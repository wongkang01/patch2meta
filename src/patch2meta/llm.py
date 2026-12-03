"""Shared helper for LLM calls (person 5): block labels, crowd extraction, zero-shot baseline.

Two backends: Anthropic's API (`run`), and any OpenAI-compatible endpoint (`run_openai`): OpenRouter (Qwen3
for the zero-shot baseline) or a vLLM server.

Every call asks for JSON that matches a schema (structured outputs), so a reply either parses or fails.
Results are appended to a JSONL cache keyed by custom_id, so a rerun only sends the jobs that are missing;
delete the cache file to start over. Batch mode (the default) costs half and usually finishes within an
hour; the batch id is saved next to the cache so an interrupted run picks the same batch up again.

Credentials go in .env (or the environment), never in git: ANTHROPIC_API_KEY for Anthropic, OPENROUTER_API_KEY
for OpenRouter. A local vLLM server needs none.
"""

import json
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import anthropic
import httpx
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "claude-opus-5-5"
# US$ per million input and output tokens, standard rate; batches cost half
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Job:
    custom_id: str  # [a-zA-Z0-9_-]{1,64}
    system: str  # shared across jobs, so it is cached
    user: str


Schema = dict | Callable[[str], dict]  # one JSON schema, or one per custom_id


def _params(job: Job, schema: Schema, model: str, effort: str, max_tokens: int) -> dict:
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": [{"type": "text", "text": job.system, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": job.user}],
        "output_config": {
            "effort": effort,
            "format": {
                "type": "json_schema",
                "schema": schema(job.custom_id) if callable(schema) else schema,
            },
        },
    }


def estimate(jobs: list[Job], model: str, out_tokens: int, batch: bool = True) -> str:
    """Rough cost before sending: about 3.5 characters per token, the shared system prompt read from cache
    after the first job, and `out_tokens` of output (thinking included) per job."""
    if not jobs:
        return "nothing to send"
    p_in, p_out = PRICES.get(model, PRICES[DEFAULT_MODEL])
    sys_tok = len(jobs[0].system) / 3.5
    user_tok = sum(len(j.user) for j in jobs) / 3.5
    cost = (sys_tok * 1.25 + sys_tok * 0.1 * (len(jobs) - 1) + user_tok) * p_in / 1e6
    cost += len(jobs) * out_tokens * p_out / 1e6
    if batch:
        cost /= 2
    return (
        f"{len(jobs)} requests, ~{(sys_tok * len(jobs) + user_tok) / 1e6:.2f}M input tokens, "
        f"~{len(jobs) * out_tokens / 1e6:.2f}M output tokens, about US${cost:.2f} on {model}"
        f"{' (batch)' if batch else ''}"
    )


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return {r["custom_id"]: r["output"] for r in rows}


def _parse(message) -> dict:
    if message.stop_reason in ("refusal", "max_tokens"):
        raise ValueError(f"stop_reason={message.stop_reason}")
    text = next(b.text for b in message.content if b.type == "text")
    return json.loads(text)


def _usage(usage) -> dict:
    return {
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "cache_read": usage.cache_read_input_tokens or 0,
    }


def _append(path: Path, custom_id: str, output: dict, usage: dict) -> None:
    row = {"custom_id": custom_id, "output": output, "usage": usage}
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def run(
    jobs: list[Job],
    schema: Schema,
    cache: Path,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = "low",
    max_tokens: int = 16000,
    batch: bool = True,
    workers: int = 4,
) -> dict[str, dict]:
    """Send the jobs not yet in `cache`, append their parsed JSON to it, and return the whole cache."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = load_cache(cache)
    todo = [j for j in jobs if j.custom_id not in done]
    if not todo:
        return done
    client = anthropic.Anthropic()
    if batch:
        _run_batch(client, todo, schema, cache, model, effort, max_tokens)
    else:
        _run_direct(client, todo, schema, cache, model, effort, max_tokens, workers)
    return load_cache(cache)


def _run_direct(client, todo, schema, cache, model, effort, max_tokens, workers) -> None:
    def one(job: Job):
        try:
            msg = client.messages.create(**_params(job, schema, model, effort, max_tokens))
            return job.custom_id, _parse(msg), _usage(msg.usage), None
        except (anthropic.APIError, ValueError, StopIteration) as e:
            return job.custom_id, None, None, e

    with ThreadPoolExecutor(workers) as pool:
        for i, (cid, out, usage, err) in enumerate(pool.map(one, todo), 1):
            if err is not None:
                print(f"  {cid}: failed ({err}); rerun to retry")
                continue
            _append(cache, cid, out, usage)
            if i % 10 == 0:
                print(f"  {i}/{len(todo)} done")


def _run_batch(client, todo, schema, cache, model, effort, max_tokens) -> None:
    id_file = cache.with_suffix(".batch")
    batch_id = id_file.read_text().strip() if id_file.exists() else None
    if batch_id is None:
        requests = [
            Request(
                custom_id=j.custom_id,
                params=MessageCreateParamsNonStreaming(**_params(j, schema, model, effort, max_tokens)),
            )
            for j in todo
        ]
        batch_id = client.messages.batches.create(requests=requests).id
        id_file.write_text(batch_id)
        print(f"  submitted batch {batch_id} ({len(todo)} requests)")
    else:
        print(f"  resuming batch {batch_id}")
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(
            f"  {b.processing_status}: {c.processing} processing, {c.succeeded} succeeded, {c.errored} errored"
        )
        time.sleep(60)
    failed = 0
    for r in client.messages.batches.results(batch_id):
        if r.result.type != "succeeded":
            failed += 1
            continue
        try:
            _append(cache, r.custom_id, _parse(r.result.message), _usage(r.result.message.usage))
        except (ValueError, StopIteration, json.JSONDecodeError):
            failed += 1
    id_file.unlink()
    if failed:
        print(f"  {failed} requests failed or did not parse; rerun to resend them")


OPENROUTER = "https://openrouter.ai/api/v1"


def openai_key() -> str | None:
    """Key for an OpenAI-compatible service, from .env: LLM_API_KEY, or OPENROUTER_API_KEY. None for local vLLM."""
    return os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")


def list_models(base_url: str, contains: str = "") -> list[dict]:
    """The server's models whose id contains `contains`, as the /models endpoint returns them."""
    key = openai_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    r = httpx.get(f"{base_url.rstrip('/')}/models", headers=headers, timeout=60)
    r.raise_for_status()
    return [m for m in r.json()["data"] if contains.lower() in m["id"].lower()]


# Qwen3 models with a thinking switch, e.g. qwen/qwen3-32b, qwen/qwen3-235b-a22b (not ...-2507)
HYBRID_QWEN3 = re.compile(r"^qwen/qwen3-\d+b(-a\d+b)?$")


def run_openai(
    jobs: list[Job],
    schema: Schema,
    cache: Path,
    *,
    model: str,
    base_url: str = OPENROUTER,
    max_tokens: int = 4000,
    think: bool = False,
    workers: int = 1,
    timeout: float = 1800,
) -> dict[str, dict]:
    """Like `run`, against an OpenAI-compatible chat endpoint: OpenRouter, or a vLLM server.

    The answer must match the JSON schema (`response_format`). On OpenRouter the request also asks only for
    providers that support every parameter sent (so the schema is enforced, not ignored), and turns Qwen3's
    thinking on or off with `reasoning.enabled` (hybrid Qwen3 models only: the 2507 instruct models have no
    switch, and their providers reject the parameter); on vLLM, thinking is switched with `chat_template_kwargs`.
    OpenRouter's free models allow 20 requests a minute and 50 a day (1,000 once US$10 of credit was bought);
    a 429 is retried after a minute, twice.
    """
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = load_cache(cache)
    todo = [j for j in jobs if j.custom_id not in done]
    if not todo:
        return done
    openrouter = "openrouter.ai" in base_url
    key = openai_key()
    if openrouter and not key:
        raise SystemExit("put OPENROUTER_API_KEY=... in .env")
    headers = {"Authorization": f"Bearer {key}"} if key else {}

    def one(job: Job):
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0.6 if think else 0.7,  # Qwen3's recommended settings for each mode
            "top_p": 0.95 if think else 0.8,
            "messages": [{"role": "system", "content": job.system}, {"role": "user", "content": job.user}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": schema(job.custom_id) if callable(schema) else schema,
                },
            },
        }
        if openrouter:
            body["provider"] = {"require_parameters": True}
            if HYBRID_QWEN3.match(model):
                body["reasoning"] = {"enabled": think}
        else:
            body["chat_template_kwargs"] = {"enable_thinking": think}
        try:
            for attempt in range(3):
                r = httpx.post(
                    f"{base_url.rstrip('/')}/chat/completions", json=body, headers=headers, timeout=timeout
                )
                if r.status_code != 429 or attempt == 2:
                    break
                time.sleep(60)
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}: {r.text[:300]}")
            d = r.json()
            if "error" in d:
                raise ValueError(str(d["error"])[:300])
            choice = d["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("hit max_tokens; raise --max-tokens")
            text = (choice["message"].get("content") or "").split("</think>")[-1].strip()
            if not text:
                raise ValueError("empty answer")
            u = d.get("usage") or {}
            usage = {"input": u.get("prompt_tokens"), "output": u.get("completion_tokens"), "cache_read": 0}
            return job.custom_id, json.loads(text), usage, None
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as e:
            return job.custom_id, None, None, e

    with ThreadPoolExecutor(workers) as pool:
        for cid, out, usage, err in pool.map(one, todo):
            if err is not None:
                print(f"  {cid}: failed ({err}); rerun to retry")
                continue
            _append(cache, cid, out, usage)
            print(f"  {cid} done ({usage['input']} tokens in, {usage['output']} out)")
    return load_cache(cache)
