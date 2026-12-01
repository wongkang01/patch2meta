"""Fetch r/leagueoflegends patch preview threads and their comments from the Arctic Shift archive.

For each Riot patch, takes threads whose title has "preview" and the patch number, posted in the three weeks
before cut(P) (00:00 UTC on the day before release, when the notes usually go up), and the comments posted
before cut(P), so the crowd sees only what was known before the notes.

Writes data/raw/crowd/threads.jsonl and data/raw/crowd/comments/<thread id>.jsonl (local, not in git).
Reruns skip threads already saved. Arctic Shift times out under load, so requests retry with backoff.

Usage: uv run python -m patch2meta.crowd.fetch [--splits dev,test] [--pro-dir data/processed]
"""

import argparse
import json
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

API = "https://arctic-shift.photon-reddit.com/api"
RAW = Path("data/raw/crowd")
SKIP = re.compile(
    r"classic|arena|\btft\b|skin|spotlight|model|aram|mayhem|swarm|wild rift|batch|\bASU\b", re.IGNORECASE
)
# A preview thread names the patch ("25.12 Patch Preview") or Phreak's video; skin, game-mode and fan posts
# that only mention a patch number are left out.
KEEP = re.compile(r"\bpatch\b|phreak", re.IGNORECASE)
MIN_COMMENTS = 20
MAX_COMMENTS = 3000


def is_preview(title: str, num_comments: int) -> bool:
    return bool(KEEP.search(title)) and not SKIP.search(title) and num_comments >= MIN_COMMENTS


def get(client: httpx.Client, path: str, params: dict) -> list[dict]:
    # Arctic Shift rate-limits with a quick 422 "Timeout. Maybe slow down a bit" that can last many minutes,
    # so pace every request and back off for up to about an hour before giving up
    for attempt in range(16):
        try:
            r = client.get(f"{API}/{path}", params=params, timeout=90)
            if r.status_code == 200:
                d = r.json()
                if d.get("error") is None:
                    time.sleep(2)
                    return d["data"] or []
        except (httpx.HTTPError, json.JSONDecodeError):
            pass
        time.sleep(min(10 * 2**attempt, 300))
    raise RuntimeError(f"Arctic Shift kept failing for {path} {params}")


def patch_tokens(patch: str, client_version: str) -> re.Pattern:
    """The patch as Reddit titles write it: 26.05, 26.5, 16.5 (client), 25.S1.2, 14.10 (but not 14.1)."""
    toks = {patch, client_version, re.sub(r"\.0(\d)$", r".\1", patch)}
    alts = "|".join(re.escape(t) for t in sorted(toks, key=len, reverse=True))
    return re.compile(rf"(?<![\w.])(?:{alts})(?!\d)", re.IGNORECASE)


def riot_patches(pro_dir: Path, splits: list[str]) -> pd.DataFrame:
    """Riot patches inside the kept pro patches of the given splits, with their cut time."""
    pm = pd.read_csv(
        pro_dir / "patch_map.csv", dtype={"patch": str, "prev_patch": str, "client_version": str}
    )
    kept = pm[pm.kept & pm.split.isin(splits)]
    wanted = {p for s in kept.riot_patches_since_prev.dropna() for p in s.split(";")} | set(kept.patch)
    rp = pm[pm.patch.isin(wanted) & pm.release_date.notna()].copy()
    rp["cut"] = pd.to_datetime(rp.release_date).dt.tz_localize(UTC) - timedelta(days=1)
    return rp


def threads_for(client: httpx.Client, patch: str, client_version: str, cut: datetime) -> list[dict]:
    pat = patch_tokens(patch, client_version)
    posts = get(
        client,
        "posts/search",
        {
            "subreddit": "leagueoflegends",
            "title": "preview",
            "after": (cut - timedelta(days=21)).strftime("%Y-%m-%d"),
            "before": cut.strftime("%Y-%m-%dT%H:%M:%S"),
            "limit": 100,
            "fields": "id,title,author,created_utc,num_comments,selftext,url",
        },
    )
    return [p for p in posts if pat.search(p["title"]) and is_preview(p["title"], p["num_comments"])]


def comments_for(client: httpx.Client, link_id: str, cut: datetime) -> list[dict]:
    out: list[dict] = []
    after = None
    while len(out) < MAX_COMMENTS:
        params = {
            "link_id": link_id,
            "limit": 100,
            "sort": "asc",
            "before": int(cut.timestamp()),
            "fields": "id,author,body,score,created_utc,parent_id",
        }
        if after is not None:
            params["after"] = after
        page = get(client, "comments/search", params)
        out += page
        if len(page) < 100:
            break
        after = page[-1]["created_utc"]
    seen, uniq = set(), []
    for c in out:
        if c["id"] not in seen:
            seen.add(c["id"])
            uniq.append(c)
    return uniq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev,test", help="pro splits to cover (train,dev,test,none)")
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"), help="where patch_map.csv is")
    args = ap.parse_args()

    (RAW / "comments").mkdir(parents=True, exist_ok=True)
    threads_path = RAW / "threads.jsonl"
    saved = {}
    if threads_path.exists():
        saved = {(t["patch"], t["id"]) for t in map(json.loads, threads_path.read_text().splitlines())}
    done_patches = {p for p, _ in saved}

    rp = riot_patches(args.pro_dir, args.splits.split(","))
    with httpx.Client(headers={"User-Agent": "patch2meta-research"}) as client:
        for row in rp.itertuples():
            if row.patch in done_patches:
                continue
            cut = row.cut.to_pydatetime()
            found = threads_for(client, row.patch, row.client_version, cut)
            rows = [{"patch": row.patch, "id": None, "cut": cut.isoformat()}]  # marks the patch as searched
            for t in found:
                cpath = RAW / "comments" / f"{t['id']}.jsonl"
                if not cpath.exists():
                    cs = comments_for(client, t["id"], cut)
                    cpath.write_text("".join(json.dumps(c) + "\n" for c in cs))
                rows.append({"patch": row.patch, "cut": cut.isoformat(), **t})
            with threads_path.open("a") as f:  # a patch is saved whole or not at all
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            print(
                f"{row.patch}: {len(found)} threads "
                + ", ".join(f"'{t['title'][:40]}' ({t['num_comments']})" for t in found)
            )


if __name__ == "__main__":
    main()
