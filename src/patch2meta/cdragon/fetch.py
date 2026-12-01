"""Download champion ability data from CommunityDragon for every patch from 10.1 onward.

Per CommunityDragon version (the game client version from data/processed/patch_map.csv), saves:
  data/raw/cdragon/<version>/summary.json.gz        champion list (id, name, alias)
  data/raw/cdragon/<version>/<alias>.json.gz         trimmed client data and game data for one champion:
      "client": name, passive and spells (names, descriptions, effectAmounts, cooldown, cost)
      "game":   the champion's root record and the spell objects it uses (DataValues, calculations)
Only the fields later steps read are kept, so the cache stays around 150 MB instead of several GB.

Usage: uv run python -m patch2meta.cdragon.fetch [--start 10.1] [--stop 16.23] [--versions 10.1,16.23]
Reruns skip files already on disk. Requests are throttled and retried with backoff.
"""

import argparse
import gzip
import json
import re
import time
from pathlib import Path

import httpx
import pandas as pd

BASE = "https://raw.communitydragon.org"
CLIENT = "plugins/rcp-be-lol-game-data/global/default/v1"
HEADERS = {"User-Agent": "patch2meta-research/0.1 (university course project)"}
RAW = Path("data/raw/cdragon")
PATCH_MAP = Path("data/processed/patch_map.csv")
DELAY_S = 0.5  # about 2 requests per second
DEADLINE_S = 45  # give up on one download after this long and retry
FIRST = "10.1"

CLIENT_SPELL_KEYS = (
    "spellKey",
    "name",
    "description",
    "dynamicDescription",
    "effectAmounts",
    "coefficients",
    "cooldown",
    "cost",
    "range",
    "maxLevel",
    "ammo",
)


def vkey(version: str) -> tuple[int, int]:
    major, minor = re.match(r"(\d+)\.(\d+)", version).groups()
    return int(major), int(minor)


def available_versions(client: httpx.Client) -> list[str]:
    html = client.get(f"{BASE}/").text  # one request; a stall here is caught by the client timeout
    return sorted(set(re.findall(r'href="(\d+\.\d+)/"', html)), key=vkey)


def folder_for(client_version: str, available: list[str]) -> str:
    """The CDragon folder for a client version: itself, or the latest folder at or before it.

    Hotfix patches ("10.16b") and the odd missing folder (10.17) share data with the previous one.
    """
    want = vkey(client_version)
    best = [v for v in available if vkey(v) <= want]
    return best[-1]


def version_table(available: list[str]) -> pd.DataFrame:
    """patch -> CDragon folder, for every patch in the patch map from 10.1 on."""
    pm = pd.read_csv(PATCH_MAP, dtype=str)
    pm = pm[pm["client_version"].map(vkey) >= vkey(FIRST)].copy()
    pm["folder"] = pm["client_version"].map(lambda v: folder_for(v, available))
    return pm[["patch", "client_version", "folder"]]


class Stalled(Exception):
    pass


def download(client: httpx.Client, url: str) -> tuple[int, bytes]:
    """One GET with a hard deadline: httpx's timeouts are per read, so a trickling stall never ends."""
    start = time.monotonic()
    with client.stream("GET", url) as r:
        chunks = []
        for chunk in r.iter_bytes():
            chunks.append(chunk)
            if time.monotonic() - start > DEADLINE_S:
                raise Stalled(url)
        return r.status_code, b"".join(chunks)


_last_request = 0.0


def throttle() -> None:
    """Start requests at least DELAY_S apart; time spent downloading counts toward the gap."""
    global _last_request
    wait = _last_request + DELAY_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


def get(client: httpx.Client, url: str, tries: int = 6):
    """Parsed JSON from a GET, with throttling and backoff. Returns None on 404."""
    for attempt in range(tries):
        throttle()
        try:
            status, body = download(client, url)
        except (httpx.HTTPError, Stalled) as e:
            print(f"  retry {attempt + 1}: {type(e).__name__} {url}", flush=True)
            time.sleep(2**attempt)
            continue
        if status == 404:
            return None
        if status == 200:
            return json.loads(body)
        print(f"  retry {attempt + 1}: HTTP {status} {url}", flush=True)
        time.sleep(2**attempt * (5 if status == 429 else 1))
    raise RuntimeError(f"giving up on {url}")


def write_gz(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    tmp.replace(path)  # atomic, so a killed run never leaves a half-written file


def read_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def trim_client(c: dict) -> dict:
    p = c.get("passive") or {}
    return {
        "id": c["id"],
        "name": c["name"],
        "alias": c["alias"],
        "passive": {k: p.get(k) for k in ("name", "description")},
        "spells": [{k: s.get(k) for k in CLIENT_SPELL_KEYS} for s in c.get("spells", [])],
    }


def trim_game(alias: str, b: dict) -> dict:
    """The root record plus every spell object under Characters/<alias>/Spells/."""
    prefix = f"characters/{alias.lower()}/"
    out = {}
    for k, o in b.items():
        kl = k.lower()
        if not kl.startswith(prefix) or not isinstance(o, dict):
            continue
        if kl.endswith("/characterrecords/root"):
            out[k] = o
        elif "mSpell" in o:
            out[k] = {"mScriptName": o.get("mScriptName"), "mSpell": o["mSpell"]}
    return out


def is_champion(row: dict) -> bool:
    # id -1 is "None"; ids in the tens of thousands are game-mode copies (e.g. Jade_Annie)
    return 0 < row["id"] < 1000


def previous_cached(folder: str) -> Path | None:
    """The latest cached version before `folder` that has a champion list."""
    earlier = [p for p in RAW.iterdir() if p.is_dir() and re.fullmatch(r"\d+\.\d+", p.name)]
    earlier = [p for p in earlier if vkey(p.name) < vkey(folder) and (p / "summary.json.gz").exists()]
    return max(earlier, key=lambda p: vkey(p.name)) if earlier else None


def fetch_version(client: httpx.Client, folder: str) -> tuple[int, int]:
    """Fetch one version. Some versions (e.g. 11.7) have game data but no client data on CDragon:
    their champion list and descriptions then come from the previous cached version, marked with
    "client_from", while the numbers still come from this version's game data."""
    d = RAW / folder
    d.mkdir(parents=True, exist_ok=True)
    sp = d / "summary.json.gz"
    prev = previous_cached(folder)
    if sp.exists():
        summary = read_gz(sp)
    else:
        rows = get(client, f"{BASE}/{folder}/{CLIENT}/champion-summary.json")
        if rows is None:
            if prev is None:
                raise RuntimeError(f"{folder}: no champion list and no earlier version to borrow it from")
            print(f"  {folder}: no client data on CDragon, borrowing champion list from {prev.name}")
            summary = read_gz(prev / "summary.json.gz")
        else:
            summary = [{k: x[k] for k in ("id", "name", "alias")} for x in rows if is_champion(x)]
        write_gz(sp, summary)
    fetched = missing = 0
    for ch in summary:
        path = d / f"{ch['alias']}.json.gz"
        if path.exists():
            continue
        c = get(client, f"{BASE}/{folder}/{CLIENT}/champions/{ch['id']}.json")
        client_from = folder
        trimmed = trim_client(c) if c is not None else None
        if trimmed is None and prev is not None and (prev / path.name).exists():
            trimmed, client_from = read_gz(prev / path.name)["client"], prev.name
        a = ch["alias"].lower()
        b = get(client, f"{BASE}/{folder}/game/data/characters/{a}/{a}.bin.json")
        if trimmed is None or b is None:
            missing += 1
            print(f"  {folder} {ch['alias']}: client {trimmed is not None}, game {b is not None}")
        write_gz(
            path,
            {
                "client": trimmed,
                "client_from": client_from,
                "game": trim_game(ch["alias"], b) if b is not None else None,
            },
        )
        fetched += 1
    return fetched, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=FIRST, help="first client version (inclusive)")
    ap.add_argument("--stop", default=None, help="last client version (inclusive)")
    ap.add_argument("--versions", default=None, help="comma-separated folders, overrides start/stop")
    args = ap.parse_args()

    with httpx.Client(headers=HEADERS, timeout=30) as client:
        table = version_table(available_versions(client))
        RAW.mkdir(parents=True, exist_ok=True)
        table.to_csv(RAW / "versions.csv", index=False)
        folders = sorted(set(table["folder"]), key=vkey)
        if args.versions:
            folders = args.versions.split(",")
        else:
            folders = [f for f in folders if vkey(f) >= vkey(args.start)]
            if args.stop:
                folders = [f for f in folders if vkey(f) <= vkey(args.stop)]
        print(f"{len(folders)} versions to check")
        failed = []
        for folder in folders:
            t = time.time()
            try:
                fetched, missing = fetch_version(client, folder)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError, httpx.HTTPError) as e:
                # keep going overnight; a rerun retries this version
                failed.append(folder)
                print(f"{folder}: FAILED {type(e).__name__}: {e}", flush=True)
                continue
            print(f"{folder}: fetched {fetched}, missing {missing}, {time.time() - t:.0f}s", flush=True)
        print(f"done; failed versions: {failed or 'none'}", flush=True)


if __name__ == "__main__":
    main()
