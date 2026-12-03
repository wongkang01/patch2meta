"""Champion portraits for the demo site, fetched once from CommunityDragon and committed.

Reads CommunityDragon's champion list (id, name), whose names are the canonical names used in
prepatch_stats.parquet, downloads each square portrait, trims the frame and writes a 96 px WebP. The
build stops if any champion in prepatch_stats.parquet has no portrait, so the site never ships a hole.

Writes web/public/champions/<slug>.webp and web/public/champions/index.json (name, slug, cdragonId), which
demo/export.py reads. Needs Pillow, which is not a project dependency:

Usage: uv run --with pillow python -m patch2meta.demo.icons
"""

import io
import json
import re
from pathlib import Path

import httpx
import pandas as pd

BASE = "https://raw.communitydragon.org/latest/plugins/rcp-be-lol-game-data/global/default/v1"
OUT = Path("web/public/champions")
INDEX = OUT / "index.json"
SIZE = 96
TRIM = 0.08  # share of each side cut away: the client portraits carry a dark frame


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def main() -> None:
    from PIL import Image

    wanted = sorted(
        pd.read_parquet("data/processed/prepatch_stats.parquet", columns=["champion"]).champion.unique()
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        listed = client.get(f"{BASE}/champion-summary.json").raise_for_status().json()
        ids = {c["name"]: c["id"] for c in listed if 0 < c["id"] < 1000}  # higher ids are game-mode copies
        missing = [n for n in wanted if n not in ids]
        if missing:
            raise SystemExit(f"CommunityDragon has no champion named: {missing}")
        index = []
        for name in wanted:
            png = client.get(f"{BASE}/champion-icons/{ids[name]}.png").raise_for_status().content
            img = Image.open(io.BytesIO(png)).convert("RGB")
            w, h = img.size
            img = img.crop((int(w * TRIM), int(h * TRIM), int(w * (1 - TRIM)), int(h * (1 - TRIM))))
            img.resize((SIZE, SIZE), Image.LANCZOS).save(
                OUT / f"{slug(name)}.webp", "WEBP", quality=82, method=6
            )
            index.append({"name": name, "slug": slug(name), "cdragonId": ids[name]})
    INDEX.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(index)} portraits to {OUT}")


if __name__ == "__main__":
    main()
