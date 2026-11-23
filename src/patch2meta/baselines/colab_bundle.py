"""Pack what notebooks/zeroshot_colab.ipynb needs into one zip to upload to Colab: the code, the parsed notes
(data/processed/changes.jsonl), and person 2's patch_map.csv and prepatch_stats.parquet (under pro/).

Works with uncommitted code, so Colab does not need a pushed branch.
Usage: uv run python -m patch2meta.baselines.colab_bundle [--pro-dir data/processed]
Writes data/colab/patch2meta_colab.zip (local, not in git).
"""

import argparse
import zipfile
from pathlib import Path

OUT = Path("data/colab/patch2meta_colab.zip")
PRO_FILES = ("patch_map.csv", "prepatch_stats.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"), help="where person 2's files are")
    args = ap.parse_args()

    missing = [f for f in PRO_FILES if not (args.pro_dir / f).exists()]
    if missing:
        raise SystemExit(f"missing in {args.pro_dir}: {', '.join(missing)}; pass --pro-dir")

    files = [Path("pyproject.toml"), Path("README.md"), Path("data/processed/changes.jsonl")]
    files += [p for p in Path("src").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [p for p in Path("docs").rglob("*.md")]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.as_posix())
        for f in PRO_FILES:
            z.write(args.pro_dir / f, f"pro/{f}")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(files) + len(PRO_FILES)} files)")
    print("upload it in the notebook's first cell, or put it in Google Drive under patch2meta_zeroshot/")


if __name__ == "__main__":
    main()
