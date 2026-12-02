"""Build data/processed/ability_text.parquet from the CommunityDragon cache (see fetch.py).

One AbilityText row per kept pro patch from 10.1 on, per champion, per slot (P, Q, W, E, R):
  text    the client's plain description, no numbers
  detail  the client's tooltip template with numbers filled in, per rank ("35/60/85/110/135"):
          - before about 12.10, @Effect1Amount@ placeholders come from the client's effectAmounts
          - later, @Name@ placeholders come from the game data: the spell's DataValues, or its
            mSpellCalculations, rendered as "35/60/85 (+50% AP)"
          Placeholders that cannot be resolved become "?"; tags are stripped.
A blank `text` (CDragon ships a few, e.g. every passive in 10.12) is filled from `detail`, else from the
same ability in the previous patch.

Stored as zstd-compressed Parquet (~1.7 MB vs ~62 MB uncompressed JSONL).

Usage: uv run python -m patch2meta.cdragon.text
"""

import gzip
import json
import re
from pathlib import Path

import pandas as pd

from patch2meta.cdragon.fetch import PATCH_MAP, RAW
from patch2meta.schema import AbilityText

OUT = Path("data/processed/ability_text.parquet")
SLOTS = ("Q", "W", "E", "R")


def load_ability_text(path: Path | None = None) -> pd.DataFrame:
    """Load AbilityText rows from Parquet (default) or JSONL, with None (not NaN) for missing `detail`."""
    src = path or OUT
    if src.suffix == ".jsonl":
        df = pd.DataFrame([json.loads(line) for line in src.read_text(encoding="utf-8").splitlines()])
    else:
        df = pd.read_parquet(src)
    if "detail" in df.columns:
        df["detail"] = df["detail"].astype(object).where(df["detail"].notna(), None)
    return df


# StatByCoefficient mStat codes seen in the game data; anything else renders as "stat<n>"
STATS = {
    0: "AP",
    1: "armor",
    2: "AD",
    3: "attack speed",
    5: "MR",
    6: "move speed",
    7: "crit chance",
    11: "max health",
    12: "max mana",
    29: "lethality",
}
FORMULA = {1: "base ", 2: "bonus "}

# Before about 2021 the game data stores calculations under hashed keys, with untyped parts
OLD_CALCS, OLD_PARTS, OLD_STAT_FORMULA = "{94572284}", "{50f145c0}", "{7d3150ec}"
# Old client templates: "(+@CharAbilityPower@)" is coefficient1 of the stat, "@CharAbilityPower2@" coefficient2
CHAR_STAT = re.compile(
    r"char(abilitypower|totalphysical|bonusphysical|bonushealth|maxhealth|armor|spellblock)(\d?)"
)
CHAR_LABEL = {
    "abilitypower": "AP",
    "totalphysical": "AD",
    "bonusphysical": "bonus AD",
    "bonushealth": "bonus health",
    "maxhealth": "max health",
    "armor": "armor",
    "spellblock": "MR",
}
PLACEHOLDER = re.compile(r"@([A-Za-z0-9_.:]+?)(?:\*(-?[\d.]+))?@")
TAG = re.compile(r"<[^>]+>")


def fmt(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def ranks(values: list[float], max_level: int, mult: float = 1.0) -> str:
    """Rank values joined by "/": index 1..max_level of a 7-long array (index 0 is unused)."""
    vals = values[1 : max_level + 1] if len(values) > max_level else values
    vals = [v * mult for v in vals] or [0.0]
    if len({round(v, 4) for v in vals}) == 1:
        return fmt(vals[0])
    return "/".join(fmt(v) for v in vals)


def data_values(spell: dict) -> dict[str, list[float]]:
    dv = spell.get("DataValues") or spell.get("mDataValues") or []
    out = {}
    for d in dv:
        name = d.get("name") or d.get("mName")
        vals = d.get("values") or d.get("mValues")
        if name and vals:
            out[name.lower()] = vals
    return out


RATIO_NAME = re.compile(r"ratio|scal|coef|percent|ap$|ad$|bonus", re.IGNORECASE)


def part_type(p: dict, first: bool = True, dv: dict | None = None) -> str:
    """The __type of an untyped (pre-2021) formula part, from its fields.

    A stat ratio on AP omits mStat (0 is the default), so {"mDataValue": "APRatio"} looks like a flat value:
    treat it as a ratio when its name says so, or when it is not the first part and every value is small.
    """
    if "mSubparts" in p:
        return "SumOfSubPartsCalculationPart"
    if "mNumber" in p:
        return "NumberCalculationPart"
    if "mEffectIndex" in p:
        return "EffectValueCalculationPart"
    if "mDataValue" in p:
        name = str(p["mDataValue"])
        vals = (dv or {}).get(name.lower(), [])
        small = bool(vals) and max(abs(v) for v in vals) <= 2
        if "mStat" in p or RATIO_NAME.search(name) or (not first and small):
            return "StatByNamedDataValueCalculationPart"
        return "NamedDataValueCalculationPart"
    if "mCoefficient" in p or "mStat" in p:
        return "StatByCoefficientCalculationPart"
    if "mStartValue" in p:
        return "ByCharLevelInterpolationCalculationPart"
    return "unknown"


class Calc:
    """Renders a GameCalculation as rank values plus scaling terms, e.g. "35/60/85 (+50% AP)"."""

    def __init__(self, spell: dict, effects: dict[str, list[float]], max_level: int):
        self.dv = data_values(spell)
        calcs = spell.get("mSpellCalculations") or spell.get(OLD_CALCS) or {}
        self.calcs = {k.lower(): v for k, v in calcs.items()}
        self.effects = effects
        self.n = max_level

    def part(self, p: dict, depth: int, first: bool = True) -> tuple[list[float] | None, list[str]]:
        """(per-rank numbers or None, scaling strings) for one formula part."""
        t = p.get("__type") or part_type(p, first, self.dv)
        if "mStatFormula" not in p and OLD_STAT_FORMULA in p:
            p = {**p, "mStatFormula": p[OLD_STAT_FORMULA]}
        zero = [0.0] * 7
        if t == "NamedDataValueCalculationPart":
            return self.dv.get(str(p.get("mDataValue", "")).lower()), []
        if t == "NumberCalculationPart":
            return [p.get("mNumber", 0.0)] * 7, []
        if t == "EffectValueCalculationPart":
            return self.effects.get(f"effect{p.get('mEffectIndex', 1)}amount"), []
        if t in ("StatByCoefficientCalculationPart", "StatByNamedDataValueCalculationPart"):
            stat = FORMULA.get(p.get("mStatFormula", 0), "") + STATS.get(
                p.get("mStat", 0), f"stat{p.get('mStat')}"
            )
            if t == "StatByCoefficientCalculationPart":
                coef = fmt(p.get("mCoefficient", 0.0) * 100)
            else:
                vals = self.dv.get(str(p.get("mDataValue", "")).lower())
                coef = ranks([v * 100 for v in vals], self.n) if vals else "?"
            return zero, [f"(+{coef}% {stat})"]
        if t == "ByCharLevelInterpolationCalculationPart":
            lo, hi = p.get("mStartValue", 0.0), p.get("mEndValue", 0.0)
            return zero, [f"({fmt(lo)} to {fmt(hi)} by level)"]
        if t == "SumOfSubPartsCalculationPart" and depth < 5:
            return self.parts(p.get("mSubparts", []), depth + 1)
        return None, ["(?)"]  # a part type this renderer does not handle

    def parts(self, parts: list[dict], depth: int) -> tuple[list[float] | None, list[str]]:
        total, scal, ok = [0.0] * 7, [], False
        for i, p in enumerate(parts):
            vals, s = self.part(p, depth, first=i == 0)
            if vals is not None:
                total = [a + b for a, b in zip(total, list(vals) + [0.0] * (7 - len(vals)))]
                ok = ok or any(vals)
            scal += s
        return (total if ok else None), scal

    def render(self, name: str, mult: float, depth: int = 0) -> str | None:
        c = self.calcs.get(name)
        if c is None or depth > 3:
            return None
        if c.get("__type") == "GameCalculationModified":
            inner = str(c.get("mModifiedGameCalculation", "")).lower()
            m = c.get("mMultiplier", {})
            factor = m.get("mNumber", 1.0) if isinstance(m, dict) else 1.0
            return self.render(inner, mult * factor, depth + 1)
        vals, scal = self.parts(c.get("mFormulaParts") or c.get(OLD_PARTS) or [], depth)
        if c.get("mDisplayAsPercent"):
            mult *= 100
        num = ranks(vals, self.n, mult) if vals else ""
        pct = "%" if c.get("mDisplayAsPercent") and num else ""
        return " ".join(x for x in [num + pct, *scal] if x) or None


def render(template: str | None, spell: dict | None, client_spell: dict) -> str | None:
    if not template:
        return None
    max_level = client_spell.get("maxLevel") or 5
    effects = {k.lower(): v for k, v in (client_spell.get("effectAmounts") or {}).items()}
    calc = Calc(spell or {}, effects, max_level)
    coefs = client_spell.get("coefficients") or {}

    def sub(m: re.Match) -> str:
        name, mult = m.group(1).lower(), float(m.group(2) or 1)
        cs = CHAR_STAT.fullmatch(name)
        if cs:
            coef = coefs.get(f"coefficient{cs.group(2) or 1}")
            return f"{fmt(coef * 100)}% {CHAR_LABEL[cs.group(1)]}" if coef else "?"
        if name in effects and any(effects[name]):
            return ranks(effects[name], max_level, mult)
        if name in calc.dv:
            return ranks(calc.dv[name], max_level, mult)
        r = calc.render(name, mult)
        return r if r is not None else "?"

    text = template.replace("<br>", " ").replace("<br/>", " ")
    text = re.sub(r"@SpellModifierDescriptionAppend@", "", text)
    text = PLACEHOLDER.sub(sub, text)
    text = TAG.sub("", re.sub(r"%i:[A-Za-z]+%", "", text))  # drop inline icon codes
    return re.sub(r"\s+", " ", text).strip() or None


def plain(s: str | None) -> str:
    return re.sub(r"\s+", " ", TAG.sub(" ", (s or "").replace("<br>", " "))).strip()


def game_spells(alias: str, game: dict | None) -> list[dict | None]:
    """The game-data spell objects for Q, W, E, R, from the root record's spellNames."""
    if not game:
        return [None] * 4
    lower = {k.lower(): v for k, v in game.items()}
    root = next((v for k, v in lower.items() if k.endswith("/characterrecords/root")), {})
    out = []
    for name in (root.get("spellNames") or [])[:4]:
        o = lower.get(f"characters/{alias.lower()}/spells/{name.lower()}")
        out.append(o["mSpell"] if o else None)
    return out + [None] * (4 - len(out))


def champion_rows(patch: str, data: dict) -> list[AbilityText]:
    c = data["client"]
    if c is None:
        return []
    rows = [
        AbilityText(
            patch=patch,
            champion=c["name"],
            slot="P",
            name=c["passive"]["name"] or "",
            text=plain(c["passive"]["description"]),
            detail=None,
        )
    ]
    spells = {s["spellKey"].upper(): s for s in c["spells"] if s.get("spellKey")}
    for slot, gs in zip(SLOTS, game_spells(c["alias"], data["game"])):
        s = spells.get(slot)
        if s is None:
            continue
        rows.append(
            AbilityText(
                patch=patch,
                champion=c["name"],
                slot=slot,
                name=s["name"] or "",
                text=plain(s["description"]),
                detail=render(s.get("dynamicDescription"), gs, s),
            )
        )
    return rows


def main() -> None:
    versions = pd.read_csv(RAW / "versions.csv", dtype=str).set_index("patch")["folder"]
    pm = pd.read_csv(PATCH_MAP, dtype=str)
    kept = [p for p in pm.loc[pm["kept"] == "True", "patch"] if p in versions.index]
    out_rows: list[dict] = []
    filled = 0
    last: dict[tuple[str, str], str] = {}  # (champion, slot) -> text of the latest patch written
    cache: dict[str, list[dict]] = {}  # folder -> rows, reused by patches sharing a folder
    for patch in kept:
        folder = versions[patch]
        if folder not in cache:
            rows = []
            for path in sorted((RAW / folder).glob("*.json.gz")):
                if path.name == "summary.json.gz":
                    continue
                with gzip.open(path, "rt", encoding="utf-8") as g:
                    rows += [r.model_dump() for r in champion_rows(patch, json.load(g))]
            cache = {folder: rows}
        for r in cache[folder]:
            r = {**r, "patch": patch}
            key = (r["champion"], r["slot"])
            if not r["text"].strip():
                # a few versions ship blank descriptions (every passive in 10.12): use the rendered
                # tooltip, else the same ability's text from the previous patch
                r["text"] = r["detail"] or last.get(key, "")
                filled += 1
            last[key] = r["text"]
            out_rows.append(r)
    pd.DataFrame(out_rows).to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {len(out_rows)} rows for {len(kept)} patches to {OUT}; {filled} blank descriptions filled")


if __name__ == "__main__":
    main()
