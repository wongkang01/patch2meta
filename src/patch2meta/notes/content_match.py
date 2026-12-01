"""Content-based rationale fallback matcher for gameplay blocks that have no name-matched rationale.

Called by `notes.riot.attach` only when a gameplay ChangeBlock still has `rationale is None` after
exact/loose heading matching. Uses non-recipe card body text, normalized old => new numeric pairs,
universal stat-delta / base-stat rounding rules, wiki sub-entity prefixes, and fuzzy/compound
heading checks to recover missed rationales (especially system blocks and class/group cards).
"""

from __future__ import annotations

import difflib
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from patch2meta.notes.riot import RiotBlock
    from patch2meta.schema import ChangeBlock

_ARROW = re.compile(r"\s*(?:⇒|→|->|>>)\s*")
_NUM_TOKEN = re.compile(r"\b\d+:\d{2}\b|\b1/0\.\d+\b|\b\d+(?:\.\d+)?%?")
_DELTA_SPEC_RE = re.compile(
    r"\b(base health|health growth|armor growth|magic resist(?:ance)? growth|"
    r"base armor|base magic resist(?:ance)?|base attack damage|base mana)\s*[:\-]?\s*([+-]\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_SIGNPOST_ONLY = re.compile(r"^(?:finally,\s+we've got|below are|here are|the following)", re.IGNORECASE)
_RECIPE_ONLY_LINE = re.compile(
    r"^(?:now builds into|no longer builds into|removed from .*? recipe|added to .*? recipe|"
    r"builds into .*? instead of|now builds from|no longer builds from)\b",
    re.IGNORECASE,
)
_BUILD_PATH_LINE = re.compile(
    r"^(?:build path|recipe|builds from|components?|combines from|upgrades? from)\s*:|"
    r"\+\s*\d+\s*g(?:old)?\b",
    re.IGNORECASE,
)
_ENTITY_SECTION_RE = re.compile(
    r"^(?:champions|items|runes|epic items|mythic items|legendary items|new items|updated items|"
    r"updated legendary items|new legendary items|legendary items balance changes|other items|"
    r"removed items|basic, starter & support items|fighter and diver items|mage items|"
    r"tank items|tank and support tank items|marksman items|marksmen items|enchanter items|lethality items|"
    r"support items|starting items|ap assassin items|assassin items|new and updated items|"
    r"critical strike item changes)$",
    re.IGNORECASE,
)
_NON_GAMEPLAY_SEC = re.compile(
    r"behavioral|player behavior|client|shop updates?|new item shop|in-game chat|chat restriction|surrender|"
    r"ping adjustments?|competitive|end of season|season start|vanguard|challenges|progression|event missions|"
    r"refund tokens|system requirements|min spec|macos|opengl|wasd|demacia rising|into the arcane|"
    r"related articles|you are here|your shop|champ select|sanctum|battle pass|objective planning|"
    r"account|streamer mode|voice|honor|clash|esports|worlds|msi|twitch|prime|loot|icymi|"
    r"spectator|queue declining",
    re.IGNORECASE,
)
_ENTITY_GROUP_HEADING_RE = re.compile(
    r"\b(?:items?|runes?|champions?|shards?|rune stat|potions?|grievous|energized|monster hunter|"
    r"support|magic resistance|radii|radius|pets?|pings?|tether|comeback|companion|buff sharing|"
    r"funnel|immolate|ability proc|gameplay quality|ornn|masterwork|tear|lethality|enchanter|"
    r"tank|mage|fighter|marksman|assassin|adc|boots|row \d|slot \d|durability|base stat|cleanup|"
    r"feats? of strength|role quest|other vision|long-range|detailed information|empowered|"
    r"area of effect|dot|aoe|on-ability|vgu|asu|visual update|other changes|item shop|trinket|"
    r"challenging smite|smite|relic shield line|other champion|lane swap|catchup experience)\b",
    re.IGNORECASE,
)
_SYSTEM_GROUP_HEADING_RE = re.compile(
    r"\b(?:vision|bount(?:y|ies)|jungle|turrets?|minions?|dragons?|drakes?|herald|baron|voidgrub|"
    r"atakhan|scuttl|smite|teleport|heal|shield|lifesteal|life steal|slow resist|attack speed|"
    r"critical strike|ability haste|role quest|feats? of strength|death|respawn|fountain|"
    r"homeguard|alcove|brush|terrain|map|rift|cap|gold|xp|experience|wave|plat(?:e|ing)|assist|"
    r"patience|fog of war|faelight|ward|hex-?gate|tower|inhibitor|nexus|camp|buff|monster|gromp|"
    r"krug|raptor|wol(?:f|ves)|sentinel|brambleback|cinders|insight|plant|cone|honeyfruit|scryer|"
    r"durability|base stat|stat update|system|grievous|ping|tether|catchup)\b",
    re.IGNORECASE,
)
_META_WIKI_NAMES = {"tooltips", "removed items", "general", "new items", "updated items"}
_PAIRED_ITEMS = [
    frozenset({"archangelsstaff", "seraphsembrace"}),
    frozenset({"wintersapproach", "fimbulwinter"}),
    frozenset({"manamune", "muramana"}),
    frozenset({"spellthiefsedge", "frostfang", "shardoftrueice"}),
    frozenset({"spectralsickle", "harrowingcrescent", "blackmistscythe"}),
    frozenset({"relicshield", "targonsbuckler", "bulwarkofthemountain"}),
    frozenset({"steelshoulderguards", "runesteelspaulders", "pauldronsofwhiterock"}),
]
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "into", "now", "are", "was", "were",
    "has", "have", "had", "not", "but", "can", "will", "all", "per", "when", "they", "their",
    "its", "his", "her", "you", "your", "more", "less", "than", "also", "been", "only", "new",
    "old", "removed", "changed", "increased", "decreased", "reduced", "updated", "fixed", "bug",
    "effect", "longer", "based", "instead", "additional", "while", "after", "before", "during",
    "upon", "each", "every", "first", "other", "same", "does", "note", "unchanged", "undocumented",
    "there", "these", "those", "which", "where", "being", "some", "make", "making", "made",
    "just", "very", "much", "many", "most", "such", "both", "about", "over", "under", "between",
    "through", "still", "because", "should", "would", "could", "here", "what", "them", "then",
    "well", "even", "back", "down", "like", "take", "taking", "give", "giving",
    "champions", "champion", "enemies", "enemy", "target", "targets", "seconds", "second",
    "units", "level", "levels", "value", "values", "bonus", "base", "total",
}  # fmt: skip


def is_build_path_line(text: str) -> bool:
    return bool(_BUILD_PATH_LINE.search(text))


def is_signpost(text: str | None) -> bool:
    return bool(text and _SIGNPOST_ONLY.match(text.strip()))


def _norm_quotes(s: str) -> str:
    return s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')


def _stem(w: str) -> str:
    if len(w) <= 4:
        return w
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 5 and w[-3] in ("s", "x", "z", "h"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _tokenize_words(text: str) -> set[str]:
    text = _norm_quotes(text).lower().replace("hex-gate", "hextech gate").replace("hexgate", "hextech gate")
    out: set[str] = set()
    for w in re.findall(r"[a-z]{3,}", text):
        if w not in _STOPWORDS:
            sw = _stem(w)
            if sw not in _STOPWORDS and len(sw) >= 3:
                out.add(sw)
    return out


def _norm_stat_name(s: str) -> str:
    low = s.lower()
    if "health growth" in low:
        return "health_growth"
    if "base health" in low and "regen" not in low:
        return "base_health"
    if "armor growth" in low:
        return "armor_growth"
    if "magic resist" in low and "growth" in low:
        return "mr_growth"
    if "base armor" in low:
        return "base_armor"
    if "base magic resist" in low or "base mr" in low:
        return "base_mr"
    if "attack damage growth" in low or "ad growth" in low:
        return "ad_growth"
    if "base attack damage" in low or "base ad" in low:
        return "base_ad"
    if "mana growth" in low:
        return "mana_growth"
    if "base mana" in low and "regen" not in low:
        return "base_mana"
    if "mana regen" in low and "growth" in low:
        return "mpregen_growth"
    if "mana regen" in low:
        return "base_mpregen"
    if "health regen" in low and "growth" in low:
        return "hpregen_growth"
    if "health regen" in low:
        return "base_hpregen"
    return ""


def extract_pairs(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for m in _ARROW.finditer(text):
        left = text[max(0, m.start() - 80) : m.start()].strip()
        right = text[m.end() : min(len(text), m.end() + 80)].strip()
        if ":" in left:
            left = left.rsplit(":", 1)[-1].strip()
        right = re.split(r"\n|(?<=[.)%0-9])\s+[A-Z][a-z]+(?:\s+[A-Z]?[a-z]+){0,3}\s*:", right)[0].strip()
        if left and right:
            pairs.append((left, right))
    return pairs


def extract_delta_specs(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in _DELTA_SPEC_RE.finditer(text):
        st = _norm_stat_name(m.group(1))
        if st:
            try:
                out[st] = float(m.group(2))
            except ValueError:
                pass
    return out


def is_rounding_cleanup(body: str, heading: str, section: str) -> bool:
    return bool(
        re.search(r"rounded to the nearest", body, re.IGNORECASE)
        and re.search(
            r"base stat|base ad|base mr|base hp|base health|mana regen",
            f"{body} {heading} {section}",
            re.IGNORECASE,
        )
    )


def _extract_nums(s: str) -> list[str]:
    out: list[str] = []
    for tok in _NUM_TOKEN.findall(s):
        if ":" in tok:
            out.append(tok)
        elif tok.startswith("1/0."):
            try:
                denom = float(tok.split("/")[1])
                out.append(f"{round(1.0 / denom, 1):g}")
            except (ValueError, ZeroDivisionError):
                pass
        else:
            is_pct = tok.endswith("%")
            num_s = tok[:-1] if is_pct else tok
            try:
                out.append(f"{float(num_s):g}" + ("%" if is_pct else ""))
            except ValueError:
                pass
    return out


def _strip_pct(tok: str) -> str:
    return tok.removesuffix("%")


def _side_matches(wiki_str: str, riot_str: str) -> tuple[bool, bool]:
    wn, rn = _extract_nums(wiki_str), _extract_nums(riot_str)
    if not wn or not rn:
        return False, False
    wb, rb = [_strip_pct(x) for x in wn], [_strip_pct(x) for x in rn]
    if wb == rb:
        strong = len(wb) >= 2 or any((":" in x or "." in x or float(x) >= 10) for x in wb)
        return True, strong
    if len(wb) == 2 and len(rb) >= 2 and wb[0] == rb[0] and (wb[-1] == rb[-1] or wb[-1] in rb[1:6]):
        return True, True
    if len(wb) >= 3 and len(rb) >= 2 and wb[0] == rb[0] and wb[-1] in rb:
        return True, True
    if len(wb) == 1 and wb[0] == rb[0]:
        x = wb[0]
        is_pct = wn[0].endswith("%") or rn[0].endswith("%")
        strong = (":" in x) or ("." in x) or (float(x) >= (10 if is_pct else 15))
        return True, strong
    if len(wb) >= 2:
        for i in range(len(rb) - len(wb) + 1):
            if rb[i : i + len(wb)] == wb:
                return True, True
    return False, False


def _is_paired_items(a: str, b: str, key_fn) -> bool:
    ka, kb = key_fn(a), key_fn(b)
    if not ka or not kb or ka == kb:
        return False
    pair = {ka, kb}
    return any(pair <= fam for fam in _PAIRED_ITEMS)


def _is_group_heading(kind: str, heading: str) -> bool:
    if kind == "system":
        return bool(_SYSTEM_GROUP_HEADING_RE.search(heading) or _ENTITY_GROUP_HEADING_RE.search(heading))
    if heading.lower() in (
        "mythic items",
        "new legendary items",
        "updated legendary items",
        "all items",
        "ornn item upgrades",
    ):
        return False
    return bool(_ENTITY_GROUP_HEADING_RE.search(heading))


def _is_recipe_only(b: ChangeBlock) -> bool:
    gp = [line for line in b.lines if line.gameplay]
    return bool(gp) and all(_RECIPE_ONLY_LINE.match(line.raw.strip()) for line in gp)


def _relevant_lines(b: ChangeBlock):
    out = []
    for line in b.lines:
        if (line.tag or "").lower() == "bug fix":
            continue
        if not line.gameplay and re.search(
            r"\b(?:vfx|sfx|icon|splash|skin|chroma|animation|voiceover|vo\b|tooltip bug)\b",
            line.raw,
            re.IGNORECASE,
        ):
            continue
        out.append(line)
    return out or [line for line in b.lines if line.gameplay]


def _subentities(b: ChangeBlock, key_fn) -> list[str]:
    subs: list[str] = []
    seen: set[str] = set()
    for line in _relevant_lines(b):
        if ":" in line.attribute:
            for part in line.attribute.split(":")[:-1]:
                pref = part.strip()
                k = key_fn(pref)
                if (
                    len(k) >= 4
                    and k not in seen
                    and pref.lower()
                    not in (
                        "new effect",
                        "removed",
                        "bug fix",
                        "undocumented",
                        "general",
                        "stats",
                        "base stats",
                        "elemental rift",
                        "unique passive",
                        "passive",
                        "active",
                        "monsters",
                        "neutral buffs",
                    )
                ):
                    seen.add(k)
                    subs.append(pref)
        if m := re.match(r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b", line.attribute.strip()):
            pref = m.group(1)
            k = key_fn(pref)
            if (
                len(k) >= 6
                and k not in seen
                and pref.lower()
                not in ("new effect", "bug fix", "base health", "base armor", "base mana", "base attack")
            ):
                seen.add(k)
                subs.append(pref)
    return subs


def _fuzzy_sim(a: str, b: str, key_fn) -> float:
    ka, kb = key_fn(a), key_fn(b)
    if not ka or not kb or min(len(ka), len(kb)) < 5:
        return 0.0
    if ka == kb:
        return 1.0
    return difflib.SequenceMatcher(None, ka, kb).ratio()


def _delta_package_hits(b: ChangeBlock, e: RiotBlock) -> int:
    if b.kind != "champion" or len(e.delta_specs) < 2:
        return 0
    hits = 0
    for line in b.lines:
        if not line.gameplay or line.old is None or line.new is None:
            continue
        st = _norm_stat_name(f"{line.attribute} {line.raw}")
        if st not in e.delta_specs:
            continue
        on, nn = _extract_nums(line.old), _extract_nums(line.new)
        if len(on) == 1 and len(nn) == 1 and ":" not in on[0] and ":" not in nn[0]:
            try:
                if abs((float(_strip_pct(nn[0])) - float(_strip_pct(on[0]))) - e.delta_specs[st]) <= 0.06:
                    hits += 1
            except ValueError:
                pass
    return hits


def _rounding_cleanup_hits(b: ChangeBlock, e: RiotBlock) -> int:
    if b.kind != "champion" or not e.is_rounding_cleanup:
        return 0
    hits = 0
    for line in b.lines:
        if not line.gameplay or line.old is None or line.new is None:
            continue
        if not _norm_stat_name(f"{line.attribute} {line.raw}"):
            continue
        on, nn = _extract_nums(line.old), _extract_nums(line.new)
        if len(on) == 1 and len(nn) == 1 and ":" not in on[0] and ":" not in nn[0]:
            try:
                ov, nv = float(_strip_pct(on[0])), float(_strip_pct(nn[0]))
                if (
                    0 < abs(nv - ov) < 1.0
                    and "." in _strip_pct(on[0])
                    and (abs(nv - round(nv, 1)) < 1e-6 or abs(nv * 20 - round(nv * 20)) < 1e-6)
                ):
                    hits += 1
            except ValueError:
                pass
    return hits


def _score(b: ChangeBlock, e: RiotBlock, key_fn) -> dict:
    rel_lines = _relevant_lines(b)
    gp_lines = [line for line in b.lines if line.gameplay]
    strong_pairs = weak_pairs = 0
    for line in gp_lines:
        if line.old is not None and line.new is not None:
            for ro, rn in e.raw_pairs:
                m1, s1 = _side_matches(line.old, ro)
                m2, s2 = _side_matches(line.new, rn)
                if m1 and m2:
                    if s1 or s2:
                        strong_pairs += 1
                    else:
                        weak_pairs += 1
                    break

    body_nums = {_strip_pct(x) for x in _extract_nums(e.body_no_recipe)}
    dist_nums: set[str] = set()
    for line in rel_lines:
        for tok in _extract_nums(line.raw):
            bare = _strip_pct(tok)
            if bare in body_nums and (
                ":" in bare or "." in bare or (bare.isdigit() and int(bare) >= 15 and int(bare) != 100)
            ):
                dist_nums.add(bare)

    kb, kh = key_fn(b.name), key_fn(e.name)
    exact_heading = bool(kb and kh and kb == kh)
    if not exact_heading and b.kind == "champion" and "&" in b.name:
        first_part = key_fn(b.name.split("&")[0])
        exact_heading = bool(first_part and kh == first_part)
    and_split = False
    if not exact_heading and kb and re.search(r"\s+(?:and|&)\s+", e.name, re.IGNORECASE):
        and_split = any(key_fn(p) == kb for p in re.split(r"\s+(?:and|&)\s+", e.name, flags=re.IGNORECASE))

    fuzzy = _fuzzy_sim(b.name, e.name, key_fn)
    shard = bool(
        b.kind == "rune"
        and re.search(r"shard", b.name, re.IGNORECASE)
        and re.search(r"\b(?:shard|rune stat)\b", e.name, re.IGNORECASE)
    )
    b_stems, h_stems, s_stems = _tokenize_words(b.name), _tokenize_words(e.name), _tokenize_words(e.section)
    sys_heading = bool(b.kind == "system" and b_stems and (b_stems <= h_stems or b_stems <= s_stems))

    subs = _subentities(b, key_fn)
    sub_heading_hits: list[str] = []
    for sub in subs:
        ksub = key_fn(sub)
        sub_stems = _tokenize_words(sub)
        if (
            ksub and kh and (ksub == kh or (len(ksub) >= 5 and (ksub in kh or (len(kh) >= 5 and kh in ksub))))
        ) or (len(sub_stems) >= 2 and (sub_stems <= h_stems or sub_stems <= s_stems)):
            sub_heading_hits.append(sub)

    b_norm = _norm_quotes(b.name).lower()
    body_low = _norm_quotes(f"{e.name}\n{e.body_no_recipe}").lower()
    min_len = 3 if b.kind == "champion" else 5
    name_in_body = bool(len(kb) >= min_len and re.search(rf"\b{re.escape(b_norm)}\b", body_low))
    sub_in_body = [sub for sub in subs if len(key_fn(sub)) >= 5 and _norm_quotes(sub).lower() in body_low]

    wk: set[str] = set()
    for line in rel_lines:
        wk |= _tokenize_words(f"{line.attribute} {line.raw}")
    ek = _tokenize_words(f"{e.name} {e.body_no_recipe}")
    rk = _tokenize_words(e.rationale or "")
    return {
        "strong_pairs": strong_pairs,
        "weak_pairs": weak_pairs,
        "dist_nums": len(dist_nums),
        "exact_heading": exact_heading,
        "and_split": and_split,
        "fuzzy": fuzzy,
        "shard": shard,
        "sys_heading": sys_heading,
        "sub_heading_hits": sub_heading_hits,
        "name_in_body": name_in_body,
        "sub_in_body": sub_in_body,
        "kw_count": len(wk & ek),
        "kw_rat_count": len(wk & rk),
        "delta_hits": _delta_package_hits(b, e),
        "rounding_hits": _rounding_cleanup_hits(b, e),
    }


def _evaluate(b: ChangeBlock, e: RiotBlock, sc: dict, key_fn) -> tuple[int, str]:
    if e.is_shop_ui or e.is_bugfix or e.is_cosmetic:
        return 0, ""
    if b.name.lower() in _META_WIKI_NAMES:
        return 0, ""
    if "ornn" in f"{e.name} {e.section}".lower() and "ornn" not in b.name.lower():
        return 0, ""
    if b.kind == "rune" and (
        re.search(r"\bitems?\b", e.section, re.IGNORECASE)
        or not (
            sc["exact_heading"]
            or sc["and_split"]
            or sc["shard"]
            or sc["name_in_body"]
            or re.search(r"\b(?:rune|shard|keystone)\b", f"{e.name} {e.section}", re.IGNORECASE)
        )
    ):
        return 0, ""
    if (
        b.kind == "system"
        and re.search(r"\bchampion", e.section, re.IGNORECASE)
        and not (sc["exact_heading"] or sc["sub_heading_hits"] or sc["sys_heading"])
    ):
        return 0, ""
    recipe_only = _is_recipe_only(b)
    grp_hd = _is_group_heading(b.kind, e.name)
    ent_sec = bool(_ENTITY_SECTION_RE.match(e.section.strip()))
    non_ent_sec = (not ent_sec) and (not _NON_GAMEPLAY_SEC.search(e.section))

    if sc["delta_hits"] >= 2:
        return 93, "universal_stat_delta_package"
    if sc["rounding_hits"] >= 1:
        return 91, "base_stat_rounding_cleanup"

    if e.entry_kind == "prose_card":
        if ent_sec and key_fn(e.name) == key_fn(e.section):
            return 0, ""
        if sc["exact_heading"]:
            return 95, "exact_name_heading"
        if sc["sub_heading_hits"] and sc["kw_count"] >= 2:
            return 82, "prose_subentity_heading"
        if b.kind == "system" and (sc["sys_heading"] or sc["sub_in_body"]) and sc["kw_count"] >= 3:
            return 78, "prose_system_topic"
        if (
            not recipe_only
            and sc["name_in_body"]
            and (sc["kw_count"] >= 3 or (non_ent_sec and sc["kw_count"] >= 1))
            and not re.search(
                r"is the category of item|when we introduced mythic", e.body_text, re.IGNORECASE
            )
        ):
            # Guard against partial overlap on champions with multiple uncovered numeric lines
            if b.kind == "champion":
                num_gp = sum(1 for ln in b.lines if ln.gameplay and ln.old is not None and ln.new is not None)
                if num_gp >= 2 and sc["strong_pairs"] == 0:
                    return 0, ""
            return 74, "prose_named_kw"
        return 0, ""

    if recipe_only:
        return (100, "exact_name_heading") if (sc["exact_heading"] or sc["and_split"]) else (0, "")

    if (
        b.kind == "system"
        and ent_sec
        and not _SYSTEM_GROUP_HEADING_RE.search(e.name)
        and not sc["exact_heading"]
        and not sc["sub_heading_hits"]
        and not sc["sys_heading"]
    ):
        return 0, ""

    if sc["exact_heading"]:
        if e.entry_kind == "nested_h4_in_titled":
            if (
                sc["strong_pairs"] >= 1
                or sc["weak_pairs"] >= 1
                or sc["dist_nums"] >= 1
                or sc["kw_count"] >= 1
            ):
                return 92, "nested_h4_exact_heading"
            return 0, ""
        return 100, "exact_name_heading"
    if sc["and_split"]:
        return 98, "compound_and_heading"
    if sc["fuzzy"] >= 0.85 and (
        sc["strong_pairs"] >= 1 or sc["weak_pairs"] >= 1 or sc["dist_nums"] >= 1 or sc["kw_count"] >= 2
    ):
        return 96, "fuzzy_heading_plus_content"
    if sc["shard"] and (
        sc["strong_pairs"] >= 1 or sc["weak_pairs"] >= 1 or sc["dist_nums"] >= 1 or sc["kw_count"] >= 2
    ):
        return 90, "shard_heading_plus_content"

    if b.kind in ("champion", "item", "rune") and not grp_hd and not non_ent_sec:
        if (
            sc["name_in_body"]
            and _is_paired_items(b.name, e.name, key_fn)
            and (sc["strong_pairs"] >= 1 or (sc["weak_pairs"] >= 1 and sc["kw_count"] >= 2))
        ):
            return 76, "paired_item_inside_card"
        return 0, ""

    if sc["sub_heading_hits"]:
        if sc["strong_pairs"] >= 1 or sc["weak_pairs"] >= 1 or sc["dist_nums"] >= 1 or sc["kw_count"] >= 2:
            return 90, "subentity_heading_plus_content"
        if any(key_fn(s) == key_fn(e.name) for s in sc["sub_heading_hits"]):
            return 85, "subentity_exact_heading"

    if sc["strong_pairs"] >= 1:
        if b.kind == "system":
            if sc["sys_heading"] or sc["sub_in_body"] or sc["kw_count"] >= 2 or sc["strong_pairs"] >= 2:
                return 88 + min(sc["strong_pairs"], 5), "strong_pair_system"
        elif (grp_hd or non_ent_sec) and (
            sc["name_in_body"] or sc["kw_count"] >= 2 or sc["strong_pairs"] >= 2
        ):
            return 86 + min(sc["strong_pairs"], 5), "strong_pair_group"

    if (
        sc["weak_pairs"] >= 2
        and sc["kw_count"] >= 2
        and (b.kind == "system" or sc["name_in_body"] or ((grp_hd or non_ent_sec) and sc["kw_count"] >= 3))
    ):
        return 82, "multi_weak_pairs"
    if (
        sc["weak_pairs"] >= 1
        and (sc["name_in_body"] or sc["sub_in_body"] or sc["sys_heading"])
        and sc["kw_count"] >= 2
    ):
        return 80, "weak_pair_plus_entity"

    if b.kind == "system" and (sc["sys_heading"] or sc["sub_in_body"]):
        if sc["dist_nums"] >= 1 and sc["kw_count"] >= 2:
            return (84 if sc["sys_heading"] else 80), "system_entity_num_kw"
        if sc["kw_count"] >= 4 or (sc["kw_count"] >= 2 and sc["kw_rat_count"] >= 3):
            return (82 if sc["sys_heading"] else 76), "system_entity_kw"

    if sc["name_in_body"] and (grp_hd or non_ent_sec):
        if sc["dist_nums"] >= 1 and (sc["kw_count"] >= 1 or sc["kw_rat_count"] >= 2):
            return 84, "named_in_group_list_num"
        if sc["kw_count"] >= 2 or sc["kw_rat_count"] >= 2:
            return 80, "named_in_group_list_kw"
        if sc["kw_count"] >= 1 and non_ent_sec:
            return 77, "named_in_group_section"

    return 0, ""


def _effective_rationale(e: RiotBlock) -> str | None:
    if e.rationale:
        return e.rationale
    if e.sec_intro and not is_signpost(e.sec_intro):
        return e.sec_intro
    return None


def find_rationale_by_content(
    b: ChangeBlock,
    riot: list[RiotBlock],
    key_fn,
    own_match: RiotBlock | None = None,
) -> tuple[str | None, list[RiotBlock]]:
    """Recover rationale prose for a gameplay ChangeBlock whose name match failed or had no prose.

    Returns (rationale_text_or_None, matched_RiotBlocks). For merged system blocks that cleanly
    match multiple distinct Riot sub-cards in the same section (e.g., 26.01 Vision, 11.10 Jungle
    camps, 25.S1.3 Dragon), distinct rationales are concatenated in page order with a blank line.
    When `own_match` is provided (primary matching already found the block's own card without prose),
    other named sibling entities' cards are excluded so a block cannot borrow a sibling's rationale.
    """
    hits: list[tuple[int, RiotBlock, dict, str, int]] = []
    for page_idx, e in enumerate(riot):
        if _effective_rationale(e) is None:
            continue
        sc = _score(b, e, key_fn)
        if (
            own_match is not None
            and e is not own_match
            and sc["delta_hits"] < 2
            and sc["rounding_hits"] < 1
            and not _is_group_heading(b.kind, e.name)
            and e.entry_kind not in ("bare_card", "prose_card")
        ):
            continue
        score, reason = _evaluate(b, e, sc, key_fn)
        if score > 0:
            hits.append((score, e, sc, reason, page_idx))
    if not hits:
        return None, []

    hits.sort(key=lambda x: (x[0], x[2]["strong_pairs"], x[2]["kw_count"]), reverse=True)
    top_score, top_e, _top_sc, top_reason, _ = hits[0]

    if top_score >= 94 and top_reason in (
        "exact_name_heading",
        "compound_and_heading",
        "fuzzy_heading_plus_content",
    ):
        kept = [
            h
            for h in hits
            if h[3] in ("exact_name_heading", "compound_and_heading", "fuzzy_heading_plus_content")
        ]
    elif top_reason in ("universal_stat_delta_package", "base_stat_rounding_cleanup"):
        kept = [hits[0]]
    else:
        kept = [hits[0]]
        if b.kind == "system":
            for h in hits[1:]:
                if (
                    h[0] >= top_score - 8
                    and h[0] >= 78
                    and h[1].section == top_e.section
                    and (h[2]["sys_heading"] or h[2]["sub_heading_hits"])
                ):
                    kept.append(h)

    # Guard nested_h4_in_titled: only attach when paired item or explicit system topic mention
    if kept[0][1].entry_kind == "nested_h4_in_titled":
        parent = kept[0][1].parent_heading or ""
        rat0 = _effective_rationale(kept[0][1]) or ""
        is_paired = _is_paired_items(b.name, parent, key_fn) or (
            key_fn(b.name) and key_fn(b.name) in key_fn(parent)
        )
        sys_cue = b.kind == "system" and any(
            w in rat0.lower()
            for w in (
                "gromp",
                "krug",
                "camp",
                "jungle",
                "monster",
                "turret",
                "dragon",
                "herald",
                "baron",
                "minion",
                "bounty",
                "ward",
                "vision",
            )
        )
        if not (is_paired or sys_cue):
            return None, []

    kept.sort(key=lambda h: h[4])  # preserve Riot page order when concatenating sub-cards
    rats: list[str] = []
    matched: list[RiotBlock] = []
    for _, e, _, _, _ in kept:
        r = _effective_rationale(e)
        if r and r not in rats:
            rats.append(r)
            matched.append(e)
    if not rats:
        return None, []
    return "\n\n".join(rats), matched
