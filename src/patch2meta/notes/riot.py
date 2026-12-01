"""Riot's rationale prose from an official patch notes page, and matching it to wiki blocks.

Each change on a Riot page is a div.patch-change-block with the name in h3.change-title, a one-line
summary in .summary, the designer rationale in blockquote.context, and ability headings in
h4.change-detail-title ("Q - Piltover Peacemaker"). The same layout is used from 9.1 to 26.x.
Blocks under a "Mid-Patch Updates" heading were added after release and are dropped, as are blocks
for game modes, skins and the store.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag

from patch2meta.schema import ChangeBlock

_MID_PATCH = re.compile(r"mid-?\s*patch|^\d{1,2}/\d{1,2}(?:/\d{2,4})?\b", re.IGNORECASE)
_SKIP_SECTIONS = re.compile(
    r"aram|arena|urf|spellbook|nexus blitz|one[- ]for[- ]all|swiftplay|doom bots|brawl|swarm|"
    r"classic\b|clash|tft|teamfight tactics|skins?\b|chromas?|mythic shop|ranked|patch highlights",
    re.IGNORECASE,
)
_GAME_MODE = re.compile(
    r"\b(?:aram|arena|arurf|urf|swiftplay|nexus blitz|one[- ]for[- ]all|spellbook|doom bots|brawl|swarm|classic)\b",
    re.IGNORECASE,
)
_REMOVED_ONLY = re.compile(r"^the following items have been removed\s*:", re.IGNORECASE)
# "[NEW] Doran's Bow", "[REWORKED] Statikk Shiv", "new Zeri", "updated Janna"
_TAG = re.compile(r"^(?:\[[A-Z ]+\]|(?:new|updated|removed|reworked)\b)\s*")


@dataclass
class RiotBlock:
    name: str
    section: str  # the h2 it sits under, e.g. "Champions"
    rationale: str | None
    ability_titles: list[str] = field(default_factory=list)  # ["Passive - Headshot", "Q - ..."]
    from_heading: bool = False  # an h4/group heading entry rather than a titled block


def _text(el: Tag) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).replace(" ,", ",").replace(" .", ".")


def _is_change_block(t: Tag) -> bool:
    return t.name == "div" and "patch-change-block" in (t.get("class") or [])


def _is_card(t: Tag) -> bool:
    cls = t.get("class") or []
    return t.name == "div" and ("white-stone" in cls or "patch-change-block" in cls)


def _is_header_primary_h2(h2: Tag) -> bool:
    p = h2.parent
    return p is not None and p.name == "header" and "header-primary" in (p.get("class") or [])


def _prose(el: Tag) -> list[str]:
    return [p for p in (_text(x) for x in (el.find_all("p") or [el])) if p]


def _is_removed_only(prose: list[str]) -> bool:
    return bool(prose and _REMOVED_ONLY.match(" ".join(prose).strip()))


def _split_names(text: str) -> list[str]:
    # "Trailblazer (formerly known as ...)", "ARCHANGEL'S STAFF / SERAPH'S EMBRACE"
    cleaned = re.sub(r"\(.*?\)", "", _TAG.sub("", text))
    return [nm.strip() for nm in cleaned.split("/") if nm.strip()]


def _multi_h3_blocks(el: Tag, section: str) -> list[RiotBlock]:
    """Split a div.patch-change-block containing multiple h3.change-title entries."""
    out: list[RiotBlock] = []
    cur_title: str | None = None
    cur_prose: list[str] = []
    cur_abilities: list[str] = []

    def flush() -> None:
        if cur_title is not None:
            out.append(
                RiotBlock(
                    name=_TAG.sub("", cur_title),
                    section=section,
                    rationale="\n".join(p for p in cur_prose if p) or None,
                    ability_titles=cur_abilities,
                )
            )

    for child in el.find_all(
        lambda t: (
            (t.name == "h3" and "change-title" in (t.get("class") or []))
            or (t.name == "h4" and "change-detail-title" in (t.get("class") or []))
            or t.name == "blockquote"
            or "summary" in (t.get("class") or [])
        )
    ):
        cls = child.get("class") or []
        if child.name == "h3":
            flush()
            cur_title, cur_prose, cur_abilities = _text(child), [], []
        elif cur_title is not None:
            if child.name == "h4":
                cur_abilities.append(_text(child))
            elif child.name == "blockquote":
                cur_prose.extend(_prose(child))
            elif "summary" in cls and (s := _text(child)):
                cur_prose.append(s)
    flush()
    return out


def riot_blocks(html: str) -> list[RiotBlock]:
    """Patch-day change blocks on a Riot patch notes page, in page order.

    Processes card-by-card (div.white-stone / div.patch-change-block) so rationale prose never leaks
    across cards, handles multi-h3 titled cards, h3/h4 category headers inside grouped cards, and
    nested game-mode sub-h2 sections, and skips mid-patch/hotfix and removed-items-only callouts.
    """
    soup = BeautifulSoup(html, "lxml")
    out: list[RiotBlock] = []
    section = ""
    top_skip = False
    sec_skip = False
    seen_sr_h2s: set[str] = set()
    after_mode_h2 = False
    sec_intro: str | None = None

    def reset_section(htxt: str, hid: str, is_primary: bool) -> None:
        nonlocal section, top_skip, sec_skip, after_mode_h2, sec_intro
        is_mode_id = bool(_GAME_MODE.search(hid))
        skip_here = bool(_MID_PATCH.search(htxt) or _SKIP_SECTIONS.search(htxt) or is_mode_id)
        if is_primary:
            if (
                not skip_here
                and after_mode_h2
                and htxt.lower() in seen_sr_h2s
                and htxt.lower() in ("champions", "items", "systems", "runes")
            ):
                skip_here = True
            top_skip = skip_here
            sec_skip = top_skip
            if _GAME_MODE.search(htxt) or is_mode_id:
                after_mode_h2 = True
            elif not skip_here:
                seen_sr_h2s.add(htxt.lower())
                if htxt.lower() in ("champions", "items", "runes", "systems"):
                    after_mode_h2 = False
        else:
            sec_skip = top_skip or skip_here
        section = htxt
        sec_intro = None

    processed: set[int] = set()
    for el in soup.find_all(lambda t: t.name == "h2" or _is_card(t)):
        if el.name == "h2":
            if el.find_parent(_is_card):
                continue
            reset_section(_text(el), str(el.get("id") or ""), _is_header_primary_h2(el))
            continue

        if id(el) in processed or el.find_parent(_is_card):
            continue
        processed.add(id(el))

        if (inner_h2 := el.find("h2")) is not None:
            reset_section(_text(inner_h2), str(inner_h2.get("id") or ""), is_primary=False)
        if sec_skip:
            continue

        # 1. Titled patch-change-block (1 or more h3.change-title)
        if _is_change_block(el) and (titles := el.select("h3.change-title")):
            if len(titles) == 1:
                prose = [_text(s) for s in el.select(".summary")]
                prose += [p for q in el.select("blockquote") for p in _prose(q)]
                out.append(
                    RiotBlock(
                        name=_TAG.sub("", _text(titles[0])),
                        section=section,
                        rationale="\n".join(p for p in prose if p) or None,
                        ability_titles=[_text(h) for h in el.select("h4.change-detail-title")],
                    )
                )
            else:
                out.extend(_multi_h3_blocks(el, section))
            continue

        nodes = [
            n
            for n in el.find_all(["h3", "h4", "blockquote"])
            if not (n.name == "h4" and n.find_parent("blockquote"))
        ]
        card_h3s = [n for n in nodes if n.name == "h3"]
        card_h4s = [n for n in nodes if n.name == "h4"]

        # 2. Intro-only card (no h3/h4): replaces section intro for subsequent bare cards (never concatenates)
        if not card_h3s and not card_h4s:
            bqs = [p for n in nodes for p in _prose(n)]
            if bqs and not _is_removed_only(bqs):
                sec_intro = "\n".join(bqs)
            continue

        # 3. Card with h3s and/or h4s — strictly scoped to this card
        card_intro: list[str] = []
        items: list[tuple[str, set[str], str, list[str]]] = []
        for n in nodes:
            if n.name in ("h3", "h4"):
                items.append((n.name, set(n.get("class") or []), _text(n), []))
            elif items:
                items[-1][3].extend(_prose(n))
            else:
                card_intro.extend(_prose(n))
        card_intro_str = "\n".join(card_intro) or None

        # Structural group-h4 detection: a non-ability-title h4 with a blockquote followed (before
        # the next h3 or non-ability-title h4-with-bq) by at least one bare h4 sets group prose.
        is_h4_group = [False] * len(items)
        for i, (tag, cls, _, bqs) in enumerate(items):
            if tag != "h4" or not bqs or "ability-title" in cls:
                continue
            for j in range(i + 1, len(items)):
                jtag, jcls, _, jbqs = items[j]
                if jtag == "h3":
                    break
                if jbqs:
                    if "ability-title" in jcls:
                        continue
                    break
                is_h4_group[i] = True
                break

        h3_prose: str | None = None
        seen_h3 = False
        h4_group_prose: str | None = None
        for i, (tag, cls, txt, bqs) in enumerate(items):
            if tag == "h3":
                h3_own = "\n".join(bqs) or None
                h3_child = None
                if not h3_own and "ability-title" not in cls and card_h4s:
                    child_bqs = []
                    for j in range(i + 1, len(items)):
                        if items[j][0] == "h3":
                            break
                        child_bqs.extend(items[j][3])
                    h3_child = "\n".join(child_bqs) or None
                h3_rat = h3_own or h3_child or card_intro_str or sec_intro
                # Emit entity h3s (e.g. V25.10 items, V9.1 runes, V9.23 Rift Herald, V11.13 Galeforce)
                is_entity_h3 = (not card_h4s) or ("ability-title" in cls)
                for nm in _split_names(txt):
                    out.append(
                        RiotBlock(name=nm, section=section, rationale=h3_rat, from_heading=not is_entity_h3)
                    )
                if "ability-title" not in cls:
                    seen_h3 = True
                    h3_prose = h3_own
                    h4_group_prose = None
                continue

            if is_h4_group[i]:
                h4_group_prose = "\n".join(bqs) or None
                rat = h4_group_prose
            else:
                own_str = "\n".join(bqs) or None
                if own_str:
                    rat = own_str
                elif h4_group_prose:
                    rat = h4_group_prose
                elif seen_h3:
                    rat = h3_prose or card_intro_str
                else:
                    rat = card_intro_str or sec_intro
            for nm in _split_names(txt):
                out.append(RiotBlock(name=nm, section=section, rationale=rat, from_heading=True))

    deduped: list[RiotBlock] = []
    for b in out:  # some pages (13.17) repeat every block
        if not any((o.name, o.section) == (b.name, b.section) for o in deduped):
            deduped.append(b)
    return deduped


_ALIASES = {"nunuwillump": "nunu", "nunuandwillump": "nunu"}
_KIND_SECTION = {"champion": "champion", "item": "item", "rune": "rune"}
_LOOSE_SUFFIX = re.compile(r"^(?:s|\s*(?:line\b|[(/&-].*))$", re.IGNORECASE)


def key(name: str) -> str:
    """Name key that ignores case, accents, spaces and punctuation ("Nunu & Willump" -> "nunu")."""
    k = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    k = re.sub(r"[^a-z0-9]", "", k)
    return _ALIASES.get(k, k)


def _loose_ok(a: str, b: str) -> bool:
    """Prefix match that blocks short generic false positives like 'Boots' -> 'Boots of Mobility'."""
    ka, kb = key(a), key(b)
    if len(ka) < 4 or len(kb) < 4 or not (ka.startswith(kb) or kb.startswith(ka)):
        return False
    if min(len(ka), len(kb)) >= 6:
        return True
    short, long_txt = (b, a) if ka.startswith(kb) else (a, b)
    norm_s = re.sub(r"['’.,]", "", short).strip().lower()
    norm_l = re.sub(r"['’.,]", "", long_txt).strip().lower()
    if norm_l.startswith(norm_s) and _LOOSE_SUFFIX.match(norm_l[len(norm_s) :]):
        return True
    rem_k = ka[len(kb) :] if ka.startswith(kb) else kb[len(ka) :]
    return rem_k in ("s", "line")


def _find(block: ChangeBlock, riot: list[RiotBlock]) -> RiotBlock | None:
    k = key(block.name)
    if not k:
        return None
    exact = [r for r in riot if key(r.name) == k]
    loose = [
        r
        for r in riot
        if not r.from_heading  # h4/group headings are often topics ("Rift Herald Fight"), match them exactly
        and _loose_ok(block.name, r.name)
    ]
    want = _KIND_SECTION.get(block.kind)
    for cands in (exact, loose):
        cands.sort(key=lambda r: r.from_heading)  # a titled block beats an h4 entry of the same name
        if want:
            same = [r for r in cands if want in r.section.lower()]
            if same:
                return same[0]
        if cands:
            return cands[0]
    return None


def _ability_label(ability: str, titles: list[str]) -> str:
    """ "Headshot" -> "Passive - Headshot" when Riot's block has that heading."""
    k = key(ability)
    for t in titles:
        _, sep, name = t.partition(" - ")
        if sep and k and (key(name) == k or k in [key(p) for p in name.split("/")]):
            return t
    return ability


def attach(blocks: list[ChangeBlock], riot: list[RiotBlock]) -> list[RiotBlock]:
    """Fill block.rationale and Riot-style ability labels in place; return titled Riot blocks left
    unmatched (h4 entries are left out: many are not changes, e.g. 14.1's "TOP SIDE")."""
    used: set[int] = set()
    for b in blocks:
        r = _find(b, riot)
        if r is None:
            continue
        used.add(id(r))
        b.rationale = r.rationale
        for line in b.lines:
            if line.ability:
                line.ability = _ability_label(line.ability, r.ability_titles)
    return [r for r in riot if id(r) not in used and not r.from_heading]
