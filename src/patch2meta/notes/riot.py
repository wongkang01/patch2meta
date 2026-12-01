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

from patch2meta.notes.content_match import (
    extract_delta_specs,
    extract_pairs,
    find_rationale_by_content,
    is_build_path_line,
    is_rounding_cleanup,
    is_signpost,
)
from patch2meta.schema import ChangeBlock

_MID_PATCH = re.compile(r"mid-?\s*patch|^\d{1,2}/\d{1,2}(?:/\d{2,4})?\b", re.IGNORECASE)
_SKIP_SECTIONS = re.compile(
    r"aram|arena|arurf|urf|ultra rapid fire|spellbook|nexus blitz|one[- ]for[- ]all|swiftplay|"
    r"doom bots|brawl|swarm|classic\b|clash|tft|teamfight tactics|skins?\b|chromas?|mythic shop|"
    r"ranked|patch highlights|game modes?|quickplay|mayhem|augments?|anvils?|prismatic items?|"
    r"guest of honor|practice tool|co-?op vs\.? ai|custom games?",
    re.IGNORECASE,
)
_GAME_MODE = re.compile(
    r"\b(?:aram|arena|arurf|urf|ultra rapid fire|swiftplay|nexus blitz|one[- ]for[- ]all|spellbook|"
    r"doom bots|brawl|swarm|classic|game modes?|quickplay|mayhem|augments?|anvils?|prismatic items?|"
    r"guest of honor|practice tool|co-?op vs\.? ai|custom games?)\b",
    re.IGNORECASE,
)
_REMOVED_ONLY = re.compile(r"^the following (?:items|runes) have been removed\s*:", re.IGNORECASE)
_BUGFIX_SEC = re.compile(r"bug\s*fix|qol\s+change", re.IGNORECASE)
_COSMETIC_SEC = re.compile(
    r"vfx|sfx|icon update|animation update|splash art|skins?|chromas?|mythic content|"
    r"essence emporium|personalization|hall of legends|honor recall",
    re.IGNORECASE,
)
_SHOP_UI_SEC = re.compile(r"^new item shop$|^in-game shop", re.IGNORECASE)
_INTRO_BANNER_H3 = re.compile(r"tuning|overview|summary|general|intro", re.IGNORECASE)
_NESTED_SKIP_H4 = re.compile(r"^(?:Passive|Q|W|E|R)\s*[-–]|^(?:Base Stats|General|Stats)$", re.IGNORECASE)
# "[NEW] Doran's Bow", "[REWORKED] Statikk Shiv", "new Zeri", "updated Janna"
_TAG = re.compile(r"^(?:\[[A-Z ]+\]|(?:new|updated|removed|reworked)\b)\s*")


@dataclass
class RiotBlock:
    name: str
    section: str  # the h2 it sits under, e.g. "Champions"
    rationale: str | None
    ability_titles: list[str] = field(default_factory=list)  # ["Passive - Headshot", "Q - ..."]
    from_heading: bool = False  # an h4/group heading entry rather than a titled block
    entry_kind: str = "titled"
    parent_heading: str | None = None
    sec_intro: str | None = None
    body_text: str = ""
    body_no_recipe: str = ""
    raw_pairs: list[tuple[str, str]] = field(default_factory=list)
    delta_specs: dict[str, float] = field(default_factory=dict)
    is_rounding_cleanup: bool = False
    is_bugfix: bool = False
    is_cosmetic: bool = False
    is_shop_ui: bool = False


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
    return [p for p in (_text(x) for x in (el.find_all("p") or [el])) if p and p != "PLACEHOLDER"]


def _is_removed_only(prose: list[str]) -> bool:
    return bool(prose and _REMOVED_ONLY.match(" ".join(prose).strip()))


def _split_names(text: str) -> list[str]:
    # "Trailblazer (formerly known as ...)", "ARCHANGEL'S STAFF / SERAPH'S EMBRACE"
    cleaned = re.sub(r"\(.*?\)", "", _TAG.sub("", text))
    return [nm.strip() for nm in cleaned.split("/") if nm.strip()]


def _extract_body_between(
    card: Tag, start_el: Tag | None, stop_els: set[int]
) -> tuple[str, str, list[tuple[str, str]], bool]:
    """Extract non-blockquote change lines (all and without build-path lines) and old => new pairs."""
    lines: list[str] = []
    lines_nr: list[str] = []
    pairs: list[tuple[str, str]] = []
    has_change = False
    started = start_el is None
    for d in card.descendants:
        if not isinstance(d, Tag):
            continue
        if id(d) in stop_els:
            if started:
                break
            if start_el is not None and id(d) == id(start_el):
                started = True
            continue
        if not started or d.name == "blockquote" or d.find_parent("blockquote"):
            continue
        cls = d.get("class") or []
        txt = ""
        if d.name == "div" and "attribute-change" in cls or d.name == "li":
            has_change = True
            txt = _text(d)
        elif (
            d.name == "p"
            and "summary" not in cls
            and not d.find_parent("li")
            and not d.find_parent(lambda t: t.name == "div" and "attribute-change" in (t.get("class") or []))
        ):
            txt = _text(d)
        if txt and txt != "PLACEHOLDER":
            lines.append(txt)
            if not is_build_path_line(txt):
                lines_nr.append(txt)
            pairs.extend(extract_pairs(txt))
    return "\n".join(lines), "\n".join(lines_nr), pairs, has_change


def _make_block(
    *,
    name: str,
    section: str,
    rationale: str | None,
    ability_titles: list[str] | None = None,
    from_heading: bool = False,
    entry_kind: str = "titled",
    parent_heading: str | None = None,
    sec_intro: str | None = None,
    body_text: str = "",
    body_no_recipe: str = "",
    raw_pairs: list[tuple[str, str]] | None = None,
    is_bugfix: bool = False,
    is_cosmetic: bool = False,
    is_shop_ui: bool = False,
) -> RiotBlock:
    return RiotBlock(
        name=name,
        section=section,
        rationale=rationale,
        ability_titles=ability_titles or [],
        from_heading=from_heading,
        entry_kind=entry_kind,
        parent_heading=parent_heading,
        sec_intro=sec_intro,
        body_text=body_text,
        body_no_recipe=body_no_recipe,
        raw_pairs=raw_pairs if raw_pairs is not None else [],
        delta_specs=extract_delta_specs(body_text),
        is_rounding_cleanup=is_rounding_cleanup(body_text, name, section),
        is_bugfix=is_bugfix,
        is_cosmetic=is_cosmetic,
        is_shop_ui=is_shop_ui,
    )


def _multi_h3_blocks(
    el: Tag,
    section: str,
    *,
    sec_intro: str | None,
    is_bugfix: bool,
    is_cosmetic: bool,
    is_shop_ui: bool,
) -> list[RiotBlock]:
    """Split a div.patch-change-block containing multiple h3.change-title entries."""
    out: list[RiotBlock] = []
    titles = el.select("h3.change-title")
    stop_set = {id(t) for t in titles}
    for t in titles:
        cur_prose: list[str] = []
        cur_abilities: list[str] = []
        started = False
        for d in el.descendants:
            if not isinstance(d, Tag):
                continue
            if id(d) in stop_set:
                if started:
                    break
                if id(d) == id(t):
                    started = True
                continue
            if not started:
                continue
            cls = d.get("class") or []
            if d.name == "h4" and "change-detail-title" in cls:
                cur_abilities.append(_text(d))
            elif d.name == "blockquote":
                cur_prose.extend(_prose(d))
            elif "summary" in cls and (s := _text(d)) and s != "PLACEHOLDER":
                cur_prose.append(s)
        body_txt, body_nr, pairs, _ = _extract_body_between(el, t, stop_set)
        t_name = _TAG.sub("", _text(t))
        out.append(
            _make_block(
                name=t_name,
                section=section,
                rationale="\n".join(p for p in cur_prose if p) or None,
                ability_titles=cur_abilities,
                entry_kind="multi_h3",
                sec_intro=None if is_bugfix else sec_intro,
                body_text=body_txt,
                body_no_recipe=body_nr,
                raw_pairs=pairs,
                is_bugfix=is_bugfix,
                is_cosmetic=is_cosmetic or bool(_COSMETIC_SEC.search(t_name)),
                is_shop_ui=is_shop_ui,
            )
        )
    return out


def riot_blocks(html: str) -> list[RiotBlock]:
    """Patch-day change blocks on a Riot patch notes page, in page order.

    Processes card-by-card (div.white-stone / div.patch-change-block) so rationale prose never leaks
    across cards, handles multi-h3 titled cards, h3/h4 category headers inside grouped cards, bare
    and prose-only cards, nested h4 sub-entries, and nested game-mode sub-h2 sections, and skips
    mid-patch/hotfix and removed-items-only callouts.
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

        is_bf = bool(_BUGFIX_SEC.search(section))
        is_cos = bool(_COSMETIC_SEC.search(section))
        is_shop = bool(_SHOP_UI_SEC.search(section.strip()))

        # 1. Titled patch-change-block (1 or more h3.change-title)
        if _is_change_block(el) and (titles := el.select("h3.change-title")):
            if len(titles) == 1:
                prose = [s for s in (_text(x) for x in el.select(".summary")) if s and s != "PLACEHOLDER"]
                prose += [p for q in el.select("blockquote") for p in _prose(q)]
                own_rat = "\n".join(prose) or None
                body_txt, body_nr, pairs, _ = _extract_body_between(el, None, set())
                t_name = _TAG.sub("", _text(titles[0]))
                out.append(
                    _make_block(
                        name=t_name,
                        section=section,
                        rationale=own_rat,
                        ability_titles=[_text(h) for h in el.select("h4.change-detail-title")],
                        entry_kind="titled",
                        sec_intro=None if is_bf else sec_intro,
                        body_text=body_txt,
                        body_no_recipe=body_nr,
                        raw_pairs=pairs,
                        is_bugfix=is_bf,
                        is_cosmetic=is_cos or bool(_COSMETIC_SEC.search(t_name)),
                        is_shop_ui=is_shop,
                    )
                )
                h4s = [h for h in el.find_all("h4") if not h.find_parent("blockquote")]
                stop_set = {id(h) for h in h4s}
                for h4 in h4s:
                    h4_txt = _text(h4)
                    if _NESTED_SKIP_H4.match(h4_txt):
                        continue
                    sub_body, sub_nr, sub_pairs, _ = _extract_body_between(el, h4, stop_set)
                    for nm in _split_names(h4_txt):
                        out.append(
                            _make_block(
                                name=nm,
                                section=section,
                                rationale=own_rat,
                                from_heading=True,
                                entry_kind="nested_h4_in_titled",
                                parent_heading=t_name,
                                sec_intro=None if is_bf else sec_intro,
                                body_text=sub_body,
                                body_no_recipe=sub_nr,
                                raw_pairs=sub_pairs,
                                is_bugfix=is_bf,
                                is_cosmetic=is_cos,
                                is_shop_ui=is_shop,
                            )
                        )
            else:
                out.extend(
                    _multi_h3_blocks(
                        el,
                        section,
                        sec_intro=sec_intro,
                        is_bugfix=is_bf,
                        is_cosmetic=is_cos,
                        is_shop_ui=is_shop,
                    )
                )
            continue

        nodes = [
            n
            for n in el.find_all(["h3", "h4", "blockquote"])
            if not (n.name == "h4" and n.find_parent("blockquote"))
        ]
        card_h3s = [n for n in nodes if n.name == "h3"]
        card_h4s = [n for n in nodes if n.name == "h4"]

        # 2. Card with no h3/h4: either a section intro / standalone prose card, or a bare change card
        if not card_h3s and not card_h4s:
            bqs = [p for n in nodes for p in _prose(n)]
            body_txt, body_nr, pairs, has_ch = _extract_body_between(el, None, set())
            if not has_ch and not pairs:
                if bqs and not _is_removed_only(bqs):
                    bq_str = "\n".join(bqs)
                    if not is_bf:
                        sec_intro = bq_str
                    out.append(
                        _make_block(
                            name=section,
                            section=section,
                            rationale=None if is_bf else bq_str,
                            from_heading=True,
                            entry_kind="prose_card",
                            body_text=bq_str + ("\n" + body_txt if body_txt else ""),
                            body_no_recipe=bq_str + ("\n" + body_nr if body_nr else ""),
                            raw_pairs=extract_pairs(bq_str),
                            is_bugfix=is_bf,
                            is_cosmetic=is_cos,
                            is_shop_ui=is_shop,
                        )
                    )
                continue
            lead_strong = None
            first_p = el.find("p")
            if first_p and not first_p.find_parent(["blockquote", "li"]):
                st = first_p.find("strong")
                if st and _text(st) == _text(first_p) and len(_text(st)) <= 80:
                    lead_strong = _text(st)
            own_rat = ("\n".join(bqs) if (bqs and not _is_removed_only(bqs)) else None) if not is_bf else None
            if own_rat and lead_strong is None:
                sec_intro = own_rat
            eff_rat = own_rat or (None if is_bf or is_signpost(sec_intro) else sec_intro)
            out.append(
                _make_block(
                    name=lead_strong or section,
                    section=section,
                    rationale=eff_rat,
                    from_heading=True,
                    entry_kind="bare_card",
                    parent_heading=section if lead_strong else None,
                    sec_intro=None if is_bf else sec_intro,
                    body_text=body_txt,
                    body_no_recipe=body_nr,
                    raw_pairs=pairs,
                    is_bugfix=is_bf,
                    is_cosmetic=is_cos,
                    is_shop_ui=is_shop,
                )
            )
            continue

        # 3. Single-h3 prose-only banner card (no h4, no change lines): sets sec_intro for banner titles
        body_all, body_nr_all, pairs_all, has_ch_all = _extract_body_between(el, None, set())
        if len(card_h3s) == 1 and not card_h4s and not has_ch_all and not pairs_all:
            bqs = [p for n in nodes if n.name == "blockquote" for p in _prose(n)]
            h3_txt = _text(card_h3s[0])
            if bqs and not _is_removed_only(bqs):
                bq_str = "\n".join(bqs)
                is_banner = bool(_INTRO_BANNER_H3.search(h3_txt))
                if not is_bf and is_banner:
                    sec_intro = bq_str
                for nm in _split_names(h3_txt):
                    out.append(
                        _make_block(
                            name=nm,
                            section=section,
                            rationale=None if is_bf else bq_str,
                            from_heading=is_banner,
                            entry_kind="prose_card" if is_banner else "untitled_h3",
                            parent_heading=section,
                            body_text=bq_str + ("\n" + body_all if body_all else ""),
                            body_no_recipe=bq_str + ("\n" + body_nr_all if body_nr_all else ""),
                            raw_pairs=extract_pairs(bq_str),
                            is_bugfix=is_bf,
                            is_cosmetic=is_cos or bool(_COSMETIC_SEC.search(nm)),
                            is_shop_ui=is_shop,
                        )
                    )
            continue

        # 4. Card with h3s and/or h4s — strictly scoped to this card
        card_intro: list[str] = []
        items: list[tuple[Tag, str, set[str], str, list[str]]] = []
        for n in nodes:
            if n.name in ("h3", "h4"):
                items.append((n, n.name, set(n.get("class") or []), _text(n), []))
            elif items:
                items[-1][4].extend(_prose(n))
            else:
                card_intro.extend(_prose(n))
        card_intro_str = "\n".join(card_intro) or None

        # Structural group-h4 detection: a non-ability-title h4 with a blockquote followed (before
        # the next h3 or non-ability-title h4-with-bq) by at least one bare h4 sets group prose.
        is_h4_group = [False] * len(items)
        for i, (_, tag, cls, _, bqs) in enumerate(items):
            if tag != "h4" or not bqs or "ability-title" in cls:
                continue
            for j in range(i + 1, len(items)):
                _, jtag, jcls, _, jbqs = items[j]
                if jtag == "h3":
                    break
                if jbqs:
                    if "ability-title" in jcls:
                        continue
                    break
                is_h4_group[i] = True
                break

        stop_set = {id(it[0]) for it in items}
        h3_prose: str | None = None
        seen_h3 = False
        cur_h3_txt: str | None = None
        h4_group_prose: str | None = None
        for i, (node, tag, cls, txt, bqs) in enumerate(items):
            sub_body, sub_nr, sub_pairs, _ = _extract_body_between(el, node, stop_set)
            if tag == "h3":
                h3_own = "\n".join(bqs) or None
                h3_child = None
                if not h3_own and "ability-title" not in cls and card_h4s:
                    child_bqs = []
                    for j in range(i + 1, len(items)):
                        if items[j][1] == "h3":
                            break
                        child_bqs.extend(items[j][4])
                    h3_child = "\n".join(child_bqs) or None
                h3_rat = h3_own or h3_child or card_intro_str or sec_intro
                # Emit entity h3s (e.g. V25.10 items, V9.1 runes, V9.23 Rift Herald, V11.13 Galeforce)
                is_entity_h3 = (not card_h4s) or ("ability-title" in cls)
                for nm in _split_names(txt):
                    out.append(
                        _make_block(
                            name=nm,
                            section=section,
                            rationale=h3_rat,
                            from_heading=not is_entity_h3,
                            entry_kind="untitled_h3",
                            parent_heading=section,
                            sec_intro=None if is_bf else sec_intro,
                            body_text=sub_body,
                            body_no_recipe=sub_nr,
                            raw_pairs=sub_pairs,
                            is_bugfix=is_bf,
                            is_cosmetic=is_cos or bool(_COSMETIC_SEC.search(nm)),
                            is_shop_ui=is_shop,
                        )
                    )
                if "ability-title" not in cls:
                    seen_h3 = True
                    cur_h3_txt = txt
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
                out.append(
                    _make_block(
                        name=nm,
                        section=section,
                        rationale=rat,
                        from_heading=True,
                        entry_kind="untitled_h4",
                        parent_heading=cur_h3_txt or section,
                        sec_intro=None if is_bf else sec_intro,
                        body_text=sub_body,
                        body_no_recipe=sub_nr,
                        raw_pairs=sub_pairs,
                        is_bugfix=is_bf,
                        is_cosmetic=is_cos or bool(_COSMETIC_SEC.search(nm)),
                        is_shop_ui=is_shop,
                    )
                )

    deduped: list[RiotBlock] = []
    for b in out:  # some pages (13.17) repeat every block
        if b.entry_kind in ("bare_card", "prose_card"):
            sig = (b.name, b.section, b.entry_kind, b.rationale, b.body_text)
            if not any((o.name, o.section, o.entry_kind, o.rationale, o.body_text) == sig for o in deduped):
                deduped.append(b)
        elif not any((o.name, o.section, o.entry_kind) == (b.name, b.section, b.entry_kind) for o in deduped):
            deduped.append(b)
    return deduped


_ALIASES = {
    "nunuwillump": "nunu",
    "nunuandwillump": "nunu",
    "kledskaarl": "kled",
    "sunfirecape": "sunfireaegis",
    "warmogsheart": "warmogsarmor",
    "bloodline": "legendbloodline",
    "biscuitdelivery": "totalbiscuitofeverlastingwill",
    "sweepinglens": "oraclelens",
}
_KIND_SECTION = {"champion": "champion", "item": "item", "rune": "rune"}
_LOOSE_SUFFIX = re.compile(r"^(?:s|\s*(?:line\b|[(/&-].*))$", re.IGNORECASE)
_PRIMARY_SKIP_KINDS = frozenset({"nested_h4_in_titled", "bare_card", "prose_card"})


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
    primary = [r for r in riot if r.entry_kind not in _PRIMARY_SKIP_KINDS]
    exact = [r for r in primary if key(r.name) == k]
    loose = [
        r
        for r in primary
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
        if r is not None:
            used.add(id(r))
            b.rationale = r.rationale
            for line in b.lines:
                if line.ability:
                    line.ability = _ability_label(line.ability, r.ability_titles)
        if b.gameplay and b.rationale is None:
            rat, matched = find_rationale_by_content(b, riot, key, own_match=r)
            if rat is not None:
                b.rationale = rat
                for m in matched:
                    used.add(id(m))
    return [r for r in riot if id(r) not in used and not r.from_heading]
