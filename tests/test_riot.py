"""Regression tests for Riot patch-note rationale extraction and block matching."""

from pathlib import Path

import pytest

from patch2meta.notes.riot import _loose_ok, attach, riot_blocks
from patch2meta.schema import ChangeBlock, ChangeLine


def _block(patch: str, kind: str, name: str) -> ChangeBlock:
    return ChangeBlock(
        block_id=f"{patch}:{kind}:{name}",
        patch=patch,
        kind=kind,
        name=name,
        rationale=None,
        lines=[
            ChangeLine(
                ability=None,
                attribute="cost",
                old="100",
                new="90",
                rel_change=-0.1,
                raw="Cost reduced to 90 from 100.",
                tag=None,
                gameplay=True,
            )
        ],
        gameplay=True,
    )


def test_grouped_white_stone_cards_do_not_leak():
    """Grouped h3 cards (like V11.2 Tank Mythics vs Lethality Items) stay scoped to their own group."""
    html = """
    <header class="header-primary"><h2>Items</h2></header>
    <div class="white-stone accent-before">
      <h3 class="change-title">Lethality Items</h3>
      <blockquote class="blockquote context">Lethality rationale.</blockquote>
      <h4 class="change-detail-title">Umbral Glaive</h4>
      <h4 class="change-detail-title">Chempunk Chainsword</h4>
    </div>
    <div class="white-stone accent-before">
      <h3 class="change-title">Tank Mythics</h3>
      <blockquote class="blockquote context">Tank mythic rationale.</blockquote>
      <h4 class="change-detail-title">Sunfire Aegis</h4>
      <h4 class="change-detail-title">Turbo Chemtank</h4>
    </div>
    """
    blocks = [
        _block("11.2", "item", "Umbral Glaive"),
        _block("11.2", "item", "Chempunk Chainsword"),
        _block("11.2", "item", "Sunfire Aegis"),
        _block("11.2", "item", "Turbo Chemtank"),
    ]
    attach(blocks, riot_blocks(html))
    by_name = {b.name: b.rationale for b in blocks}
    assert by_name["Umbral Glaive"] == "Lethality rationale."
    assert by_name["Chempunk Chainsword"] == "Lethality rationale."
    assert by_name["Sunfire Aegis"] == "Tank mythic rationale."
    assert by_name["Turbo Chemtank"] == "Tank mythic rationale."


def test_h4_category_header_applies_to_bare_items_not_section_intro():
    """Category h4 headers (like V14.19 Epic Items) propagate to bare member h4s, while own BQs win."""
    html = """
    <header class="header-primary"><h2>Items</h2></header>
    <div class="patch-change-block white-stone">
      <blockquote class="blockquote context">Broad completed-item nerf intro.</blockquote>
    </div>
    <div class="patch-change-block white-stone">
      <h4 class="change-detail-title">Epic Items</h4>
      <blockquote class="blockquote context">Epic re-pricing rationale.</blockquote>
      <h4 class="change-detail-title ability-title">Glacial Buckler</h4>
      <h4 class="change-detail-title ability-title">Wit's End</h4>
      <blockquote class="blockquote context">Wit's End own rationale.</blockquote>
      <h4 class="change-detail-title ability-title">Forbidden Idol</h4>
    </div>
    """
    blocks = [
        _block("14.19", "item", "Glacial Buckler"),
        _block("14.19", "item", "Wit's End"),
        _block("14.19", "item", "Forbidden Idol"),
    ]
    attach(blocks, riot_blocks(html))
    by_name = {b.name: b.rationale for b in blocks}
    assert by_name["Glacial Buckler"] == "Epic re-pricing rationale."
    assert by_name["Wit's End"] == "Wit's End own rationale."
    assert by_name["Forbidden Idol"] == "Epic re-pricing rationale."


def test_removed_items_callout_and_multi_h3_and_game_mode_skip():
    """Removed-items callouts are ignored, multi-h3 cards split cleanly, and Classic/Swiftplay sub-h2s skip."""
    html = """
    <header class="header-primary"><h2>Champions</h2></header>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">Ahri</h3>
      <blockquote class="blockquote context">SR Ahri rationale.</blockquote>
    </div>
    <header class="header-primary"><h2>Fighter Items</h2></header>
    <div class="white-stone">
      <blockquote class="blockquote context">The following items have been removed: Goredrinker.</blockquote>
    </div>
    <div class="white-stone">
      <h4 class="change-detail-title ability-title">Spear of Shojin</h4>
    </div>
    <header class="header-primary"><h2>Runes</h2></header>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">Summon Aery</h3>
      <blockquote class="blockquote context">Aery rationale.</blockquote>
      <h3 class="change-title">Arcane Comet</h3>
      <blockquote class="blockquote context">Comet rationale.</blockquote>
    </div>
    <header class="header-primary"><h2>Classic</h2></header>
    <div class="white-stone">
      <h4 class="change-detail-title ability-title">Twitch</h4>
      <blockquote class="blockquote context">Classic mode Twitch rationale.</blockquote>
    </div>
    <header class="header-primary"><h2 id="patch-swiftplay">Swiftplay</h2></header>
    <header class="header-primary"><h2>Champions</h2></header>
    <div class="white-stone">
      <h4 class="change-detail-title ability-title">Yorick</h4>
      <blockquote class="blockquote context">Swiftplay Yorick rationale.</blockquote>
    </div>
    """
    blocks = [
        _block("14.1", "item", "Spear of Shojin"),
        _block("26.11", "rune", "Summon Aery"),
        _block("26.11", "rune", "Arcane Comet"),
        _block("26.16", "champion", "Twitch"),
        _block("25.S1.3", "champion", "Yorick"),
    ]
    attach(blocks, riot_blocks(html))
    by_name = {b.name: b.rationale for b in blocks}
    assert by_name["Spear of Shojin"] is None
    assert by_name["Summon Aery"] == "Aery rationale."
    assert by_name["Arcane Comet"] == "Comet rationale."
    assert by_name["Twitch"] is None
    assert by_name["Yorick"] is None


def test_mid_section_intro_card_and_unhandled_h3_and_loose_matching():
    """Intro cards replace (not concatenate), entity h3s match, and Boots never matches Boots of Mobility."""
    html = """
    <header class="header-primary"><h2>Runes</h2></header>
    <div class="white-stone">
      <h4 class="change-detail-title ability-title">Lethal Tempo</h4>
      <blockquote class="blockquote context">Lethal Tempo rationale.</blockquote>
    </div>
    <div class="patch-change-block white-stone">
      <blockquote class="blockquote context">Rune tracker update.</blockquote>
    </div>
    <div class="white-stone">
      <h4 class="change-detail-title ability-title">Legend: Alacrity</h4>
    </div>
    <div class="white-stone">
      <h3>Shield Bash</h3>
      <blockquote class="blockquote context">Shield Bash rationale.</blockquote>
    </div>
    """
    blocks = [
        _block("14.4", "rune", "Lethal Tempo"),
        _block("14.4", "rune", "Legend: Alacrity"),
        _block("9.1", "rune", "Shield Bash"),
    ]
    attach(blocks, riot_blocks(html))
    by_name = {b.name: b.rationale for b in blocks}
    assert by_name["Lethal Tempo"] == "Lethal Tempo rationale."
    assert by_name["Legend: Alacrity"] == "Rune tracker update."
    assert by_name["Shield Bash"] == "Shield Bash rationale."

    assert not _loose_ok("Boots", "Boots of Mobility")
    assert _loose_ok("Mosstomper Seedling", "Mosstomper")
    assert _loose_ok("Jack of All Trades", "Jack of All Trades Jack of All Trades")
    assert _loose_ok("Relic Shield", "Relic Shield Line")


def _block_lines(
    patch: str, kind: str, name: str, lines: list[tuple[str, str | None, str | None, str]]
) -> ChangeBlock:
    return ChangeBlock(
        block_id=f"{patch}:{kind}:{name}",
        patch=patch,
        kind=kind,
        name=name,
        rationale=None,
        lines=[
            ChangeLine(
                ability=None,
                attribute=attr,
                old=old,
                new=new,
                rel_change=None,
                raw=raw,
                tag=None,
                gameplay=True,
            )
            for attr, old, new, raw in lines
        ],
        gameplay=True,
    )


def test_v5_titled_empty_sec_intro_signpost_and_recipe_guard():
    """Empty titled blocks inherit non-signpost banner/section intros; signposts and recipe-only blocks do not."""
    html = """
    <header class="header-primary"><h2>Runes</h2></header>
    <div class="white-stone">
      <h3>Minor Rune Tuning</h3>
      <blockquote class="blockquote context">Giving power back to minor runes.</blockquote>
    </div>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">Ghost Poro</h3>
      <div class="attribute-change">Duration: 60 seconds ⇒ 90 seconds</div>
    </div>
    <header class="header-primary"><h2>Items</h2></header>
    <div class="white-stone">
      <blockquote class="blockquote context">Here are the item updates below.</blockquote>
    </div>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">B. F. Sword</h3>
      <div class="attribute-change">Attack Damage: 40 ⇒ 45</div>
    </div>
    <div class="white-stone">
      <h3>Enchanter Items</h3>
      <blockquote class="blockquote context">Enchanter items were too strong.</blockquote>
      <p>Forbidden Idol and Ardent Censer tuning.</p>
    </div>
    """
    blocks = [
        _block_lines(
            "9.9", "rune", "Ghost Poro", [("duration", "60", "90", "Duration increased to 90 from 60.")]
        ),
        _block_lines("14.1", "item", "B. F. Sword", [("ad", "40", "45", "AD increased to 45 from 40.")]),
        _block_lines(
            "12.14",
            "item",
            "Forbidden Idol",
            [("recipe", None, None, "Now builds into Ardent Censer instead of Mikael's.")],
        ),
    ]
    attach(blocks, riot_blocks(html))
    by_name = {b.name: b.rationale for b in blocks}
    assert by_name["Ghost Poro"] == "Giving power back to minor runes."
    assert by_name["B. F. Sword"] is None
    assert by_name["Forbidden Idol"] is None


def test_v5_bare_card_prose_card_and_multi_subcard_system_concat():
    """Bare cards, prose-only cards, and multi-subcard system blocks recover and concatenate rationales."""
    html = """
    <header class="header-primary"><h2>Systems</h2></header>
    <div class="white-stone">
      <p><strong>DRAGON PATIENCE</strong></p>
      <blockquote class="blockquote context">Adding the patience bar to all dragons.</blockquote>
      <ul><li>Patience leash range: 1000 ⇒ 900</li></ul>
    </div>
    <header class="header-primary"><h2>Slow Resistance Calculation Adjustment</h2></header>
    <div class="white-stone">
      <blockquote class="blockquote context">Adjusting how slow resistance stacks to match tenacity stacking.</blockquote>
    </div>
    <header class="header-primary"><h2>Vision</h2></header>
    <div class="white-stone">
      <h3>Faelights</h3>
      <blockquote class="blockquote context">Faelights improve vision around side lanes.</blockquote>
      <ul><li>Faelight bonus vision radius: 900</li></ul>
    </div>
    <div class="white-stone">
      <h3>Other Vision Changes</h3>
      <blockquote class="blockquote context">Buffing trinket cooldowns alongside Faelights.</blockquote>
      <ul><li>Stealth Ward cooldown: 210 seconds ⇒ 170 seconds</li></ul>
    </div>
    """
    blocks = [
        _block_lines(
            "13.17",
            "system",
            "Dragon",
            [("Dragon: leash range", "1000", "900", "Dragon patience leash range reduced to 900 from 1000.")],
        ),
        _block_lines(
            "10.4",
            "system",
            "Combat rules",
            [
                (
                    "Slow Resistance: stacking",
                    None,
                    None,
                    "Slow resistance now stacks multiplicatively like tenacity.",
                )
            ],
        ),
        _block_lines(
            "26.01",
            "system",
            "Vision",
            [
                ("Faelights", None, None, "Faelight wards reveal bonus vision radius of 900 units."),
                (
                    "Stealth Ward",
                    "210",
                    "170",
                    "Stealth Ward cooldown reduced to 170 seconds from 210 seconds.",
                ),
            ],
        ),
    ]
    attach(blocks, riot_blocks(html))
    by_name = {b.name: b.rationale for b in blocks}
    assert by_name["Dragon"] == "Adding the patience bar to all dragons."
    assert by_name["Combat rules"] == "Adjusting how slow resistance stacks to match tenacity stacking."
    assert by_name["Vision"] == (
        "Faelights improve vision around side lanes.\n\nBuffing trinket cooldowns alongside Faelights."
    )


def test_v5_delta_package_rounding_fuzzy_aliases_and_ornn_guard():
    """Durability deltas, base-stat rounding, Riot typos/aliases recover cleanly; Ornn cards do not leak."""
    html = """
    <header class="header-primary"><h2>Champions</h2></header>
    <div class="white-stone">
      <h3>Champion Durability Update</h3>
      <blockquote class="blockquote context">All champions receive the Durability Base Stat Package.</blockquote>
      <ul>
        <li>Base Health: +70</li>
        <li>Health Growth: +14</li>
      </ul>
    </div>
    <div class="white-stone">
      <h3>Base Stat Cleanup</h3>
      <blockquote class="blockquote context">Rounding out remaining fractional base stats.</blockquote>
      <ul><li>Base armor rounded to the nearest whole number.</li></ul>
    </div>
    <header class="header-primary"><h2>Items</h2></header>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">Duskblade of Drakkthar</h3>
      <blockquote class="blockquote context">Duskblade has been overshadowed.</blockquote>
      <div class="attribute-change">Bonus damage: 15% ⇒ 20%</div>
    </div>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">Warmog's Heart</h3>
      <blockquote class="blockquote context">Warmog's is too strong on support tanks.</blockquote>
      <div class="attribute-change">Cost: 3100 ⇒ 3300</div>
    </div>
    <header class="header-primary"><h2>Ornn Item Upgrades</h2></header>
    <div class="white-stone">
      <blockquote class="blockquote context">New Ornn masterwork items!</blockquote>
      <ul><li>Spear of Shojin: 55 AD</li></ul>
    </div>
    """
    blocks = [
        _block_lines(
            "12.10",
            "champion",
            "Ahri",
            [
                ("Base health", "500", "570", "Base health increased to 570 from 500."),
                ("Health growth", "82", "96", "Health growth increased to 96 from 82."),
            ],
        ),
        _block_lines(
            "11.1",
            "champion",
            "Rakan",
            [("Base armor", "32.04", "32", "Base armor reduced to 32 from 32.04.")],
        ),
        _block_lines(
            "13.11",
            "item",
            "Duskblade of Draktharr",
            [("Nightstalker", "15%", "20%", "Bonus damage increased to 20% from 15%.")],
        ),
        _block_lines(
            "14.17",
            "item",
            "Warmog's Armor",
            [("Cost", "3100", "3300", "Cost increased to 3300 from 3100.")],
        ),
        _block_lines(
            "14.1",
            "item",
            "Spear of Shojin",
            [("Attack damage", "60", "55", "Attack damage reduced to 55 from 60.")],
        ),
    ]
    attach(blocks, riot_blocks(html))
    by_name = {b.name: b.rationale for b in blocks}
    assert by_name["Ahri"] == "All champions receive the Durability Base Stat Package."
    assert by_name["Rakan"] == "Rounding out remaining fractional base stats."
    assert by_name["Duskblade of Draktharr"] == "Duskblade has been overshadowed."
    assert by_name["Warmog's Armor"] == "Warmog's is too strong on support tanks."
    assert by_name["Spear of Shojin"] is None


def test_v5_own_empty_card_no_sibling_borrow_and_no_cross_section_system_leak():
    """Empty own cards never borrow sibling prose; system fallback rejects unanchored/cross-section leaks."""
    html = """
    <header class="header-primary"><h2>Marksman Items</h2></header>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">Statikk Shiv</h3>
      <blockquote class="blockquote context">Statikk Shiv waveclear tuning.</blockquote>
      <div class="attribute-change">Total Cost: 2800 gold ⇒ 2600 gold</div>
      <div class="attribute-change">Critical Strike Chance: 30% ⇒ 25%</div>
    </div>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">Rapid Firecannon</h3>
      <div class="attribute-change">Total Cost: 2800 gold ⇒ 2600 gold</div>
      <div class="attribute-change">Critical Strike Chance: 30% ⇒ 25%</div>
    </div>
    <header class="header-primary"><h2>Voidgrubs</h2></header>
    <div class="white-stone">
      <h3>Voidgrubs</h3>
      <blockquote class="blockquote context">Brand new residents moving into the Baron pit.</blockquote>
      <ul><li>Voidgrub stacks grant 25 true damage to structures and 50 health shield against monsters and turrets.</li></ul>
    </div>
    <header class="header-primary"><h2>Dragon</h2></header>
    <div class="white-stone">
      <h3>Dragon Slayer</h3>
      <blockquote class="blockquote context">Snowballing in League currently happens very quickly.</blockquote>
      <ul><li>Infernal Dragon bonus AD and AP: 80 ⇒ 100</li></ul>
    </div>
    <header class="header-primary"><h2>Starting Items</h2></header>
    <div class="patch-change-block white-stone">
      <h3 class="change-title">Doran's Blade</h3>
      <blockquote class="blockquote context">Buffing starter items for lane survivability.</blockquote>
      <div class="attribute-change">Health: 80 ⇒ 100</div>
    </div>
    """
    blocks = [
        _block_lines(
            "9.3",
            "item",
            "Rapid Firecannon",
            [
                ("Total cost", "2800", "2600", "Total cost reduced to 2600 from 2800."),
                ("Critical strike chance", "30%", "25%", "Critical strike chance reduced to 25% from 30%."),
            ],
        ),
        _block_lines(
            "14.1",
            "system",
            "Combat rules",
            [
                (
                    "Omnivamp",
                    None,
                    None,
                    "Omnivamp grants 25 healing from true damage and 50 healing against monsters, structures, and turrets.",
                ),
            ],
        ),
        _block_lines(
            "13.20",
            "system",
            "Dragon",
            [("Dragon: Infernal", "80", "100", "Infernal Dragon bonus increased to 100 from 80.")],
        ),
    ]
    attach(blocks, riot_blocks(html))
    by_name = {b.name: b.rationale for b in blocks}
    assert by_name["Rapid Firecannon"] is None
    assert by_name["Combat rules"] is None
    assert by_name["Dragon"] == "Snowballing in League currently happens very quickly."


_RIOT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "riot"


@pytest.mark.skipif(
    not ((_RIOT_DIR / "V14.1.html").exists() and (_RIOT_DIR / "V26.01.html").exists()),
    reason="raw Riot HTML cache not present",
)
def test_v5_real_html_v14_1_and_v26_01_system_precision():
    """Pinned checks against cached V14.1 and V26.01 Riot HTML verify no cross-section contamination."""
    v14_1_blocks = [
        _block_lines(
            "14.1",
            "system",
            "Dragon",
            [
                (
                    "Infernal Rift",
                    None,
                    None,
                    "Infernal Dragon terrain embers grant movement speed and adaptive force.",
                )
            ],
        ),
        _block_lines(
            "14.1",
            "system",
            "Combat rules",
            [
                (
                    "Lethality",
                    None,
                    None,
                    "Lethality now grants 1 flat armor penetration per point at all levels.",
                )
            ],
        ),
    ]
    attach(v14_1_blocks, riot_blocks((_RIOT_DIR / "V14.1.html").read_text()))
    by_14_1 = {b.name: b.rationale for b in v14_1_blocks}
    assert by_14_1["Dragon"] is not None
    assert by_14_1["Dragon"].startswith("Given the terrain changes we")
    assert "\n\n" not in by_14_1["Dragon"]
    assert by_14_1["Combat rules"] is None

    v26_01_blocks = [
        _block_lines(
            "26.01",
            "system",
            "Vision",
            [
                (
                    "Faelights",
                    None,
                    None,
                    "Faelight rings empower wards to reveal bonus vision around side lanes.",
                ),
                (
                    "Stealth Ward",
                    "210",
                    "170",
                    "Yellow trinket Stealth Ward cooldown reduced to 170 from 210.",
                ),
            ],
        ),
        _block_lines(
            "26.01",
            "system",
            "Turrets",
            [
                (
                    "Outer Turrets",
                    None,
                    None,
                    "Outer turret health bar updated with permanent turret plates.",
                ),
                ("Inner Turrets", None, None, "T2 and T3 turrets now receive turret plates."),
            ],
        ),
    ]
    attach(v26_01_blocks, riot_blocks((_RIOT_DIR / "V26.01.html").read_text()))
    by_26_01 = {b.name: b.rationale for b in v26_01_blocks}
    assert by_26_01["Vision"] is not None
    assert by_26_01["Vision"].startswith("Faelights are a new map feature")
    assert "Faelight's goals are meant to be delivered" in by_26_01["Vision"]
    assert by_26_01["Turrets"] is not None
    assert "Demolish" not in by_26_01["Turrets"]
