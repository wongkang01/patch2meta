"""Regression tests for Riot patch-note rationale extraction and block matching."""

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
