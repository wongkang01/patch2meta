import pandas as pd

from patch2meta.baselines.anonymize import Anonymizer
from patch2meta.baselines.contamination import pre_post
from patch2meta.schema import ChangeBlock, ChangeLine


def line(ability, raw):
    return ChangeLine(
        ability=ability, attribute="x", old=None, new=None, rel_change=None, raw=raw, tag=None, gameplay=True
    )


def block(kind, name, lines, rationale=None, patch="14.1"):
    return ChangeBlock(
        block_id=f"{patch}:{kind}:{name}",
        patch=patch,
        kind=kind,
        name=name,
        rationale=rationale,
        lines=lines,
        gameplay=True,
    )


CHAMPS = ["Ahri", "Aurelion Sol", "Kai'Sa", "Dr. Mundo", "Sivir"]
BLOCKS = [
    block("champion", "Sivir", [line("Q - Boomerang Blade", "damage up"), line("Ricochet", "ratio up")]),
    block("champion", "Sivir", [line("W - Ricochet", "ratio up")], patch="13.1"),
    # an item name in a champion line's ability field must not become an "ability"
    block("champion", "Ahri", [line("Eclipse", "x")]),
    block("item", "Eclipse", [line(None, "Eclipse now grants 10 AD")]),
]


def test_names_and_abilities_are_scrubbed():
    a = Anonymizer(CHAMPS, BLOCKS)
    m = a.mapping("14.1")
    text = (
        "Sivir's Boomerang Blade and Ricochet; Aurelion's stars; Kai’sa and Kai'Sa; Mundo goes where he "
        "pleases; Dr. Mundo too."
    )
    out = a.text(text, m)
    assert a.leaks(out) == []
    assert f"{m['Sivir']}'s Ability_Q and Ability_W" in out
    assert out.count(m["Kai'Sa"]) == 2 and out.count(m["Dr. Mundo"]) == 2
    assert m["Aurelion Sol"] + "'s stars" in out


def test_items_keep_their_names():
    a = Anonymizer(CHAMPS, BLOCKS)
    assert "Eclipse" not in a.slots
    assert (
        a.text("Eclipse now grants 10 AD", a.mapping("14.1"), abilities=False) == "Eclipse now grants 10 AD"
    )


def test_mapping_is_per_patch_and_stable():
    a = Anonymizer(CHAMPS, BLOCKS)
    assert a.mapping("14.1") == a.mapping("14.1")
    assert sorted(a.mapping("14.1").values()) == sorted(a.mapping("14.2").values())
    assert any(a.mapping("14.1")[c] != a.mapping("14.2")[c] for c in CHAMPS)


def test_pre_post_difference():
    v = pd.Series([0.3, 0.3, 0.1, 0.1], index=list("abcd"))
    post = pd.Series([False, False, True, True], index=list("abcd"))
    r = pre_post(v, post)
    assert (r["n_pre"], r["n_post"]) == (2, 2)
    assert abs(r["diff"] - 0.2) < 1e-9
