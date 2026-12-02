from pathlib import Path

from patch2meta.cdragon.text import fmt, load_ability_text, plain, ranks
from patch2meta.schema import AbilityText


def test_fmt_and_ranks_formatting():
    assert fmt(10.0) == "10"
    assert fmt(-0.0) == "0"
    assert fmt(35.50) == "35.5"
    assert ranks([0, 40, 65, 90, 115, 140], 5) == "40/65/90/115/140"
    assert ranks([0, 50, 50, 50], 3) == "50"


def test_plain_strips_html_tags():
    assert plain("Deals <magicDamage>50</magicDamage><br>damage.") == "Deals 50 damage."


def test_load_ability_text_parquet_validates_schema():
    path = Path("data/processed/ability_text.parquet")
    assert path.exists()
    df = load_ability_text(path)
    assert len(df) == 126_010
    assert set(df["slot"].unique()) == {"P", "Q", "W", "E", "R"}
    for rec in df.iloc[[0, len(df) // 2, -1]].to_dict("records"):
        AbilityText.model_validate(rec)
