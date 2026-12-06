"""Input groups of the post hoc LightGBM refit (report Appendix J, Table 8)."""

from patch2meta.models.lgbm.groups import group_columns


def test_groups_split_the_frozen_columns_in_their_order():
    cols = ["pre_ban_rate", "own_n_lines", "pre_main_role", "sys_item_changed", "pre_presence", "own_changed"]
    groups = group_columns(cols)
    assert groups["all"] == cols
    assert groups["stats_only"] == ["pre_ban_rate", "pre_main_role", "pre_presence"]
    assert groups["notes_only"] == ["own_n_lines", "pre_main_role", "sys_item_changed", "own_changed"]
