"""Tests for the System 1 (Jev) benchmark module."""

from pathlib import Path

from patch2meta.eval.jev import label_questions
from patch2meta.labels.blocks import ALLOWED


def test_label_questions_match_allowed_change_types():
    for kind, allowed in ALLOWED.items():
        q = label_questions(kind)
        assert set(q["change_type"]["criteria"]) == {t.value for t in allowed}
        assert set(q["intent"]["criteria"]) == {"buff", "nerf", "shift", "fix_qol", "unclear"}


def test_jev_module_never_references_private_test_labels():
    src = Path("src/patch2meta/eval/jev.py").read_text()
    assert "labels_test" not in src
    assert "data/private" not in src
