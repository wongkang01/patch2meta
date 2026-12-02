import pytest

from patch2meta.release import hf


def test_todos_finds_placeholder_lines(tmp_path):
    doc = tmp_path / "card.md"
    doc.write_text("# Card\n- **License:** TODO\nDone line.\n")
    assert hf.todos(doc) == ["- **License:** TODO"]
    doc.write_text("# Card\nAll filled in.\n")
    assert hf.todos(doc) == []


def test_push_model_does_not_rebuild_dataset(tmp_path, monkeypatch):
    card = tmp_path / "model-card.md"
    card.write_text("# Model\n- License: TODO\n")
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    monkeypatch.setattr(hf, "MODEL_CARD", card)
    monkeypatch.setattr(
        hf,
        "build_dataset",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not build dataset")),
    )
    with pytest.raises(SystemExit):
        hf.main(
            [
                "--push-model",
                "org/model",
                "--model-dir",
                str(model_dir),
                "--pro-dir",
                str(tmp_path / "missing"),
            ]
        )
