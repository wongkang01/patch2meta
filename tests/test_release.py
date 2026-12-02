from patch2meta.release.hf import todos


def test_todos_finds_placeholder_lines(tmp_path):
    doc = tmp_path / "card.md"
    doc.write_text("# Card\n- **License:** TODO\nDone line.\n")
    assert todos(doc) == ["- **License:** TODO"]
    doc.write_text("# Card\nAll filled in.\n")
    assert todos(doc) == []
