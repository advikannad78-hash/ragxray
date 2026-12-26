"""Tests for corpus ingestion (.md, .txt, .json, .py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragxray.ingest import load_corpus


def test_load_corpus_all_supported_types(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("# Main Guide\n\nSome markdown content.", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("Plain text specification.", encoding="utf-8")
    (tmp_path / "limits.json").write_text(
        json.dumps({"title": "Limits", "quotas": {"max_rpm": 600, "burst": 120}}),
        encoding="utf-8",
    )
    (tmp_path / "helper.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    docs = load_corpus(tmp_path)
    assert [d.doc_id for d in docs] == ["guide.md", "helper.py", "limits.json", "notes.txt"]
    by_id = {d.doc_id: d for d in docs}
    assert by_id["guide.md"].doc_type == "markdown"
    assert by_id["guide.md"].metadata["title"] == "Main Guide"
    assert by_id["limits.json"].metadata["json_flattened"] is True
    assert "quotas.max_rpm: 600" in by_id["limits.json"].text
    assert by_id["helper.py"].doc_type == "python"
    assert by_id["notes.txt"].doc_type == "text"


def test_load_corpus_single_file_and_errors(tmp_path: Path) -> None:
    single = tmp_path / "only.md"
    single.write_text("# Solo\nHello world.", encoding="utf-8")
    docs = load_corpus(single)
    assert len(docs) == 1
    assert docs[0].doc_id == "only.md"

    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        load_corpus(empty_dir)


def test_load_corpus_invalid_json_falls_back_gracefully(tmp_path: Path) -> None:
    bad = tmp_path / "broken.json"
    bad.write_text("{not valid json", encoding="utf-8")
    docs = load_corpus(tmp_path)
    assert len(docs) == 1
    assert docs[0].metadata["json_flattened"] is False
    assert "{not valid json" in docs[0].text
