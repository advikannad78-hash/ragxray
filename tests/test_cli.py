"""CLI integration tests for ragxray."""

from __future__ import annotations

import json
from pathlib import Path

from ragxray.cli import main

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_cli_demo(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "demo_out"
    rc = main(["demo", "--output", str(out_dir), "--top-k", "4"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ragxray compare" in out
    assert "Best config (*):" in out
    assert (out_dir / "ragxray_report.html").is_file()
    summary_path = out_dir / "ragxray_summary.json"
    assert summary_path.is_file()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 24


def test_cli_eval_and_json_html_outputs(tmp_path: Path, capsys) -> None:
    json_out = tmp_path / "eval.json"
    html_out = tmp_path / "eval.html"
    rc = main(
        [
            "eval",
            "--corpus",
            str(EXAMPLES_DIR / "corpus"),
            "--qa",
            str(EXAMPLES_DIR / "golden_qa.jsonl"),
            "--chunker",
            "markdown",
            "--retriever",
            "hybrid",
            "--top-k",
            "4",
            "--json",
            str(json_out),
            "--html",
            str(html_out),
        ]
    )
    assert rc == 0
    assert "ragxray eval" in capsys.readouterr().out
    assert json_out.is_file()
    assert html_out.is_file()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["question_count"] == 18


def test_cli_inspect_and_compare(tmp_path: Path, capsys) -> None:
    rc = main(
        [
            "inspect",
            "--corpus",
            str(EXAMPLES_DIR / "corpus"),
            "--query",
            "XFetch cache stampede Redis",
            "--top-k",
            "3",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "caching_and_redis.md" in out
    assert "BM25=" in out and "RRF=" in out

    rc2 = main(
        [
            "compare",
            "--corpus",
            str(EXAMPLES_DIR / "corpus"),
            "--qa",
            str(EXAMPLES_DIR / "golden_qa.jsonl"),
            "--chunkers",
            "fixed,markdown",
            "--retrievers",
            "bm25,hybrid",
            "--sizes",
            "260",
            "--html",
            str(tmp_path / "cmp.html"),
        ]
    )
    assert rc2 == 0
    assert (tmp_path / "cmp.html").is_file()
