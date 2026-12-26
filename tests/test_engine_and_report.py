"""End-to-end tests for evaluation engine, comparison matrix, and zero-CDN HTML report."""

from __future__ import annotations

from pathlib import Path

from ragxray.engine import compare_configs, evaluate_config, inspect_query, load_golden_qa
from ragxray.html_report import render_html_report, write_html_report
from ragxray.ingest import load_corpus
from ragxray.models import RunConfig

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_examples_corpus_and_matrix_end_to_end(tmp_path: Path) -> None:
    docs = load_corpus(EXAMPLES_DIR / "corpus")
    questions = load_golden_qa(EXAMPLES_DIR / "golden_qa.jsonl")
    assert len(docs) == 9
    assert len(questions) == 18

    matrix = compare_configs(
        docs,
        questions,
        corpus_name="corpus",
        chunkers=["fixed", "sliding", "sentence", "markdown"],
        retrievers=["bm25", "tfidf", "hybrid"],
        chunk_sizes=[220, 420],
        top_k=4,
    )
    assert len(matrix.runs) == 24
    best = matrix.best_run()
    assert 0.5 < best.metrics["ndcg"] <= 1.0
    assert best.cause_counts.get("missing_doc", 0) == 1
    assert best.cause_counts.get("hit", 0) >= 8

    html_path = write_html_report(matrix, tmp_path / "debugger.html")
    html = html_path.read_text(encoding="utf-8")
    # Zero external CDN references (only localhost ollama_url config string may exist in JSON payload)
    import re
    external_urls = [
        u for u in re.findall(r"https?://[^\s\"'<>\\]+", html)
        if not u.startswith("http://localhost:")
    ]
    assert external_urls == [], f"Unexpected external URLs in HTML report: {external_urls[:5]}"
    assert "<script src=" not in html and "<link " not in html
    assert "Chunker &times; Retriever Comparison Matrix" in html
    assert "ragxray" in html
    assert "BM25" in html and "TF-IDF" in html and "RRF" in html
    assert 'data-theme="dark"' in html


def test_single_eval_and_script_escaping() -> None:
    docs = load_corpus(EXAMPLES_DIR / "corpus")
    questions = load_golden_qa(EXAMPLES_DIR / "golden_qa.jsonl")
    report = evaluate_config(docs, questions, RunConfig(chunker="markdown", retriever="hybrid", top_k=4))
    assert report.question_count == len(questions)
    html = render_html_report(report, corpus_name="aurora</script><alert>")
    assert "</script><alert>" not in html
    assert "<\\/script><alert>" in html


def test_inspect_query_returns_decomposed_scores() -> None:
    docs = load_corpus(EXAMPLES_DIR / "corpus")
    hits = inspect_query(docs, "Argon2id API key hashing", RunConfig(chunker="markdown", retriever="hybrid", top_k=3))
    assert len(hits) == 3
    assert hits[0].chunk.doc_id == "auth_and_oauth.md"
    assert hits[0].bm25_score > 0
    assert hits[0].tfidf_score > 0
    assert hits[0].rrf_score > 0
