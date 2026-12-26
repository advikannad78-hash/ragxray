"""Command-line interface for ragxray."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .chunking import CHUNKERS
from .engine import (
    DEFAULT_COMPARE_CHUNK_SIZES,
    compare_configs,
    evaluate_config,
    inspect_query,
    load_golden_qa,
)
from .html_report import write_html_report
from .ingest import load_corpus
from .models import ComparisonMatrix, EvalReport, RunConfig
from .retrievers import RETRIEVERS


def _parse_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_int_csv(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _find_bundled_examples() -> tuple[Path, Path]:
    """Locate examples/ relative to the installed editable repo root."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "examples",
        Path.cwd() / "examples",
    ]
    for cand in candidates:
        corpus = cand / "corpus"
        qa = cand / "golden_qa.jsonl"
        if corpus.is_dir() and qa.is_file():
            return corpus, qa
    raise FileNotFoundError(
        "Bundled examples/ directory not found. Run from the repository root or pass --corpus and --qa."
    )


def _print_eval_summary(report: EvalReport) -> None:
    cfg = report.config
    m = report.metrics
    print(f"ragxray eval — {cfg.label}")
    print(
        f"Corpus: {report.corpus_size} docs | Chunks: {report.chunk_count} "
        f"(avg {report.avg_chunk_chars:.1f} chars) | Questions: {report.question_count} "
        f"| Elapsed: {report.elapsed_ms:.1f} ms"
    )
    print("-" * 74)
    print(
        f"  NDCG@{cfg.top_k}:      {m['ndcg']:.3f}   "
        f"MRR:          {m['mrr']:.3f}   "
        f"Hit Rate@{cfg.top_k}: {m['hit_rate']*100:5.1f}%"
    )
    print(
        f"  Recall@{cfg.top_k}:    {m['recall']*100:5.1f}%  "
        f"Precision@{cfg.top_k}: {m['precision']*100:5.1f}%"
    )
    print("-" * 74)
    print("Diagnostics breakdown:")
    for cause, count in sorted(report.cause_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {cause:<22} {count:>3}")


def _print_matrix_table(matrix: ComparisonMatrix) -> None:
    print(f"ragxray compare — {matrix.corpus_name} ({len(matrix.runs)} configs, top_k={matrix.top_k})")
    print("-" * 92)
    header = (
        f"{'Chunker':<10} {'Retriever':<9} {'Size':>5} {'Chunks':>7} "
        f"{'NDCG@K':>8} {'MRR':>7} {'Recall':>8} {'Prec':>8} {'HitRate':>8}"
    )
    print(header)
    print("-" * 92)
    ordered = sorted(
        matrix.runs,
        key=lambda r: (r.metrics["ndcg"], r.metrics["mrr"], r.metrics["recall"]),
        reverse=True,
    )
    for r in ordered:
        star = "*" if r.config.short_key == matrix.best_config_key else " "
        print(
            f"{star}{r.config.chunker:<9} {r.config.retriever:<9} {r.config.chunk_size:>5} "
            f"{r.chunk_count:>7} {r.metrics['ndcg']:>8.3f} {r.metrics['mrr']:>7.3f} "
            f"{r.metrics['recall']*100:>7.1f}% {r.metrics['precision']*100:>7.1f}% "
            f"{r.metrics['hit_rate']*100:>7.1f}%"
        )
    print("-" * 92)
    best = matrix.best_run()
    print(f"Best config (*): {best.config.label} (NDCG@{matrix.top_k}={best.metrics['ndcg']:.3f}, MRR={best.metrics['mrr']:.3f})")
    print("Best-config diagnostics:")
    for cause, count in sorted(best.cause_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {cause:<22} {count:>3}")


def _cmd_eval(args: argparse.Namespace) -> int:
    docs = load_corpus(args.corpus)
    questions = load_golden_qa(args.qa)
    config = RunConfig(
        chunker=args.chunker,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
        retriever=args.retriever,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    report = evaluate_config(docs, questions, config)
    _print_eval_summary(report)

    if args.json:
        out_json = Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {out_json}")
    if args.html:
        out_html = write_html_report(report, args.html, corpus_name=Path(args.corpus).name)
        print(f"Wrote HTML debugger: {out_html}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    docs = load_corpus(args.corpus)
    questions = load_golden_qa(args.qa)
    chunkers = _parse_csv(args.chunkers) if args.chunkers else list(CHUNKERS.keys())
    retrievers = _parse_csv(args.retrievers) if args.retrievers else list(RETRIEVERS)
    sizes = _parse_int_csv(args.sizes) if args.sizes else list(DEFAULT_COMPARE_CHUNK_SIZES)

    matrix = compare_configs(
        docs,
        questions,
        corpus_name=Path(args.corpus).name,
        chunkers=chunkers,
        retrievers=retrievers,
        chunk_sizes=sizes,
        overlap_ratio=args.overlap_ratio,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    _print_matrix_table(matrix)

    if args.json:
        out_json = Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(matrix.to_dict(), indent=2), encoding="utf-8")
        print(f"Wrote JSON matrix: {out_json}")
    if args.html:
        out_html = write_html_report(matrix, args.html)
        print(f"Wrote HTML debugger: {out_html}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    docs = load_corpus(args.corpus)
    config = RunConfig(
        chunker=args.chunker,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
        retriever=args.retriever,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    hits = inspect_query(docs, args.query, config)
    print(f"ragxray inspect — query: {args.query!r}")
    print(f"Config: {config.label} | top_k={config.top_k}")
    print("-" * 80)
    for sc in hits:
        heading = f" | § {sc.chunk.heading}" if sc.chunk.heading else ""
        print(
            f"#{sc.rank} {sc.chunk.doc_id} [L{sc.chunk.start_line}-{sc.chunk.end_line}]{heading}"
        )
        score_line = f"   BM25={sc.bm25_score:.3f}  TF-IDF={sc.tfidf_score:.3f}  RRF={sc.rrf_score:.4f}"
        if sc.dense_score > 0:
            score_line += f"  Dense={sc.dense_score:.4f}"
        print(score_line)
        preview = " ".join(sc.chunk.text.split())
        if len(preview) > 190:
            preview = preview[:187] + "..."
        print(f"   {preview}")
        print()
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    if args.corpus and args.qa:
        corpus_path, qa_path = Path(args.corpus), Path(args.qa)
    else:
        corpus_path, qa_path = _find_bundled_examples()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = load_corpus(corpus_path)
    questions = load_golden_qa(qa_path)

    matrix = compare_configs(
        docs,
        questions,
        corpus_name=corpus_path.name,
        chunkers=list(CHUNKERS.keys()),
        retrievers=list(RETRIEVERS),
        chunk_sizes=[220, 420],
        top_k=args.top_k,
    )
    _print_matrix_table(matrix)

    html_path = write_html_report(matrix, out_dir / "ragxray_report.html")
    json_path = out_dir / "ragxray_summary.json"
    json_path.write_text(json.dumps(matrix.to_dict(), indent=2), encoding="utf-8")
    print("\nNote: bundled examples/ (Aurora Platform corpus & golden_qa.jsonl) are synthetic illustrative demo data.")
    print(f"Demo artifacts written:")
    print(f"  HTML debugger: {html_path}")
    print(f"  JSON summary:  {json_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragxray",
        description="RAG Retrieval Debugger & Visualizer — compare chunkers, retrievers, RRF, and miss diagnostics.",
    )
    parser.add_argument("--version", action="version", version=f"ragxray {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate one chunker + retriever configuration.")
    p_eval.add_argument("--corpus", required=True, help="Path to corpus directory or file.")
    p_eval.add_argument("--qa", required=True, help="Path to golden Q&A JSONL or JSON file.")
    p_eval.add_argument("--chunker", default="markdown", choices=sorted(CHUNKERS))
    p_eval.add_argument("--chunk-size", type=int, default=380)
    p_eval.add_argument("--overlap", type=int, default=80)
    p_eval.add_argument("--retriever", default="hybrid", choices=list(RETRIEVERS))
    p_eval.add_argument("--top-k", type=int, default=5)
    p_eval.add_argument("--rrf-k", type=int, default=60)
    p_eval.add_argument("--bm25-k1", type=float, default=1.5)
    p_eval.add_argument("--bm25-b", type=float, default=0.75)
    p_eval.add_argument("--ollama-model", default=None, help="Optional Ollama embedding model for hybrid fusion.")
    p_eval.add_argument("--ollama-url", default="http://localhost:11434")
    p_eval.add_argument("--html", default=None, help="Output path for interactive HTML debugger.")
    p_eval.add_argument("--json", default=None, help="Output path for JSON eval report.")
    p_eval.set_defaults(func=_cmd_eval)

    # compare
    p_cmp = sub.add_parser("compare", help="Run chunkers x retrievers x chunk sizes comparison matrix.")
    p_cmp.add_argument("--corpus", required=True, help="Path to corpus directory or file.")
    p_cmp.add_argument("--qa", required=True, help="Path to golden Q&A JSONL or JSON file.")
    p_cmp.add_argument("--chunkers", default=None, help="Comma-separated chunkers (default: all 4).")
    p_cmp.add_argument("--retrievers", default=None, help="Comma-separated retrievers (default: all 3).")
    p_cmp.add_argument("--sizes", default=None, help="Comma-separated chunk sizes (default: 220,420).")
    p_cmp.add_argument("--overlap-ratio", type=float, default=0.2)
    p_cmp.add_argument("--top-k", type=int, default=5)
    p_cmp.add_argument("--rrf-k", type=int, default=60)
    p_cmp.add_argument("--ollama-model", default=None)
    p_cmp.add_argument("--ollama-url", default="http://localhost:11434")
    p_cmp.add_argument("--html", default=None, help="Output path for interactive HTML debugger.")
    p_cmp.add_argument("--json", default=None, help="Output path for JSON matrix.")
    p_cmp.set_defaults(func=_cmd_compare)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect top-K chunks and decomposed scores for one query.")
    p_ins.add_argument("--corpus", required=True, help="Path to corpus directory or file.")
    p_ins.add_argument("--query", required=True, help="Query text to inspect.")
    p_ins.add_argument("--chunker", default="markdown", choices=sorted(CHUNKERS))
    p_ins.add_argument("--chunk-size", type=int, default=380)
    p_ins.add_argument("--overlap", type=int, default=80)
    p_ins.add_argument("--retriever", default="hybrid", choices=list(RETRIEVERS))
    p_ins.add_argument("--top-k", type=int, default=5)
    p_ins.add_argument("--rrf-k", type=int, default=60)
    p_ins.add_argument("--ollama-model", default=None)
    p_ins.add_argument("--ollama-url", default="http://localhost:11434")
    p_ins.set_defaults(func=_cmd_inspect)

    # demo
    p_demo = sub.add_parser("demo", help="Run bundled mini knowledge base and generate interactive HTML debugger.")
    p_demo.add_argument("--corpus", default=None, help="Optional override corpus path.")
    p_demo.add_argument("--qa", default=None, help="Optional override golden Q&A path.")
    p_demo.add_argument("--top-k", type=int, default=4)
    p_demo.add_argument("--output", default="ragxray_demo_out", help="Directory for generated demo outputs.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ragxray error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
