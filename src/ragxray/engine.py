"""High-level evaluation, comparison matrix, and single-query inspection engine."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

from .chunking import CHUNKERS, chunk_documents
from .diagnostics import diagnose_question
from .embeddings import OllamaEmbeddingProvider
from .ingest import load_corpus
from .metrics import aggregate_metrics, evaluate_ranking
from .models import (
    ComparisonMatrix,
    Document,
    EvalReport,
    GoldenQuestion,
    QuestionEval,
    RunConfig,
    ScoredChunk,
)
from .retrievers import RETRIEVERS, HybridRRFRetriever, build_retriever
from .tokenize import find_span_matches

DEFAULT_COMPARE_CHUNK_SIZES: tuple[int, ...] = (220, 420)


def load_golden_qa(path: str | Path) -> list[GoldenQuestion]:
    """Load golden Q&A evaluation items from JSONL or JSON array."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Golden Q&A file not found: {target}")

    raw = target.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        raise ValueError(f"Golden Q&A file is empty: {target}")

    records: list[dict[str, object]] = []
    if target.suffix.lower() == ".json":
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("JSON golden Q&A file must contain a top-level array of objects.")
        records = [r for r in parsed if isinstance(r, dict)]
    else:
        for line_no, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no} in {target} is not a JSON object.")
            records.append(item)

    questions: list[GoldenQuestion] = []
    for idx, rec in enumerate(records, start=1):
        qid = str(rec.get("id") or rec.get("qid") or f"q{idx:02d}")
        question_text = str(rec.get("question") or rec.get("query") or "").strip()
        if not question_text:
            raise ValueError(f"Golden Q&A entry '{qid}' is missing a 'question' field.")
        raw_docs = rec.get("expected_docs") or rec.get("relevant_docs") or rec.get("doc_ids") or []
        if isinstance(raw_docs, str):
            expected_docs = [raw_docs]
        else:
            expected_docs = [str(d).replace("\\", "/") for d in raw_docs]
        raw_spans = rec.get("expected_spans") or rec.get("ground_truth_spans") or []
        if isinstance(raw_spans, str):
            expected_spans = [raw_spans]
        else:
            expected_spans = [str(s) for s in raw_spans if str(s).strip()]
        raw_rel = rec.get("relevance") or {}
        relevance = (
            {str(k).replace("\\", "/"): float(v) for k, v in raw_rel.items()}
            if isinstance(raw_rel, dict)
            else {}
        )
        questions.append(
            GoldenQuestion(
                qid=qid,
                question=question_text,
                expected_docs=expected_docs,
                expected_spans=expected_spans,
                category=str(rec.get("category") or "general"),
                difficulty=str(rec.get("difficulty") or "medium"),
                notes=str(rec.get("notes") or ""),
                relevance=relevance,
            )
        )

    if not questions:
        raise ValueError(f"No valid golden Q&A items loaded from {target}")
    return questions


def _decorate_chunks(
    ranking: list[ScoredChunk],
    question: GoldenQuestion,
    bm25_scores: list[float],
    tfidf_scores: list[float],
    rrf_scores: list[float],
    dense_scores: list[float],
    chunk_id_to_idx: dict[str, int],
) -> list[ScoredChunk]:
    expected_set = set(question.expected_docs)
    decorated: list[ScoredChunk] = []
    for item in ranking:
        idx = chunk_id_to_idx[item.chunk.chunk_id]
        matched, partial = find_span_matches(item.chunk.text, question.expected_spans)
        decorated.append(
            ScoredChunk(
                rank=item.rank,
                chunk=item.chunk,
                score=item.score,
                bm25_score=bm25_scores[idx],
                tfidf_score=tfidf_scores[idx],
                rrf_score=rrf_scores[idx],
                dense_score=dense_scores[idx],
                is_relevant_doc=item.chunk.doc_id in expected_set,
                matched_spans=matched,
                partial_span_hits=partial,
            )
        )
    return decorated


def _build_embedding_provider(config: RunConfig) -> OllamaEmbeddingProvider | None:
    if not config.ollama_model:
        return None
    return OllamaEmbeddingProvider(model=config.ollama_model, base_url=config.ollama_url)


def evaluate_config(
    docs: list[Document],
    questions: list[GoldenQuestion],
    config: RunConfig,
) -> EvalReport:
    """Evaluate a single chunker + retriever configuration over docs and golden Q&A."""
    t0 = time.perf_counter()
    docs_by_id = {d.doc_id: d for d in docs}
    chunks = chunk_documents(
        docs,
        strategy=config.chunker,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    chunk_id_to_idx = {ch.chunk_id: i for i, ch in enumerate(chunks)}
    provider = _build_embedding_provider(config)

    # Always compute full BM25 + TF-IDF + RRF scores so the HTML debugger can inspect all rankers
    hybrid_probe = HybridRRFRetriever(
        chunks,
        rrf_k=config.rrf_k,
        bm25_k1=config.bm25_k1,
        bm25_b=config.bm25_b,
        embedding_provider=provider if config.retriever == "hybrid" else None,
    )
    active_retriever = (
        hybrid_probe
        if config.retriever == "hybrid"
        else build_retriever(
            config.retriever,
            chunks,
            rrf_k=config.rrf_k,
            bm25_k1=config.bm25_k1,
            bm25_b=config.bm25_b,
        )
    )

    question_evals: list[QuestionEval] = []
    cause_counter: Counter[str] = Counter()
    category_buckets: dict[str, list[dict[str, float]]] = {}

    for q in questions:
        rrf_scores, bm25_scores, tfidf_scores, dense_scores = hybrid_probe.score_components(q.question)
        raw_full = active_retriever.retrieve(q.question, top_k=0)
        full_ranking = _decorate_chunks(
            raw_full,
            q,
            bm25_scores,
            tfidf_scores,
            rrf_scores,
            dense_scores,
            chunk_id_to_idx,
        )
        top_slice = full_ranking[: max(1, config.top_k)]

        q_metrics, first_rel_rank, matched_docs, missing_docs = evaluate_ranking(
            q, full_ranking, config.top_k
        )
        cause, detail, hint, best_overall, overlap, split_spans = diagnose_question(
            q,
            docs_by_id,
            chunks,
            full_ranking,
            config.top_k,
            matched_docs,
            missing_docs,
            first_rel_rank,
        )
        hit = cause == "hit"
        cause_counter[cause] += 1
        category_buckets.setdefault(q.category, []).append(q_metrics)

        question_evals.append(
            QuestionEval(
                question=q,
                retrieved=top_slice,
                metrics=q_metrics,
                hit=hit,
                first_relevant_rank=first_rel_rank,
                diagnosis=cause,
                diagnosis_detail=detail,
                diagnosis_hint=hint,
                best_rank_overall=best_overall,
                lexicon_overlap=overlap,
                matched_doc_ids=matched_docs,
                missing_doc_ids=missing_docs,
                split_spans=split_spans,
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_chars = (sum(len(c.text) for c in chunks) / len(chunks)) if chunks else 0.0
    overall = aggregate_metrics([qe.metrics for qe in question_evals])
    cat_metrics = {cat: aggregate_metrics(vals) for cat, vals in sorted(category_buckets.items())}

    return EvalReport(
        config=config,
        corpus_size=len(docs),
        chunk_count=len(chunks),
        avg_chunk_chars=avg_chars,
        question_count=len(questions),
        metrics=overall,
        cause_counts=dict(cause_counter),
        category_metrics=cat_metrics,
        questions=question_evals,
        elapsed_ms=elapsed_ms,
    )


def compare_configs(
    docs: list[Document],
    questions: list[GoldenQuestion],
    *,
    corpus_name: str = "corpus",
    chunkers: Iterable[str] | None = None,
    retrievers: Iterable[str] | None = None,
    chunk_sizes: Iterable[int] | None = None,
    overlap_ratio: float = 0.2,
    top_k: int = 5,
    rrf_k: int = 60,
    ollama_model: str | None = None,
    ollama_url: str = "http://localhost:11434",
) -> ComparisonMatrix:
    """Run a side-by-side matrix across chunkers x retrievers x chunk sizes."""
    c_list = list(chunkers) if chunkers is not None else list(CHUNKERS.keys())
    r_list = list(retrievers) if retrievers is not None else list(RETRIEVERS)
    s_list = [int(s) for s in (chunk_sizes if chunk_sizes is not None else DEFAULT_COMPARE_CHUNK_SIZES)]

    runs: list[EvalReport] = []
    for chunker in c_list:
        for size in s_list:
            overlap = 0 if chunker == "fixed" else max(20, min(int(size * overlap_ratio), size // 2))
            for retriever in r_list:
                cfg = RunConfig(
                    chunker=chunker,
                    chunk_size=size,
                    chunk_overlap=overlap,
                    retriever=retriever,
                    top_k=top_k,
                    rrf_k=rrf_k,
                    ollama_model=ollama_model if retriever == "hybrid" else None,
                    ollama_url=ollama_url,
                )
                runs.append(evaluate_config(docs, questions, cfg))

    best = max(
        runs,
        key=lambda r: (
            r.metrics.get("ndcg", 0.0),
            r.metrics.get("mrr", 0.0),
            r.metrics.get("recall", 0.0),
            r.metrics.get("hit_rate", 0.0),
        ),
    )
    return ComparisonMatrix(
        corpus_name=corpus_name,
        top_k=top_k,
        runs=runs,
        best_config_key=best.config.short_key,
    )


def inspect_query(
    docs: list[Document],
    query: str,
    config: RunConfig,
) -> list[ScoredChunk]:
    """Retrieve and return decomposed BM25/TF-IDF/RRF scores for an ad-hoc query."""
    chunks = chunk_documents(
        docs,
        strategy=config.chunker,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    chunk_id_to_idx = {ch.chunk_id: i for i, ch in enumerate(chunks)}
    provider = _build_embedding_provider(config)
    hybrid_probe = HybridRRFRetriever(
        chunks,
        rrf_k=config.rrf_k,
        bm25_k1=config.bm25_k1,
        bm25_b=config.bm25_b,
        embedding_provider=provider if config.retriever == "hybrid" else None,
    )
    active = (
        hybrid_probe
        if config.retriever == "hybrid"
        else build_retriever(
            config.retriever,
            chunks,
            rrf_k=config.rrf_k,
            bm25_k1=config.bm25_k1,
            bm25_b=config.bm25_b,
        )
    )
    rrf_scores, bm25_scores, tfidf_scores, dense_scores = hybrid_probe.score_components(query)
    raw = active.retrieve(query, top_k=config.top_k)
    dummy = GoldenQuestion(qid="inspect", question=query, expected_docs=[])
    return _decorate_chunks(raw, dummy, bm25_scores, tfidf_scores, rrf_scores, dense_scores, chunk_id_to_idx)


def load_corpus_and_qa(corpus_path: str | Path, qa_path: str | Path) -> tuple[list[Document], list[GoldenQuestion]]:
    """Convenience helper loading both corpus and golden Q&A."""
    return load_corpus(corpus_path), load_golden_qa(qa_path)
