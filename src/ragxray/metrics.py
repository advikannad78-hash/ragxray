"""Information retrieval evaluation metrics: Recall@K, Precision@K, MRR, NDCG@K, Hit Rate@K."""

from __future__ import annotations

import math

from .models import GoldenQuestion, ScoredChunk


def _doc_relevance_map(question: GoldenQuestion) -> dict[str, float]:
    if question.relevance:
        return {doc: max(0.0, float(grade)) for doc, grade in question.relevance.items()}
    return {doc: 1.0 for doc in question.expected_docs}


def _dcg(gains: list[float]) -> float:
    total = 0.0
    for idx, gain in enumerate(gains):
        if gain > 0.0:
            total += ((2.0 ** gain) - 1.0) / math.log2(idx + 2.0)
    return total


def evaluate_ranking(
    question: GoldenQuestion,
    retrieved: list[ScoredChunk],
    top_k: int,
) -> tuple[dict[str, float], int | None, list[str], list[str]]:
    """Compute per-query IR metrics over the top-K retrieved chunks.

    Returns ``(metrics_dict, first_relevant_rank, matched_doc_ids, missing_doc_ids)``.
    Duplicate chunks from the same document count once toward Recall@K and NDCG@K
    ideal gains so multi-chunk documents cannot inflate scores above 1.0.
    """
    k = max(1, int(top_k))
    top_items = retrieved[:k]
    rel_map = _doc_relevance_map(question)
    expected_set = set(question.expected_docs)

    if not expected_set:
        return (
            {
                "recall": 0.0,
                "precision": 0.0,
                "mrr": 0.0,
                "ndcg": 0.0,
                "hit_rate": 0.0,
            },
            None,
            [],
            [],
        )

    matched_docs: list[str] = []
    seen_rel_docs: set[str] = set()
    relevant_chunk_hits = 0
    first_rel_rank: int | None = None
    gains: list[float] = []

    for item in top_items:
        doc_id = item.chunk.doc_id
        is_rel = doc_id in expected_set and item.score > 0.0
        if is_rel:
            relevant_chunk_hits += 1
            if first_rel_rank is None:
                first_rel_rank = item.rank
            if doc_id not in seen_rel_docs:
                seen_rel_docs.add(doc_id)
                matched_docs.append(doc_id)
                gains.append(rel_map.get(doc_id, 1.0))
            else:
                # Duplicate chunk from an already-credited document gets 0 gain in DCG
                gains.append(0.0)
        else:
            gains.append(0.0)

    missing_docs = [doc for doc in question.expected_docs if doc not in seen_rel_docs]

    recall = len(seen_rel_docs) / len(expected_set)
    precision = relevant_chunk_hits / len(top_items) if top_items else 0.0
    mrr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0
    hit_rate = 1.0 if seen_rel_docs else 0.0

    ideal_gains = sorted((rel_map.get(doc, 1.0) for doc in expected_set), reverse=True)[:k]
    idcg = _dcg(ideal_gains)
    ndcg = (_dcg(gains) / idcg) if idcg > 0.0 else 0.0

    return (
        {
            "recall": recall,
            "precision": precision,
            "mrr": mrr,
            "ndcg": min(1.0, ndcg),
            "hit_rate": hit_rate,
        },
        first_rel_rank,
        matched_docs,
        missing_docs,
    )


def aggregate_metrics(per_query: list[dict[str, float]]) -> dict[str, float]:
    """Compute unweighted macro-average of each metric across queries."""
    keys = ("recall", "precision", "mrr", "ndcg", "hit_rate")
    if not per_query:
        return {k: 0.0 for k in keys}
    n = float(len(per_query))
    return {k: sum(m.get(k, 0.0) for m in per_query) / n for k in keys}
