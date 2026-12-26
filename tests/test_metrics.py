"""Tests for IR evaluation metrics (Recall@K, Precision@K, MRR, NDCG@K, Hit Rate@K)."""

from __future__ import annotations

import math

import pytest

from ragxray.metrics import aggregate_metrics, evaluate_ranking
from ragxray.models import Chunk, GoldenQuestion, ScoredChunk


def _sc(rank: int, doc_id: str, score: float = 1.0) -> ScoredChunk:
    ch = Chunk(
        chunk_id=f"{doc_id}::t::{rank}",
        doc_id=doc_id,
        text="text",
        start_char=0,
        end_char=4,
        start_line=1,
        end_line=1,
        strategy="test",
        chunk_index=rank,
    )
    return ScoredChunk(rank=rank, chunk=ch, score=score)


def test_perfect_single_doc_ranking() -> None:
    q = GoldenQuestion(qid="q1", question="test", expected_docs=["a.md"])
    m, first_rank, matched, missing = evaluate_ranking(q, [_sc(1, "a.md"), _sc(2, "b.md")], top_k=2)
    assert first_rank == 1
    assert matched == ["a.md"]
    assert missing == []
    assert m["recall"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(0.5)
    assert m["mrr"] == pytest.approx(1.0)
    assert m["ndcg"] == pytest.approx(1.0)
    assert m["hit_rate"] == pytest.approx(1.0)


def test_multi_doc_deduplicates_duplicate_chunks_in_recall_and_ndcg() -> None:
    q = GoldenQuestion(qid="q2", question="multi", expected_docs=["a.md", "b.md"])
    ranked = [_sc(1, "a.md"), _sc(2, "a.md"), _sc(3, "b.md"), _sc(4, "c.md")]
    m, first_rank, matched, missing = evaluate_ranking(q, ranked, top_k=4)
    assert first_rank == 1
    assert matched == ["a.md", "b.md"]
    assert missing == []
    assert m["recall"] == pytest.approx(1.0)
    # 3 relevant chunk hits out of 4
    assert m["precision"] == pytest.approx(0.75)
    # Gains: [1, 0, 1, 0], ideal: [1, 1, 0, 0]
    expected_ndcg = (1.0 / math.log2(2) + 1.0 / math.log2(4)) / (1.0 / math.log2(2) + 1.0 / math.log2(3))
    assert m["ndcg"] == pytest.approx(expected_ndcg, abs=1e-6)


def test_zero_score_does_not_count_as_hit() -> None:
    q = GoldenQuestion(qid="q3", question="miss", expected_docs=["a.md"])
    m, first_rank, matched, missing = evaluate_ranking(q, [_sc(1, "a.md", score=0.0)], top_k=3)
    assert first_rank is None
    assert matched == []
    assert missing == ["a.md"]
    assert all(v == 0.0 for v in m.values())


def test_aggregate_metrics() -> None:
    agg = aggregate_metrics(
        [
            {"recall": 1.0, "precision": 0.5, "mrr": 1.0, "ndcg": 1.0, "hit_rate": 1.0},
            {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0, "hit_rate": 0.0},
        ]
    )
    assert agg["recall"] == pytest.approx(0.5)
    assert agg["precision"] == pytest.approx(0.25)
    assert agg["mrr"] == pytest.approx(0.5)
    assert agg["ndcg"] == pytest.approx(0.5)
    assert agg["hit_rate"] == pytest.approx(0.5)
