"""Tests for BM25, TF-IDF, Hybrid RRF, and cosine similarity."""

from __future__ import annotations

import pytest

from ragxray.embeddings import cosine_similarity
from ragxray.models import Chunk
from ragxray.retrievers import BM25Retriever, HybridRRFRetriever, TFIDFRetriever, build_retriever


def _chunks() -> list[Chunk]:
    texts = [
        ("auth.md", "JWT access tokens expire in 15 minutes and use ES256 signatures."),
        ("redis.md", "Redis cluster cache uses allkeys-lru eviction and XFetch stampede protection."),
        ("rate.txt", "Token bucket rate limiting returns HTTP 429 with Retry-After seconds header."),
        ("deploy.md", "Argo Rollouts canary stages run at 5%, 25%, 50%, and 100% traffic weights."),
    ]
    return [
        Chunk(
            chunk_id=f"{doc}::test::0",
            doc_id=doc,
            text=txt,
            start_char=0,
            end_char=len(txt),
            start_line=1,
            end_line=1,
            strategy="test",
            chunk_index=0,
        )
        for doc, txt in texts
    ]


@pytest.mark.parametrize("name", ["bm25", "tfidf", "hybrid"])
def test_all_retrievers_rank_exact_match_first(name: str) -> None:
    ret = build_retriever(name, _chunks())
    hits = ret.retrieve("How does Redis prevent cache stampede?", top_k=3)
    assert len(hits) == 3
    assert hits[0].chunk.doc_id == "redis.md"
    assert hits[0].rank == 1
    assert hits[0].score > 0.0


def test_hybrid_rrf_score_matches_exact_formula() -> None:
    chunks = _chunks()
    hyb = HybridRRFRetriever(chunks, rrf_k=60)
    rrf, bm25, tfidf, dense = hyb.score_components("JWT ES256 access tokens")
    # auth.md is rank 1 in both BM25 and TF-IDF -> 1/(60+1) + 1/(60+1)
    assert rrf[0] == pytest.approx(2.0 / 61.0, abs=1e-9)
    assert bm25[0] > 0
    assert tfidf[0] > 0
    assert dense[0] == 0.0


def test_hybrid_supports_mock_embedding_provider() -> None:
    class FakeProvider:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            # Make deploy.md align strongly with the query vector
            return [[1.0, 0.0] if "Argo" in t else [0.0, 1.0] for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

    hyb = HybridRRFRetriever(_chunks(), rrf_k=60, embedding_provider=FakeProvider())  # type: ignore[arg-type]
    # Pure semantic query with zero lexical overlap against deploy.md
    hits = hyb.retrieve("progressive rollout orchestration", top_k=2)
    assert hits[0].chunk.doc_id == "deploy.md"
    assert hits[0].dense_score == pytest.approx(1.0, abs=1e-9)


def test_bm25_and_tfidf_zero_scores_on_unmatched_query() -> None:
    chunks = _chunks()
    bm25 = BM25Retriever(chunks)
    tfidf = TFIDFRetriever(chunks)
    assert all(s == 0.0 for s in bm25.score_map("xylophone zebra quasars"))
    assert all(s == 0.0 for s in tfidf.score_map("xylophone zebra quasars"))


def test_cosine_similarity_properties() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0
