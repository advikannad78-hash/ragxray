"""Three core retrievers (BM25, TF-IDF, Hybrid RRF) plus optional dense fusion."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter

from .embeddings import OllamaEmbeddingProvider, cosine_similarity
from .models import Chunk, ScoredChunk
from .tokenize import tokenize


class BaseRetriever(ABC):
    """Abstract retriever interface returning scored chunks sorted best-first."""

    name: str

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)

    @abstractmethod
    def score_all(self, query: str) -> list[tuple[int, float]]:
        """Return ``(chunk_index, score)`` for every chunk sorted descending."""

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        ranked = self.score_all(query)
        limit = len(ranked) if top_k <= 0 else min(top_k, len(ranked))
        out: list[ScoredChunk] = []
        for rank_idx in range(limit):
            chunk_idx, score = ranked[rank_idx]
            out.append(
                ScoredChunk(
                    rank=rank_idx + 1,
                    chunk=self.chunks[chunk_idx],
                    score=score,
                )
            )
        return out


class BM25Retriever(BaseRetriever):
    """Okapi BM25 retriever with Lucene-safe non-negative IDF smoothing."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(chunks)
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for ch in self.chunks:
            # Boost heading terms slightly by prepending heading once
            indexed_text = f"{ch.heading} {ch.text}" if ch.heading else ch.text
            tokens = tokenize(indexed_text)
            counts = Counter(tokens)
            self._doc_freqs.append(counts)
            self._doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        n_docs = len(self.chunks)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_map(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        scores = [0.0] * len(self.chunks)
        if not q_tokens or not self.chunks:
            return scores
        for i, counts in enumerate(self._doc_freqs):
            dl = self._doc_lens[i]
            if dl == 0:
                continue
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
            total = 0.0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1.0)) / (tf + denom_norm)
            scores[i] = total
        return scores

    def score_all(self, query: str) -> list[tuple[int, float]]:
        scores = self.score_map(query)
        return sorted(
            enumerate(scores),
            key=lambda item: (-item[1], item[0]),
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        scores = self.score_map(query)
        ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))
        limit = len(ranked) if top_k <= 0 else min(top_k, len(ranked))
        return [
            ScoredChunk(
                rank=r + 1,
                chunk=self.chunks[idx],
                score=score,
                bm25_score=score,
            )
            for r, (idx, score) in enumerate(ranked[:limit])
        ]


class TFIDFRetriever(BaseRetriever):
    """Sublinear TF-IDF vector retriever using L2-normalized cosine similarity."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk]) -> None:
        super().__init__(chunks)
        self._doc_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for ch in self.chunks:
            indexed_text = f"{ch.heading} {ch.text}" if ch.heading else ch.text
            counts = Counter(tokenize(indexed_text))
            self._doc_tfs.append(counts)
            for term in counts:
                df[term] += 1

        n_docs = len(self.chunks)
        self._idf: dict[str, float] = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self._doc_vecs: list[dict[str, float]] = []
        for counts in self._doc_tfs:
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for term, tf in counts.items():
                weight = (1.0 + math.log(tf)) * self._idf[term]
                vec[term] = weight
                norm_sq += weight * weight
            norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
            if norm > 0:
                for term in list(vec):
                    vec[term] /= norm
            self._doc_vecs.append(vec)

    def _query_vec(self, query: str) -> dict[str, float]:
        counts = Counter(tokenize(query))
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, tf in counts.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            weight = (1.0 + math.log(tf)) * idf
            vec[term] = weight
            norm_sq += weight * weight
        norm = math.sqrt(norm_sq)
        if norm > 0:
            for term in list(vec):
                vec[term] /= norm
        return vec

    def score_map(self, query: str) -> list[float]:
        qvec = self._query_vec(query)
        scores = [0.0] * len(self.chunks)
        if not qvec or not self.chunks:
            return scores
        for i, dvec in enumerate(self._doc_vecs):
            if not dvec:
                continue
            if len(qvec) <= len(dvec):
                scores[i] = sum(w * dvec.get(t, 0.0) for t, w in qvec.items())
            else:
                scores[i] = sum(w * qvec.get(t, 0.0) for t, w in dvec.items())
        return scores

    def score_all(self, query: str) -> list[tuple[int, float]]:
        scores = self.score_map(query)
        return sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        scores = self.score_map(query)
        ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))
        limit = len(ranked) if top_k <= 0 else min(top_k, len(ranked))
        return [
            ScoredChunk(
                rank=r + 1,
                chunk=self.chunks[idx],
                score=score,
                tfidf_score=score,
            )
            for r, (idx, score) in enumerate(ranked[:limit])
        ]


class HybridRRFRetriever(BaseRetriever):
    """Reciprocal Rank Fusion (RRF) combining BM25, TF-IDF, and optional Ollama dense vectors."""

    name = "hybrid"

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        embedding_provider: OllamaEmbeddingProvider | None = None,
    ) -> None:
        super().__init__(chunks)
        self.rrf_k = max(1, int(rrf_k))
        self.bm25 = BM25Retriever(chunks, k1=bm25_k1, b=bm25_b)
        self.tfidf = TFIDFRetriever(chunks)
        self.embedding_provider = embedding_provider
        self._chunk_embeddings: list[list[float]] | None = None
        if embedding_provider is not None and chunks:
            self._chunk_embeddings = embedding_provider.embed_texts([c.text for c in chunks])

    def _ranks_from_scores(self, scores: list[float]) -> list[int]:
        """Convert score vector to 1-based dense rank positions (tie-broken by index)."""
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        ranks = [0] * len(scores)
        for pos, idx in enumerate(order, start=1):
            ranks[idx] = pos
        return ranks

    def score_components(self, query: str) -> tuple[list[float], list[float], list[float], list[float]]:
        """Return ``(rrf_scores, bm25_scores, tfidf_scores, dense_scores)``."""
        bm25_scores = self.bm25.score_map(query)
        tfidf_scores = self.tfidf.score_map(query)
        n = len(self.chunks)
        dense_scores = [0.0] * n

        bm25_ranks = self._ranks_from_scores(bm25_scores)
        tfidf_ranks = self._ranks_from_scores(tfidf_scores)

        has_dense = False
        dense_ranks = [0] * n
        if self.embedding_provider is not None and self._chunk_embeddings is not None:
            q_vec = self.embedding_provider.embed_query(query)
            dense_scores = [cosine_similarity(q_vec, emb) for emb in self._chunk_embeddings]
            dense_ranks = self._ranks_from_scores(dense_scores)
            has_dense = True

        rrf_scores = [0.0] * n
        for i in range(n):
            total = 0.0
            if bm25_scores[i] > 0.0:
                total += 1.0 / (self.rrf_k + bm25_ranks[i])
            if tfidf_scores[i] > 0.0:
                total += 1.0 / (self.rrf_k + tfidf_ranks[i])
            if has_dense and dense_scores[i] > 0.0:
                total += 1.0 / (self.rrf_k + dense_ranks[i])
            rrf_scores[i] = total
        return rrf_scores, bm25_scores, tfidf_scores, dense_scores

    def score_all(self, query: str) -> list[tuple[int, float]]:
        rrf, bm25, tfidf, dense = self.score_components(query)
        return sorted(
            ((i, rrf[i]) for i in range(len(self.chunks))),
            key=lambda item: (-item[1], -(bm25[item[0]] + tfidf[item[0]] + dense[item[0]]), item[0]),
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        rrf, bm25, tfidf, dense = self.score_components(query)
        order = sorted(
            range(len(self.chunks)),
            key=lambda i: (-rrf[i], -(bm25[i] + tfidf[i] + dense[i]), i),
        )
        limit = len(order) if top_k <= 0 else min(top_k, len(order))
        return [
            ScoredChunk(
                rank=r + 1,
                chunk=self.chunks[idx],
                score=rrf[idx],
                bm25_score=bm25[idx],
                tfidf_score=tfidf[idx],
                rrf_score=rrf[idx],
                dense_score=dense[idx],
            )
            for r, idx in enumerate(order[:limit])
        ]


RETRIEVERS: tuple[str, ...] = ("bm25", "tfidf", "hybrid")


def build_retriever(
    name: str,
    chunks: list[Chunk],
    *,
    rrf_k: int = 60,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    embedding_provider: OllamaEmbeddingProvider | None = None,
) -> BaseRetriever:
    """Instantiate a retriever by name (``bm25``, ``tfidf``, or ``hybrid``)."""
    key = name.lower().strip()
    if key == "bm25":
        return BM25Retriever(chunks, k1=bm25_k1, b=bm25_b)
    if key == "tfidf":
        return TFIDFRetriever(chunks)
    if key == "hybrid":
        return HybridRRFRetriever(
            chunks,
            rrf_k=rrf_k,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            embedding_provider=embedding_provider,
        )
    raise ValueError(f"Unknown retriever '{name}'. Valid options: {list(RETRIEVERS)}")
