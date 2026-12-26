"""Data models for ragxray."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """A source document ingested from a corpus directory or file."""

    doc_id: str
    path: str
    text: str
    doc_type: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    """A retrievable span carved out of a Document by a chunking strategy."""

    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    strategy: str
    chunk_index: int
    heading: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GoldenQuestion:
    """A golden evaluation query with ground-truth documents and optional spans."""

    qid: str
    question: str
    expected_docs: list[str]
    expected_spans: list[str] = field(default_factory=list)
    category: str = "general"
    difficulty: str = "medium"
    notes: str = ""
    relevance: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScoredChunk:
    """A retrieved chunk with decomposed scores across rankers."""

    rank: int
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    tfidf_score: float = 0.0
    rrf_score: float = 0.0
    dense_score: float = 0.0
    is_relevant_doc: bool = False
    matched_spans: list[str] = field(default_factory=list)
    partial_span_hits: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "text": self.chunk.text,
            "start_char": self.chunk.start_char,
            "end_char": self.chunk.end_char,
            "start_line": self.chunk.start_line,
            "end_line": self.chunk.end_line,
            "strategy": self.chunk.strategy,
            "chunk_index": self.chunk.chunk_index,
            "heading": self.chunk.heading,
            "score": round(self.score, 6),
            "bm25_score": round(self.bm25_score, 6),
            "tfidf_score": round(self.tfidf_score, 6),
            "rrf_score": round(self.rrf_score, 6),
            "dense_score": round(self.dense_score, 6),
            "is_relevant_doc": self.is_relevant_doc,
            "matched_spans": list(self.matched_spans),
            "partial_span_hits": list(self.partial_span_hits),
        }


@dataclass(frozen=True)
class RunConfig:
    """Configuration for a single chunking + retrieval evaluation run."""

    chunker: str = "markdown"
    chunk_size: int = 380
    chunk_overlap: int = 80
    retriever: str = "hybrid"
    top_k: int = 5
    rrf_k: int = 60
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    ollama_model: str | None = None
    ollama_url: str = "http://localhost:11434"

    @property
    def label(self) -> str:
        return f"{self.chunker} | {self.retriever} | sz={self.chunk_size}"

    @property
    def short_key(self) -> str:
        return f"{self.chunker}:{self.retriever}:{self.chunk_size}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["label"] = self.label
        data["short_key"] = self.short_key
        return data


@dataclass
class QuestionEval:
    """Evaluation and root-cause diagnostic result for a single query."""

    question: GoldenQuestion
    retrieved: list[ScoredChunk]
    metrics: dict[str, float]
    hit: bool
    first_relevant_rank: int | None
    diagnosis: str  # "hit" or one of the 5 miss root causes
    diagnosis_detail: str
    diagnosis_hint: str
    best_rank_overall: int | None = None
    lexicon_overlap: float = 0.0
    matched_doc_ids: list[str] = field(default_factory=list)
    missing_doc_ids: list[str] = field(default_factory=list)
    split_spans: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question.to_dict(),
            "retrieved": [s.to_dict() for s in self.retrieved],
            "metrics": {k: round(v, 6) for k, v in self.metrics.items()},
            "hit": self.hit,
            "first_relevant_rank": self.first_relevant_rank,
            "diagnosis": self.diagnosis,
            "diagnosis_detail": self.diagnosis_detail,
            "diagnosis_hint": self.diagnosis_hint,
            "best_rank_overall": self.best_rank_overall,
            "lexicon_overlap": round(self.lexicon_overlap, 4),
            "matched_doc_ids": list(self.matched_doc_ids),
            "missing_doc_ids": list(self.missing_doc_ids),
            "split_spans": list(self.split_spans),
        }


@dataclass
class EvalReport:
    """Full evaluation output for one RunConfig over a corpus + golden Q&A set."""

    config: RunConfig
    corpus_size: int
    chunk_count: int
    avg_chunk_chars: float
    question_count: int
    metrics: dict[str, float]
    cause_counts: dict[str, int]
    category_metrics: dict[str, dict[str, float]]
    questions: list[QuestionEval]
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "corpus_size": self.corpus_size,
            "chunk_count": self.chunk_count,
            "avg_chunk_chars": round(self.avg_chunk_chars, 1),
            "question_count": self.question_count,
            "metrics": {k: round(v, 6) for k, v in self.metrics.items()},
            "cause_counts": dict(self.cause_counts),
            "category_metrics": {
                cat: {k: round(v, 6) for k, v in m.items()}
                for cat, m in self.category_metrics.items()
            },
            "questions": [q.to_dict() for q in self.questions],
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


@dataclass
class ComparisonMatrix:
    """Multi-configuration benchmark matrix across chunkers x retrievers x chunk sizes."""

    corpus_name: str
    top_k: int
    runs: list[EvalReport]
    best_config_key: str
    metric_order: list[str] = field(
        default_factory=lambda: ["ndcg", "mrr", "recall", "precision", "hit_rate"]
    )

    def best_run(self) -> EvalReport:
        for run in self.runs:
            if run.config.short_key == self.best_config_key:
                return run
        return self.runs[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "corpus_name": self.corpus_name,
            "top_k": self.top_k,
            "best_config_key": self.best_config_key,
            "metric_order": list(self.metric_order),
            "runs": [r.to_dict() for r in self.runs],
        }
