"""ragxray: RAG Retrieval Debugger & Visualizer."""

from .chunking import CHUNKERS, chunk_document, chunk_documents
from .diagnostics import CAUSE_DESCRIPTIONS, CAUSE_HINTS, diagnose_question
from .embeddings import OllamaEmbeddingProvider, cosine_similarity
from .engine import (
    DEFAULT_COMPARE_CHUNK_SIZES,
    compare_configs,
    evaluate_config,
    inspect_query,
    load_golden_qa,
)
from .html_report import render_html_report, write_html_report
from .ingest import SUPPORTED_EXTENSIONS, load_corpus
from .metrics import aggregate_metrics, evaluate_ranking
from .models import (
    ComparisonMatrix,
    Document,
    EvalReport,
    GoldenQuestion,
    QuestionEval,
    RunConfig,
    ScoredChunk,
    Chunk,
)
from .retrievers import RETRIEVERS, BaseRetriever, BM25Retriever, HybridRRFRetriever, TFIDFRetriever, build_retriever

__all__ = [
    "__version__",
    "CHUNKERS",
    "RETRIEVERS",
    "SUPPORTED_EXTENSIONS",
    "CAUSE_DESCRIPTIONS",
    "CAUSE_HINTS",
    "DEFAULT_COMPARE_CHUNK_SIZES",
    "Document",
    "Chunk",
    "GoldenQuestion",
    "ScoredChunk",
    "QuestionEval",
    "RunConfig",
    "EvalReport",
    "ComparisonMatrix",
    "load_corpus",
    "load_golden_qa",
    "chunk_document",
    "chunk_documents",
    "BaseRetriever",
    "BM25Retriever",
    "TFIDFRetriever",
    "HybridRRFRetriever",
    "build_retriever",
    "OllamaEmbeddingProvider",
    "cosine_similarity",
    "evaluate_ranking",
    "aggregate_metrics",
    "diagnose_question",
    "evaluate_config",
    "compare_configs",
    "inspect_query",
    "render_html_report",
    "write_html_report",
]

__version__ = "0.1.0"
