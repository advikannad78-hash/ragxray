"""Miss root-cause diagnostics and actionable fix hints for RAG failures."""

from __future__ import annotations

from .models import Chunk, Document, GoldenQuestion, ScoredChunk
from .tokenize import content_terms, find_span_matches, normalize_whitespace

MISS_CAUSES: tuple[str, ...] = (
    "missing_doc",
    "chunk_boundary_split",
    "rank_buried",
    "vocab_mismatch",
    "wrong_top_hit",
)

CAUSE_DESCRIPTIONS: dict[str, str] = {
    "hit": "All expected documents retrieved cleanly inside top-K.",
    "missing_doc": "Expected source document is absent from the indexed corpus.",
    "chunk_boundary_split": "An expected answer span was fractured across adjacent chunk boundaries.",
    "rank_buried": "Relevant chunk exists and matches lexically, but ranked below top-K.",
    "vocab_mismatch": "Query wording shares very few tokens with the target document vocabulary.",
    "wrong_top_hit": "A relevant chunk appeared in top-K, yet an unrelated chunk ranked #1 (or a multi-hop doc was crowded out).",
}

CAUSE_HINTS: dict[str, str] = {
    "hit": "No action needed — preserve this configuration as a regression guard.",
    "missing_doc": "Verify corpus ingestion filters, file paths, and sync pipeline; add the missing source doc or remove stale Q&A.",
    "chunk_boundary_split": "Increase chunk_size, add chunk_overlap (sliding/sentence), or switch to heading-aware markdown chunking.",
    "rank_buried": "Raise top_k, switch to hybrid RRF fusion, tune BM25 (k1/b), or add a cross-encoder reranker stage.",
    "vocab_mismatch": "Enable dense/hybrid embeddings (e.g. Ollama nomic-embed-text), query expansion/HyDE, or synonym normalization.",
    "wrong_top_hit": "Inspect distracting high-term-frequency boilerplate; boost headings/titles, tune RRF k, or decompose multi-hop queries.",
}


def _span_exists_in_doc(doc_text: str, span: str) -> bool:
    return normalize_whitespace(span) in normalize_whitespace(doc_text)


def diagnose_question(
    question: GoldenQuestion,
    docs_by_id: dict[str, Document],
    all_chunks: list[Chunk],
    full_ranking: list[ScoredChunk],
    top_k: int,
    matched_doc_ids: list[str],
    missing_doc_ids: list[str],
    first_relevant_rank: int | None,
) -> tuple[str, str, str, int | None, float, list[str]]:
    """Classify a query outcome into ``hit`` or one of 5 retrieval failure modes.

    Returns:
        ``(cause, detail, hint, best_rank_overall, lexicon_overlap, split_spans)``
    """
    expected = question.expected_docs
    expected_set = set(expected)

    # Compute overall best rank of any expected document with score > 0
    best_rank_overall: int | None = None
    for sc in full_ranking:
        if sc.chunk.doc_id in expected_set and sc.score > 0.0:
            best_rank_overall = sc.rank
            break

    # Compute query -> expected corpus vocabulary overlap
    q_terms = content_terms(question.question)
    present_expected_docs = [docs_by_id[d] for d in expected if d in docs_by_id]
    target_terms: set[str] = set()
    for doc in present_expected_docs:
        target_terms.update(content_terms(doc.text))
    lexicon_overlap = (len(q_terms & target_terms) / len(q_terms)) if q_terms else 0.0

    # 1. Missing source doc(s) from corpus
    absent_from_corpus = [d for d in expected if d not in docs_by_id]
    if absent_from_corpus:
        detail = (
            f"Corpus is missing {len(absent_from_corpus)} expected document(s): "
            + ", ".join(absent_from_corpus)
        )
        return (
            "missing_doc",
            detail,
            CAUSE_HINTS["missing_doc"],
            best_rank_overall,
            lexicon_overlap,
            [],
        )

    # Detect spans fractured across chunk boundaries
    split_spans: list[str] = []
    if question.expected_spans:
        chunks_by_doc: dict[str, list[Chunk]] = {}
        for ch in all_chunks:
            if ch.doc_id in expected_set:
                chunks_by_doc.setdefault(ch.doc_id, []).append(ch)
        for span in question.expected_spans:
            exists_in_some_doc = any(_span_exists_in_doc(d.text, span) for d in present_expected_docs)
            if not exists_in_some_doc:
                continue
            contained_in_single_chunk = False
            for d_id in expected:
                for ch in chunks_by_doc.get(d_id, []):
                    full_hits, _ = find_span_matches(ch.text, [span])
                    if full_hits:
                        contained_in_single_chunk = True
                        break
                if contained_in_single_chunk:
                    break
            if not contained_in_single_chunk:
                split_spans.append(span)

    # 2. Check clean hit (all expected docs retrieved, rank #1 relevant, no split spans)
    if (
        not missing_doc_ids
        and first_relevant_rank == 1
        and not split_spans
    ):
        detail = (
            f"Retrieved {len(matched_doc_ids)}/{len(expected)} expected doc(s) with rank #1 hit."
        )
        return ("hit", detail, CAUSE_HINTS["hit"], best_rank_overall, lexicon_overlap, [])

    # 3. Chunk boundary split — span exists whole in doc, absent from any single chunk
    if split_spans:
        preview = "; ".join(f'"{s[:56]}..."' if len(s) > 56 else f'"{s}"' for s in split_spans[:2])
        detail = (
            f"Expected span(s) exist in source docs but were sliced across chunks: {preview}."
        )
        return (
            "chunk_boundary_split",
            detail,
            CAUSE_HINTS["chunk_boundary_split"],
            best_rank_overall,
            lexicon_overlap,
            split_spans,
        )

    # 4. Vocabulary mismatch — very little lexical overlap between question and target docs
    if (best_rank_overall is None or best_rank_overall > top_k) and lexicon_overlap < 0.25:
        detail = (
            f"Only {lexicon_overlap:.0%} of query content terms appear in the target doc(s); "
            "lexical rankers cannot surface the answer reliably."
        )
        return (
            "vocab_mismatch",
            detail,
            CAUSE_HINTS["vocab_mismatch"],
            best_rank_overall,
            lexicon_overlap,
            [],
        )

    # 5. Rank buried — relevant doc exists and has lexical overlap, but missed top-K
    if first_relevant_rank is None:
        rank_txt = f"rank #{best_rank_overall}" if best_rank_overall is not None else "no positive lexical score"
        detail = (
            f"No expected document landed in top-{top_k} (best match at {rank_txt}, "
            f"term overlap {lexicon_overlap:.0%})."
        )
        cause = "rank_buried" if best_rank_overall is not None else "vocab_mismatch"
        return (
            cause,
            detail,
            CAUSE_HINTS[cause],
            best_rank_overall,
            lexicon_overlap,
            [],
        )

    # 6. Wrong top hit (rank #1 is irrelevant, or multi-hop companion doc missed top-K)
    top_doc = full_ranking[0].chunk.doc_id if full_ranking else "none"
    if missing_doc_ids and first_relevant_rank == 1:
        detail = (
            f"Retrieved {matched_doc_ids[0]} at #1, but missed companion doc(s) "
            f"in top-{top_k}: {', '.join(missing_doc_ids)}."
        )
    elif missing_doc_ids:
        detail = (
            f"Distractor '{top_doc}' ranked #1 (first relevant at #{first_relevant_rank}); "
            f"still missing {', '.join(missing_doc_ids)}."
        )
    else:
        detail = (
            f"Distractor '{top_doc}' outranked expected doc(s) "
            f"(first relevant landed at rank #{first_relevant_rank})."
        )
    return (
        "wrong_top_hit",
        detail,
        CAUSE_HINTS["wrong_top_hit"],
        best_rank_overall,
        lexicon_overlap,
        [],
    )
