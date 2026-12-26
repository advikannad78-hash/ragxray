"""Four real chunking strategies: fixed, sliding, sentence, and markdown."""

from __future__ import annotations

import re
from typing import Callable

from .models import Chunk, Document
from .tokenize import line_number_at

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(#-])|\n{2,}")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _make_chunk(
    doc: Document,
    strategy: str,
    index: int,
    start: int,
    end: int,
    heading: str = "",
) -> Chunk | None:
    raw = doc.text[start:end]
    lead_ws = len(raw) - len(raw.lstrip())
    trail_ws = len(raw) - len(raw.rstrip())
    clean_start = start + lead_ws
    clean_end = end - trail_ws
    if clean_end <= clean_start:
        return None
    snippet = doc.text[clean_start:clean_end]
    return Chunk(
        chunk_id=f"{doc.doc_id}::{strategy}::{index}",
        doc_id=doc.doc_id,
        text=snippet,
        start_char=clean_start,
        end_char=clean_end,
        start_line=line_number_at(doc.text, clean_start),
        end_line=line_number_at(doc.text, max(clean_start, clean_end - 1)),
        strategy=strategy,
        chunk_index=index,
        heading=heading,
        metadata={"doc_type": doc.doc_type, "char_len": len(snippet)},
    )


def chunk_fixed(doc: Document, chunk_size: int = 380, chunk_overlap: int = 0) -> list[Chunk]:
    """Split strictly into non-overlapping fixed character windows."""
    size = max(40, int(chunk_size))
    chunks: list[Chunk] = []
    pos = 0
    idx = 0
    text_len = len(doc.text)
    while pos < text_len:
        end = min(text_len, pos + size)
        ch = _make_chunk(doc, "fixed", idx, pos, end)
        if ch is not None:
            chunks.append(ch)
            idx += 1
        pos = end
    return chunks


def chunk_sliding(doc: Document, chunk_size: int = 380, chunk_overlap: int = 80) -> list[Chunk]:
    """Sliding character window with configurable overlap and word-edge snapping."""
    size = max(40, int(chunk_size))
    overlap = max(0, min(int(chunk_overlap), size - 16))
    step = max(16, size - overlap)

    chunks: list[Chunk] = []
    text = doc.text
    text_len = len(text)
    pos = 0
    idx = 0

    while pos < text_len:
        raw_end = min(text_len, pos + size)
        end = raw_end
        if raw_end < text_len:
            # Prefer snapping backward to a nearby whitespace boundary (within 20% of chunk size)
            snap_floor = pos + int(size * 0.8)
            space_at = text.rfind(" ", snap_floor, raw_end)
            nl_at = text.rfind("\n", snap_floor, raw_end)
            best = max(space_at, nl_at)
            if best > snap_floor:
                end = best
        ch = _make_chunk(doc, "sliding", idx, pos, end)
        if ch is not None:
            chunks.append(ch)
            idx += 1
        if end >= text_len:
            break
        next_pos = max(pos + 1, end - overlap if overlap > 0 else end)
        if next_pos <= pos:
            next_pos = pos + step
        pos = min(next_pos, text_len)
    return chunks


def _split_sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.start()
        if end > start:
            spans.append((start, end))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def chunk_sentence(doc: Document, chunk_size: int = 380, chunk_overlap: int = 80) -> list[Chunk]:
    """Pack complete sentences up to ``chunk_size`` with sentence-level overlap."""
    size = max(60, int(chunk_size))
    overlap = max(0, min(int(chunk_overlap), size // 2))
    spans = _split_sentence_spans(doc.text)

    chunks: list[Chunk] = []
    idx = 0
    cursor = 0
    n = len(spans)

    while cursor < n:
        win_start = spans[cursor][0]
        win_end = spans[cursor][1]
        end_cursor = cursor

        while end_cursor + 1 < n:
            candidate_end = spans[end_cursor + 1][1]
            if candidate_end - win_start <= size:
                end_cursor += 1
                win_end = candidate_end
            else:
                break

        # Hard-slice a single oversized sentence/block if needed
        if win_end - win_start > int(size * 1.45):
            sub_pos = win_start
            while sub_pos < win_end:
                sub_end = min(win_end, sub_pos + size)
                ch = _make_chunk(doc, "sentence", idx, sub_pos, sub_end)
                if ch is not None:
                    chunks.append(ch)
                    idx += 1
                if sub_end >= win_end:
                    break
                sub_pos = max(sub_pos + 16, sub_end - overlap)
            cursor = end_cursor + 1
            continue

        ch = _make_chunk(doc, "sentence", idx, win_start, win_end)
        if ch is not None:
            chunks.append(ch)
            idx += 1

        if end_cursor + 1 >= n:
            break

        # Carry trailing sentence(s) as overlap if they fit within overlap budget
        next_cursor = end_cursor + 1
        if overlap > 0 and end_cursor > cursor:
            carry = 0
            while next_cursor - 1 > cursor:
                sent_len = spans[next_cursor - 1][1] - spans[next_cursor - 1][0]
                if carry + sent_len <= overlap:
                    next_cursor -= 1
                    carry += sent_len
                else:
                    break
        cursor = next_cursor
    return chunks


def _pack_section(
    doc: Document,
    strategy: str,
    start_idx: int,
    section_start: int,
    section_end: int,
    heading: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Emit a section as one chunk if small, else pack paragraphs/sentences under the same heading."""
    if section_end - section_start <= chunk_size:
        ch = _make_chunk(doc, strategy, start_idx, section_start, section_end, heading=heading)
        return [ch] if ch is not None else []

    section_text = doc.text[section_start:section_end]
    # Split on blank lines first; keep code fences intact where possible
    para_spans: list[tuple[int, int]] = []
    block_start = 0
    in_fence = False
    pos = 0
    for line in section_text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        if not in_fence and not stripped.strip() and pos > block_start:
            para_spans.append((section_start + block_start, section_start + pos))
            block_start = pos + len(line)
        pos += len(line)
    if block_start < len(section_text):
        para_spans.append((section_start + block_start, section_end))

    chunks: list[Chunk] = []
    idx = start_idx
    p = 0
    while p < len(para_spans):
        w_start = para_spans[p][0]
        w_end = para_spans[p][1]
        p_end = p
        while p_end + 1 < len(para_spans) and para_spans[p_end + 1][1] - w_start <= chunk_size:
            p_end += 1
            w_end = para_spans[p_end][1]

        if w_end - w_start > int(chunk_size * 1.35):
            # Split oversized paragraph/code block with sliding window preserving heading
            sub_pos = w_start
            step = max(32, chunk_size - min(chunk_overlap, chunk_size // 2))
            while sub_pos < w_end:
                sub_end = min(w_end, sub_pos + chunk_size)
                ch = _make_chunk(doc, strategy, idx, sub_pos, sub_end, heading=heading)
                if ch is not None:
                    chunks.append(ch)
                    idx += 1
                if sub_end >= w_end:
                    break
                sub_pos += step
        else:
            ch = _make_chunk(doc, strategy, idx, w_start, w_end, heading=heading)
            if ch is not None:
                chunks.append(ch)
                idx += 1
        p = p_end + 1
    return chunks


def chunk_markdown(doc: Document, chunk_size: int = 380, chunk_overlap: int = 80) -> list[Chunk]:
    """Structure-aware chunker respecting Markdown headings, Python defs, and paragraphs."""
    size = max(60, int(chunk_size))
    overlap = max(0, min(int(chunk_overlap), size // 2))
    text = doc.text

    # Gather structural section boundaries while ignoring headings inside fenced code blocks
    boundaries: list[tuple[int, str]] = []
    if doc.doc_type == "python":
        py_re = re.compile(r"^(?:class|def|async\s+def)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
        for m in py_re.finditer(text):
            boundaries.append((m.start(), m.group(1)))
    else:
        in_fence = False
        offset = 0
        heading_stack: list[tuple[int, str]] = []
        for line in text.splitlines(keepends=True):
            stripped = line.lstrip()
            if stripped.startswith("```"):
                in_fence = not in_fence
            elif not in_fence and stripped.startswith("#"):
                m = _HEADING_RE.match(line.rstrip("\r\n"))
                if m:
                    level = len(m.group(1))
                    title = m.group(2).strip()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, title))
                    breadcrumb = " > ".join(t for _, t in heading_stack)
                    boundaries.append((offset, breadcrumb))
            offset += len(line)

    if not boundaries:
        # Fallback to paragraph/sentence-aware packing with document title if present
        title = str(doc.metadata.get("title", ""))
        return _pack_section(doc, "markdown", 0, 0, len(text), title, size, overlap)

    chunks: list[Chunk] = []
    if boundaries[0][0] > 0:
        preamble = _pack_section(
            doc, "markdown", 0, 0, boundaries[0][0], str(doc.metadata.get("title", "")), size, overlap
        )
        chunks.extend(preamble)

    for i, (start, heading) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        section_chunks = _pack_section(doc, "markdown", len(chunks), start, end, heading, size, overlap)
        chunks.extend(section_chunks)

    return chunks


ChunkerFn = Callable[[Document, int, int], list[Chunk]]

CHUNKERS: dict[str, ChunkerFn] = {
    "fixed": chunk_fixed,
    "sliding": chunk_sliding,
    "sentence": chunk_sentence,
    "markdown": chunk_markdown,
}


def chunk_document(
    doc: Document,
    strategy: str = "markdown",
    chunk_size: int = 380,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Chunk a single document using one of ``fixed``, ``sliding``, ``sentence``, ``markdown``."""
    key = strategy.lower().strip()
    if key not in CHUNKERS:
        raise ValueError(f"Unknown chunker '{strategy}'. Valid options: {sorted(CHUNKERS)}")
    return CHUNKERS[key](doc, chunk_size, chunk_overlap)


def chunk_documents(
    docs: list[Document],
    strategy: str = "markdown",
    chunk_size: int = 380,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Chunk a list of documents deterministically."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, strategy, chunk_size, chunk_overlap))
    return all_chunks
