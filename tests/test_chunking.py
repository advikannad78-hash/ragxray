"""Tests for the four chunking strategies: fixed, sliding, sentence, markdown."""

from __future__ import annotations

import pytest

from ragxray.chunking import CHUNKERS, chunk_document
from ragxray.models import Document


SAMPLE_MD = """# Platform Overview

Aurora handles multi-region traffic routing across two cloud zones. Requests pass through TLS termination and rate limiting before hitting workers.

## Authentication

Access tokens are ES256 JWTs valid for 15 minutes. Refresh tokens rotate on every exchange and revoke the entire family upon replay detection.

## Code Example

```python
# This comment must not be treated as a heading
def verify_token(token: str) -> bool:
    return bool(token)
```

Keys rotate every 30 days via JWKS discovery endpoints.
"""


def _doc(text: str = SAMPLE_MD, doc_type: str = "markdown") -> Document:
    return Document(doc_id="sample.md", path="/tmp/sample.md", text=text, doc_type=doc_type)


@pytest.mark.parametrize("strategy", sorted(CHUNKERS))
def test_all_chunkers_produce_valid_offsets(strategy: str) -> None:
    doc = _doc()
    chunks = chunk_document(doc, strategy=strategy, chunk_size=180, chunk_overlap=40)
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.strategy == strategy
        assert ch.chunk_index == idx
        assert ch.text == doc.text[ch.start_char : ch.end_char]
        assert ch.start_line >= 1
        assert ch.end_line >= ch.start_line
        assert ch.text.strip() != ""


def test_fixed_has_no_overlap_and_exact_windows() -> None:
    doc = _doc("A" * 250, doc_type="text")
    chunks = chunk_document(doc, strategy="fixed", chunk_size=100)
    assert [len(c.text) for c in chunks] == [100, 100, 50]
    assert chunks[0].end_char == chunks[1].start_char


def test_sliding_creates_overlapping_windows() -> None:
    text = " ".join(f"word{i}" for i in range(90))
    doc = _doc(text, doc_type="text")
    chunks = chunk_document(doc, strategy="sliding", chunk_size=140, chunk_overlap=40)
    assert len(chunks) >= 3
    assert chunks[1].start_char < chunks[0].end_char


def test_markdown_preserves_headings_and_ignores_code_fence_comments() -> None:
    doc = _doc()
    chunks = chunk_document(doc, strategy="markdown", chunk_size=400, chunk_overlap=60)
    headings = [c.heading for c in chunks]
    assert any("Platform Overview > Authentication" in h for h in headings)
    assert any("Platform Overview > Code Example" in h for h in headings)
    assert not any("This comment must not" in h for h in headings)


def test_markdown_chunker_handles_python_defs() -> None:
    py_doc = Document(
        doc_id="mod.py",
        path="/tmp/mod.py",
        doc_type="python",
        text='"""Module doc."""\n\ndef alpha():\n    return 1\n\nclass Beta:\n    def run(self):\n        return 2\n',
    )
    chunks = chunk_document(py_doc, strategy="markdown", chunk_size=300)
    headings = [c.heading for c in chunks]
    assert "alpha" in headings
    assert "Beta" in headings


def test_unknown_chunker_raises() -> None:
    with pytest.raises(ValueError, match="Unknown chunker"):
        chunk_document(_doc(), strategy="semantic_magic")
