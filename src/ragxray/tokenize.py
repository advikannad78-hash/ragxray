"""Tokenization, normalization, and ground-truth span matching utilities."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[a-z0-9]+", re.IGNORECASE)
_SUBTOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "him", "his", "how", "i", "if", "in", "into", "is", "it",
        "its", "may", "me", "might", "more", "most", "must", "my", "no", "not",
        "of", "on", "or", "our", "out", "over", "should", "so", "some", "such",
        "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "to", "too", "under", "up", "us", "very", "was", "we",
        "were", "what", "when", "where", "which", "who", "whom", "why", "will",
        "with", "would", "you", "your",
    }
)


def light_stem(token: str) -> str:
    """Fast deterministic suffix stripper suitable for technical English."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix in ("ization", "ational", "fulness", "ousness", "iveness"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    for suffix in ("ations", "ation", "ments", "ment", "ness", "ities", "ity", "ingly", "edly"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        base = token[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            return base[:-1]
        return base
    if token.endswith("ed") and len(token) > 4:
        base = token[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            return base[:-1]
        return base
    if token.endswith("es") and len(token) > 4 and token[-3] in "sxzho":
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = True,
    stem: bool = True,
    split_compounds: bool = True,
) -> list[str]:
    """Tokenize text into normalized lowercase terms.

    Preserves hyphenated/underscored identifiers (e.g. ``x-ratelimit-remaining``)
    and optionally emits their sub-tokens so technical code queries match reliably.
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        raw = match.group(0)
        if split_compounds and ("-" in raw or "_" in raw):
            parts = _SUBTOKEN_RE.findall(raw)
            for part in parts:
                if remove_stopwords and part in STOPWORDS:
                    continue
                if len(part) == 1 and not part.isdigit():
                    continue
                tokens.append(light_stem(part) if stem else part)
            compact = raw.replace("-", "").replace("_", "")
            if len(compact) >= 3:
                tokens.append(compact)
        else:
            if remove_stopwords and raw in STOPWORDS:
                continue
            if len(raw) == 1 and not raw.isdigit():
                continue
            tokens.append(light_stem(raw) if stem else raw)
    return tokens


def content_terms(text: str) -> set[str]:
    """Return unique normalized content terms for vocabulary-overlap diagnostics."""
    return set(tokenize(text, remove_stopwords=True, stem=True))


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace runs and lowercase for resilient span matching."""
    return " ".join(text.lower().split())


def find_span_matches(text: str, expected_spans: list[str]) -> tuple[list[str], list[str]]:
    """Classify each expected span as full match or partial overlap against ``text``.

    A partial match requires >= 45% content-term overlap (or at least 2 shared
    terms for multi-term spans) without the full normalized substring appearing.
    """
    norm_text = normalize_whitespace(text)
    chunk_terms = content_terms(text)
    matched: list[str] = []
    partial: list[str] = []
    for span in expected_spans:
        norm_span = normalize_whitespace(span)
        if not norm_span:
            continue
        if norm_span in norm_text:
            matched.append(span)
            continue
        span_terms = content_terms(span)
        if not span_terms:
            continue
        overlap = len(span_terms & chunk_terms) / len(span_terms)
        if overlap >= 0.45 and (len(span_terms) == 1 or len(span_terms & chunk_terms) >= 2):
            partial.append(span)
    return matched, partial


def line_number_at(text: str, char_offset: int) -> int:
    """Return 1-based line number for ``char_offset`` within ``text``."""
    clamped = max(0, min(char_offset, len(text)))
    return text.count("\n", 0, clamped) + 1
