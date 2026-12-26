"""Tests for all miss root-cause diagnostic categories."""

from __future__ import annotations

from ragxray.diagnostics import diagnose_question
from ragxray.models import Chunk, Document, GoldenQuestion, ScoredChunk


def _doc(doc_id: str, text: str) -> Document:
    return Document(doc_id=doc_id, path=f"/tmp/{doc_id}", text=text, doc_type="markdown")


def _chunk(doc_id: str, text: str, idx: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}::t::{idx}",
        doc_id=doc_id,
        text=text,
        start_char=0,
        end_char=len(text),
        start_line=1,
        end_line=1,
        strategy="test",
        chunk_index=idx,
    )


def _sc(rank: int, ch: Chunk, score: float) -> ScoredChunk:
    return ScoredChunk(rank=rank, chunk=ch, score=score)


def test_diagnoses_missing_doc() -> None:
    q = GoldenQuestion(qid="q1", question="apollo federation?", expected_docs=["graphql.md"])
    cause, detail, *_ = diagnose_question(q, {}, [], [], 3, [], ["graphql.md"], None)
    assert cause == "missing_doc"
    assert "graphql.md" in detail


def test_diagnoses_chunk_boundary_split() -> None:
    text = "Canary stage one runs 5% traffic for 5 minutes and stage two runs 25% traffic."
    doc = _doc("deploy.md", text)
    c0 = _chunk("deploy.md", "Canary stage one runs 5% traffic for", 0)
    c1 = _chunk("deploy.md", "5 minutes and stage two runs 25% traffic.", 1)
    q = GoldenQuestion(
        qid="q2",
        question="canary stage one traffic minutes?",
        expected_docs=["deploy.md"],
        expected_spans=["5% traffic for 5 minutes"],
    )
    cause, _, _, _, _, split_spans = diagnose_question(
        q, {"deploy.md": doc}, [c0, c1], [_sc(1, c0, 2.0), _sc(2, c1, 1.5)], 2, ["deploy.md"], [], 1
    )
    assert cause == "chunk_boundary_split"
    assert split_spans == ["5% traffic for 5 minutes"]


def test_diagnoses_vocab_mismatch() -> None:
    doc = _doc("rate.txt", "Token bucket throttling returns HTTP 429 tarpitted.")
    c0 = _chunk("rate.txt", doc.text)
    q = GoldenQuestion(
        qid="q3",
        question="What happens when a caller spams relentlessly?",
        expected_docs=["rate.txt"],
    )
    cause, _, _, _, overlap, _ = diagnose_question(
        q, {"rate.txt": doc}, [c0], [_sc(1, c0, 0.0)], 3, [], ["rate.txt"], None
    )
    assert cause == "vocab_mismatch"
    assert overlap < 0.25


def test_diagnoses_rank_buried() -> None:
    doc = _doc("auth.md", "OAuth refresh token rotation and Argon2id hashing policy.")
    noise = _chunk("noise.md", "general noise")
    target = _chunk("auth.md", doc.text)
    q = GoldenQuestion(
        qid="q4",
        question="OAuth refresh token rotation policy?",
        expected_docs=["auth.md"],
    )
    ranking = [_sc(1, noise, 3.0), _sc(2, noise, 2.5), _sc(3, target, 1.2)]
    cause, _, _, best_overall, _, _ = diagnose_question(
        q, {"auth.md": doc}, [noise, target], ranking, 2, [], ["auth.md"], None
    )
    assert cause == "rank_buried"
    assert best_overall == 3


def test_diagnoses_wrong_top_hit() -> None:
    doc = _doc("auth.md", "OAuth refresh token rotation.")
    noise = _chunk("noise.md", "refresh token unrelated")
    target = _chunk("auth.md", doc.text)
    q = GoldenQuestion(
        qid="q5",
        question="OAuth refresh token rotation?",
        expected_docs=["auth.md"],
    )
    ranking = [_sc(1, noise, 3.0), _sc(2, target, 2.0)]
    cause, *_ = diagnose_question(
        q, {"auth.md": doc}, [noise, target], ranking, 3, ["auth.md"], [], 2
    )
    assert cause == "wrong_top_hit"


def test_diagnoses_clean_hit() -> None:
    doc = _doc("auth.md", "Access tokens are valid for 15 minutes.")
    target = _chunk("auth.md", doc.text)
    q = GoldenQuestion(
        qid="q6",
        question="How long are access tokens valid?",
        expected_docs=["auth.md"],
        expected_spans=["valid for 15 minutes"],
    )
    cause, *_ = diagnose_question(
        q, {"auth.md": doc}, [target], [_sc(1, target, 4.0)], 3, ["auth.md"], [], 1
    )
    assert cause == "hit"
