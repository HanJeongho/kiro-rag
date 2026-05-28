"""Unit tests for Pipeline orchestration.

No AWS credentials required. Uses protocol-conforming in-memory fakes so
the tests never import boto3/chromadb/pypdf.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

from rag_pipeline_reference import Pipeline
from rag_pipeline_reference.models import (
    Answer,
    Chunk,
    ChunkMatch,
    Document,
    SourceReference,
)


# ---- in-memory fakes ------------------------------------------------------


class FakeLoader:
    def __init__(self, documents: Sequence[Document] = ()) -> None:
        self.documents = tuple(documents)
        self.calls: list[Path] = []

    def load(self, directory: Path) -> Sequence[Document]:
        self.calls.append(directory)
        return self.documents


class FakeChunker:
    """Chunker that emits one chunk per document, or raises ValueError on empty text."""

    def __init__(self) -> None:
        self.calls: list[Document] = []

    def split(self, document: Document) -> Sequence[Chunk]:
        self.calls.append(document)
        if not document.text:
            raise ValueError(f"empty document: {document.source_path}")
        return (
            Chunk(
                id=f"{document.id}:0000",
                document_id=document.id,
                ordinal=0,
                text=document.text,
                source_path=document.source_path,
                mime_type=document.mime_type,
                page_count=document.page_count,
            ),
        )


class FakeEmbedder:
    def __init__(self, *, fail_on_chunk_id: str | None = None) -> None:
        self.fail_on_chunk_id = fail_on_chunk_id
        self.calls: list[Sequence[Chunk]] = []
        self.query_calls: list[str] = []

    def embed(self, chunks: Sequence[Chunk]) -> Sequence[Sequence[float]]:
        self.calls.append(tuple(chunks))
        for c in chunks:
            if c.id == self.fail_on_chunk_id:
                raise RuntimeError(f"embed failed on {c.id}")
        return tuple((0.1, 0.2, 0.3) for _ in chunks)

    def embed_query(self, question: str) -> Sequence[float]:
        self.query_calls.append(question)
        return (0.1, 0.2, 0.3)


class FakeVectorStore:
    def __init__(self) -> None:
        self.upserts: list[tuple[Sequence[Chunk], Sequence[Sequence[float]]]] = []
        self.query_calls: list[tuple[Sequence[float], int]] = []

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        self.upserts.append((tuple(chunks), tuple(vectors)))

    def query(self, vector: Sequence[float], k: int) -> Sequence[ChunkMatch]:
        self.query_calls.append((tuple(vector), k))
        return ()


class FakeRetriever:
    def __init__(self, matches: Sequence[ChunkMatch] = ()) -> None:
        self.matches = tuple(matches)
        self.calls: list[str] = []

    def retrieve(self, question: str) -> Sequence[ChunkMatch]:
        self.calls.append(question)
        return self.matches


class FakeGenerator:
    def __init__(self, answer: Answer | None = None) -> None:
        self.answer = answer if answer is not None else Answer(text="ok", sources=())
        self.calls: list[tuple[str, Sequence[ChunkMatch]]] = []

    def generate(self, question: str, matches: Sequence[ChunkMatch]) -> Answer:
        self.calls.append((question, tuple(matches)))
        return self.answer


def _mk_pipeline(**overrides) -> tuple[Pipeline, dict]:
    stages = {
        "document_loader": FakeLoader(),
        "chunker": FakeChunker(),
        "embedder": FakeEmbedder(),
        "vector_store": FakeVectorStore(),
        "retriever": FakeRetriever(),
        "generator": FakeGenerator(),
    }
    stages.update(overrides)
    return Pipeline(**stages), stages


# ---- _assert_implements ---------------------------------------------------


def test_construction_rejects_stage_missing_method(tmp_path: Path) -> None:
    class BadLoader:
        # Missing the ``load`` method entirely.
        pass

    with pytest.raises(TypeError):
        _mk_pipeline(document_loader=BadLoader())


def test_construction_rejects_mismatched_signature() -> None:
    class BadChunker:
        def split(self, doc_wrong_name: Document) -> Sequence[Chunk]:
            return ()

    with pytest.raises(TypeError, match="split"):
        _mk_pipeline(chunker=BadChunker())


# ---- ingest: input shape --------------------------------------------------


def test_ingest_accepts_single_pathlike(tmp_path: Path) -> None:
    doc = Document(
        id="d1", source_path=str(tmp_path / "a.txt"), text="hello",
        mime_type="text/plain", page_count=None,
    )
    pipeline, stages = _mk_pipeline(document_loader=FakeLoader([doc]))
    n = pipeline.ingest(tmp_path)
    assert n == 1
    assert stages["document_loader"].calls == [tmp_path]


def test_ingest_accepts_single_element_iterable(tmp_path: Path) -> None:
    doc = Document(
        id="d1", source_path=str(tmp_path / "a.txt"), text="hello",
        mime_type="text/plain", page_count=None,
    )
    pipeline, stages = _mk_pipeline(document_loader=FakeLoader([doc]))
    n = pipeline.ingest([tmp_path])
    assert n == 1
    assert stages["document_loader"].calls == [tmp_path]


def test_ingest_rejects_multi_element_iterable() -> None:
    pipeline, _ = _mk_pipeline()
    with pytest.raises(ValueError, match="exactly one"):
        pipeline.ingest([Path("/a"), Path("/b")])


def test_ingest_rejects_empty_iterable() -> None:
    pipeline, _ = _mk_pipeline()
    with pytest.raises(ValueError, match="exactly one"):
        pipeline.ingest([])


# ---- ingest: empty-document skip + mid-batch failure ---------------------


def test_ingest_skips_empty_documents(tmp_path: Path) -> None:
    good = Document(id="g", source_path="/x.txt", text="hi",
                    mime_type="text/plain", page_count=None)
    empty = Document(id="e", source_path="/y.txt", text="",
                     mime_type="text/plain", page_count=None)
    pipeline, stages = _mk_pipeline(document_loader=FakeLoader([good, empty]))
    n = pipeline.ingest(tmp_path)
    # Empty doc is silently skipped; only the good one is persisted.
    assert n == 1
    assert len(stages["vector_store"].upserts) == 1


def test_ingest_mid_batch_failure_preserves_prior_upserts(tmp_path: Path) -> None:
    doc_ok = Document(id="ok", source_path="/ok.txt", text="fine",
                      mime_type="text/plain", page_count=None)
    doc_bad = Document(id="bad", source_path="/bad.txt", text="poison",
                       mime_type="text/plain", page_count=None)
    # FakeEmbedder will raise when it sees chunk id "bad:0000".
    embedder = FakeEmbedder(fail_on_chunk_id="bad:0000")
    pipeline, stages = _mk_pipeline(
        document_loader=FakeLoader([doc_ok, doc_bad]),
        embedder=embedder,
    )
    with pytest.raises(RuntimeError, match="bad:0000"):
        pipeline.ingest(tmp_path)
    # doc_ok made it into the store; doc_bad did not.
    upserted_ids = [c.id for batch in stages["vector_store"].upserts for c in batch[0]]
    assert "ok:0000" in upserted_ids
    assert "bad:0000" not in upserted_ids


# ---- ask / ask_with_matches validation -----------------------------------


@pytest.mark.parametrize("bad_question", [None, 42, 3.14, b"bytes", ["list"]])
def test_ask_rejects_non_string(bad_question) -> None:
    pipeline, _ = _mk_pipeline()
    with pytest.raises(ValueError, match="string"):
        pipeline.ask(bad_question)


@pytest.mark.parametrize("bad_question", ["", "   ", "\n\t"])
def test_ask_rejects_empty_or_whitespace(bad_question) -> None:
    pipeline, _ = _mk_pipeline()
    with pytest.raises(ValueError, match="empty"):
        pipeline.ask(bad_question)


def test_ask_rejects_question_over_4000_chars_stripped() -> None:
    pipeline, _ = _mk_pipeline()
    with pytest.raises(ValueError, match="4000"):
        pipeline.ask("x" * 4001)


def test_ask_validation_does_not_invoke_retriever() -> None:
    retriever = FakeRetriever()
    pipeline, _ = _mk_pipeline(retriever=retriever)
    with pytest.raises(ValueError):
        pipeline.ask("")
    assert retriever.calls == []


# ---- ask_with_matches return shape + ask delegation ----------------------


def test_ask_with_matches_returns_tuple_of_matches() -> None:
    match = ChunkMatch(
        chunk=Chunk(
            id="d:0000", document_id="d", ordinal=0, text="t",
            source_path="/p", mime_type="text/plain", page_count=None,
        ),
        score=0.9,
    )
    retriever = FakeRetriever([match])
    answer = Answer(text="done", sources=(SourceReference("/p", "d:0000"),))
    generator = FakeGenerator(answer=answer)
    pipeline, _ = _mk_pipeline(retriever=retriever, generator=generator)
    ans, matches = pipeline.ask_with_matches("what?")
    assert ans is answer
    assert matches == (match,)
    assert isinstance(matches, tuple)


def test_ask_delegates_to_ask_with_matches() -> None:
    answer = Answer(text="delegated", sources=())
    pipeline, stages = _mk_pipeline(generator=FakeGenerator(answer=answer))
    result = pipeline.ask("question one")
    assert result is answer
    # Validation lives in ask_with_matches; both entry points produce a single
    # retriever invocation (not a duplicate one).
    assert stages["retriever"].calls == ["question one"]
