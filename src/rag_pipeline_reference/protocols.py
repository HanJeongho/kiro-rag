"""Vendor-SDK-free seam layer for the six RAG pipeline stages.

This module defines the six ``typing.Protocol`` contracts that every stage
implementation in the package must satisfy:

* :class:`DocumentLoader` — reads source files from disk into ``Document`` records.
* :class:`Chunker` — splits a ``Document`` into ``Chunk`` records.
* :class:`Embedder` — turns chunks (or a query string) into numeric vectors.
* :class:`VectorStore` — persists vectors and performs top-k similarity search.
* :class:`Retriever` — embeds a question and queries the vector store.
* :class:`Generator` — turns retrieved passages into a grounded ``Answer``.

Every Protocol is decorated with :func:`typing.runtime_checkable` so
``isinstance(obj, DocumentLoader)`` verifies attribute/method presence at
runtime. A stricter signature check lives in the pipeline module and is
responsible for matching parameter names and type annotations.

Import invariant
----------------
This module is the vendor-SDK-free seam layer and MUST NOT import any
third-party vendor SDK. In particular it must not import ``boto3``,
``botocore``, ``chromadb``, or ``pypdf``. The only permitted imports are
the Python standard library and the package's own :mod:`.models` module.
A unit test in ``tests/unit/test_protocols.py`` enforces this rule by
parsing the module AST.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

from .models import Answer, Chunk, ChunkMatch, Document


@runtime_checkable
class DocumentLoader(Protocol):
    """Loads source files from a directory into ``Document`` records."""

    def load(self, directory: Path) -> Sequence[Document]: ...


@runtime_checkable
class Chunker(Protocol):
    """Splits a ``Document`` into a sequence of ``Chunk`` records."""

    def split(self, document: Document) -> Sequence[Chunk]: ...


@runtime_checkable
class Embedder(Protocol):
    """Turns chunk text or a query string into numeric vectors.

    The two-method shape keeps the error-path contract clean:
    ``embed`` receives ``Chunk`` records so an implementation can surface
    ``chunk.id`` in error messages, while ``embed_query`` receives a plain
    string so the retriever does not have to fabricate a throwaway chunk.
    """

    def embed(self, chunks: Sequence[Chunk]) -> Sequence[Sequence[float]]: ...

    def embed_query(self, question: str) -> Sequence[float]: ...


@runtime_checkable
class VectorStore(Protocol):
    """Persists ``(chunk, vector)`` pairs and serves top-k similarity queries."""

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None: ...

    def query(self, vector: Sequence[float], k: int) -> Sequence[ChunkMatch]: ...


@runtime_checkable
class Retriever(Protocol):
    """Embeds a question and returns the most similar stored chunks.

    ``top_k`` is a constructor-owned retrieval budget on implementations of
    this Protocol; it is deliberately not a parameter of ``retrieve`` so
    the pipeline's ``ask`` code path stays free of tuning knobs.
    """

    def retrieve(self, question: str) -> Sequence[ChunkMatch]: ...


@runtime_checkable
class Generator(Protocol):
    """Turns a question plus retrieved matches into a grounded ``Answer``."""

    def generate(
        self,
        question: str,
        matches: Sequence[ChunkMatch],
    ) -> Answer: ...
