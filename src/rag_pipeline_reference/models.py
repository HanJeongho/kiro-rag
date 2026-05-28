"""Core data models for the RAG pipeline reference.

All carriers here are ``@dataclass(frozen=True, slots=True)`` so they are
immutable, hashable, cheap to compare, and cheap to construct. The module
depends only on the Python standard library — no ``boto3``, ``chromadb``,
or ``pypdf``.

Identity conventions
--------------------
* ``Document.id`` is derived from the absolute source path as
  ``sha1(absolute_source_path).hexdigest()[:16]``. Using the absolute path
  makes the id stable across runs on the same machine; truncating the SHA-1
  digest to 16 hex characters keeps ids short enough to be safe as filename
  components and as Chroma id prefixes while retaining enough entropy for
  any realistic corpus.
* ``Chunk.id`` is ``f"{document_id}:{ordinal:04d}"`` where ``ordinal`` is
  the chunk's zero-based index within its parent document. The 4-digit
  zero-padded ordinal keeps ids lexicographically sortable and supports
  up to 10,000 chunks per document, which comfortably exceeds the
  ``chunk_size`` lower bound of 1 character against the 100,000-character
  upper bound declared by the Chunker contract. Re-chunking the same
  ``Document`` with the same ``chunk_size`` and ``chunk_overlap`` yields
  the same ids in the same order.
* ``SourceReference`` carries only the source path and chunk id so the
  ``Answer`` object stays small and easy to serialize.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """A single source file loaded from disk.

    Attributes:
        id: Stable document identifier, ``sha1(absolute_source_path)[:16]``.
        source_path: Absolute filesystem path the document was loaded from.
        text: Full decoded/extracted text of the document.
        mime_type: ``"text/plain"`` for ``.txt`` sources, ``"application/pdf"``
            for ``.pdf`` sources.
        page_count: Number of pages for PDF sources; ``None`` for plain text.
    """

    id: str
    source_path: str
    text: str
    mime_type: str
    page_count: int | None


@dataclass(frozen=True, slots=True)
class Chunk:
    """A fixed-size slice of a parent ``Document``.

    Attributes:
        id: Stable chunk identifier, ``f"{document_id}:{ordinal:04d}"``.
        document_id: ``Document.id`` of the parent document.
        ordinal: Zero-based index of this chunk within the parent document.
        text: The chunk's text content.
        source_path: Copied from the parent ``Document.source_path``.
        mime_type: Copied from the parent ``Document.mime_type``.
        page_count: Copied from the parent ``Document.page_count``.
    """

    id: str
    document_id: str
    ordinal: int
    text: str
    source_path: str
    mime_type: str
    page_count: int | None


@dataclass(frozen=True, slots=True)
class ChunkMatch:
    """A retrieved ``Chunk`` paired with its similarity score.

    Attributes:
        chunk: The matched ``Chunk``.
        score: Cosine similarity in the closed interval ``[-1.0, 1.0]``.
    """

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class SourceReference:
    """A minimal citation pointing back to a retrieved chunk.

    Attributes:
        source_path: Absolute path of the source file the chunk came from.
        chunk_id: ``Chunk.id`` of the cited chunk.
    """

    source_path: str
    chunk_id: str


@dataclass(frozen=True, slots=True)
class Answer:
    """The final answer returned by the Generator.

    Attributes:
        text: The generated answer string.
        sources: One ``SourceReference`` per chunk placed in the prompt,
            in the same order as the retrieved matches. An empty tuple
            indicates the Generator answered without any retrieved passages
            (e.g., when retrieval returned zero matches).
    """

    text: str
    sources: tuple[SourceReference, ...]
