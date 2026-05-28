"""Unit tests for :class:`CharacterSlidingChunker`.

These tests run entirely offline — no AWS credentials and no third-party
runtime dependencies beyond ``pytest``. They validate the contract declared
by Requirements 3.5–3.10, 11.1, and 11.7 of the RAG pipeline reference spec:

* Constructor validation (non-int, out-of-bounds, ``overlap >= size``).
* Id stability across repeated ``split`` calls with the same parameters.
* Per-chunk metadata is copied from the parent :class:`Document`.
* Empty documents raise ``ValueError`` naming the source path.
* The single-chunk short-circuit fires when ``len(text) <= chunk_size``.
* Round-trip reconstruction (Req 3.8) for ``L < chunk_size``,
  ``L == chunk_size``, ``L == 2 * chunk_size - 1``, and
  ``L == 3 * chunk_size - 1``: concatenating every chunk except the last
  with its trailing ``chunk_overlap`` characters stripped, then appending
  the last chunk unchanged, reproduces the input byte-for-byte.
"""

from __future__ import annotations

from typing import Sequence

import pytest

from rag_pipeline_reference.models import Chunk, Document
from rag_pipeline_reference.stages.chunker_char import CharacterSlidingChunker


def _doc(
    text: str,
    *,
    doc_id: str = "doc1",
    source_path: str = "/tmp/a.txt",
    mime_type: str = "text/plain",
    page_count: int | None = None,
) -> Document:
    """Build a minimal :class:`Document` for chunker tests."""
    return Document(
        id=doc_id,
        source_path=source_path,
        text=text,
        mime_type=mime_type,
        page_count=page_count,
    )


# ---------------------------------------------------------------------------
# Constructor validation (Reqs 3.5, 3.6, 11.1, 11.7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_size", [0, -1, 100_001])
def test_chunk_size_out_of_range_raises(bad_size: int) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        CharacterSlidingChunker(chunk_size=bad_size)


@pytest.mark.parametrize("bad_size", [1.0, "10", True, False])
def test_chunk_size_non_int_raises(bad_size: object) -> None:
    # ``isinstance(True, int) is True`` in Python, so the chunker's explicit
    # ``bool`` rejection is what keeps ``True``/``False`` out of this range.
    with pytest.raises(ValueError, match="chunk_size"):
        CharacterSlidingChunker(chunk_size=bad_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_overlap", [-1, 100_000])
def test_chunk_overlap_out_of_range_raises(bad_overlap: int) -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        CharacterSlidingChunker(chunk_size=100, chunk_overlap=bad_overlap)


@pytest.mark.parametrize("bad_overlap", [1.0, "5", True])
def test_chunk_overlap_non_int_raises(bad_overlap: object) -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        CharacterSlidingChunker(chunk_size=100, chunk_overlap=bad_overlap)  # type: ignore[arg-type]


def test_overlap_ge_size_raises() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        CharacterSlidingChunker(chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError, match="chunk_overlap"):
        CharacterSlidingChunker(chunk_size=10, chunk_overlap=15)


# ---------------------------------------------------------------------------
# split(): empty doc / single-chunk branch / metadata (Reqs 3.9, 3.10)
# ---------------------------------------------------------------------------


def test_empty_document_raises() -> None:
    chunker = CharacterSlidingChunker()
    with pytest.raises(ValueError, match="/tmp/a.txt"):
        chunker.split(_doc(""))


def test_single_chunk_branch_when_text_fits() -> None:
    chunker = CharacterSlidingChunker(chunk_size=100, chunk_overlap=10)
    doc = _doc("hello", page_count=3)

    chunks = chunker.split(doc)

    assert len(chunks) == 1
    (only,) = chunks
    assert only.ordinal == 0
    assert only.text == "hello"
    assert only.id == "doc1:0000"
    assert only.document_id == "doc1"
    assert only.source_path == doc.source_path
    assert only.mime_type == doc.mime_type
    assert only.page_count == 3


def test_single_chunk_branch_when_text_equals_chunk_size() -> None:
    # Boundary: ``n == chunk_size`` must still use the single-chunk branch.
    chunker = CharacterSlidingChunker(chunk_size=5, chunk_overlap=2)
    doc = _doc("abcde")

    chunks = chunker.split(doc)

    assert len(chunks) == 1
    assert chunks[0].text == "abcde"
    assert chunks[0].ordinal == 0


def test_metadata_copied_onto_every_chunk() -> None:
    chunker = CharacterSlidingChunker(chunk_size=5, chunk_overlap=2)
    doc = _doc(
        "abcdefghijklmno",
        doc_id="docX",
        source_path="/x/y.pdf",
        mime_type="application/pdf",
        page_count=9,
    )

    chunks = chunker.split(doc)

    # Sanity: we are exercising the multi-chunk branch.
    assert len(chunks) > 1
    for c in chunks:
        assert c.source_path == "/x/y.pdf"
        assert c.mime_type == "application/pdf"
        assert c.page_count == 9
        assert c.document_id == "docX"
        assert c.id == f"docX:{c.ordinal:04d}"


# ---------------------------------------------------------------------------
# Id stability across repeated split() calls (Reqs 3.10, 11.1)
# ---------------------------------------------------------------------------


def test_id_stability_across_repeated_split() -> None:
    chunker = CharacterSlidingChunker(chunk_size=5, chunk_overlap=2)
    doc = _doc("abcdefghijklmno")

    first = chunker.split(doc)
    second = chunker.split(doc)

    assert [c.id for c in first] == [c.id for c in second]
    assert [c.text for c in first] == [c.text for c in second]
    assert [c.ordinal for c in first] == [c.ordinal for c in second]


def test_id_stability_with_fresh_chunker_same_params() -> None:
    # A brand-new chunker with identical parameters must produce identical ids.
    doc = _doc("abcdefghijklmno")
    a = CharacterSlidingChunker(chunk_size=5, chunk_overlap=2).split(doc)
    b = CharacterSlidingChunker(chunk_size=5, chunk_overlap=2).split(doc)

    assert [c.id for c in a] == [c.id for c in b]
    assert [c.text for c in a] == [c.text for c in b]


# ---------------------------------------------------------------------------
# Round-trip property (Req 3.8)
# ---------------------------------------------------------------------------


def _round_trip(chunks: Sequence[Chunk], overlap: int) -> str:
    """Reconstruct the parent text by stripping trailing overlap chars.

    Req 3.8 states: concatenating all but the last chunk with their trailing
    ``chunk_overlap`` characters removed, then appending the last chunk
    unchanged, must equal the original input byte-for-byte.
    """
    if not chunks:
        return ""
    if len(chunks) == 1:
        return chunks[0].text
    parts = [c.text[:-overlap] if overlap > 0 else c.text for c in chunks[:-1]]
    parts.append(chunks[-1].text)
    return "".join(parts)


@pytest.mark.parametrize(
    "length_factor",
    [
        pytest.param("L < chunk_size", id="short"),
        pytest.param("L == chunk_size", id="exact"),
        pytest.param("L == 2*chunk_size - 1", id="2size-1"),
        pytest.param("L == 3*chunk_size - 1", id="3size-1"),
    ],
)
def test_round_trip_preserves_input_bytes(length_factor: str) -> None:
    chunk_size = 10
    chunk_overlap = 3
    lengths = {
        "L < chunk_size": chunk_size - 1,
        "L == chunk_size": chunk_size,
        "L == 2*chunk_size - 1": 2 * chunk_size - 1,
        "L == 3*chunk_size - 1": 3 * chunk_size - 1,
    }
    n = lengths[length_factor]

    # Deterministic input: letters cycling a..z so failures are easy to read.
    text = "".join(chr(ord("a") + (i % 26)) for i in range(n))

    chunker = CharacterSlidingChunker(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = list(chunker.split(_doc(text)))

    assert _round_trip(chunks, chunk_overlap) == text
