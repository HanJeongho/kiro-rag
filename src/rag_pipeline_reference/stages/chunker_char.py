"""Default :class:`Chunker` implementation: character-based sliding window.

This module implements Requirement 3 of the spec verbatim. It is stdlib-only —
no ``boto3``, no ``chromadb``, no ``pypdf``. It imports only from the Python
standard library and from the package's ``models`` module.

The slicing formula is lifted directly from Requirement 3.7::

    chunks = [
        text[i*step : min(i*step + chunk_size, n)]
        for i in range(ceil((n - chunk_overlap) / step))
    ]

where ``step = chunk_size - chunk_overlap`` and ``n = len(document.text)``.
A dedicated single-chunk branch short-circuits the formula when
``0 < n <= chunk_size`` to avoid the off-by-one edge cases that the general
expression would otherwise require special-casing.
"""

from __future__ import annotations

import math
from typing import Sequence

from ..models import Chunk, Document


# Closed-interval bounds declared by Requirement 3.2.
_CHUNK_SIZE_MIN = 1
_CHUNK_SIZE_MAX = 100_000
_CHUNK_OVERLAP_MIN = 0
_CHUNK_OVERLAP_MAX = 99_999


class CharacterSlidingChunker:
    """Split a :class:`Document` into fixed-size character windows.

    The chunker slices ``document.text`` into overlapping substrings using a
    plain character-count sliding window. It emits one :class:`Chunk` per
    window, copies the parent document's metadata (``source_path``,
    ``mime_type``, ``page_count``) onto every chunk, and assigns a stable id
    of the form ``f"{document.id}:{ordinal:04d}"`` so re-chunking the same
    document with the same parameters produces the same ids in the same order.

    Args:
        chunk_size: Window length in characters. Must be an ``int`` (not
            ``bool``) in the closed interval ``[1, 100_000]``. Defaults to
            ``1000``.
        chunk_overlap: Number of trailing characters of each window that are
            repeated at the start of the next window. Must be an ``int``
            (not ``bool``) in the closed interval ``[0, 99_999]`` and must be
            strictly less than ``chunk_size``. Defaults to ``150``.

    Raises:
        ValueError: If either parameter is not an integer, falls outside its
            allowed range, or if ``chunk_overlap >= chunk_size``. The message
            names both the parameter(s) and the received value(s).
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> None:
        # Type and range checks for ``chunk_size``. ``bool`` is a subclass of
        # ``int`` in Python, so reject it explicitly to keep the contract
        # honest.
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
            raise ValueError(
                f"chunk_size must be a positive integer, got {chunk_size!r}"
            )
        if chunk_size < _CHUNK_SIZE_MIN or chunk_size > _CHUNK_SIZE_MAX:
            raise ValueError(
                f"chunk_size must be a positive integer, got {chunk_size!r}"
            )

        # Type and range checks for ``chunk_overlap``.
        if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
            raise ValueError(
                "chunk_overlap must be a non-negative integer, "
                f"got {chunk_overlap!r}"
            )
        if (
            chunk_overlap < _CHUNK_OVERLAP_MIN
            or chunk_overlap > _CHUNK_OVERLAP_MAX
        ):
            raise ValueError(
                "chunk_overlap must be a non-negative integer, "
                f"got {chunk_overlap!r}"
            )

        # Cross-parameter check (Req 3.3).
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than "
                f"chunk_size ({chunk_size})"
            )

        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._step = chunk_size - chunk_overlap

    def split(self, document: Document) -> Sequence[Chunk]:
        """Split ``document`` into overlapping character windows.

        Args:
            document: The document to split.

        Returns:
            A tuple of :class:`Chunk` records in ascending ordinal order. For
            a document whose text length ``n`` satisfies ``0 < n <= chunk_size``
            the tuple contains exactly one chunk with ordinal ``0``.

        Raises:
            ValueError: If ``document.text`` is empty. The message names the
                document's source path.
        """
        text = document.text
        n = len(text)

        if n == 0:
            raise ValueError(
                f"Document has zero characters: {document.source_path}"
            )

        # Single-chunk short-circuit (Req 3.9). Avoids the off-by-one edge
        # cases that the general formula would otherwise require.
        if n <= self._chunk_size:
            return (self._mk_chunk(document, 0, text),)

        # General case: verbatim formula from Req 3.7.
        step = self._step
        count = max(1, math.ceil((n - self._chunk_overlap) / step))
        return tuple(
            self._mk_chunk(
                document,
                i,
                text[i * step : min(i * step + self._chunk_size, n)],
            )
            for i in range(count)
        )

    def _mk_chunk(
        self,
        document: Document,
        ordinal: int,
        text: str,
    ) -> Chunk:
        """Build a :class:`Chunk` that inherits metadata from ``document``.

        The chunk id follows the stable convention from the design:
        ``f"{document.id}:{ordinal:04d}"``. The 4-digit zero-padded ordinal
        keeps ids lexicographically sortable and supports up to 10,000 chunks
        per document, which exceeds the maximum number of chunks producible
        under the declared ``chunk_size`` / ``chunk_overlap`` bounds.
        """
        return Chunk(
            id=f"{document.id}:{ordinal:04d}",
            document_id=document.id,
            ordinal=ordinal,
            text=text,
            source_path=document.source_path,
            mime_type=document.mime_type,
            page_count=document.page_count,
        )
