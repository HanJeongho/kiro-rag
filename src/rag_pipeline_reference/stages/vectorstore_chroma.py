"""Default ``VectorStore`` implementation backed by Chroma in persistent mode.

This module is the single point in the package that imports ``chromadb``.
All other modules talk to the store through the ``VectorStore`` Protocol
defined in :mod:`rag_pipeline_reference.protocols`.

Design notes
------------
* The collection is configured with ``metadata={"hnsw:space": "cosine"}`` so
  Chroma's reported distance is ``1 - cosine_similarity``. We convert it
  back to a similarity score via ``score = 1.0 - distance`` so callers see
  a value in the closed interval ``[-1.0, 1.0]`` sorted strictly descending
  (Requirement 5.5, 5.4).
* ``chromadb.PersistentClient`` uses the on-disk directory as the source of
  truth for collections. On subsequent process starts the same
  ``(persist_dir, collection_name)`` pair reuses the existing records
  without re-embedding (Requirement 5.6).
* Chroma's ``collection.upsert`` already replaces-on-same-id, which gives
  us idempotence (Requirement 5.3) without a delete-then-add dance.
* Chroma metadata values must be primitives. ``page_count`` is optional on
  ``Chunk`` (``None`` for plain-text sources), so we encode ``None`` as
  ``-1`` on write and decode ``-1`` back to ``None`` on read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import chromadb

from ..models import Chunk, ChunkMatch


_PAGE_COUNT_SENTINEL = -1


class ChromaVectorStore:
    """Persistent Chroma-backed implementation of the ``VectorStore`` Protocol.

    Args:
        persist_dir: Directory where Chroma writes its on-disk state. The
            directory is created (including parents) if it does not yet
            exist, per Requirement 5.8.
        collection_name: Name of the Chroma collection. Defaults to
            ``"rag_ref"``. If a collection with this name already exists
            under ``persist_dir`` it is reused as-is (Requirement 5.6).
    """

    def __init__(self, persist_dir: Path, collection_name: str = "rag_ref") -> None:
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        """Persist a batch of chunks and their vectors.

        Repeated calls with the same ``chunk.id`` replace the prior record
        (Requirement 5.3). An empty input is a no-op.

        Args:
            chunks: The chunks to persist.
            vectors: The embedding for each chunk, in the same order. Must
                match ``chunks`` in length.

        Raises:
            ValueError: If ``len(chunks) != len(vectors)``.
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks={len(chunks)} vectors={len(vectors)}")
        if not chunks:
            return

        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source_path": c.source_path,
                    "mime_type": c.mime_type,
                    "document_id": c.document_id,
                    "ordinal": c.ordinal,
                    "page_count": (
                        c.page_count
                        if c.page_count is not None
                        else _PAGE_COUNT_SENTINEL
                    ),
                }
                for c in chunks
            ],
        )

    def query(
        self,
        vector: Sequence[float],
        k: int,
    ) -> Sequence[ChunkMatch]:
        """Return the top ``k`` most similar records, strictly descending by score.

        Cosine similarity is recovered from Chroma's distance as
        ``score = 1.0 - distance`` (Requirement 5.5).

        Args:
            vector: Query embedding.
            k: Maximum number of results. ``0`` short-circuits to an empty
               tuple without touching the collection (Requirement 5.7).

        Returns:
            A tuple of ``ChunkMatch`` of length ``min(k, N)`` where ``N`` is
            the current record count in the collection (Requirement 5.4).

        Raises:
            ValueError: If ``k`` is not a non-negative ``int``. ``bool`` is
                explicitly rejected because ``bool`` is an ``int`` subclass
                in Python and ``True == 1`` would otherwise slip through.
        """
        # ``bool`` is a subclass of ``int`` in Python; reject it explicitly
        # so ``True``/``False`` do not masquerade as valid ``k`` values.
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError(f"k must be a non-negative integer, got {k!r}")
        if k == 0:
            return ()

        result = self._collection.query(
            query_embeddings=[list(vector)],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        # Chroma returns each field as a list-of-lists keyed by query; we
        # sent exactly one query vector, so we only read index 0. ``ids``
        # is always returned even though it is not in the ``include`` list.
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        matches: list[ChunkMatch] = []
        for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
            raw_page_count = meta.get("page_count", _PAGE_COUNT_SENTINEL)
            page_count = (
                None
                if raw_page_count == _PAGE_COUNT_SENTINEL
                else int(raw_page_count)
            )
            chunk = Chunk(
                id=cid,
                document_id=str(meta["document_id"]),
                ordinal=int(meta["ordinal"]),
                text=doc,
                source_path=str(meta["source_path"]),
                mime_type=str(meta["mime_type"]),
                page_count=page_count,
            )
            matches.append(ChunkMatch(chunk=chunk, score=1.0 - float(dist)))

        matches.sort(key=lambda m: m.score, reverse=True)
        return tuple(matches)
