"""Default :class:`Retriever` implementation: top-k similarity search.

This module implements Requirement 6 of the spec. It is stdlib-only — no
``boto3``, no ``chromadb``, no ``pypdf``. It imports only from the Python
standard library and from the package's :mod:`..protocols` and :mod:`..models`
modules.

The retriever is intentionally thin: it validates its inputs, asks the
configured :class:`Embedder` for a single query vector, forwards that vector
to the configured :class:`VectorStore` with the constructor-owned ``top_k``
budget, and returns the store's result untouched. It does not re-rank,
reorder, filter, or deduplicate matches (Req 6.4), and it relies on the
vector store to return an empty sequence when the collection is empty
(Req 6.5).
"""

from __future__ import annotations

from typing import Sequence

from ..models import ChunkMatch
from ..protocols import Embedder, VectorStore


class TopKRetriever:
    """Retrieve the top-k most similar chunks for a question.

    The retriever owns its own retrieval budget via the ``top_k`` constructor
    parameter so the pipeline's ``ask`` code path stays free of tuning knobs.
    It performs no re-ranking, reordering, filtering, or deduplication of the
    vector store's response; whatever the store returns is what the caller
    gets.

    Args:
        embedder: An :class:`Embedder` used to embed the question. The
            retriever calls ``embedder.embed_query(question)`` exactly once
            per :meth:`retrieve` call on valid input.
        vector_store: A :class:`VectorStore` used to execute the similarity
            search. The retriever calls ``vector_store.query(vector, top_k)``
            exactly once per :meth:`retrieve` call on valid input.
        top_k: Number of matches to request from the vector store. Must be an
            ``int`` (not ``bool``) greater than or equal to 1. Defaults to
            ``4``.

    Raises:
        ValueError: If ``top_k`` is not a positive integer. The message names
            the received value.
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        top_k: int = 4,
    ) -> None:
        # ``bool`` is a subclass of ``int`` in Python, so ``True``/``False``
        # would otherwise slip past the integer check. Reject it explicitly
        # so the contract stays honest (Req 6.7).
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError(
                f"top_k must be a positive integer, got {top_k!r}"
            )

        self._embedder = embedder
        self._store = vector_store
        self._top_k = top_k

    def retrieve(self, question: str) -> Sequence[ChunkMatch]:
        """Embed ``question`` and return the vector store's top-k matches.

        Args:
            question: The query string. Must be a non-empty, non-whitespace
                ``str``.

        Returns:
            The sequence returned by the configured vector store's ``query``
            method, verbatim. May be empty if the store has no matches.

        Raises:
            ValueError: If ``question`` is not a string, is empty, or
                contains only whitespace characters. In that case the
                embedder and vector store are not invoked (Req 6.6).
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "question must be a non-empty, non-whitespace string"
            )

        vector = self._embedder.embed_query(question)
        return self._store.query(vector, self._top_k)
