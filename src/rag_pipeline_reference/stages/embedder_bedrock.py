"""Default ``Embedder`` implementation backed by Amazon Bedrock Titan v2.

This module owns the Bedrock Runtime client construction for embeddings. It
is one of only two modules in the package permitted to import ``boto3`` and
``botocore`` (the other is ``stages/generator_bedrock.py``). All other
modules talk to the embedder through the ``Embedder`` Protocol defined in
:mod:`rag_pipeline_reference.protocols`.

Design notes
------------
* **One chunk per ``InvokeModel`` call.** Titan Text Embeddings V2 accepts
  exactly one ``inputText`` per ``InvokeModel`` request. Requirement 4.5
  codifies this verbatim: a batch of ``N`` chunks yields exactly ``N``
  calls and returns ``N`` embeddings in input order. This is a reference,
  not a throughput benchmark — no batching optimisation.
* **Dimensions and normalization.** The request body fixes
  ``dimensions=1024`` and ``normalize=True`` to produce the
  1024-dimensional unit-norm embeddings the rest of the pipeline is
  configured around (Requirement 4.2).
* **Throttle retries with full jitter.** The retry envelope only fires for
  the Bedrock throttling/availability error codes listed in
  :data:`_THROTTLE_CODES`. The backoff uses the AWS full-jitter pattern:
  ``sleep(uniform(0, min(cap, base * 2**(attempt-1))))``. Non-throttling
  errors raise immediately without retry. When the retry budget is
  exhausted, the same :class:`~rag_pipeline_reference.errors.EmbedError`
  is raised that a non-throttling error would raise — the caller
  distinguishes the two via the Bedrock error code carried on the
  exception (Requirements 4.7, 4.8, 4.9).
* **No partial batch results on failure.** Because ``embed`` materialises
  its result tuple from a generator, the first failing chunk aborts the
  whole batch: the caller gets an exception and no embeddings, not a
  partial list (Requirements 4.8, 4.9).
* **Region resolution at construction.** ``resolve_region`` is called
  before the ``boto3`` client is constructed, so a process with neither
  an explicit region nor a non-empty ``AWS_REGION`` fails fast at
  construction rather than at first ``InvokeModel`` call (Requirements
  4.3, 4.4).
"""

from __future__ import annotations

import json
import random
import time
from typing import Sequence

import boto3
import botocore.exceptions

from ..config import resolve_region
from ..errors import EmbedError
from ..models import Chunk


# Bedrock error codes that indicate a transient, retry-worthy condition.
# Everything outside this set is treated as a non-throttling failure and
# surfaces immediately without retry (Requirement 4.9).
_THROTTLE_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ProvisionedThroughputExceededException",
        "ServiceUnavailableException",
    }
)


class BedrockTitanV2Embedder:
    """Amazon Bedrock Titan Text Embeddings V2 implementation of ``Embedder``.

    Args:
        region: Explicit AWS region for the Bedrock Runtime client. When
            ``None``, :func:`~rag_pipeline_reference.config.resolve_region`
            falls back to the ``AWS_REGION`` environment variable. Raises
            :class:`~rag_pipeline_reference.errors.RegionNotResolvedError`
            at construction when neither source is set to a non-empty value
            (Requirement 4.4).
        max_attempts: Maximum number of ``InvokeModel`` attempts per chunk
            (including the initial attempt). Defaults to ``4`` — one
            initial attempt plus up to three throttle retries per
            Requirement 4.7.
        initial_backoff_s: Base of the full-jitter exponential backoff, in
            seconds. Defaults to ``1.0`` per Requirement 4.7.
        max_backoff_s: Upper bound applied to every computed backoff
            interval, in seconds. Defaults to ``30.0`` per Requirement 4.7.
    """

    MODEL_ID = "amazon.titan-embed-text-v2:0"
    DIMENSIONS = 1024

    def __init__(
        self,
        region: str | None = None,
        *,
        max_attempts: int = 4,
        initial_backoff_s: float = 1.0,
        max_backoff_s: float = 30.0,
    ) -> None:
        self._region = resolve_region(region)
        self._client = boto3.client("bedrock-runtime", region_name=self._region)
        self._max_attempts = max_attempts
        self._initial_backoff_s = initial_backoff_s
        self._max_backoff_s = max_backoff_s

    def embed(self, chunks: Sequence[Chunk]) -> Sequence[Sequence[float]]:
        """Return one 1024-float embedding per chunk, in input order.

        An empty input short-circuits to an empty tuple without invoking
        ``InvokeModel`` (Requirement 4.6). A non-empty input performs
        exactly one ``InvokeModel`` call per chunk (Requirement 4.5). If
        any chunk fails, the whole batch raises — no partial results are
        returned (Requirements 4.8, 4.9).

        Args:
            chunks: Chunks to embed.

        Returns:
            A tuple of embedding vectors matching ``chunks`` in length and
            order. Each vector is itself a tuple of ``DIMENSIONS`` floats.

        Raises:
            EmbedError: If any ``InvokeModel`` call fails after the retry
                budget is exhausted (throttling) or on any non-throttling
                error. The error carries the offending chunk id and the
                underlying Bedrock error code.
        """
        if not chunks:
            return ()
        return tuple(self._invoke_one(c.text, c.id) for c in chunks)

    def embed_query(self, question: str) -> Sequence[float]:
        """Return a single 1024-float embedding for a query string.

        Uses the same retry envelope as :meth:`embed`. Failures raise
        :class:`EmbedError` with a sentinel chunk id of ``"<query>"``
        because there is no originating :class:`Chunk`.

        Args:
            question: The query string.

        Returns:
            A tuple of ``DIMENSIONS`` floats.

        Raises:
            EmbedError: If the underlying ``InvokeModel`` call fails after
                the retry budget is exhausted or on any non-throttling
                error.
        """
        return self._invoke_one(question, chunk_id="<query>")

    def _invoke_one(self, text: str, chunk_id: str) -> tuple[float, ...]:
        """Invoke ``InvokeModel`` once for a single input, with retries.

        The request body fixes ``dimensions=1024`` and ``normalize=True``
        (Requirement 4.2). Throttling errors are retried via
        :meth:`_retry_throttled`; every other outcome either returns the
        parsed embedding vector or raises :class:`EmbedError`.
        """
        body = json.dumps(
            {
                "inputText": text,
                "dimensions": self.DIMENSIONS,
                "normalize": True,
            }
        )
        return self._retry_throttled(chunk_id, body)

    def _retry_throttled(self, chunk_id: str, body: str) -> tuple[float, ...]:
        """Call Bedrock ``InvokeModel`` with throttle-aware retries.

        The loop runs up to ``self._max_attempts`` times. On a throttling
        error with attempts remaining, it sleeps for a full-jitter backoff
        interval and retries. On the final attempt, or on any non-throttling
        error, it raises :class:`EmbedError` carrying the Bedrock error
        code (Requirements 4.7, 4.8, 4.9).

        Args:
            chunk_id: Identifier of the chunk being embedded, or the
                sentinel ``"<query>"`` for :meth:`embed_query`. Surfaced on
                :class:`EmbedError` so callers can locate the offending
                input.
            body: The serialised JSON request body.

        Returns:
            The embedding vector parsed from the Bedrock response.

        Raises:
            EmbedError: On throttle-budget exhaustion or any non-throttling
                failure.
        """
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.invoke_model(
                    modelId=self.MODEL_ID,
                    body=body,
                    accept="application/json",
                    contentType="application/json",
                )
                payload = json.loads(response["body"].read())
                return tuple(payload["embedding"])
            except botocore.exceptions.ClientError as e:
                error = e.response.get("Error", {})
                code = error.get("Code", "")
                detail = error.get("Message") or str(e)
                if code in _THROTTLE_CODES and attempt < self._max_attempts:
                    delay = min(
                        self._max_backoff_s,
                        self._initial_backoff_s * (2 ** (attempt - 1)),
                    )
                    # Full jitter: sleep for a random value in [0, delay].
                    time.sleep(random.uniform(0.0, delay))
                    continue
                raise EmbedError(
                    chunk_id=chunk_id,
                    code=code,
                    message=(
                        f"embedding failed for chunk {chunk_id}: {code}: "
                        f"{detail}"
                    ),
                ) from e

        # Unreachable: the loop either returns or raises on every iteration,
        # but this satisfies type checkers that cannot prove it.
        raise EmbedError(
            chunk_id=chunk_id,
            code="",
            message=(
                f"embedding failed for chunk {chunk_id}: retry loop exited "
                "without result"
            ),
        )
