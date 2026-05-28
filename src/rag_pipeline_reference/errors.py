"""Typed exceptions raised across the ``rag_pipeline_reference`` package.

All exceptions raised by the reference implementation derive from
:class:`RagReferenceError` so callers can catch the whole family with a single
``except`` clause.  Individual subclasses carry the structured fields that the
corresponding stage contracts require:

- :class:`RegionNotResolvedError` is raised when the AWS region cannot be
  resolved from either an explicit configuration value or the ``AWS_REGION``
  environment variable (Requirement 4.4).
- :class:`DocumentLoadError` is raised when document loading fails for a
  reason the loader cannot recover from (for example an unreadable input
  directory).
- :class:`EmbedError` carries the offending ``chunk_id`` and the underlying
  Bedrock error ``code`` so that embedding failures can be reported without
  partial batch results (Requirements 4.8 and 4.9).
- :class:`GenerateError` carries the underlying Bedrock error ``code`` so
  generation failures can be surfaced without retry or partial results
  (Requirements 7.7 and 7.8).

This module imports only from the Python standard library.
"""

from __future__ import annotations


class RagReferenceError(Exception):
    """Base class for every exception raised by this package."""


class RegionNotResolvedError(RagReferenceError):
    """Raised when the AWS region cannot be resolved.

    The region is resolved from an explicit configuration value, falling back
    to the ``AWS_REGION`` environment variable.  When neither source provides
    a non-empty value at construction time, this error is raised.
    """


class DocumentLoadError(RagReferenceError):
    """Raised when document loading fails in a non-recoverable way."""


class EmbedError(RagReferenceError):
    """Raised when an embedding call fails for a specific chunk.

    Attributes:
        chunk_id: Identifier of the chunk whose embedding call failed.
        code: Underlying Bedrock error code (empty string when unavailable).
    """

    def __init__(
        self,
        chunk_id: str,
        code: str,
        message: str | None = None,
    ) -> None:
        self.chunk_id = chunk_id
        self.code = code
        if message is None:
            message = f"embedding failed for chunk {chunk_id}: {code}"
        super().__init__(message)


class GenerateError(RagReferenceError):
    """Raised when an answer generation call fails.

    Attributes:
        code: Underlying Bedrock error code (empty string when unavailable).
    """

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        if message is None:
            message = f"generation failed: {code}"
        super().__init__(message)
