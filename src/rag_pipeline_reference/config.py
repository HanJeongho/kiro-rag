"""Configuration dataclass and AWS region resolution for ``rag_pipeline_reference``.

This module is intentionally SDK-free: it imports only from the Python
standard library and from the package's own :mod:`errors` module.  Keeping
``config`` free of ``boto3``/``chromadb``/``pypdf`` preserves the
import-graph invariant documented in the design (the only modules that pull
in vendor SDKs are the six stage implementations under ``stages/``).

The module exposes two public names:

- :class:`PipelineConfig` — a frozen, slotted dataclass carrying every
  tunable default that :func:`~rag_pipeline_reference.factory.build_default_pipeline`
  wires into the six default stages (Requirement 4.3, 9.7).
- :func:`resolve_region` — a tiny helper that resolves the effective AWS
  region from an explicit configuration value, falling back to the
  ``AWS_REGION`` environment variable, and raising
  :class:`~rag_pipeline_reference.errors.RegionNotResolvedError` when
  neither source is set to a non-empty value (Requirement 4.4, 9.8).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .errors import RegionNotResolvedError


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Tunable defaults shared by every stage built via the default factory.

    Fields:
        persist_dir: On-disk directory backing the default Chroma collection
            (Requirement 5.1, 9.6).  Defaults to ``./.rag_store``.
        collection_name: Name of the single Chroma collection used by the
            default Vector_Store (Requirement 5.2).
        region: Explicit AWS region override for the default Embedder and
            default Generator.  When ``None``, :func:`resolve_region` falls
            back to the ``AWS_REGION`` environment variable (Requirement
            4.3, 9.7).
        embedder_model_id: Bedrock model id for the default Embedder
            (Requirement 4.1).
        generator_model_id: Bedrock model id for the default Generator,
            exposed as config so a cross-region inference profile id can be
            selected without code changes (Requirement 7.2).
        chunk_size: Character count passed to the default Chunker
            (Requirement 3.2).
        chunk_overlap: Character overlap passed to the default Chunker
            (Requirement 3.2).
        top_k: Retrieval budget passed to the default Retriever
            (Requirement 6.3).
        max_tokens: ``inferenceConfig.maxTokens`` for the default Generator
            (Requirement 7.1).
        temperature: ``inferenceConfig.temperature`` for the default
            Generator; ``0.0`` keeps the end-to-end test repeatable
            (Requirement 7.1).
    """

    persist_dir: Path = Path("./.rag_store")
    collection_name: str = "rag_ref"
    region: str | None = None
    embedder_model_id: str = "amazon.titan-embed-text-v2:0"
    generator_model_id: str = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    max_tokens: int = 1024
    temperature: float = 0.0


def resolve_region(explicit: str | None) -> str:
    """Resolve the effective AWS region for Bedrock clients.

    Resolution order:

    1. If ``explicit`` is not ``None`` and its stripped value is non-empty,
       return the stripped value.
    2. Otherwise read ``AWS_REGION`` from the environment and return its
       stripped value when non-empty.
    3. Otherwise raise :class:`RegionNotResolvedError` naming both
       resolution sources (Requirement 4.4, 9.8).

    Args:
        explicit: The region passed in through configuration (for example
            :attr:`PipelineConfig.region` or the CLI ``--region`` flag).
            ``None`` signals "fall back to the environment".

    Returns:
        The resolved region string with surrounding whitespace removed.

    Raises:
        RegionNotResolvedError: When neither the explicit value nor
            ``AWS_REGION`` is set to a non-empty value.
    """

    if explicit is not None:
        stripped_explicit = explicit.strip()
        if stripped_explicit:
            return stripped_explicit

    stripped_env = os.environ.get("AWS_REGION", "").strip()
    if stripped_env:
        return stripped_env

    raise RegionNotResolvedError(
        "AWS region not resolved: neither the explicit configuration value "
        "nor the AWS_REGION environment variable is set to a non-empty value."
    )
