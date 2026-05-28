"""RAG Pipeline Reference: a pluggable, six-stage Retrieval-Augmented Generation reference implementation.

Public API
----------
The top-level package re-exports the types and functions that adapters (CLI,
Streamlit UI) and external embedders consume. Concrete stage classes are
NOT re-exported here on purpose — a developer who wants to swap a stage
imports the corresponding Protocol from this module and passes a custom
implementation directly to ``Pipeline(...)``.
"""

from .config import PipelineConfig
from .factory import build_default_pipeline
from .models import Answer, Chunk, ChunkMatch, Document, SourceReference
from .pipeline import Pipeline
from .protocols import (
    Chunker,
    DocumentLoader,
    Embedder,
    Generator,
    Retriever,
    VectorStore,
)

__all__ = [
    # Pipeline + factory
    "Pipeline",
    "build_default_pipeline",
    # Config
    "PipelineConfig",
    # Data models
    "Answer",
    "Chunk",
    "ChunkMatch",
    "Document",
    "SourceReference",
    # Protocols
    "Chunker",
    "DocumentLoader",
    "Embedder",
    "Generator",
    "Retriever",
    "VectorStore",
]
