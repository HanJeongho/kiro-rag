"""Factory that wires the six default stages into a :class:`Pipeline`.

This module is the single place where the six default stage classes are
composed into a ready-to-use :class:`~rag_pipeline_reference.pipeline.Pipeline`.
Both adapter layers — the ``rag-ref`` CLI and the ``rag-ref-ui`` Streamlit
app — go through :func:`build_default_pipeline` rather than instantiating
stages directly, so the composition rules (which concrete class plays each
role, and which configuration value feeds which constructor argument) live
in exactly one readable file.

The module itself imports only from the Python standard library and the
package's own modules. It never imports ``boto3``, ``chromadb``, or
``pypdf`` directly; those SDK imports are confined to the four stage
modules that own them. This keeps the ``factory.py`` import-graph
invariant declared in the design intact.
"""

from __future__ import annotations

from .config import PipelineConfig
from .pipeline import Pipeline
from .stages.chunker_char import CharacterSlidingChunker
from .stages.embedder_bedrock import BedrockTitanV2Embedder
from .stages.generator_bedrock import BedrockClaudeConverseGenerator
from .stages.loader_fs import FilesystemDocumentLoader
from .stages.retriever_top_k import TopKRetriever
from .stages.vectorstore_chroma import ChromaVectorStore


def build_default_pipeline(config: PipelineConfig | None = None) -> Pipeline:
    """Construct a :class:`Pipeline` wired with the six default stages.

    The function reads its tunables from a :class:`PipelineConfig`, falling
    back to :class:`PipelineConfig`'s default-constructed instance when the
    caller passes ``None``. Each stage receives only the configuration
    values its constructor actually accepts:

    * :class:`FilesystemDocumentLoader` takes no configuration (it uses the
      package's default :mod:`logging` logger).
    * :class:`CharacterSlidingChunker` receives ``chunk_size`` and
      ``chunk_overlap`` from the config (Requirement 3.2).
    * :class:`BedrockTitanV2Embedder` receives the explicit ``region``
      from the config. The Titan v2 model id is hard-coded on the stage
      class (``BedrockTitanV2Embedder.MODEL_ID``), so the
      ``embedder_model_id`` field on :class:`PipelineConfig` is not plumbed
      through here — wiring it would fail with ``TypeError`` because the
      constructor does not accept a ``model_id`` parameter.
    * :class:`ChromaVectorStore` receives ``persist_dir`` and
      ``collection_name`` from the config (Requirements 5.1, 5.2).
    * :class:`TopKRetriever` receives the constructed ``embedder``,
      ``vector_store``, and the ``top_k`` value from the config
      (Requirement 6.3).
    * :class:`BedrockClaudeConverseGenerator` receives the explicit
      ``region``, the configurable ``generator_model_id`` (so a cross-region
      inference profile id can be selected without code changes per
      Requirement 7.2), ``max_tokens``, and ``temperature`` from the config.

    Args:
        config: Optional :class:`PipelineConfig`. ``None`` means "use the
            default-constructed config", which matches the shipped defaults
            declared on :class:`PipelineConfig`.

    Returns:
        A ready-to-use :class:`Pipeline`. Every stage's Protocol-signature
        check has already been executed by the :class:`Pipeline` constructor,
        so the returned object is safe to call ``ingest`` / ``ask`` /
        ``ask_with_matches`` on immediately.
    """

    cfg = config if config is not None else PipelineConfig()

    loader = FilesystemDocumentLoader()
    chunker = CharacterSlidingChunker(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    embedder = BedrockTitanV2Embedder(region=cfg.region)
    vector_store = ChromaVectorStore(
        persist_dir=cfg.persist_dir,
        collection_name=cfg.collection_name,
    )
    retriever = TopKRetriever(
        embedder=embedder,
        vector_store=vector_store,
        top_k=cfg.top_k,
    )
    generator = BedrockClaudeConverseGenerator(
        region=cfg.region,
        model_id=cfg.generator_model_id,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
    )

    return Pipeline(
        document_loader=loader,
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        retriever=retriever,
        generator=generator,
    )
