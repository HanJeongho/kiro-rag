# Design Document

## Overview

The `rag-pipeline-reference` package is a teachable, end-to-end RAG implementation in Python 3.11+. It is deliberately small, reads top-to-bottom in one sitting, and exposes each of the six canonical RAG stages behind a `typing.Protocol` so any single stage can be swapped without touching the others.

Three design constraints drive every decision below:

1. **Protocol-first seams.** Every stage is defined by a Protocol in a vendor-SDK-free module. Default implementations live in sibling modules that each own exactly one SDK import (`boto3` or `chromadb` or `pypdf`).
2. **No mock of Bedrock.** Unit tests never import `boto3` or mock it. The single end-to-end test calls real Bedrock behind a `live` marker + `RAG_RUN_LIVE_TESTS=1` gate.
3. **One working default per stage.** The reference ships exactly six default classes — no alternates, no registry, no factory DSL. A developer who wants to swap a stage writes one class and passes it to `Pipeline(...)` directly.

The package is installed as `rag-pipeline-reference`, importable as `rag_pipeline_reference`, and exposes two console entry points: `rag-ref` (CLI with `ingest` and `ask` subcommands) and `rag-ref-ui` (a Streamlit browser UI). Both entry points are thin adapters — they share the same `build_default_pipeline(config)` factory and the same `Pipeline` object; they differ only in how they collect inputs and render outputs.

## Architecture

### High-level diagram

```
                         ┌──────────────────────────┐
                         │   rag-ref CLI            │
                         │   (click/argparse)       │
                         └────────────┬─────────────┘
                                      │ builds via
                                      ▼
                  ┌──────────────────────────────────────┐
                  │  build_default_pipeline(config)      │
                  └────────────┬─────────────────────────┘
                               │ constructs
                               ▼
                  ┌──────────────────────────────────────┐
                  │              Pipeline                │
                  │   ingest(paths)     ask(question)    │
                  └──┬──────┬───────┬────────┬─────┬─────┘
                     │      │       │        │     │
                     ▼      ▼       ▼        ▼     ▼
          ┌──────────────┐ ┌──────┐ ┌────────┐ ┌──────────┐ ┌──────────┐
          │DocumentLoader│ │Chunker│ │Embedder│ │VectorStore│ │Retriever │──▶Embedder
          │  (pypdf)     │ │(char) │ │(Bedrock│ │ (Chroma) │ │          │  │VectorStore
          │              │ │       │ │ Titan) │ │          │ │          │  │
          └──────────────┘ └──────┘ └────────┘ └──────────┘ └──────────┘
                                                                   │
                                                                   ▼
                                                            ┌──────────────┐
                                                            │  Generator   │
                                                            │(Bedrock      │
                                                            │ Converse,    │
                                                            │ Claude 4.5)  │
                                                            └──────────────┘
```

- **Ingest path** (left-to-right): DocumentLoader → Chunker → Embedder → VectorStore.
- **Ask path** (Retriever fans out): Retriever invokes Embedder, then VectorStore, hands chunks to Generator.
- The CLI is a thin adapter — it never touches stage classes directly; it builds a `Pipeline` via `build_default_pipeline(config)` and calls `ingest` or `ask`.

### Adapter layer: CLI and Streamlit UI

Both entry points sit *above* the Pipeline and share the same factory. The only structural difference is that the Streamlit adapter has to stage uploaded bytes onto disk before the Pipeline can ingest them, because `Pipeline.ingest(path)` takes a directory — not an in-memory file list.

```
         ┌──────────────────────┐         ┌──────────────────────────────┐
         │  rag-ref (CLI)       │         │  rag-ref-ui (Streamlit)      │
         │  argparse adapter    │         │  ui/launcher.py → ui/app.py  │
         └──────────┬───────────┘         └──────────────┬───────────────┘
                    │                                    │
                    │                     uploaded bytes │ written to
                    │                                    ▼
                    │                      ┌─────────────────────────┐
                    │                      │ tempfile.TemporaryDir() │
                    │                      └──────────────┬──────────┘
                    │                                     │ Path(tmpdir)
                    ▼                                     ▼
              ┌──────────────────────────────────────────────────┐
              │          build_default_pipeline(config)          │
              └──────────────────────────┬───────────────────────┘
                                         │
                                         ▼
              ┌──────────────────────────────────────────────────┐
              │                     Pipeline                     │
              │   ingest(paths)    ask(question)                 │
              │                    ask_with_matches(question)    │
              └──────────────────────────────────────────────────┘
```

- The CLI calls `Pipeline.ingest(path)` and `Pipeline.ask(question)`.
- The Streamlit UI calls `Pipeline.ingest(Path(tmpdir))` after writing uploaded bytes to a scoped temp dir (Req 14.6), and calls `Pipeline.ask_with_matches(question)` so it can render both the answer and the retrieved `ChunkMatch` list in the "Retrieved passages" panel (Req 14.9, 14.10).
- Neither adapter imports stage classes directly. Neither adapter imports `boto3`, `chromadb`, or `pypdf`. The Streamlit adapter is permitted to import `streamlit`; the CLI adapter is permitted to import `botocore.exceptions` (for `NoCredentialsError` mapping).

### Module layout

```
src/rag_pipeline_reference/
    __init__.py              # Re-exports Pipeline, build_default_pipeline, data models
    protocols.py             # The six typing.Protocol definitions + runtime_checkable.
                             #   Stdlib imports only. No boto3, no chromadb, no pypdf.
    models.py                # Frozen dataclasses: Document, Chunk, ChunkMatch,
                             #   SourceReference, Answer. Stdlib only.
    config.py                # Config dataclass + resolve_region() helper.
                             #   Stdlib only.
    pipeline.py              # Pipeline class + protocol-signature check.
                             #   Depends only on protocols.py + models.py.
    factory.py               # build_default_pipeline(config) wires the six defaults.
    stages/
        __init__.py
        loader_fs.py         # FilesystemDocumentLoader (imports pypdf)
        chunker_char.py      # CharacterSlidingChunker (stdlib only)
        embedder_bedrock.py  # BedrockTitanV2Embedder (imports boto3)
        vectorstore_chroma.py# ChromaVectorStore (imports chromadb)
        retriever_top_k.py   # TopKRetriever (stdlib only)
        generator_bedrock.py # BedrockClaudeConverseGenerator (imports boto3)
    cli/
        __init__.py
        main.py              # `rag-ref` entry point; argparse-based.
        output.py            # Helpers for formatting ingest/ask results to stdout.
    ui/
        __init__.py
        app.py               # UI_App_Module. Streamlit app. main() entry function.
        launcher.py          # Backs the `rag-ref-ui` console script. Calls
                             #   streamlit.web.cli.main_run(["<path-to-app.py>"]).
tests/
    unit/
        test_loader_fs.py
        test_chunker_char.py
        test_pipeline.py
        test_protocols.py
        test_cli_errors.py   # no-creds, missing-region, bad-path paths
        test_ui_app.py       # imports ui.app, patches build_default_pipeline,
                             # asserts main() is callable without starting Streamlit.
    live/
        test_end_to_end.py   # marked @pytest.mark.live; gated by RAG_RUN_LIVE_TESTS=1
    fixtures/
        tiny_corpus/         # unit-test fixtures (3 tiny files, not the Sample_Corpus)
sample_docs/                 # THE Sample_Corpus (2-3 pdf + 2-3 txt, synthetic topic)
pyproject.toml
README.md
```

**Import-graph invariant:** nothing in `protocols.py`, `models.py`, `config.py`, `pipeline.py`, or `factory.py` imports any third-party SDK. The only modules that `import boto3` are `stages/embedder_bedrock.py` and `stages/generator_bedrock.py`. The only module that `import chromadb` is `stages/vectorstore_chroma.py`. The only module that `import pypdf` is `stages/loader_fs.py`. `ui/app.py` is permitted to import `streamlit` and the public `rag_pipeline_reference` API (`build_default_pipeline`, `PipelineConfig`, `Answer`, `SourceReference`, `ChunkMatch`), and SHALL NOT import `boto3`, `chromadb`, or `pypdf` (Req 14.12). This is enforced by a unit test in `test_protocols.py` that parses the AST of the constrained modules.

## Data models

All data carriers are frozen `@dataclass(frozen=True, slots=True)` for immutability, equality, and cheap tests. They live in `models.py` and import only from the standard library.

```python
# models.py (sketch)
from dataclasses import dataclass, field
from typing import Mapping, Sequence

@dataclass(frozen=True, slots=True)
class Document:
    id: str                    # sha1(absolute_source_path)[:16]
    source_path: str           # absolute path
    text: str                  # decoded/extracted text
    mime_type: str             # "text/plain" | "application/pdf"
    page_count: int | None     # set only for PDFs

@dataclass(frozen=True, slots=True)
class Chunk:
    id: str                    # f"{document_id}:{ordinal:04d}"
    document_id: str
    ordinal: int               # zero-based
    text: str
    source_path: str           # copied from parent Document
    mime_type: str             # copied from parent Document
    page_count: int | None     # copied from parent Document

@dataclass(frozen=True, slots=True)
class ChunkMatch:
    chunk: Chunk
    score: float               # cosine similarity in [-1.0, 1.0]

@dataclass(frozen=True, slots=True)
class SourceReference:
    source_path: str
    chunk_id: str

@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    sources: tuple[SourceReference, ...]
```

Notes on identity:
- `Document.id = sha1(absolute_source_path).hexdigest()[:16]` — stable across runs, safe as a filename and as a Chroma id prefix.
- `Chunk.id = f"{document_id}:{ordinal:04d}"` — stable across re-chunks with same parameters (Req 3.5). 4-digit ordinal handles 10k chunks per doc, well above the 100k char / 1 char floor limit.
- `SourceReference` carries only source path + chunk id to keep the Answer object small and easy to serialize.

## Interfaces

The six Protocols, verbatim shape, in `protocols.py`. Each is decorated with `@typing.runtime_checkable` so `isinstance(obj, DocumentLoader)` verifies attribute/method presence. An additional signature check in `pipeline.py` verifies parameter names and annotations.

```python
# protocols.py (sketch)
from __future__ import annotations
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable
from .models import Answer, Chunk, ChunkMatch, Document

@runtime_checkable
class DocumentLoader(Protocol):
    def load(self, directory: Path) -> Sequence[Document]: ...

@runtime_checkable
class Chunker(Protocol):
    def split(self, document: Document) -> Sequence[Chunk]: ...

@runtime_checkable
class Embedder(Protocol):
    def embed(self, chunks: Sequence[Chunk]) -> Sequence[Sequence[float]]: ...
    def embed_query(self, question: str) -> Sequence[float]: ...

@runtime_checkable
class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...
    def query(self, vector: Sequence[float], k: int) -> Sequence[ChunkMatch]: ...

@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, question: str) -> Sequence[ChunkMatch]: ...

@runtime_checkable
class Generator(Protocol):
    def generate(self, question: str, matches: Sequence[ChunkMatch]) -> Answer: ...
```

Two design notes:

- **`Embedder` has two methods.** `embed()` takes chunks (so it can access `chunk.id` for error messages per Req 4.8/4.9) and `embed_query()` takes a plain string (so `Retriever` can ask for a query vector without fabricating a throwaway `Chunk`). This keeps the error-path contract of Req 4.8/4.9 clean.
- **`Retriever.retrieve` does not take `top_k` as a parameter.** `top_k` is a constructor parameter (Req 6.3) — the Retriever owns its own retrieval budget. This is the classic dependency-injection shape and keeps the `Pipeline.ask` code path free of tuning knobs.

## Default implementations

### FilesystemDocumentLoader (`stages/loader_fs.py`)

Responsibilities: recurse a directory without following symlinks, filter by `.txt`/`.pdf` (case-insensitive), decode/parse each file, emit `Document` records.

```python
# Outline
class FilesystemDocumentLoader:
    def __init__(self, logger: logging.Logger | None = None): ...
    def load(self, directory: Path) -> Sequence[Document]:
        # 1. Validate directory (existence, is-directory, readability) — raise NotADirectoryError.
        # 2. Walk with os.walk(followlinks=False), filter extensions case-insensitive.
        # 3. Sort filepaths lexicographically for deterministic output.
        # 4. For each file:
        #      try: read() or _extract_pdf()
        #      except Exception as e: log and continue.
        # 5. Return the successfully-loaded Document list.

    def _read_txt(self, path: Path) -> Document:
        text = path.read_text(encoding="utf-8")
        return Document(id=_doc_id(path), source_path=str(path.resolve()),
                        text=text, mime_type="text/plain", page_count=None)

    def _extract_pdf(self, path: Path) -> Document:
        reader = pypdf.PdfReader(str(path))
        pages = [p.extract_text() or "" for p in reader.pages]
        text = "\n".join(pages)
        return Document(id=_doc_id(path), source_path=str(path.resolve()),
                        text=text, mime_type="application/pdf",
                        page_count=len(reader.pages))
```

Design choices:
- Directory validation is the *loader's* job and raises a typed exception. The CLI catches that exception and maps it to stderr + non-zero exit (Req 2.5, Req 9.10). `Pipeline.ingest` does not try to catch it — this keeps the error path legible.
- Per-file failures are logged at WARNING level and skipped; the loader never aborts the whole batch for one bad file (Req 2.4).
- Empty `pypdf.extract_text()` returns `""` for that page — the Chunker's empty-doc check (Req 3.10) catches a fully-blank PDF downstream.

### CharacterSlidingChunker (`stages/chunker_char.py`)

Responsibilities: deterministically slice a `Document.text` per the exact formula in Req 3.7. Stdlib only.

```python
# Outline
class CharacterSlidingChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        # Validate types, bounds, and chunk_overlap < chunk_size.
        # Raise ValueError naming both parameters and received values (Req 3.3, 3.4).
        self._size = chunk_size
        self._overlap = chunk_overlap
        self._step = chunk_size - chunk_overlap

    def split(self, document: Document) -> Sequence[Chunk]:
        text = document.text
        n = len(text)
        if n == 0:
            raise ValueError(f"Document has zero characters: {document.source_path}")
        if n <= self._size:
            return (self._mk_chunk(document, 0, text),)
        import math
        count = max(1, math.ceil((n - self._overlap) / self._step))
        return tuple(
            self._mk_chunk(document, i, text[i * self._step : min(i * self._step + self._size, n)])
            for i in range(count)
        )
```

Design notes:
- The formula in Req 3.7 is lifted verbatim into the code. This is deliberate: the formula *is* the spec, and the test suite verifies the round-trip property from Req 3.8 across four input lengths (Req 11.7).
- The single-chunk branch (L ≤ chunk_size) short-circuits the general formula to avoid off-by-one edge cases.
- Metadata copying is centralised in `_mk_chunk` so there is one obvious place to read.

### BedrockTitanV2Embedder (`stages/embedder_bedrock.py`)

Responsibilities: call Bedrock Runtime `InvokeModel` with model `amazon.titan-embed-text-v2:0`, one call per chunk, with throttling-aware retries.

```python
# Outline
class BedrockTitanV2Embedder:
    MODEL_ID = "amazon.titan-embed-text-v2:0"
    DIMENSIONS = 1024

    def __init__(self, region: str | None = None, *, max_attempts: int = 4,
                 initial_backoff_s: float = 1.0, max_backoff_s: float = 30.0):
        # resolve_region(region) — raises if neither config nor AWS_REGION is set (Req 4.4).
        self._region = resolve_region(region)
        self._client = boto3.client("bedrock-runtime", region_name=self._region)
        self._max_attempts = max_attempts
        self._initial = initial_backoff_s
        self._cap = max_backoff_s

    def embed(self, chunks: Sequence[Chunk]) -> Sequence[Sequence[float]]:
        if not chunks:
            return ()
        return tuple(self._invoke_one(c.text, c.id) for c in chunks)

    def embed_query(self, question: str) -> Sequence[float]:
        return self._invoke_one(question, chunk_id="<query>")

    def _invoke_one(self, text: str, chunk_id: str) -> Sequence[float]:
        body = json.dumps({"inputText": text, "dimensions": 1024, "normalize": True})
        return self._retry_throttled(chunk_id, body)

    def _retry_throttled(self, chunk_id: str, body: str) -> Sequence[float]:
        import random, time
        for attempt in range(1, self._max_attempts + 1):
            try:
                resp = self._client.invoke_model(modelId=self.MODEL_ID, body=body,
                                                 accept="application/json",
                                                 contentType="application/json")
                payload = json.loads(resp["body"].read())
                return tuple(payload["embedding"])
            except botocore.exceptions.ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                if code in _THROTTLE_CODES and attempt < self._max_attempts:
                    delay = min(self._cap, self._initial * (2 ** (attempt - 1)))
                    time.sleep(random.uniform(0.0, delay))   # jitter
                    continue
                raise EmbedError(chunk_id=chunk_id, code=code) from e

_THROTTLE_CODES = frozenset({"ThrottlingException", "TooManyRequestsException",
                             "ProvisionedThroughputExceededException",
                             "ServiceUnavailableException"})
```

Design notes:
- **One chunk per call.** Titan v2 accepts one `inputText` per InvokeModel call. Req 4.5 codifies this explicitly. No batching optimisation — this is a reference, not a throughput benchmark.
- **Retry envelope.** The retry helper is only called for throttling codes. Non-throttling errors fall through to a single `EmbedError` raise (Req 4.9). After the budget is exhausted, the same `EmbedError` is raised (Req 4.8) — the caller cannot tell "throttled-then-gave-up" from "non-throttling error" except by the error code in the message, which is fine for a reference.
- **Jitter policy.** Full jitter: `sleep(uniform(0, min(cap, base * 2**attempt-1)))`. This matches AWS SDK defaults and is the recommended pattern for Bedrock.
- **Region resolution.** `resolve_region(explicit)` in `config.py` returns the explicit value if non-empty, else `os.environ.get("AWS_REGION") or None`, else raises `RegionNotResolvedError`. The Embedder's `__init__` calls this (Req 4.3, 4.4).

### ChromaVectorStore (`stages/vectorstore_chroma.py`)

Responsibilities: persistent Chroma collection with cosine similarity, upsert idempotence, `min(k, N)` query, first-run directory creation.

```python
# Outline
class ChromaVectorStore:
    def __init__(self, persist_dir: Path, collection_name: str = "rag_ref"):
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)   # Req 5.8
        self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},                 # Req 5.5
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks={len(chunks)} vectors={len(vectors)}")
        if not chunks:
            return
        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[c.text for c in chunks],
            metadatas=[{"source_path": c.source_path,
                        "mime_type": c.mime_type,
                        "document_id": c.document_id,
                        "ordinal": c.ordinal,
                        "page_count": c.page_count if c.page_count is not None else -1}
                       for c in chunks],
        )

    def query(self, vector: Sequence[float], k: int) -> Sequence[ChunkMatch]:
        if k == 0:
            return ()
        if k < 0 or not isinstance(k, int):
            raise ValueError(f"k must be a non-negative integer, got {k!r}")
        result = self._collection.query(query_embeddings=[list(vector)], n_results=k,
                                        include=["documents", "metadatas", "distances"])
        # Chroma returns distance = 1 - cosine_similarity for cosine space.
        matches = []
        for cid, doc, meta, dist in zip(result["ids"][0], result["documents"][0],
                                        result["metadatas"][0], result["distances"][0]):
            score = 1.0 - float(dist)
            chunk = Chunk(
                id=cid, document_id=meta["document_id"], ordinal=int(meta["ordinal"]),
                text=doc, source_path=meta["source_path"],
                mime_type=meta["mime_type"],
                page_count=None if meta["page_count"] == -1 else int(meta["page_count"]),
            )
            matches.append(ChunkMatch(chunk=chunk, score=score))
        matches.sort(key=lambda m: m.score, reverse=True)   # Req 5.4 strictly descending
        return tuple(matches)
```

Design notes:
- **Cosine similarity.** Chroma's cosine space returns a distance in [0, 2]; `score = 1 - distance` normalises it to [-1, 1] (Req 5.5).
- **Idempotence.** Chroma's `upsert` already replaces-on-same-id (Req 5.3). We do not need a delete-then-add dance.
- **`k=0` and `k>N` handling.** `k=0` short-circuits to empty tuple (Req 5.7). Chroma's `query(n_results=k)` with `k > N` simply returns fewer results, satisfying `min(k, N)` (Req 5.4).
- **`page_count=None` round-trip.** Chroma metadata values must be primitive; we encode `None` as `-1` on write and decode on read. This is a trade-off; documented in a code comment.

### TopKRetriever (`stages/retriever_top_k.py`)

Responsibilities: validate question and `top_k`, call `Embedder.embed_query`, call `VectorStore.query`, return results unmodified.

```python
class TopKRetriever:
    def __init__(self, embedder: Embedder, vector_store: VectorStore, top_k: int = 4):
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        self._embedder = embedder
        self._store = vector_store
        self._top_k = top_k

    def retrieve(self, question: str) -> Sequence[ChunkMatch]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty, non-whitespace string")
        vector = self._embedder.embed_query(question)
        return self._store.query(vector, self._top_k)
```

Design notes:
- Stdlib only — the Retriever never imports `boto3` or `chromadb`; it depends only on the Protocols and the models.
- `isinstance(top_k, bool)` guard: Python's `bool` is a subclass of `int`, and `True == 1` would otherwise slip past the integer check.

### BedrockClaudeConverseGenerator (`stages/generator_bedrock.py`)

Responsibilities: compose a grounded prompt, call Bedrock Converse with Claude Sonnet 4.5, return an `Answer` with source references.

```python
class BedrockClaudeConverseGenerator:
    DEFAULT_MODEL_ID = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    SYSTEM_PROMPT = (
        "You answer strictly from the passages provided by the user. "
        "If the passages do not contain the answer, say so plainly. "
        "Do not use outside knowledge. Cite passages by chunk id inline."
    )

    def __init__(self, region: str | None = None, *,
                 model_id: str = DEFAULT_MODEL_ID,
                 max_tokens: int = 1024,
                 temperature: float = 0.0,
                 max_attempts: int = 4):
        self._region = resolve_region(region)
        self._client = boto3.client("bedrock-runtime", region_name=self._region)
        self._model_id = model_id
        self._inference = {"maxTokens": max_tokens, "temperature": temperature}
        self._max_attempts = max_attempts

    def generate(self, question: str, matches: Sequence[ChunkMatch]) -> Answer:
        if not matches:
            return Answer(
                text="No relevant passages were retrieved for this question.",
                sources=(),
            )
        user_text = self._render_prompt(question, matches)
        response = self._retry_throttled(user_text)
        answer_text = response["output"]["message"]["content"][0]["text"]
        sources = tuple(
            SourceReference(source_path=m.chunk.source_path, chunk_id=m.chunk.id)
            for m in matches
        )
        return Answer(text=answer_text, sources=sources)

    def _render_prompt(self, question: str, matches: Sequence[ChunkMatch]) -> str:
        parts = [f"Question: {question}", "", "Passages:"]
        for m in matches:
            parts.append(f"[source={m.chunk.source_path} chunk_id={m.chunk.id}]")
            parts.append(m.chunk.text)
            parts.append("")
        return "\n".join(parts)

    def _retry_throttled(self, user_text: str) -> dict:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._client.converse(
                    modelId=self._model_id,
                    messages=[{"role": "user", "content": [{"text": user_text}]}],
                    system=[{"text": self.SYSTEM_PROMPT}],
                    inferenceConfig=self._inference,
                )
            except botocore.exceptions.ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                if code in _THROTTLE_CODES and attempt < self._max_attempts:
                    delay = min(30.0, 1.0 * (2 ** (attempt - 1)))
                    time.sleep(random.uniform(0.0, delay))
                    continue
                raise GenerateError(code=code) from e
```

Design notes:
- **Source-reference semantics.** `sources` is built from the *input* `matches` list, 1-to-1, regardless of which passages the model actually cites in the answer text (Req 7.5). This is a deliberate simplification: the reference is about the retrieval→grounding flow, not citation verification.
- **Prompt-size budget.** The Generator does not truncate; Req 7.9 puts that responsibility on the Retriever's `top_k`. Default `top_k=4` with `chunk_size=1000` yields ~4000 characters, well within Claude's 200k context window.
- **Model-id as config.** `model_id` is a plain constructor parameter; passing `"us.anthropic.claude-sonnet-4-5-20250929-v1:0"` enables cross-region inference profile (Req 7.2).
- **Temperature 0 default.** Deterministic enough for the end-to-end test to be repeatable without drifting over time; developers can override in their own wiring.

## Pipeline orchestration

`pipeline.py` contains the `Pipeline` class and the signature-check helper. No SDK imports.

```python
class Pipeline:
    def __init__(
        self,
        *,
        document_loader: DocumentLoader,
        chunker: Chunker,
        embedder: Embedder,
        vector_store: VectorStore,
        retriever: Retriever,
        generator: Generator,
    ):
        # Protocol check (Req 1.6, Req 8.6): isinstance + signature match.
        _assert_implements(document_loader, DocumentLoader)
        _assert_implements(chunker, Chunker)
        _assert_implements(embedder, Embedder)
        _assert_implements(vector_store, VectorStore)
        _assert_implements(retriever, Retriever)
        _assert_implements(generator, Generator)
        self._loader = document_loader
        self._chunker = chunker
        self._embedder = embedder
        self._store = vector_store
        self._retriever = retriever
        self._generator = generator

    def ingest(self, paths: Path | Sequence[Path]) -> int:
        # Normalise to single Path (Req 8.1).
        if isinstance(paths, (str, Path)):
            directory = Path(paths)
        else:
            seq = list(paths)
            if len(seq) != 1:
                raise ValueError("ingest accepts exactly one directory path")
            directory = Path(seq[0])

        documents = self._loader.load(directory)
        persisted = 0
        for doc in documents:                       # per-document batch
            try:
                chunks = self._chunker.split(doc)
            except ValueError:                      # e.g. empty document
                continue
            vectors = self._embedder.embed(chunks)  # raises on failure
            self._store.upsert(chunks, vectors)     # raises on failure
            persisted += len(chunks)
        return persisted

    def ask(self, question: str) -> Answer:
        answer, _matches = self.ask_with_matches(question)
        return answer

    def ask_with_matches(self, question: str) -> tuple[Answer, Sequence[ChunkMatch]]:
        # Same validation as ask() (Req 8.2, 8.4).
        if not isinstance(question, str):
            raise ValueError("question must be a string")
        stripped = question.strip()
        if not (1 <= len(stripped) <= 4000):
            raise ValueError(f"question length {len(stripped)} outside [1, 4000]")
        matches = self._retriever.retrieve(question)
        answer = self._generator.generate(question, matches)
        return answer, tuple(matches)
```

Two design choices worth calling out:

- **Batch = one document.** The "mid-batch failure" semantics in Req 8.3 become "if embedding or upsert raises for doc N, docs 0..N-1 remain persisted and doc N is not." This is the smallest unit that still satisfies the spec and it reads in ten lines.
- **Chunker errors are caught, SDK errors are not.** An empty document raises `ValueError` from the Chunker (Req 3.10); we want to skip that document and continue. An Embedder/VectorStore error is an infrastructure problem — we let it bubble (Req 8.3).
- **`ask` vs `ask_with_matches`.** `ask(question)` is the public contract from Req 8.2 and returns only an `Answer`; the CLI continues to use it. `ask_with_matches(question)` is a small additive method that returns `(Answer, tuple[ChunkMatch, ...])` so the Streamlit UI can render the "Retrieved passages" panel (Req 14.10) without reaching into private attributes. `ask` now delegates to `ask_with_matches` and discards the matches tuple, keeping the validation logic in exactly one place.

### Protocol signature check

`_assert_implements(obj, protocol)` does two things:

1. `isinstance(obj, protocol)` — leverages `@runtime_checkable` to verify method presence.
2. For each method declared on the Protocol, `inspect.signature(obj_method)` must have the same parameter names and annotations (structural deep-check).

If either check fails, a `TypeError` is raised at `Pipeline.__init__` time (Req 1.6, Req 8.6). This is deliberately strict — a silent fallback to the default implementation would be surprising and make errors hard to locate.

## Factory & configuration

```python
# config.py
@dataclass(frozen=True, slots=True)
class PipelineConfig:
    persist_dir: Path = Path("./.rag_store")
    collection_name: str = "rag_ref"
    region: str | None = None                          # resolved via resolve_region()
    embedder_model_id: str = "amazon.titan-embed-text-v2:0"
    generator_model_id: str = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    max_tokens: int = 1024
    temperature: float = 0.0

def resolve_region(explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env = os.environ.get("AWS_REGION", "").strip()
    if env:
        return env
    raise RegionNotResolvedError("Neither explicit config nor AWS_REGION is set.")
```

```python
# factory.py
def build_default_pipeline(config: PipelineConfig | None = None) -> Pipeline:
    config = config or PipelineConfig()
    loader = FilesystemDocumentLoader()
    chunker = CharacterSlidingChunker(chunk_size=config.chunk_size,
                                      chunk_overlap=config.chunk_overlap)
    embedder = BedrockTitanV2Embedder(region=config.region)
    store = ChromaVectorStore(persist_dir=config.persist_dir,
                              collection_name=config.collection_name)
    retriever = TopKRetriever(embedder=embedder, vector_store=store, top_k=config.top_k)
    generator = BedrockClaudeConverseGenerator(region=config.region,
                                               model_id=config.generator_model_id,
                                               max_tokens=config.max_tokens,
                                               temperature=config.temperature)
    return Pipeline(
        document_loader=loader, chunker=chunker, embedder=embedder,
        vector_store=store, retriever=retriever, generator=generator,
    )
```

## Command-line interface (`cli/main.py`)

`argparse`-based, no third-party CLI libraries. Two subcommands. Shared options are parsed at the top level.

```
rag-ref [--persist-dir PATH] [--region REGION] <subcommand> ...

Subcommands:
  ingest <path>        Recursively ingest .txt/.pdf files under <path>.
  ask "<question>"     Ask a natural-language question against the store.
```

Exit-code policy (Req 9):

| Condition                                                     | Exit code | Stream  |
|---------------------------------------------------------------|-----------|---------|
| Successful `ingest`                                           | 0         | stdout  |
| Successful `ask`                                              | 0         | stdout  |
| `ingest` directory missing / not a dir / unreadable           | 2         | stderr  |
| Zero matching files under directory                           | 0         | stdout  |
| Region unresolved (no `--region`, no `AWS_REGION`)            | 3         | stderr  |
| AWS credentials missing                                       | 4         | stderr  |
| Chunker / empty-corpus validation                             | 5         | stderr  |
| Bedrock error (post-retry) during `ingest` or `ask`           | 10        | stderr  |
| Any other unexpected exception                                | 1         | stderr  |

All non-zero codes are in the [1, 125] range per Req 9.8 / 9.9 / 9.10.

CLI flow outline:

```python
def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    try:
        config = PipelineConfig(
            persist_dir=Path(args.persist_dir),
            region=args.region,  # None if --region not supplied
        )
        config = config.__class__(**{**dataclasses.asdict(config),
                                     "region": resolve_region(args.region)})
    except RegionNotResolvedError as e:
        print(f"error: {e} See README 'Prerequisites'.", file=sys.stderr)
        return 3

    try:
        pipeline = build_default_pipeline(config)
    except botocore.exceptions.NoCredentialsError:
        print("error: AWS credentials not found. See README 'Prerequisites'.",
              file=sys.stderr)
        return 4

    if args.subcommand == "ingest":
        return _run_ingest(pipeline, Path(args.path))
    if args.subcommand == "ask":
        return _run_ask(pipeline, args.question)
```

The CLI imports `botocore.exceptions` only to catch `NoCredentialsError` — this is an acceptable boundary because the CLI is the adapter layer, not the domain layer.

## Streamlit UI (`ui/app.py`, `ui/launcher.py`)

The Streamlit UI is a second adapter — structurally parallel to the CLI, but rendered in a browser. It owns exactly one cached `Pipeline` for the lifetime of the Streamlit process, and it exposes four surfaces: a file uploader, an "Ingest uploaded files" button, an "Ask" box, and a collapsible "Retrieved passages" panel. It does not add any new stage, any new Protocol, or any new persistence.

### Responsibilities

- Build exactly one `Pipeline` via `build_default_pipeline(config)` and cache it across Streamlit reruns (Req 14.2).
- Render an upload control scoped to `.txt`/`.pdf`, accepting multiple files (Req 14.5).
- On "Ingest uploaded files", stage uploaded bytes in a `tempfile.TemporaryDirectory()`, call `Pipeline.ingest(Path(tmpdir))` once, render the integer chunk count, and delete the temp dir whether ingestion succeeded or raised (Req 14.6, 14.7).
- On "Ask", call `Pipeline.ask_with_matches(question)` once and render (a) the answer text, (b) the source references, and (c) the retrieved passages panel with chunk id, source path, cosine score rounded to 4 decimals, and chunk text (Req 14.9, 14.10).
- Degrade cleanly when region resolution fails at startup (Req 14.3) or when `Pipeline.ingest`/`Pipeline.ask` raises (Req 14.4, 14.7, 14.11).

### Pipeline caching

The UI uses `st.cache_resource` so the `Pipeline` is constructed once per Streamlit process and survives reruns triggered by user interaction. `@st.cache_resource` is Streamlit's documented pattern for shared mutable resources (connections, models, pipelines) — it caches across reruns for the lifetime of the Streamlit process, which is exactly what Req 14.2 requires.

```python
import os
from pathlib import Path
import streamlit as st
from rag_pipeline_reference import build_default_pipeline, PipelineConfig

@st.cache_resource
def _get_pipeline() -> "Pipeline":
    config = PipelineConfig(
        persist_dir=Path(os.environ.get("RAG_PERSIST_DIR", "./.rag_store")),
        region=os.environ.get("AWS_REGION") or None,
    )
    return build_default_pipeline(config)
```

Note: `region=os.environ.get("AWS_REGION") or None` passes `None` when the variable is unset or empty, which triggers the same `RegionNotResolvedError` code path used by the CLI. The UI therefore gets startup-time region validation "for free" from `resolve_region`.

### Startup error handling

`main()` wraps `_get_pipeline()` in a top-level try/except. There are two recovery paths:

- `RegionNotResolvedError` → render `st.error("AWS_REGION is not set. See README 'Prerequisites'.")`, then `st.stop()`. `st.stop()` halts the current script run *before* the upload and ask controls are rendered, so the user never sees controls that would fail on the first Bedrock call (Req 14.3).
- Any other exception from pipeline construction (e.g. Chroma cannot create the persist dir) → render `st.exception(e)` and `st.stop()`. We do not silently fall back to a partial UI.

Credential errors are not caught at startup because `boto3.client("bedrock-runtime")` does not contact AWS until the first API call. Those surface on the first ingest or ask attempt and are handled by the per-action try/except blocks described below (Req 14.4, 14.7, 14.11).

### Retrieval visibility — why `ask_with_matches`

Req 14.10 requires the UI to render the retrieved `ChunkMatch` list (chunk id, source path, rounded cosine score, text) after each successful `ask`. `Pipeline.ask(question)` returns only an `Answer`, which loses the per-match score. Two options were considered:

- **Option A — split the call in the UI.** The UI handler calls `pipeline._retriever.retrieve(question)` for matches and then `pipeline._generator.generate(question, matches)` for the `Answer`. This exposes the match list, but it reaches into private attributes (`_retriever`, `_generator`) and duplicates the validation logic that already lives in `Pipeline.ask`. Rejected.
- **Option B — add a second public method on `Pipeline` (selected).** Add `Pipeline.ask_with_matches(question) -> (Answer, tuple[ChunkMatch, ...])`. `ask(question) -> Answer` keeps its Req 8.2 contract and now delegates to `ask_with_matches`, discarding the match tuple. The CLI continues to call `ask`; only the UI calls `ask_with_matches`. This is a small additive change to the public API and leaves all existing call sites untouched.

### File upload flow

The ingest-upload handler is written as a single function invoked from the button callback:

```python
import tempfile
from pathlib import Path

def _handle_ingest(pipeline, uploaded_files) -> None:
    if not uploaded_files:
        st.warning("Select at least one .txt or .pdf file first.")
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        for uf in uploaded_files:
            safe_name = _safe_filename(uf.name)    # reject path traversal, preserve ext
            (tmpdir_path / safe_name).write_bytes(uf.getvalue())
        try:
            persisted = pipeline.ingest(tmpdir_path)
        except Exception as e:
            st.exception(e)
            return
        st.success(f"Persisted {persisted} chunks.")
```

Design notes:
- The `with tempfile.TemporaryDirectory()` context manager guarantees the temp dir is removed on both the success and exception paths (Req 14.7). We do not need explicit `shutil.rmtree` in a `finally` block.
- `_safe_filename(name)` strips any directory components (`os.path.basename`), rejects empty or dotfile-only names, and preserves the original extension so the Loader's case-insensitive `.txt`/`.pdf` filter continues to work. This prevents a maliciously named upload (`../../etc/passwd.txt`) from escaping the temp dir.
- `pipeline.ingest(tmpdir_path)` is called exactly once per button activation (Req 14.6). No partial retries inside the UI.
- `st.success` and `st.exception` are the two terminal render calls; the handler returns immediately after either.

### Ask flow

```python
def _handle_ask(pipeline, question: str) -> None:
    if not question.strip():
        st.warning("Type a question first.")
        return
    try:
        answer, matches = pipeline.ask_with_matches(question)
    except Exception as e:
        st.exception(e)
        return
    st.markdown("**Answer**")
    st.write(answer.text)
    if answer.sources:
        st.markdown("**Sources**")
        for sr in answer.sources:
            st.write(f"- `{sr.chunk_id}` — {sr.source_path}")
    with st.expander("Retrieved passages", expanded=False):
        for m in matches:
            st.markdown(
                f"**`{m.chunk.id}`** — score `{round(m.score, 4)}` — "
                f"{m.chunk.source_path}"
            )
            st.code(m.chunk.text, language=None)
```

Design notes:
- The "Retrieved passages" expander is always rendered after a successful ask, even when `matches` is empty — in that case the expander body is empty, which reads naturally to a user ("no passages retrieved"). This satisfies Req 14.10 without special-casing zero matches.
- `round(m.score, 4)` is applied at the render boundary only; the underlying `ChunkMatch.score` is untouched so tests that assert on scores can continue to use full precision.
- Any exception from `ask_with_matches` (including Pipeline validation `ValueError` and Bedrock `GenerateError`) is surfaced via `st.exception`, which renders the class name and message (Req 14.11). No answer or passages panel is rendered on the exception path.

### Launcher (`ui/launcher.py`)

The `rag-ref-ui` console script is a one-liner that shells into Streamlit's own CLI so Streamlit owns the process and the server lifecycle (Req 10.9):

```python
# ui/launcher.py
import sys
from pathlib import Path

def main() -> None:
    import streamlit.web.cli as stcli
    app_path = Path(__file__).parent / "app.py"
    sys.argv = ["streamlit", "run", str(app_path)]
    sys.exit(stcli.main())
```

By default `streamlit run` binds to `http://localhost:8501`, which is what Req 14.1 requires. The launcher does not pass `--server.port` or `--server.address` overrides, so operators who need a different port can set the standard Streamlit env vars (`STREAMLIT_SERVER_PORT`, etc.) without us touching this file.

`ui/launcher.py` imports only `sys`, `pathlib`, and `streamlit.web.cli`. `ui/app.py` imports only `streamlit` and the public `rag_pipeline_reference` API; in particular it imports `build_default_pipeline`, `PipelineConfig`, `Answer`, `SourceReference`, and `ChunkMatch` from the top-level package, and never imports `boto3`, `chromadb`, or `pypdf` (Req 14.12).

## Sequence diagrams

### Ingest

```
User           CLI              Pipeline         Loader     Chunker    Embedder         VectorStore
 │ rag-ref ingest ./docs
 ├──────────────▶│
 │               │ build_default_pipeline(cfg)
 │               ├──────────────▶│  (Pipeline ctor runs signature checks)
 │               │ ingest("./docs")
 │               ├──────────────▶│
 │               │               │ load(Path("./docs"))
 │               │               ├──────────────▶│
 │               │               │◀──── Sequence[Document] (4 docs)
 │               │               │ for doc in docs:
 │               │               │     split(doc)
 │               │               ├─────────────────────────▶│
 │               │               │◀──── Sequence[Chunk] (K chunks)
 │               │               │     embed(chunks)
 │               │               ├──────────────────────────────────────▶│
 │               │               │  ┌── K invoke_model calls (one per chunk)
 │               │               │  │   retry on throttling (4 attempts, jittered exp backoff)
 │               │               │◀─── Sequence[vector] (K × 1024 floats)
 │               │               │     upsert(chunks, vectors)
 │               │               ├──────────────────────────────────────────────────▶│
 │               │               │                                                   │ (persists to .rag_store/)
 │               │               │◀──── None
 │               │               │ (next doc, or return persisted_count)
 │               │◀──── int (total chunks persisted)
 │               │ prints "Loaded 4 documents, persisted 37 chunks" and exits 0
 │◀──────────────┤
```

### Ask

```
User           CLI           Pipeline         Retriever        Embedder      VectorStore   Generator        Bedrock
 │ rag-ref ask "What is X?"
 ├──────────────▶│
 │               │ ask("What is X?")
 │               ├──────────────▶│
 │               │               │ validate(question) — length in [1, 4000]
 │               │               │ retrieve("What is X?")
 │               │               ├──────────────▶│
 │               │               │               │ embed_query("What is X?")
 │               │               │               ├──────────────▶│ (1 Bedrock InvokeModel call)
 │               │               │               │◀──── vector (1024 floats)
 │               │               │               │ query(vector, top_k=4)
 │               │               │               ├─────────────────────────▶│
 │               │               │               │◀──── Sequence[ChunkMatch] (≤4)
 │               │               │◀──── Sequence[ChunkMatch]
 │               │               │ generate("What is X?", matches)
 │               │               ├────────────────────────────────────────────────▶│
 │               │               │                                                 │ render_prompt()
 │               │               │                                                 │ converse(modelId, messages, system) ─▶ Bedrock
 │               │               │                                                 │◀──── response
 │               │               │◀──── Answer(text=..., sources=(...,))
 │               │◀──── Answer
 │               │ prints answer, then source list if non-empty
 │◀──────────────┤ exit 0
```

## Error-handling strategy

Typed exceptions defined in `rag_pipeline_reference.errors`:

- `RegionNotResolvedError` — raised by `resolve_region()` when neither explicit nor env var is set.
- `DocumentLoadError` — wraps per-file decode/parse failures (used internally; logged, not raised to Pipeline).
- `EmbedError(chunk_id, code, message)` — raised by `BedrockTitanV2Embedder` after retry budget or on non-throttling errors (Req 4.8, 4.9). Message includes chunk_id and Bedrock error code.
- `GenerateError(code, message)` — raised by `BedrockClaudeConverseGenerator` after retry budget or on non-throttling errors (Req 7.7, 7.8).

`ValueError` is used for validation failures (question length, chunk parameter bounds, empty document) per the requirements. `TypeError` is used for Pipeline protocol-signature mismatches. All typed errors inherit from `RagReferenceError` so callers can catch the whole family.

The CLI layer is the only place that maps exceptions to exit codes. Library consumers (tests, downstream code) get raw exceptions.

## Testing strategy

### Unit suite (no AWS, < 10 s total)

| Test module               | What it covers                                                                 |
|---------------------------|---------------------------------------------------------------------------------|
| `test_loader_fs.py`       | Recursive walk, case-insensitive match, symlinks not followed, per-file failure logged-and-continued, zero-match message, UTF-8 decode, PDF page-order + page-count, absolute paths. Uses `tests/fixtures/tiny_corpus/`. |
| `test_chunker_char.py`    | Parameter validation (type, bounds, overlap ≥ size). Stable ids across re-chunks. Single-chunk branch. Round-trip property (Req 3.8) at L < size, L = size, 2·size−1, 3·size−1 (Req 11.7). Metadata copy. Empty-doc ValueError. |
| `test_pipeline.py`        | Protocol signature check raises TypeError on missing method. `ingest` normalises single path & single-path iterable. Mid-batch failure: one doc raises on embed → prior docs stay, failing doc not persisted (uses in-memory fake stages). `ask` validation (non-string, empty, whitespace-only, 4001 chars). |
| `test_protocols.py`       | AST-level assertion that `protocols.py`, `models.py`, `config.py`, `pipeline.py`, `factory.py` do not import `boto3`, `chromadb`, or `pypdf`. |
| `test_cli_errors.py`      | `subprocess.run([sys.executable, "-m", "rag_pipeline_reference.cli.main", ...])` with temp dirs: bad path → exit 2, region unset → exit 3. No AWS calls made because the CLI fails before `build_default_pipeline`. |
| `test_ui_app.py`          | Imports `rag_pipeline_reference.ui.app`, monkey-patches `build_default_pipeline` to return a stub Pipeline exposing `ingest` and `ask_with_matches` methods, and asserts `app.main` is a callable attribute. The test never calls `streamlit.web.cli.main_run`, never starts a Streamlit server, and runs without AWS credentials or Bedrock access (Req 11.8). |

Fakes used in `test_pipeline.py`:

```python
class FakeEmbedder:
    def embed(self, chunks): return [[float(i)] * 1024 for i, _ in enumerate(chunks)]
    def embed_query(self, q): return [0.0] * 1024

class FakeVectorStore:
    def __init__(self): self.records = []
    def upsert(self, chunks, vectors): self.records.extend(zip(chunks, vectors))
    def query(self, vector, k): return tuple(ChunkMatch(c, 1.0) for c, _ in self.records[:k])
```

These are protocol-conforming classes, **not mocks of boto3 or chromadb** — Req 11.4/11.6 forbids that, but fakes for internal Protocols are fine and standard practice.

### Live end-to-end suite (real Bedrock)

`tests/live/test_end_to_end.py` contains a single test marked `@pytest.mark.live`. It runs only when:

- The `live` marker is explicitly selected (`pytest -m live`), **and**
- `RAG_RUN_LIVE_TESTS` is set to `"1"`.

Implementation:

```python
@pytest.mark.live
def test_ingest_and_ask_against_sample_corpus(tmp_path):
    if os.environ.get("RAG_RUN_LIVE_TESTS") != "1":
        pytest.skip("Set RAG_RUN_LIVE_TESTS=1 and select -m live to run.")
    config = PipelineConfig(persist_dir=tmp_path / ".rag_store")
    try:
        pipeline = build_default_pipeline(config)
    except (NoCredentialsError, AccessDeniedException) as e:
        pytest.fail(f"Missing prerequisite: {e}")
    persisted = pipeline.ingest(Path("sample_docs"))
    assert persisted > 0
    answer = pipeline.ask(QUESTION_WITH_KNOWN_SUBSTRING)
    assert len(answer.sources) >= 1
    assert any(snippet in answer.text for snippet in KNOWN_VERBATIM_SUBSTRINGS)
```

The `pyproject.toml` registers the marker in `[tool.pytest.ini_options]` so `pytest` does not warn:

```toml
[tool.pytest.ini_options]
markers = ["live: end-to-end test that hits real AWS Bedrock"]
```

Default `pytest` invocations (no `-m live`) run the full unit suite and skip the live test per Req 11.4. This means CI and fresh clones stay green without AWS.

## Sample corpus

Three text files and two PDFs on a neutral, fully synthetic topic:

- **Topic:** *The Meridian Coffee Cooperative* — a made-up cooperative of coffee farmers. Neutral, factually isolated, no trademarks, no real people.
- **Files:**
  - `sample_docs/overview.txt` — short overview paragraph (≈2 kB).
  - `sample_docs/members.txt` — list of (fictional) member farms with one-line descriptions.
  - `sample_docs/roasting_guide.pdf` — ≈4 pages of fabricated roasting guidance.
  - `sample_docs/harvest_2024.pdf` — ≈3 pages of fabricated harvest-year notes.
  - `sample_docs/glossary.pdf` — ≈2 pages of fabricated coffee-glossary entries.
- **License:** the whole corpus is published under the same license as the repo (MIT) with a `sample_docs/LICENSE-CORPUS.md` file making redistribution explicit (Req 2.7).
- **Known-answer question** for the live test: `"Who founded the Meridian Coffee Cooperative?"` with a known substring like `"Avila-Thorne"` (a fabricated name) guaranteed to appear verbatim in `overview.txt`.

## Packaging & build

`pyproject.toml` skeleton:

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "rag-pipeline-reference"
version = "0.1.0"
description = "A small, teachable RAG reference implementation on Amazon Bedrock + Chroma."
requires-python = ">=3.11"
readme = "README.md"
license = { text = "MIT" }
dependencies = [
  "boto3>=1.34",
  "chromadb>=0.5",
  "pypdf>=4.0",
  "streamlit>=1.37",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0",
]

[project.scripts]
rag-ref = "rag_pipeline_reference.cli.main:main"
rag-ref-ui = "rag_pipeline_reference.ui.launcher:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
markers = ["live: end-to-end test that hits real AWS Bedrock"]
```

## Documentation plan

`README.md` sections (Req 12):

1. **Overview** — one-paragraph "what this is" plus a link to the glossary in the requirements doc.
2. **## Prerequisites** — AWS default credential provider chain, `AWS_REGION`, and the two Bedrock model ids verbatim.
3. **## How the stages connect** — a condensed version of the ingest + ask sequence diagrams above, plus a table mapping each stage to a class and file path:

| Stage          | Class                              | File                                                 |
|----------------|------------------------------------|------------------------------------------------------|
| DocumentLoader | `FilesystemDocumentLoader`         | `src/rag_pipeline_reference/stages/loader_fs.py`     |
| Chunker        | `CharacterSlidingChunker`          | `src/rag_pipeline_reference/stages/chunker_char.py`  |
| Embedder       | `BedrockTitanV2Embedder`           | `src/rag_pipeline_reference/stages/embedder_bedrock.py` |
| VectorStore    | `ChromaVectorStore`                | `src/rag_pipeline_reference/stages/vectorstore_chroma.py` |
| Retriever      | `TopKRetriever`                    | `src/rag_pipeline_reference/stages/retriever_top_k.py` |
| Generator      | `BedrockClaudeConverseGenerator`   | `src/rag_pipeline_reference/stages/generator_bedrock.py` |

4. **## Swap a stage** — one fenced Python block showing a hand-rolled `SentenceWindowChunker` and passing it to `Pipeline(...)` (Req 12.4).
5. **## Run the reference** — verbatim `rag-ref ingest sample_docs` and `rag-ref ask "..."` commands, each with a fenced expected-output block, plus a verbatim `rag-ref-ui` invocation in a fenced block documenting the browser launch at `http://localhost:8501` and the `AWS_REGION` / optional `RAG_PERSIST_DIR` environment variables that govern it (Req 12.5, Req 14.1, Req 14.2).
6. **## Out of scope** — fine-tuning, model training (Req 12.6).
7. **## Out of scope: deployment** — Docker, AWS Lambda, ECS, Kubernetes, `developer is responsible` (Req 13.4).

## Requirements traceability

| Requirement                            | Satisfied by                                                                                   |
|----------------------------------------|------------------------------------------------------------------------------------------------|
| 1 Pluggable interfaces                 | `protocols.py` (R1.1, R1.2); `Pipeline.__init__` signature & `_assert_implements` (R1.3, R1.5, R1.6); six default modules (R1.4). |
| 2 Document ingestion                   | `FilesystemDocumentLoader` recursive walk + symlink guard + case-insensitive match (R2.1), UTF-8 read (R2.2), pypdf page-order + `\n` join + page count (R2.3), per-file error log-and-continue (R2.4), directory validation errors → CLI exit 2 (R2.5, Req 9.10), zero-match CLI message (R2.6), `sample_docs/` corpus (R2.7). |
| 3 Chunking                             | `CharacterSlidingChunker` — constructor validation (R3.2–R3.4), id stability (R3.5), metadata copy (R3.6), exact slicing formula (R3.7), round-trip property (R3.8), single-chunk branch (R3.9), empty-doc ValueError (R3.10). |
| 4 Embedding via Bedrock                | `BedrockTitanV2Embedder` — `InvokeModel` with `amazon.titan-embed-text-v2:0` (R4.1), 1024-dim (R4.2), `resolve_region` (R4.3, R4.4), one call per chunk preserving order (R4.5), empty-input short-circuit (R4.6), jittered exponential retries with 30s cap (R4.7), EmbedError with chunk id + code after budget or on non-throttling (R4.8, R4.9). |
| 5 Chroma vector store                  | `ChromaVectorStore` — PersistentClient + configured dir (R5.1, R5.8), named collection (R5.2), upsert-by-id idempotence (R5.3), `min(k, N)` strictly descending (R5.4), cosine distance config + [-1, 1] score (R5.5), collection reuse (R5.6), `k=0` short-circuit (R5.7). |
| 6 Retrieval                            | `TopKRetriever` — question validation (R6.1, R6.2, R6.6), `top_k` constructor + validation (R6.3, R6.7), order preservation (R6.4), empty-result passthrough (R6.5). |
| 7 Generation via Bedrock Claude        | `BedrockClaudeConverseGenerator` — Converse with Claude 4.5 (R7.1), configurable model_id for inference profiles (R7.2), labeled-passage prompt (R7.3), system instruction via Converse `system` (R7.4), 1-to-1 source references from input matches (R7.5), empty-matches short-circuit (R7.6), jittered retries (R7.7), non-throttling fail-fast (R7.8), no prompt-size budget (R7.9). |
| 8 Pipeline orchestration               | `Pipeline.ingest` accepts Path or iterable, drives stages in order, returns count (R8.1). `Pipeline.ask` validates 1–4000 length and drives Retriever→Generator (R8.2, R8.4). Per-document batching with raise-on-embed/upsert → prior docs stay (R8.3, R8.5). `_assert_implements` at construction (R8.6). `build_default_pipeline(config)` in `factory.py` (R8.7). |
| 9 CLI                                  | `rag-ref` console script (R9.1). `ingest`/`ask` flows with stdout prints and exit 0 (R9.2, R9.3). Conditional source-list printing (R9.4, R9.5). `--persist-dir` and `--region` options (R9.6, R9.7). `resolve_region` failure → exit 3 with stderr message (R9.8). `NoCredentialsError` catch → exit 4 (R9.9). Bad-path catch → exit 2 (R9.10). |
| 10 Packaging                           | `pyproject.toml` — name `rag-pipeline-reference`, requires-python `>=3.11`, `src/` layout (R10.1–R10.5), dependency pins for `boto3`, `chromadb`, `pypdf` (R10.6), `dev` extras with `pytest>=8.0` (R10.7), `streamlit>=1.37` runtime dependency (R10.8), `rag-ref-ui` console script pointing at `ui/launcher.py:main` (R10.9), unchanged top-level `rag_pipeline_reference` public exports so the UI addition is additive (R10.10). |
| 11 Testing                             | Unit suite modules above (R11.1); `test_end_to_end.py` live test (R11.2); pytest marker `live` + `RAG_RUN_LIVE_TESTS=1` gate (R11.3, R11.4); missing-prereq failure (R11.5); no Bedrock mocks (R11.6); chunker round-trip across four lengths (R11.7); `test_ui_app.py` imports `ui.app`, patches `build_default_pipeline`, asserts `main` is callable, never starts Streamlit (R11.8); live test remains CLI-driven and does not depend on the UI (R11.9). |
| 12 Documentation                       | README sections plan above (R12.1–R12.6). |
| 13 Scope boundaries                    | Import-graph / file-layout invariants (R13.1, R13.2, R13.3); README `## Out of scope: deployment` section (R13.4); UI is in scope but adds no auth, no multi-user isolation, no persistent upload storage, and no deployment manifests (R13.5). |
| 14 Streamlit UI                        | `ui/launcher.py` launches `streamlit run ui/app.py`, binding `http://localhost:8501` by default (R14.1); `_get_pipeline()` builds once via `build_default_pipeline(config)` with `RAG_PERSIST_DIR`/`AWS_REGION` env resolution, cached by `@st.cache_resource` (R14.2); `RegionNotResolvedError` → `st.error` + `st.stop()` before upload/ask controls render (R14.3); Bedrock credential errors on first call surface via per-action `st.exception` with README pointer (R14.4); `st.file_uploader(type=["txt", "pdf"], accept_multiple_files=True)` (R14.5); ingest handler uses `tempfile.TemporaryDirectory`, calls `pipeline.ingest` exactly once, renders chunk count, deletes temp dir on success or failure (R14.6, R14.7); single-line text input + "Ask" button (R14.8); ask handler calls `pipeline.ask_with_matches` once, renders `Answer.text` and `SourceReference` entries (R14.9); `st.expander("Retrieved passages")` renders each `ChunkMatch` with chunk id, source path, `round(score, 4)`, and text (R14.10); exception on `ask` → `st.exception` with no answer or passages panel (R14.11); `ui/app.py` import graph limited to `streamlit` plus the public `rag_pipeline_reference` API (R14.12). |

## Risks and trade-offs

- **One InvokeModel call per chunk.** On corpora larger than a few hundred chunks this is slow. The trade-off is legibility; a production version would batch. Documented in a code comment above `BedrockTitanV2Embedder.embed`.
- **Chroma metadata primitive-only.** We encode `page_count=None` as `-1`. A real system would use a richer store or sidecar. Documented inline.
- **Signature-check strictness.** The structural check in `_assert_implements` is stricter than `@runtime_checkable` alone. That is intentional (Req 1.6 forbids silent fallback) but means adapters written against an older Protocol version will fail fast after upgrades — which is the right behaviour for a reference.
- **End-to-end test can drift.** The live test asserts a substring known to appear in the sample corpus. We use a low-temperature (0.0) setting and a substring that is itself a unique fabricated proper noun, minimising drift. If Bedrock-side regressions still cause flakiness, the fix is to expand the substring set, not to mock.
- **Region default.** We do not ship a hard-coded default region. A developer with no `AWS_REGION` and no `--region` will see a clear error on first run — better than silently using `us-east-1` and getting "model not available" later.
