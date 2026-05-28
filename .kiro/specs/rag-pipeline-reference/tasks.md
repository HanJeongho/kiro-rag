# Implementation Plan: RAG Pipeline Reference

## Overview

Convert the feature design into a series of prompts for a code-generation LLM that will implement each step with incremental progress. Make sure that each prompt builds on the previous prompts, and ends with wiring things together. There should be no hanging or orphaned code that isn't integrated into a previous step. Focus ONLY on tasks that involve writing, modifying, or testing code.

Implementation language is **Python 3.11+** (explicit in the design). The package follows the `src/` layout at `src/rag_pipeline_reference/` and exposes two console scripts: `rag-ref` (CLI) and `rag-ref-ui` (Streamlit UI). The build runs top-down: scaffold packaging → data models / errors / config → Protocols → six default stages → Pipeline orchestration + factory → CLI adapter → Streamlit UI adapter → sample corpus → live end-to-end test → README.

## Tasks

- [x] 1. Scaffold the installable package and test layout
  - [x] 1.1 Author `pyproject.toml` at the project root
    - Declare build system (`setuptools>=68`, `wheel`), distribution name `rag-pipeline-reference`, version, `requires-python = ">=3.11"`, README, MIT license
    - Declare runtime dependencies `boto3>=1.34`, `chromadb>=0.5`, `pypdf>=4.0`, and `streamlit>=1.37`
    - Declare `[project.optional-dependencies].dev = ["pytest>=8.0"]`
    - Declare `[project.scripts]` entries `rag-ref = "rag_pipeline_reference.cli.main:main"` and `rag-ref-ui = "rag_pipeline_reference.ui.launcher:main"`
    - Configure `[tool.setuptools.packages.find] where = ["src"]`
    - Register `[tool.pytest.ini_options] markers = ["live: end-to-end test that hits real AWS Bedrock"]`
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8, 10.9_

  - [x] 1.2 Create the `src/rag_pipeline_reference/` package skeleton
    - Create `src/rag_pipeline_reference/__init__.py` with a minimal docstring and an empty `__all__` list (public exports will be populated in task 10.3)
    - Create subpackage directories with `__init__.py` files: `stages/`, `cli/`, `ui/` (the `ui/__init__.py` here is an empty placeholder; its final form is finalized in task 13.1)
    - _Requirements: 10.3, 10.5, 10.10_

  - [x] 1.3 Create the `tests/` tree
    - Create `tests/unit/`, `tests/live/`, and `tests/fixtures/tiny_corpus/` directories with `__init__.py` files where appropriate
    - Add three tiny hand-authored fixture files under `tests/fixtures/tiny_corpus/` (two `.txt` and one `.pdf`) for loader and chunker tests; these are distinct from the shipped `sample_docs/` corpus
    - _Requirements: 11.1, 11.7_

- [x] 2. Implement core data models, errors, and configuration
  - [x] 2.1 Write `src/rag_pipeline_reference/models.py`
    - Define frozen, slotted dataclasses: `Document`, `Chunk`, `ChunkMatch`, `SourceReference`, `Answer`
    - Use stdlib only; document the id conventions (`Document.id = sha1(abs_path)[:16]`, `Chunk.id = f"{document_id}:{ordinal:04d}"`)
    - _Requirements: 2.2, 2.3, 3.5, 3.6, 7.5_

  - [x] 2.2 Write `src/rag_pipeline_reference/errors.py`
    - Define `RagReferenceError` base class and the typed subclasses `RegionNotResolvedError`, `DocumentLoadError`, `EmbedError(chunk_id, code, message)`, `GenerateError(code, message)`
    - _Requirements: 4.4, 4.8, 4.9, 7.7, 7.8_

  - [x] 2.3 Write `src/rag_pipeline_reference/config.py`
    - Define `PipelineConfig` frozen dataclass with defaults (`persist_dir`, `collection_name="rag_ref"`, `region=None`, `embedder_model_id`, `generator_model_id`, `chunk_size=1000`, `chunk_overlap=150`, `top_k=4`, `max_tokens=1024`, `temperature=0.0`)
    - Implement `resolve_region(explicit: str | None) -> str` that returns the trimmed explicit value when non-empty, falls back to `AWS_REGION`, and otherwise raises `RegionNotResolvedError` naming both resolution sources
    - _Requirements: 4.3, 4.4, 9.7, 9.8_

  - [ ]* 2.4 Write unit tests for `resolve_region` in `tests/unit/test_config.py`
    - Cover explicit-region, env-only, both-unset (raises `RegionNotResolvedError`), and empty-string inputs
    - _Requirements: 4.3, 4.4_

- [x] 3. Define stage Protocols
  - [x] 3.1 Write `src/rag_pipeline_reference/protocols.py`
    - Declare six `@runtime_checkable` `typing.Protocol` classes: `DocumentLoader.load`, `Chunker.split`, `Embedder.embed` + `Embedder.embed_query`, `VectorStore.upsert` + `VectorStore.query`, `Retriever.retrieve`, `Generator.generate` — matching the signatures in the design
    - Import only from the Python standard library and the package's `models` module (no `boto3`, no `chromadb`, no `pypdf`)
    - _Requirements: 1.1, 1.2, 1.5, 1.6_

  - [x]* 3.2 Write `tests/unit/test_protocols.py`
    - Parse the AST of `protocols.py`, `models.py`, `config.py`, `pipeline.py`, and `factory.py` and assert none of them import `boto3`, `chromadb`, or `pypdf`
    - Assert each Protocol is `runtime_checkable` and exposes the expected method names
    - _Requirements: 1.2, 13.1_

- [x] 4. Implement the default `FilesystemDocumentLoader`
  - [x] 4.1 Write `src/rag_pipeline_reference/stages/loader_fs.py`
    - Use `os.walk(followlinks=False)` and filter files whose extension is `.txt` or `.pdf` via case-insensitive match
    - Validate that the input directory exists, is a directory, and is readable; raise a typed exception otherwise (the CLI translates this to exit code 2)
    - Emit one `Document` per `.txt` file (UTF-8 decode) and one `Document` per `.pdf` file (extract each page via `pypdf`, join with `\n`, record page count)
    - Log and skip per-file decode/parse failures (do not abort the batch)
    - This is the only module (alongside the Embedder/Generator/VectorStore) permitted to import `pypdf`
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_

  - [ ]* 4.2 Write `tests/unit/test_loader_fs.py`
    - Cover recursive walk, case-insensitive `.TXT`/`.PDF`, symlinks are not followed, per-file failures are logged and skipped, UTF-8 decoding, PDF page order preserved with `\n` join, page count recorded, absolute-path normalization
    - Uses `tests/fixtures/tiny_corpus/` and must not require AWS credentials
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 11.1_

- [x] 5. Implement the default `CharacterSlidingChunker`
  - [x] 5.1 Write `src/rag_pipeline_reference/stages/chunker_char.py`
    - Constructor accepts `chunk_size: int = 1000`, `chunk_overlap: int = 150`; validate types and bounds and raise `ValueError` (naming both parameters and values) when `chunk_overlap >= chunk_size`, `chunk_size < 1`, or `chunk_overlap < 0`
    - Implement `split(document)` using the exact slicing formula from the design: `text[i*step : min(i*step + size, n)]` for `i in range(ceil((n - overlap) / step))`, with a short-circuit single-chunk branch when `0 < n <= chunk_size`
    - Raise `ValueError` naming the source path when the document text is empty
    - Copy parent metadata (source path, mime type, page count) onto every emitted chunk; use stable ids `f"{document_id}:{ordinal:04d}"`
    - Stdlib only — no third-party imports
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.9, 3.10_

  - [x]* 5.2 Write `tests/unit/test_chunker_char.py`
    - Cover constructor validation (non-int, out-of-bounds, `overlap >= size`), id stability across repeated calls with the same parameters, metadata copy, empty-document `ValueError`, single-chunk branch
    - Include the round-trip case from Req 3.8 for input text lengths `L < chunk_size`, `L == chunk_size`, `L == 2 * chunk_size - 1`, and `L == 3 * chunk_size - 1` (the concat-minus-trailing-overlap reconstruction must be byte-for-byte equal to the input)
    - _Requirements: 3.5, 3.6, 3.7, 3.8, 3.9, 3.10, 11.1, 11.7_

- [x] 6. Implement the default `BedrockTitanV2Embedder`
  - [x] 6.1 Write `src/rag_pipeline_reference/stages/embedder_bedrock.py`
    - Construct the Bedrock Runtime `boto3` client using `resolve_region` (raising at construction when neither explicit config nor `AWS_REGION` is set)
    - Implement `embed(chunks)` — one `InvokeModel` call per chunk against `amazon.titan-embed-text-v2:0`, payload `{"inputText": text, "dimensions": 1024, "normalize": True}`, returning a tuple of 1024-float vectors in input order; short-circuit to `()` for an empty input list
    - Implement `embed_query(question)` — single `InvokeModel` call returning one 1024-float vector
    - Retry throttling errors with full jitter exponential backoff (base 1s, cap 30s, up to 4 attempts total); on budget exhaustion or on non-throttling failures raise `EmbedError` with chunk id and Bedrock error code; the enclosing batch returns no partial results on failure
    - This module is the only one (besides the Generator) permitted to import `boto3`/`botocore`
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9_

- [x] 7. Implement the default `ChromaVectorStore`
  - [x] 7.1 Write `src/rag_pipeline_reference/stages/vectorstore_chroma.py`
    - Construct a `chromadb.PersistentClient` rooted at the configured `persist_dir`; create the directory if it does not exist; `get_or_create_collection(name, metadata={"hnsw:space": "cosine"})`
    - Implement `upsert(chunks, vectors)` via Chroma's `collection.upsert` so repeated calls with the same id replace the prior record (idempotence); encode `page_count=None` as `-1` in metadata and decode on read
    - Implement `query(vector, k)` — short-circuit `k == 0` to `()`, reject negative/non-int `k`, otherwise call `collection.query(n_results=k)`, convert distance to score via `score = 1.0 - distance`, sort strictly descending, return a tuple of `ChunkMatch`
    - Reuse an existing collection on startup without re-embedding
    - This module is the only one permitted to import `chromadb`
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8_

- [x] 8. Implement the default `TopKRetriever`
  - [x] 8.1 Write `src/rag_pipeline_reference/stages/retriever_top_k.py`
    - Constructor accepts `embedder: Embedder`, `vector_store: VectorStore`, `top_k: int = 4`; validate `top_k` is a positive integer (reject `bool`, `0`, negatives, non-integers) and raise at construction on failure
    - `retrieve(question)` rejects non-string, empty, and whitespace-only questions with a validation error and does not call the Embedder or VectorStore in that case
    - On valid input, invoke `embedder.embed_query(question)` exactly once and `vector_store.query(vector, top_k)` exactly once; return the VectorStore result unchanged (no re-rank, no filter, no dedup)
    - Return an empty sequence if the VectorStore returns zero results
    - Stdlib only — no third-party imports
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7_

- [x] 9. Implement the default `BedrockClaudeConverseGenerator`
  - [x] 9.1 Write `src/rag_pipeline_reference/stages/generator_bedrock.py`
    - Construct the Bedrock Runtime client via `resolve_region`; expose `model_id` as a constructor parameter defaulting to `anthropic.claude-sonnet-4-5-20250929-v1:0` so a cross-region inference profile id (e.g. `us.anthropic.claude-sonnet-4-5-20250929-v1:0`) is selectable without code changes
    - Implement `generate(question, matches)` — return an `Answer("No relevant passages were retrieved for this question.", sources=())` (no Bedrock call) when `matches` is empty; otherwise compose a prompt that labels every passage with `[source=<path> chunk_id=<id>]`, invoke the `Converse` API with the prompt as the user message and a fixed system instruction directing the model to answer only from the passages, and return an `Answer(text, sources)` with one `SourceReference` per input match (1-to-1, in input order)
    - Retry throttling errors with full jitter exponential backoff (base 1s, cap 30s, 4 attempts total); raise `GenerateError` carrying the Bedrock error code on retry-budget exhaustion or on non-throttling failures; do not enforce a prompt-size budget
    - Use `inferenceConfig = {"maxTokens": max_tokens, "temperature": temperature}` with `temperature` defaulting to `0.0`
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9_

- [x] 10. Implement Pipeline orchestration, factory, and public exports
  - [x] 10.1 Write `src/rag_pipeline_reference/pipeline.py`
    - Define `Pipeline` with keyword-only constructor parameters for all six stages; run `_assert_implements` on each (combines `isinstance` on the runtime-checkable Protocol with an `inspect.signature` parameter-name/annotation deep-check) and raise `TypeError` at construction when any stage is missing or mismatched
    - Implement `ingest(paths)` accepting a single path-like or an iterable (reject iterables of length != 1 with a clear `ValueError`), drive Document_Loader → (per-document) Chunker → Embedder → VectorStore, skip documents where the Chunker raises `ValueError` (empty doc), propagate Embedder/VectorStore failures unchanged, and return the integer count of chunks persisted
    - Implement `ask_with_matches(question) -> tuple[Answer, Sequence[ChunkMatch]]` — validate `question` is a non-empty string of stripped length in `[1, 4000]`, invoke Retriever once, invoke Generator once, return both the `Answer` and the retrieved `ChunkMatch` tuple
    - Implement `ask(question) -> Answer` as a thin delegator that calls `ask_with_matches` and discards the match tuple, so the Req 8.2 contract for `ask` is preserved exactly and all validation lives in one place
    - No third-party imports
    - _Requirements: 1.3, 1.6, 8.1, 8.2, 8.3, 8.4, 8.5, 8.6_

  - [x] 10.2 Write `src/rag_pipeline_reference/factory.py`
    - Implement `build_default_pipeline(config: PipelineConfig | None = None) -> Pipeline` wiring `FilesystemDocumentLoader`, `CharacterSlidingChunker`, `BedrockTitanV2Embedder`, `ChromaVectorStore`, `TopKRetriever`, `BedrockClaudeConverseGenerator` using the config values
    - _Requirements: 1.4, 8.7_

  - [x] 10.3 Update `src/rag_pipeline_reference/__init__.py` to export the public API
    - Re-export `Pipeline`, `build_default_pipeline`, `PipelineConfig`, `Answer`, `SourceReference`, `ChunkMatch`, `Document`, `Chunk`, and the Protocols (`DocumentLoader`, `Chunker`, `Embedder`, `VectorStore`, `Retriever`, `Generator`)
    - Do not introduce any new breaking change to symbols that existed before the UI addition: only add to `__all__`, never remove or rename — this preserves any pre-UI importer of the package (Req 10.10)
    - _Requirements: 1.4, 8.7, 10.10, 14.12_

  - [x]* 10.4 Write `tests/unit/test_pipeline.py`
    - Use protocol-conforming in-memory fakes (`FakeEmbedder`, `FakeVectorStore`, etc.) — never mock `boto3`, `chromadb`, or `pypdf`
    - Cover: `_assert_implements` raises `TypeError` at construction when a stage is missing a method or has a mismatched signature; `ingest` normalises a single `Path` and a single-element iterable; mid-batch failure semantics (docs before the failing one stay persisted, the failing doc persists nothing, exception propagates unchanged); `ask` validation for non-string, empty, whitespace-only, 4001-char inputs; `ask_with_matches` returns `(Answer, tuple[ChunkMatch, ...])` and `ask` delegates to it without duplicating validation
    - _Requirements: 1.6, 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 11.1, 11.6_

- [x] 11. Checkpoint — core library passes unit tests
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Implement the `rag-ref` CLI adapter
  - [x] 12.1 Write `src/rag_pipeline_reference/cli/output.py`
    - Helpers to format a successful `ingest` result (documents loaded + chunks persisted) and a successful `ask` result (answer string, optional source-reference section only when `answer.sources` is non-empty)
    - _Requirements: 9.2, 9.3, 9.4, 9.5_

  - [x] 12.2 Write `src/rag_pipeline_reference/cli/main.py`
    - `argparse`-based adapter with top-level options `--persist-dir` (default `./.rag_store`) and `--region`, plus subcommands `ingest <path>` and `ask "<question>"`
    - Build config, call `resolve_region` via the config flow; on `RegionNotResolvedError` print an error to stderr naming both resolution sources and exit 3
    - Construct the pipeline via `build_default_pipeline(config)`; catch `botocore.exceptions.NoCredentialsError` and exit 4 with a README-prerequisites pointer on stderr
    - For `ingest`: reject missing / non-directory / unreadable paths with an error to stderr and exit 2; on zero matching files print a "0 matching files found under <path>" message to stdout and exit 0 without invoking the Embedder or VectorStore
    - For `ask`: print the `Answer.text`, then the source-reference list only when non-empty, and exit 0 on success
    - This module is the only one (besides the package entry points) permitted to import `botocore.exceptions`
    - _Requirements: 2.5, 2.6, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9, 9.10_

  - [ ]* 12.3 Write `tests/unit/test_cli_errors.py`
    - Use `subprocess.run([sys.executable, "-m", "rag_pipeline_reference.cli.main", ...])` with temp dirs
    - Cover: path that does not exist → exit 2 with stderr message; region unset (no `--region`, `AWS_REGION` unset or empty) → exit 3 with stderr message naming both resolution sources
    - The test must complete without AWS credentials; the CLI must fail before `build_default_pipeline` is reached in the region-unset case
    - _Requirements: 9.8, 9.10, 11.1_

- [x] 13. Implement the Streamlit UI adapter
  - [x] 13.1 Finalize `src/rag_pipeline_reference/ui/__init__.py`
    - Keep the module empty apart from a short docstring so the `ui` subpackage is importable without side effects; no symbols re-exported here (the UI consumes the package's top-level public API instead)
    - _Requirements: 10.10, 14.12_

  - [x] 13.2 Write `src/rag_pipeline_reference/ui/app.py`
    - Module-level imports are limited to `streamlit` and the public `rag_pipeline_reference` API (`build_default_pipeline`, `PipelineConfig`, `Answer`, `SourceReference`, `ChunkMatch`); explicitly must NOT import `boto3`, `chromadb`, or `pypdf`
    - Implement `_get_pipeline()` decorated with `@st.cache_resource`, constructing `PipelineConfig(persist_dir=Path(os.environ.get("RAG_PERSIST_DIR", "./.rag_store")), region=os.environ.get("AWS_REGION") or None)` and returning `build_default_pipeline(config)` so a single Pipeline is cached for the Streamlit process
    - Implement `_safe_filename(name)` — reduce to `os.path.basename`, reject empty / dotfile-only names, preserve the original extension so `.txt`/`.pdf` filtering still works after upload; prevent path traversal
    - Implement `_handle_ingest(pipeline, uploaded_files)` — warn-and-return when no files are selected; otherwise open `tempfile.TemporaryDirectory()`, write each upload's bytes into that temp dir via `_safe_filename`, call `pipeline.ingest(Path(tmpdir))` exactly once, render the integer chunk count via `st.success`, and render any exception via `st.exception`; the `with` context guarantees the temp dir is removed on both success and failure paths
    - Implement `_handle_ask(pipeline, question)` — warn-and-return on empty/whitespace question; otherwise call `pipeline.ask_with_matches(question)` exactly once, render the `Answer.text`, render the `SourceReference` list (each entry displaying `source_path` and `chunk_id`) only when non-empty, and render an `st.expander("Retrieved passages")` that iterates the `ChunkMatch` tuple and shows each chunk id, source path, `round(score, 4)`, and full chunk text; on exception render `st.exception` and do NOT render an answer or the panel
    - Implement `main()` — guard `_get_pipeline()` with a top-level `try/except`: on `RegionNotResolvedError` call `st.error("AWS_REGION is not set. See README 'Prerequisites'.")` followed by `st.stop()` (so upload and ask controls never render); on any other construction failure call `st.exception(e)` + `st.stop()`; when construction succeeds, render an `st.file_uploader(type=["txt", "pdf"], accept_multiple_files=True)`, an "Ingest uploaded files" button wired to `_handle_ingest`, an `st.text_input` for the question, and an "Ask" button wired to `_handle_ask`
    - Module must expose `main` as a callable top-level attribute so the unit test in 13.4 can assert it
    - _Requirements: 14.1, 14.2, 14.3, 14.4, 14.5, 14.6, 14.7, 14.8, 14.9, 14.10, 14.11, 14.12, 13.5_

  - [x] 13.3 Write `src/rag_pipeline_reference/ui/launcher.py`
    - Implement `main()` that sets `sys.argv = ["streamlit", "run", str(Path(__file__).parent / "app.py")]` and delegates to `streamlit.web.cli.main()` (wrapping it in `sys.exit(...)`), which starts a Streamlit server bound to `http://localhost:8501` by default
    - Imports limited to `sys`, `pathlib`, and `streamlit.web.cli`
    - This is the entry point backing the `rag-ref-ui` console script declared in task 1.1
    - _Requirements: 10.9, 14.1_

  - [ ]* 13.4 Write `tests/unit/test_ui_app.py`
    - Import `rag_pipeline_reference.ui.app` and assert `callable(getattr(app, "main"))`
    - Monkey-patch `rag_pipeline_reference.ui.app.build_default_pipeline` (and/or the Streamlit cache) to return a stub Pipeline exposing `ingest` and `ask_with_matches` methods with the correct signatures — verify the module can be imported and its entry function referenced without contacting AWS
    - Do NOT call `streamlit.web.cli.main_run`, do NOT call `app.main()` in a way that starts the Streamlit runtime, do NOT start a Streamlit server process
    - Must run to completion without AWS credentials and without Bedrock model access
    - _Requirements: 11.1, 11.8, 14.12_

- [x] 14. Ship the sample corpus
  - [x] 14.1 Populate `sample_docs/`
    - Author 2 or 3 `.txt` files and 2 or 3 `.pdf` files on a single neutral synthetic topic (e.g., the made-up "Meridian Coffee Cooperative" from the design)
    - Include at least one unique fabricated proper noun that the live end-to-end test can assert against as a verbatim substring of length ≥ 3
    - Add `sample_docs/LICENSE-CORPUS.md` making redistribution with the reference implementation explicit under the repository license
    - _Requirements: 2.7, 11.2_

- [x] 15. Implement the live end-to-end test
  - [x]* 15.1 Write `tests/live/test_end_to_end.py`
    - Mark the test with `@pytest.mark.live`; inside the test, call `pytest.skip(...)` when `os.environ.get("RAG_RUN_LIVE_TESTS") != "1"`, with a skip reason naming both the `live` marker and the `RAG_RUN_LIVE_TESTS=1` opt-in
    - When opted in: construct a `PipelineConfig` with `persist_dir = tmp_path / ".rag_store"`, call `build_default_pipeline(config)`, call `pipeline.ingest(Path("sample_docs"))`, then call `pipeline.ask("Who founded the Meridian Coffee Cooperative?")` (or equivalent known-answer question); assert the returned `Answer.sources` has length ≥ 1 and that the `Answer.text` contains at least one predeclared verbatim substring of length ≥ 3 that appears in the sample corpus
    - On missing AWS credentials or disabled Bedrock model access, fail (do not skip) with an error message naming the missing prerequisite (AWS credentials or the specific Bedrock model id that is unavailable)
    - The test exercises `build_default_pipeline`, `Pipeline.ingest`, and `Pipeline.ask` directly (the CLI-driven path); it does NOT drive or depend on the Streamlit UI
    - No Bedrock mocking is used anywhere in this test or its helpers
    - _Requirements: 11.2, 11.3, 11.4, 11.5, 11.6, 11.9_

- [x] 16. Author the README
  - [x] 16.1 Write `README.md` at the project root
    - Include the required level-2 sections in this order: `## Prerequisites` (mentioning the default AWS credential provider chain, the `AWS_REGION` environment variable, and the two Bedrock model ids `amazon.titan-embed-text-v2:0` and `anthropic.claude-sonnet-4-5-20250929-v1:0` verbatim), `## How the stages connect` (walk through Document_Loader, Chunker, Embedder, Vector_Store, Retriever, and Generator in that order, citing each stage's class name and repo-relative file path), `## Swap a stage` (a fenced Python block defining a class implementing one of the stage Protocols and constructing `Pipeline` with it), `## Run the reference` (verbatim `rag-ref ingest` and `rag-ref ask` commands, each followed by a fenced expected-output block for the shipped `sample_docs/`), `## Out of scope` (explicitly naming fine-tuning and model training as excluded), and `## Out of scope: deployment` (whose body contains the literal tokens `Docker`, `AWS Lambda`, `ECS`, `Kubernetes`, and the literal phrase `developer is responsible`)
    - Mention `rag-ref-ui` alongside `rag-ref` in the "Run the reference" section as an optional browser UI, without introducing a Docker/Lambda/ECS/Kubernetes deployment story for it
    - _Requirements: 12.1, 12.2, 12.3, 12.4, 12.5, 12.6, 13.4, 13.5_

- [x] 17. Final checkpoint — full suite passes
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional test sub-tasks and can be skipped for a faster first pass; core implementation tasks (no `*`) are always implemented.
- Every task cites the specific acceptance criteria it satisfies; traceability from tasks back to requirements mirrors the traceability table in `design.md`.
- The design has no dedicated "Correctness Properties" section, so the workflow's PBT-applicability rule means test sub-tasks are unit and integration tests only. The round-trip unit test on the Chunker (task 5.2) verifies the mathematical property from Req 3.8 as an ordinary unit test covering the four input lengths named in Req 11.7.
- No test mocks `boto3` or `chromadb`. Fast tests use protocol-conforming in-memory fakes (Req 11.6); the only test that contacts real Bedrock is `tests/live/test_end_to_end.py`, gated by `-m live` + `RAG_RUN_LIVE_TESTS=1`.
- The Streamlit UI is strictly additive. `src/rag_pipeline_reference/__init__.py` only grows — no existing symbol is renamed or removed — so any pre-UI importer of the package continues to work (Req 10.10).
- Adapters (CLI and Streamlit UI) never import stage classes directly; both share `build_default_pipeline(config)`. The CLI calls `Pipeline.ask`; the UI calls `Pipeline.ask_with_matches` so it can render retrieved passages.
- No deployment artifacts (Docker, AWS Lambda, ECS, Kubernetes, CDK, Terraform, serverless framework) are produced by any task; Req 13.2 and Req 13.5 exclude them.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3", "14.1"] },
    { "id": 1, "tasks": ["2.1", "2.2"] },
    { "id": 2, "tasks": ["2.3", "3.1", "4.1", "5.1", "7.1", "13.1"] },
    { "id": 3, "tasks": ["2.4", "4.2", "5.2", "6.1", "8.1", "9.1", "10.1"] },
    { "id": 4, "tasks": ["10.2", "10.4", "12.1"] },
    { "id": 5, "tasks": ["3.2", "10.3"] },
    { "id": 6, "tasks": ["12.2", "13.2", "15.1"] },
    { "id": 7, "tasks": ["12.3", "13.3", "13.4", "16.1"] }
  ]
}
```
