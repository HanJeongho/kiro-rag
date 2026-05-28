# Requirements Document

## Introduction

This feature delivers a concrete, from-scratch Retrieval-Augmented Generation (RAG) reference implementation that developers can clone, run, read, and adapt. The reference covers six stages end-to-end: document ingestion, chunking, embedding, vector storage, retrieval, and answer generation. Each stage sits behind a Python Protocol so any single implementation can be swapped, and the reference ships exactly one working default per stage.

The default stack targets Amazon Bedrock for both embeddings (Titan Text Embeddings V2) and answer generation (Claude Sonnet 4.5), with Chroma as the local persistent vector store. The reference is delivered as an installable Python package with a CLI that ingests a small synthetic document set and answers questions against it. A browser-based Streamlit user interface ships alongside the CLI so developers can upload documents, ask questions, and inspect retrieved passages without leaving the browser.

Fine-tuning and model training are explicitly out of scope.

## Glossary

- **Reference_Implementation**: The Python package and CLI produced by this feature, comprising all stages, interfaces, default implementations, sample corpus, tests, and documentation.
- **Pipeline**: The Python orchestration class that wires the six stages together and exposes `ingest(paths)` and `ask(question)` entry points.
- **Document_Loader**: The stage that reads source files (`.txt`, `.pdf`) from a filesystem path and emits `Document` records containing extracted text and source metadata. Implements the `DocumentLoader` Protocol. The default implementation uses `pypdf` for PDF text extraction.
- **Chunker**: The stage that splits a `Document` into fixed-size, optionally overlapping `Chunk` records. Implements the `Chunker` Protocol.
- **Embedder**: The stage that converts `Chunk` text into fixed-dimension numeric vectors. The default implementation calls the Amazon Bedrock Titan Text Embeddings V2 model (`amazon.titan-embed-text-v2:0`). Implements the `Embedder` Protocol.
- **Vector_Store**: The stage that persists `(chunk_id, vector, text, metadata)` tuples and performs top-k similarity search. The default implementation is Chroma running in persistent client mode against a local directory. Implements the `VectorStore` Protocol.
- **Retriever**: The stage that embeds an incoming question and queries the `Vector_Store` for the top-k most similar chunks. Implements the `Retriever` Protocol.
- **Generator**: The stage that composes retrieved chunks into a grounded prompt and invokes the answer LLM. The default implementation calls the Amazon Bedrock Converse API with Claude Sonnet 4.5 (`anthropic.claude-sonnet-4-5-20250929-v1:0`). Implements the `Generator` Protocol.
- **CLI**: The command-line entry point exposed by the package (`rag-ref ingest` and `rag-ref ask`).
- **Document**: A data record carrying a source path, raw extracted text, and metadata (filename, mime type, page count for PDFs).
- **Chunk**: A data record carrying a stable chunk id, parent document id, ordinal index, text, and metadata inherited from its `Document`.
- **Sample_Corpus**: The shipped set of 2–3 `.pdf` files and 2–3 `.txt` files authored for this reference on a single neutral synthetic topic, stored under `sample_docs/`.
- **EARS**: The Easy Approach to Requirements Syntax used throughout this document.
- **Bedrock_Region**: The AWS region string (e.g., `us-west-2`) the default `Embedder` and default `Generator` use to construct the Bedrock Runtime client. Sourced from an explicit configuration value or the `AWS_REGION` environment variable.
- **Streamlit_UI**: The browser-based user interface delivered by this feature, rendered by the Streamlit framework against a single cached `Pipeline` instance.
- **UI_App_Module**: The Python module that defines the Streamlit app (suggested location: `src/rag_pipeline_reference/ui/app.py`).
- **UI_Entry_Point**: The `rag-ref-ui` console script that launches the Streamlit app against the UI_App_Module.

## Requirements

### Requirement 1: Pluggable Stage Interfaces

**User Story:** As a developer studying the reference, I want each RAG stage exposed behind an explicit Python Protocol, so that I can replace any single stage without modifying the others.

#### Acceptance Criteria

1. THE Reference_Implementation SHALL define exactly six stage contracts as `typing.Protocol` subclasses named `DocumentLoader`, `Chunker`, `Embedder`, `VectorStore`, `Retriever`, and `Generator`.
2. THE Protocols module SHALL import only from the Python standard library and internal type definitions within the Reference_Implementation package, and SHALL NOT import `boto3`, `chromadb`, or any other third-party vendor SDK.
3. THE Pipeline constructor SHALL declare all six stage dependencies as constructor parameters typed to the Protocols defined in criterion 1, and the constructor signature SHALL NOT reference any concrete default implementation class.
4. THE Reference_Implementation SHALL ship exactly one default implementation class per Protocol, totaling six default implementation classes, each importable from the Reference_Implementation package.
5. WHEN a developer replaces a single stage with an alternative implementation whose public methods match the corresponding Protocol method signatures (name, parameter names, parameter types, and return type), THE Reference_Implementation SHALL execute the full `rag-ref` CLI flow end-to-end without modification to the Protocols module, the five default implementation modules other than the one being replaced, the Pipeline module, or the CLI entry-point module.
6. IF an alternative stage implementation does not match the corresponding Protocol method signatures, THEN THE Reference_Implementation SHALL raise an observable error at Pipeline construction or at first invocation of the mismatched method, and SHALL NOT silently fall back to a default implementation.

### Requirement 2: Document Ingestion

**User Story:** As a developer, I want the reference to load a small mixed corpus of `.txt` and `.pdf` files from a local directory, so that I can see how raw sources become structured records.

#### Acceptance Criteria

1. WHEN the Document_Loader is invoked with a directory path, THE Document_Loader SHALL recursively traverse the directory without following symbolic links and SHALL select files whose extension is `.txt` or `.pdf` using case-insensitive matching.
2. WHEN the Document_Loader processes a selected `.txt` file, THE Document_Loader SHALL decode the file contents as UTF-8 and emit exactly one `Document` record containing the raw decoded text, the absolute source path, and a mime type of `text/plain`.
3. WHEN the Document_Loader processes a selected `.pdf` file, THE Document_Loader SHALL extract text from every page in ascending page order, join the per-page text using a single `\n` separator, and emit exactly one `Document` record containing the concatenated text, the absolute source path, a mime type of `application/pdf`, and the total page count.
4. IF decoding or parsing of an individual file fails, THEN THE Document_Loader SHALL log the absolute source path and the underlying error message, SHALL NOT terminate ingestion, and SHALL continue processing the remaining files.
5. IF the supplied directory path does not exist, is not a directory, or is not readable by the current process, THEN THE CLI SHALL exit with a non-zero status code and SHALL print a message naming the offending path and the failure reason.
6. IF recursive traversal of the supplied directory yields zero files whose extension matches `.txt` or `.pdf`, THEN THE CLI SHALL exit with exit code 0, SHALL print a message naming the directory path and stating that zero matching files were found, and THE Pipeline SHALL NOT invoke the Embedder or the Vector_Store.
7. THE Sample_Corpus SHALL contain 2 or 3 `.pdf` files and 2 or 3 `.txt` files authored on a single neutral synthetic topic and licensed for redistribution with the Reference_Implementation.

### Requirement 3: Chunking

**User Story:** As a developer, I want documents split into overlapping fixed-size chunks, so that retrieval returns passages of a size the answer LLM can ground against.

#### Acceptance Criteria

1. THE Chunker SHALL split each `Document` into `Chunk` records using a character-count-based sliding window.
2. THE Chunker SHALL expose `chunk_size` and `chunk_overlap` as constructor parameters where `chunk_size` is an integer in the closed interval [1, 100000] defaulting to 1000 and `chunk_overlap` is an integer in the closed interval [0, 99999] defaulting to 150.
3. IF `chunk_overlap` is greater than or equal to `chunk_size` at construction, THEN THE Chunker SHALL raise a `ValueError` whose message names both parameter names and the received values.
4. IF `chunk_size` or `chunk_overlap` is not an integer, or `chunk_size` is less than 1, or `chunk_overlap` is less than 0 at construction, THEN THE Chunker SHALL raise a `ValueError` whose message names the offending parameter and the received value.
5. THE Chunker SHALL assign each `Chunk` a stable id formed from the parent document id and a zero-based ordinal index, and SHALL produce the same ids in the same order when re-chunking the same `Document` with the same `chunk_size` and `chunk_overlap`.
6. THE Chunker SHALL copy the parent `Document` metadata (source path, mime type, and page count when present) onto every emitted `Chunk`.
7. WHEN the Chunker processes a `Document` of text length N, THE Chunker SHALL emit chunks whose texts are the substrings `T[i*(chunk_size - chunk_overlap) : min(i*(chunk_size - chunk_overlap) + chunk_size, N)]` for each non-negative integer `i` in the range `[0, ceil((N - chunk_overlap) / (chunk_size - chunk_overlap)))`.
8. WHEN every emitted `Chunk` except the last has its trailing `chunk_overlap` characters removed and the resulting strings are concatenated in ascending ordinal order with the last chunk's text appended unchanged, THE resulting string SHALL be byte-for-byte equal to the original `Document` text.
9. WHERE a `Document` has a text length L satisfying `0 < L <= chunk_size`, THE Chunker SHALL emit exactly one `Chunk` with ordinal index 0 containing the full document text.
10. IF a `Document` contains zero characters after loading, THEN THE Chunker SHALL raise a `ValueError` whose message names the document source path and SHALL emit no chunks for that document.

### Requirement 4: Embedding via Amazon Bedrock

**User Story:** As a developer, I want chunk text converted to vectors using Amazon Bedrock Titan Text Embeddings V2, so that the reference demonstrates a production-grade managed embedding path.

#### Acceptance Criteria

1. THE default Embedder SHALL invoke the Amazon Bedrock Runtime `InvokeModel` API with model id `amazon.titan-embed-text-v2:0`.
2. THE default Embedder SHALL produce a 1024-dimension embedding for every input `Chunk`.
3. THE default Embedder SHALL construct its Bedrock Runtime client using an AWS region resolved from an explicit configuration value, falling back to the `AWS_REGION` environment variable when the explicit value is not provided.
4. IF neither the explicit region configuration value nor the `AWS_REGION` environment variable is set to a non-empty value at construction time, THEN THE default Embedder SHALL raise an exception at construction whose message names both resolution sources.
5. WHEN the default Embedder receives a batch of N `Chunk` records with N >= 1, THE default Embedder SHALL perform exactly N `InvokeModel` calls, one per chunk, and return a list of N embeddings in the same order as the input batch.
6. WHEN the default Embedder receives an empty list of `Chunk` records, THE default Embedder SHALL return an empty list without invoking `InvokeModel`.
7. IF an `InvokeModel` call fails with a throttling error, THEN THE default Embedder SHALL retry the call up to 3 additional times (4 attempts total) using exponential backoff with jitter starting at 1 second and with each backoff delay capped at 30 seconds, before surfacing the error.
8. IF the throttling retry budget in criterion 7 is exhausted without a successful response, THEN THE default Embedder SHALL raise an exception whose message includes the source chunk id and the underlying Bedrock error code, and the enclosing batch call SHALL return no partial results.
9. IF an `InvokeModel` call fails with a non-throttling error, THEN THE default Embedder SHALL raise an exception whose message includes the source chunk id and the underlying Bedrock error code without retrying, and the enclosing batch call SHALL return no partial results.

### Requirement 5: Vector Storage with Chroma

**User Story:** As a developer, I want embeddings persisted to a local Chroma collection, so that I can rerun queries without re-embedding the corpus on every invocation.

#### Acceptance Criteria

1. THE default Vector_Store SHALL use the Chroma persistent client and write its data under a configured on-disk directory path.
2. THE default Vector_Store SHALL upsert `(chunk_id, vector, text, metadata)` tuples into a single Chroma collection whose name is a configuration value.
3. WHEN `upsert` is invoked twice with the same `chunk_id`, THE default Vector_Store SHALL retain exactly one record for that `chunk_id` whose vector, text, and metadata reflect the most recent call (idempotence).
4. WHEN `query(vector, k)` is invoked with integer `k >= 1`, THE default Vector_Store SHALL return exactly `min(k, N)` records, where `N` is the current number of records in the collection, sorted by strictly descending cosine similarity, each record carrying its chunk id, text, metadata, and similarity score.
5. THE default Vector_Store SHALL configure the collection's distance function so that the score returned from `query` is a cosine similarity in the closed interval [−1.0, 1.0].
6. WHILE the persistent directory exists and contains a previously written collection with the configured name, THE default Vector_Store SHALL reuse that collection on startup without re-embedding existing records.
7. IF `query(vector, k)` is invoked with `k = 0`, THEN THE default Vector_Store SHALL return an empty result list without raising an error and without mutating the collection.
8. WHEN the default Vector_Store is initialized against a configured persistent directory that does not yet exist, THE default Vector_Store SHALL create the directory and initialize an empty collection with the configured name before accepting any `upsert` or `query` call.

### Requirement 6: Retrieval

**User Story:** As a developer, I want a question embedded and matched against the stored vectors, so that the pipeline returns the passages most relevant to the question.

#### Acceptance Criteria

1. WHEN the Retriever receives a question string containing at least one non-whitespace character, THE Retriever SHALL invoke the configured Embedder on that question to produce a single query vector.
2. WHEN the Retriever receives a question string containing at least one non-whitespace character, THE Retriever SHALL invoke the configured Vector_Store's `query` method exactly once with the query vector and the configured `top_k` value.
3. THE Retriever SHALL expose a `top_k` constructor parameter defaulting to 4, where `top_k` must be a positive integer (>= 1).
4. WHEN the Vector_Store returns results, THE Retriever SHALL return the retrieved chunks in the order produced by the Vector_Store without re-ranking, reordering, filtering, or deduplication.
5. IF the Vector_Store returns zero results for a given question, THEN THE Retriever SHALL return an empty list without raising an exception.
6. IF the question string is empty or contains only whitespace characters, THEN THE Retriever SHALL raise a validation error and SHALL NOT invoke the Embedder or the Vector_Store.
7. IF `top_k` supplied at construction is not a positive integer (for example 0, negative, or non-integer), THEN THE Retriever SHALL raise a validation error at construction.

### Requirement 7: Answer Generation via Amazon Bedrock Claude

**User Story:** As a developer, I want retrieved passages turned into a grounded answer by Claude Sonnet 4.5, so that I can observe the full RAG loop end-to-end.

#### Acceptance Criteria

1. WHEN the default Generator is invoked with a non-empty list of chunks and a question string, THE default Generator SHALL invoke the Bedrock Runtime `Converse` API using model id `anthropic.claude-sonnet-4-5-20250929-v1:0`.
2. THE default Generator SHALL expose the Bedrock model id as a configuration value such that a cross-region inference profile id (for example `us.anthropic.claude-sonnet-4-5-20250929-v1:0`) is selectable without code changes.
3. WHEN composing the prompt for the `Converse` call, THE default Generator SHALL include the user question and the text of every supplied `Chunk`, and SHALL label every retrieved passage with its source path and chunk id such that both labels are observable in the rendered prompt text.
4. WHEN invoking the `Converse` API, THE default Generator SHALL pass a system instruction via the Converse `system` parameter directing the model to answer only from the supplied passages and to state when the passages do not contain the answer.
5. WHEN the `Converse` call returns a successful response, THE default Generator SHALL return an answer object containing (a) the generated answer string and (b) a list of source references with exactly one entry per chunk placed in the prompt, where each entry carries the source path and chunk id of that chunk.
6. IF the list of chunks passed to the Generator is empty, THEN THE default Generator SHALL return an answer object whose answer string states that no relevant passages were found and whose source reference list is empty, without invoking Bedrock.
7. IF a `Converse` call fails with a throttling error, THEN THE default Generator SHALL retry the call up to 3 additional times (4 attempts total) using exponential backoff with jitter starting at 1 second with each backoff delay capped at 30 seconds, and after all 4 attempts fail SHALL raise an exception whose message includes the underlying Bedrock error code.
8. IF a `Converse` call fails with a non-throttling error (including validation, access-denied, model-unavailable, network/timeout, or any other non-throttling category), THEN THE default Generator SHALL raise an exception whose message includes the underlying Bedrock error code without retrying.
9. THE default Generator SHALL NOT enforce a prompt-size budget, as bounding prompt size is the responsibility of the Retriever's `top_k` configuration.

### Requirement 8: Pipeline Orchestration

**User Story:** As a developer, I want a single `Pipeline` class that wires the six stages together, so that I can read one file and understand how the pieces connect.

#### Acceptance Criteria

1. WHEN `ingest(paths)` is invoked on the Pipeline, THE Pipeline SHALL accept either a single path-like value or an iterable of path-like values, normalize the input internally, drive Document_Loader, Chunker, Embedder, and Vector_Store in that order, and return the integer count of chunks persisted during this call.
2. WHEN `ask(question)` is invoked on the Pipeline, THE Pipeline SHALL validate that `question` is a string whose length after stripping surrounding whitespace is within [1, 4000] before driving the Retriever and Generator, and SHALL return the Generator's answer object.
3. IF `ingest` fails mid-batch because the Embedder or Vector_Store raises an exception, THEN THE Pipeline SHALL propagate the original exception unchanged, SHALL NOT retry, SHALL leave already-persisted chunks from prior successful batches in the Vector_Store, and SHALL NOT persist any chunks from the failing batch.
4. IF `ask` validation fails because `question` is not a string, has length 0 after stripping surrounding whitespace, or has length greater than 4000, THEN THE Pipeline SHALL raise a validation error and SHALL NOT invoke the Retriever or Generator.
5. IF the Retriever or Generator raises an exception during `ask`, THEN THE Pipeline SHALL propagate the original exception unchanged and SHALL NOT return a partial answer object.
6. WHEN the Pipeline constructor is invoked, THE Pipeline SHALL accept all six stage instances as constructor parameters, and IF any stage is missing or does not satisfy the Protocols defined in Requirement 1 based on a method-signature check, THEN THE Pipeline SHALL raise a type error at construction.
7. WHEN `build_default_pipeline(config)` is invoked, THE Reference_Implementation SHALL construct the Pipeline with the six default stage implementations wired together and return the Pipeline instance.

### Requirement 9: Command-Line Interface

**User Story:** As a developer trying the reference for the first time, I want a small CLI that ingests a folder and answers questions, so that I can validate the full loop from a terminal.

#### Acceptance Criteria

1. THE CLI SHALL be installed as a console entry point named `rag-ref` when the package is installed.
2. WHEN the CLI is invoked as `rag-ref ingest <path>`, THE CLI SHALL construct the default Pipeline, call `ingest` with the supplied path, print the number of documents loaded and the number of chunks persisted to standard output, and exit with status code 0 on success.
3. WHEN the CLI is invoked as `rag-ref ask "<question>"`, THE CLI SHALL construct the default Pipeline, call `ask` with the supplied question, print the answer string to standard output, and exit with status code 0 on success.
4. WHERE the answer object returned by `ask` carries a non-empty source reference list, THE CLI SHALL print the source references to standard output after the answer string.
5. WHERE the answer object returned by `ask` carries an empty source reference list, THE CLI SHALL NOT print a source reference section.
6. THE CLI SHALL accept a `--persist-dir` option that overrides the on-disk directory used by the default Vector_Store, defaulting to `./.rag_store`.
7. THE CLI SHALL accept a `--region` option that overrides the AWS region used by the default Embedder and default Generator, and THE CLI SHALL treat the `AWS_REGION` environment variable as the default only when it is set to a non-empty value.
8. IF neither `--region` nor a non-empty `AWS_REGION` environment variable is provided, THEN THE CLI SHALL print an error message to standard error naming both resolution sources and SHALL exit with a non-zero status code in the range [1, 125].
9. IF a required AWS credential is missing at invocation time, THEN THE CLI SHALL print an error message to standard error pointing the user to the README prerequisites section and SHALL exit with a non-zero status code in the range [1, 125].
10. IF the path supplied to `ingest` does not exist, is not a directory, or is not readable by the current process, THEN THE CLI SHALL print an error message to standard error naming the offending path and the failure reason and SHALL exit with a non-zero status code in the range [1, 125].

### Requirement 10: Packaging and Installation

**User Story:** As a developer, I want the reference delivered as an installable Python package, so that I can install it with standard tooling and import its classes into my own code.

#### Acceptance Criteria

1. THE Reference_Implementation SHALL declare its build configuration in a `pyproject.toml` file at the project root.
2. THE Reference_Implementation SHALL declare a minimum Python version of 3.11 in `pyproject.toml`.
3. THE Reference_Implementation SHALL declare the distribution name `rag-pipeline-reference` and the top-level import package name `rag_pipeline_reference` in `pyproject.toml`.
4. THE Reference_Implementation SHALL be installable via `pip install -e .` from a local clone.
5. THE Reference_Implementation SHALL use the `src/` package layout, with the importable package located at `src/rag_pipeline_reference/`.
6. THE Reference_Implementation SHALL declare `boto3 >= 1.34`, `chromadb >= 0.5`, and `pypdf >= 4.0` as runtime dependencies in `pyproject.toml`.
7. THE Reference_Implementation SHALL declare `pytest >= 8.0` as a development dependency in `pyproject.toml` under `[project.optional-dependencies]` with key `dev`.
8. THE Reference_Implementation SHALL declare `streamlit >= 1.37` as a runtime dependency in `pyproject.toml`.
9. THE Reference_Implementation SHALL declare a second console script named `rag-ref-ui` in `pyproject.toml` whose behavior, when invoked, is to launch a Streamlit server running the UI_App_Module (implementers may wrap this in a small Python launcher that invokes `streamlit.web.cli.main_run` with the module path; the requirement constrains behavior, not the specific implementation mechanism).
10. THE top-level package exports of `rag_pipeline_reference` SHALL remain unchanged by the addition of the UI_App_Module, so that adding the UI module SHALL NOT break any importer that depends on the pre-UI public API surface of the package.

### Requirement 11: Testing Strategy

**User Story:** As a developer, I want fast unit tests for the non-Bedrock stages and a live end-to-end test against real Bedrock, so that I can trust the reference without maintaining a mocking layer.

#### Acceptance Criteria

1. THE Reference_Implementation SHALL include a unit test suite covering Document_Loader, Chunker, and Pipeline orchestration that completes in aggregate in under 10 seconds on a baseline developer laptop (2 CPU cores, 8 GB RAM) and SHALL run to completion without AWS credentials or Bedrock model access.
2. THE Reference_Implementation SHALL include a live end-to-end test that invokes `build_default_pipeline`, executes `ingest` on the Sample_Corpus, executes `ask` with a predefined question whose answer appears in the Sample_Corpus, and asserts that (a) the Generator's source reference list contains at least one entry and (b) the answer string contains at least one substring of length greater than or equal to 3 characters that appears verbatim in the Sample_Corpus.
3. THE live end-to-end test SHALL be runnable via `pytest`, SHALL be marked with the `pytest` marker `live`, and SHALL execute only when the `live` marker is selected AND the environment variable `RAG_RUN_LIVE_TESTS` equals `1`.
4. WHEN `RAG_RUN_LIVE_TESTS` is not set to `1` or the `live` marker is not selected, THE live end-to-end test SHALL be skipped rather than failed, with a skip reason naming the opt-in requirement (the `live` marker and `RAG_RUN_LIVE_TESTS=1`).
5. IF the live end-to-end test is opted in per criterion 3 but AWS credentials are missing or Bedrock model access for `amazon.titan-embed-text-v2:0` or `anthropic.claude-sonnet-4-5-20250929-v1:0` is not enabled, THEN THE test SHALL fail with an error message naming the missing prerequisite (AWS credentials or the specific Bedrock model identifier).
6. THE Reference_Implementation SHALL NOT include mocks or stubs for the Bedrock Runtime client in its test suite.
7. THE Chunker unit tests SHALL include a case verifying the round-trip property from Requirement 3.8 for inputs of length (a) less than `chunk_size`, (b) equal to `chunk_size`, (c) equal to `2 * chunk_size - 1`, and (d) equal to `3 * chunk_size - 1`.
8. THE unit test suite SHALL include at least one test for the UI_App_Module that imports the module and asserts the module exposes a callable top-level entry function named `main` (or equivalent documented entry function), AND the test SHALL run to completion without AWS credentials, without Bedrock model access, and without starting a Streamlit server process (for example by monkey-patching `build_default_pipeline` to return a fake Pipeline and by not calling any function that starts the Streamlit runtime).
9. THE live end-to-end test described in criteria 11.2 through 11.5 SHALL remain a CLI-driven test that exercises `build_default_pipeline`, `ingest`, and `ask` directly, and SHALL NOT be modified to drive or depend on the Streamlit_UI.

### Requirement 12: Documentation

**User Story:** As a first-time reader of the reference, I want a README that tells me how the stages connect and what I need to run it, so that I can make sense of the code without guessing.

#### Acceptance Criteria

1. THE Reference_Implementation SHALL ship a file named `README.md` at the project root.
2. THE `README.md` SHALL contain a level-2 heading with the exact text `## Prerequisites`, AND the section body SHALL name the default AWS credential provider chain, the `AWS_REGION` environment variable, and the two Bedrock model ids `amazon.titan-embed-text-v2:0` and `anthropic.claude-sonnet-4-5-20250929-v1:0` verbatim.
3. THE `README.md` SHALL contain a level-2 heading with the exact text `## How the stages connect`, AND the section body SHALL walk through Document_Loader, Chunker, Embedder, Vector_Store, Retriever, and Generator in that order and SHALL cite, for each stage, a Python class name and a repo-relative file path.
4. THE `README.md` SHALL contain a level-2 heading with the exact text `## Swap a stage`, AND the section body SHALL include a fenced python code block that defines a class implementing one of the stage Protocols and constructs `Pipeline` passing that class.
5. THE `README.md` SHALL contain a level-2 heading with the exact text `## Run the reference`, AND the section body SHALL include at least one verbatim `rag-ref ingest` command and one verbatim `rag-ref ask` command, each followed by a fenced code block showing expected output for the shipped Sample_Corpus.
6. THE `README.md` SHALL contain a level-2 heading with the exact text `## Out of scope`, AND the section body SHALL explicitly name fine-tuning and model training as excluded.

### Requirement 13: Scope Boundaries

**User Story:** As a stakeholder, I want the reference to stay focused on the six canonical RAG stages, so that the code remains a teachable starting point rather than a production platform.

#### Acceptance Criteria

1. THE Reference_Implementation SHALL NOT contain, at any directory depth, any Python source file whose basename matches `train*.py` or `finetune*.py` (case-insensitive), any Python source file that imports `transformers.Trainer`, `peft`, `trl`, `torch.optim`, or `sagemaker.huggingface`, or any `pyproject.toml` dependency entry naming `transformers`, `peft`, `trl`, `torch`, `accelerate`, or `sagemaker`, so that fine-tuning and model-training code are absent by repository-grep verification.
2. THE Reference_Implementation SHALL NOT contain, at any directory depth, any of the following deployment artifacts identifiable by file listing or grep: a file whose basename is `Dockerfile`, matches `Dockerfile.*`, matches `*.Dockerfile`, or matches `docker-compose*.yml`/`docker-compose*.yaml`; a file whose basename is `template.yaml` or `template.yml` that contains the string `AWS::Serverless`; a file whose basename is `cdk.json` or any Python source file that imports `aws_cdk`; a file whose basename is `serverless.yml` or `serverless.yaml`; any file whose extension is `.tf` or `.tfvars`; or any Python source file that defines a top-level function with signature `lambda_handler(event, context)`.
3. THE Reference_Implementation SHALL NOT contain, at any directory depth, a directory whose basename is `evals`, `evaluation`, or `benchmarks`; any Python source file whose basename matches `eval_*.py`, `*_eval.py`, or `benchmark_*.py`; or any `pyproject.toml` dependency entry naming `ragas`, `deepeval`, `trulens-eval`, or `langsmith`, with the sole exception that the single end-to-end test described in Requirement 11.2 is permitted under its existing test module path.
4. THE `README.md` SHALL contain exactly one top-level section whose heading matches the regex `^##\s+Out of scope:\s+deployment\b` on a single line, and the body of that section (the lines between this heading and the next `^##\s` heading or end-of-file) SHALL contain each of the literal tokens `Docker`, `AWS Lambda`, `ECS`, `Kubernetes`, and the literal phrase `developer is responsible`.
5. THE Streamlit_UI SHALL be in scope for this feature AND SHALL NOT add authentication, multi-user session isolation, persistent upload storage beyond the scoped temporary directory described in Requirement 14, or any deployment manifest (including but not limited to Docker, Kubernetes, ECS, AWS Lambda, or CDK artifacts), so that the deployment exclusions in criteria 13.2 and 13.4 continue to apply unchanged to the UI.

### Requirement 14: Streamlit User Interface

**User Story:** As a developer trying the reference, I want a browser-based Streamlit UI that lets me upload documents, ask questions, and inspect retrieved passages, so that I can explore the pipeline without using the terminal.

#### Acceptance Criteria

1. THE Streamlit_UI SHALL be launched via the `rag-ref-ui` console script AND SHALL open in a web browser at `http://localhost:8501` by default.
2. WHEN the Streamlit_UI starts, THE Streamlit_UI SHALL construct exactly one default `Pipeline` via `build_default_pipeline(config)` using configuration resolved from environment variables (`AWS_REGION` for region, and an optional `RAG_PERSIST_DIR` falling back to `./.rag_store` for the persistent directory), AND THE Streamlit_UI SHALL cache that Pipeline for the Streamlit session using `st.cache_resource` so that no subsequent user interaction rebuilds the Pipeline.
3. IF region resolution fails at startup because neither the `AWS_REGION` environment variable nor any equivalent explicit configuration value is set to a non-empty value, THEN THE Streamlit_UI SHALL render an error message naming `AWS_REGION` AND SHALL NOT render the ask control or the upload control.
4. IF required AWS credentials are missing at the first Bedrock call, THEN THE Streamlit_UI SHALL render the underlying Bedrock error code and a pointer to the README `## Prerequisites` section.
5. THE Streamlit_UI SHALL expose a file uploader that accepts only files whose extension is `.txt` or `.pdf` using case-insensitive matching AND that supports selecting multiple files at once.
6. WHEN the user activates an "Ingest uploaded files" control with at least one file selected in the uploader, THE Streamlit_UI SHALL write the uploaded bytes into a freshly created temporary directory, invoke `Pipeline.ingest(<temp_dir>)` exactly once, render the integer count of chunks persisted returned by `Pipeline.ingest`, AND delete the temporary directory after ingestion completes or fails.
7. IF `Pipeline.ingest` raises an exception during UI-initiated ingestion, THEN THE Streamlit_UI SHALL render the exception class name and message, SHALL delete the temporary directory, AND SHALL NOT persist any partial state beyond what the Pipeline itself persisted before the exception was raised.
8. THE Streamlit_UI SHALL expose a single-line text input for the user's question AND an "Ask" control that submits the text.
9. WHEN the user submits a non-empty question via the "Ask" control, THE Streamlit_UI SHALL invoke `Pipeline.ask_with_matches(question)` exactly once to obtain a `(Answer, Sequence[ChunkMatch])` tuple, AND SHALL render from the `Answer` half of that tuple (a) its `text` attribute and (b) the list of `SourceReference` entries from its `sources` attribute, where each entry SHALL display its `source_path` and its `chunk_id`.
10. THE Streamlit_UI SHALL render a collapsible panel (for example a `st.expander`) labeled `Retrieved passages` that, after each successful `ask_with_matches` call, SHALL render for each `ChunkMatch` in the second half of the returned tuple: the chunk id, the source path, the cosine similarity score rounded to 4 decimal places, and the full chunk text.
11. IF `Pipeline.ask_with_matches` raises an exception, THEN THE Streamlit_UI SHALL render the exception class name and message AND SHALL NOT render an answer or a `Retrieved passages` panel for that submission.
12. THE UI_App_Module (located at `src/rag_pipeline_reference/ui/app.py`) SHALL depend only on `streamlit`, the public Pipeline API (`build_default_pipeline`, `PipelineConfig`), and the public data models (`Answer`, `SourceReference`, `ChunkMatch`) from the `rag_pipeline_reference` package, AND SHALL NOT import `boto3`, `chromadb`, or `pypdf` directly.
