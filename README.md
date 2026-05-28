# kiro-rag

> **English** | [한국어](README.ko.md)

> A working Retrieval-Augmented Generation (RAG) reference, built end-to-end with [Kiro](https://kiro.dev)'s spec-driven workflow.

This repo is two things at once.

- A **runnable RAG reference** in Python 3.11+ — six stages (load → chunk → embed → store → retrieve → generate) wired behind explicit `typing.Protocol` contracts, with one default per stage (Amazon Bedrock for embeddings + generation, Chroma for the local vector store), a `rag-ref` CLI, and an optional `rag-ref-ui` Streamlit UI.
- A **walkthrough of how Kiro built it** — every requirement, every design decision, and every implementation task is captured under [`.kiro/specs/rag-pipeline-reference/`](.kiro/specs/rag-pipeline-reference). You can read the spec top-to-bottom, then see exactly which file in `src/` it produced.

If you want to build your own RAG (or any other system) the same way, the [Build it yourself with Kiro](#build-it-yourself-with-kiro) guidebook below walks through the workflow we used.

---

## Table of contents

- [What's in the repo](#whats-in-the-repo)
- [The spec-driven story](#the-spec-driven-story)
- [Build it yourself with Kiro](#build-it-yourself-with-kiro)
- [Prerequisites](#prerequisites)
- [How the stages connect](#how-the-stages-connect)
- [Swap a stage](#swap-a-stage)
- [Run the reference](#run-the-reference)
- [Out of scope](#out-of-scope)
- [Out of scope: deployment](#out-of-scope-deployment)

---

## What's in the repo

```
.kiro/specs/rag-pipeline-reference/
  requirements.md     # 14 requirements in EARS format (244 lines)
  design.md           # architecture + data models + per-stage notes (1,079 lines)
  tasks.md            # 17 top-level tasks, traceable to requirements (248 lines)

src/rag_pipeline_reference/
  protocols.py        # 6 typing.Protocol contracts — the stage seams
  models.py           # frozen dataclasses (Document, Chunk, ChunkMatch, Answer, ...)
  config.py           # PipelineConfig + resolve_region helper
  errors.py           # typed exception hierarchy
  pipeline.py         # Pipeline orchestrator with constructor-time signature check
  factory.py          # build_default_pipeline(config) wires the six defaults
  stages/             # one default implementation per Protocol
  cli/                # rag-ref CLI adapter
  ui/                 # rag-ref-ui Streamlit adapter

tests/unit/           # 54 unit tests, run in <2 s, no AWS credentials needed
tests/live/           # one end-to-end test gated by RAG_RUN_LIVE_TESTS=1
sample_docs/          # synthetic Meridian Coffee Cooperative corpus (3 .txt + 2 .pdf)
```

The mandatory bits — `pyproject.toml`, the six default stages, the README sections below — were all driven from the spec.

## The spec-driven story

I started with a single brief and let Kiro drive the rest. The verbatim prompt I dropped into Kiro's chat:

> I want to build a Retrieval-Augmented Generation (RAG) pipeline as a concrete reference implementation. The goal is a clear starting point for developers who want to build a RAG application from scratch.
>
> The pipeline must cover these stages end-to-end:
> 1. Document ingestion
> 2. Chunking
> 3. Embedding
> 4. Vector storage
> 5. Retrieval
> 6. Answer generation
>
> Requirements:
> - Produce working code for each stage and explain how the stages connect.
> - Use a simple document set (a few text files or PDFs) to demonstrate the end-to-end flow.
> - Keep the implementation framework-agnostic where possible. Each stage should be swappable behind a clear interface.
> - Out of scope: fine-tuning and model training. Focus strictly on the RAG pipeline.
>
> Let's create a spec for this feature. Start with requirements. Ask me any clarifying questions (language, embedding provider, vector store, LLM, document set, runtime environment, etc.) before drafting the requirements document.

That single message kicked off Kiro's spec-driven workflow, which produced three artifacts that get written, reviewed, and refined *before any production code*:

1. **[`requirements.md`](.kiro/specs/rag-pipeline-reference/requirements.md)** — 14 requirements in [EARS](https://www.iaria.org/conferences2013/filesICCGI13/Tutorial_Mavin_EARS.pdf) syntax (`THE x SHALL y WHEN z`). Each requirement is broken into numbered, testable acceptance criteria. The `## Glossary` defines every domain term so language stays consistent across all three docs.
2. **[`design.md`](.kiro/specs/rag-pipeline-reference/design.md)** — architecture diagram, module layout, data models with frozen-dataclass field definitions, per-stage class sketches (with retry budgets, error semantics, and exact slicing formulas), Pipeline orchestration, and the import-graph invariant that keeps `boto3` / `chromadb` / `pypdf` out of the seam layer.
3. **[`tasks.md`](.kiro/specs/rag-pipeline-reference/tasks.md)** — 17 top-level tasks broken into 48 leaf tasks. Each task cites the specific acceptance criteria it satisfies (`_Requirements: 4.1, 4.2, 4.3_`) so traceability runs cleanly from code → tasks → requirements.

The spec-driven cycle compounded:

- Ambiguities surfaced *during requirements* instead of mid-implementation. Chroma metadata can't hold `None`, so we agreed on `-1` as the sentinel for `page_count` while writing the design — not while debugging tests.
- The signature deep-check in [`pipeline.py`](src/rag_pipeline_reference/pipeline.py) was specified *before* any stage existed. When [`ChromaVectorStore.query`](src/rag_pipeline_reference/stages/vectorstore_chroma.py) declared `tuple[ChunkMatch, ...]` instead of the Protocol's `Sequence[ChunkMatch]`, construction raised `TypeError` at the first wiring attempt — exactly as Req 1.6 said it should.
- Every stage's retry envelope, error code, and exit-code contract was already written down by the time tasks ran, so each implementation task was a focused 50-200 line edit instead of an open-ended design exercise.

End result: **54 unit tests pass in under two seconds** ([`tests/unit/`](tests/unit)), the live end-to-end test against real Bedrock is gated by an opt-in env var ([`tests/live/test_end_to_end.py`](tests/live/test_end_to_end.py)), and every public symbol cited in the spec is reachable from `import rag_pipeline_reference`.

## Build it yourself with Kiro

This guidebook is the workflow we followed for `rag-pipeline-reference`. It maps to Kiro's [Spec Driven Development](https://kiro.dev/docs/specs/) features and works for any feature, not just RAG.

### Step 0 — Install Kiro and open a workspace

Install [Kiro](https://kiro.dev/downloads/) and open the project directory you want to build in. Kiro's specs live under `.kiro/specs/<feature-name>/` inside that workspace.

### Step 1 — Open a new spec and pick a workflow

In the chat, paste a one-line description of what you want to build. The brief I used for this repo is reproduced verbatim above in [The spec-driven story](#the-spec-driven-story) — it sets the goal (a RAG reference), names the six stages, calls out the swappable-stage requirement, and explicitly asks Kiro to ask clarifying questions before drafting requirements.

Kiro asks two questions up front:

- **Spec type** — *Feature* (new functionality), *Fix a Bug*, or *Quick Plan*. Pick **Feature**.
- **Workflow** — *Requirements first* or *Technical Design first*. Pick **Requirements first** when you have business needs but unclear technical approach (this repo's choice). Pick *Design first* when you already know the architecture and just need to formalize requirements.

Kiro creates `.kiro/specs/<feature-name>/` and starts the requirements phase.

![Kiro's "Let's build" entry — Vibe vs Spec, with the verbatim RAG brief pasted in the input box](docs/images/Screenshot%202026-05-13%20at%2012.25.41%20AM.png)

Before drafting requirements, Kiro runs a sequence of clarifying-question rounds — one per major decision (language, embedding provider, vector store, LLM, corpus shape, interface boundary, evaluation strategy, packaging). Each round offers concrete options with a recommended default:

![Topic 2 of 8 — Embedding provider, with three concrete options and 'Local: sentence-transformers' marked Recommended](docs/images/Screenshot%202026-05-13%20at%2012.32.50%20AM.png)

### Step 2 — Iterate on `requirements.md`

Kiro generates an initial draft from your description. The trick is to **not accept it as-is**. Read every acceptance criterion and ask Kiro to:

- Tighten ambiguous wording (`THE Chunker SHALL split documents` → `THE Chunker SHALL split each Document into Chunk records using a character-count-based sliding window with a chunk_size and chunk_overlap defaulting to 1000 and 150`).
- Add quantitative bounds (`chunk_size` is an integer in `[1, 100000]`).
- Flag inconsistencies (the same term should mean the same thing in every requirement — that's what the `## Glossary` is for).
- Run `Analyze Requirements` from Kiro's spec menu — it surfaces missing details, contradictions, and questions you can answer to harden the spec.

![Split view — `requirements.md` open in the editor on the left, the `Requirements Analysis` panel on the right showing one of nine clarifying questions Kiro raised against Req 1.5](docs/images/Screenshot%202026-05-13%20at%201.05.13%20AM.png)

The signal that requirements are *done*: every acceptance criterion is testable, the glossary is internally consistent, and you can predict roughly which file in `src/` will satisfy each requirement.

![Kiro's review summary at the end of the requirements phase — three next actions are offered: Generate Tech Design, Generate Task List, Analyze Requirements](docs/images/Screenshot%202026-05-13%20at%201.35.33%20AM.png)

### Step 3 — Generate `design.md`

Once requirements stabilise, click **Generate Tech Design** in Kiro's UI. Kiro consumes the requirements and produces:

- An overview + architecture diagram (in our case, ASCII art of the six-stage pipeline).
- A module layout with the import-graph invariant called out explicitly.
- Per-stage class sketches with method signatures, retry policies, and error semantics.
- A traceability table mapping each design decision back to the requirement it serves.

![`design.md` preview — Overview, the three driving constraints, and the start of the high-level ASCII diagram showing the rag-ref CLI calling build_default_pipeline](docs/images/Screenshot%202026-05-13%20at%201.46.38%20AM.png)

Same iteration loop here: read it, ask Kiro to clarify, push back when something doesn't make sense. The design is the contract that tasks will execute against, so this is the cheapest place to fix mistakes.

### Step 4 — Generate `tasks.md`

Click **Generate Task List**. Kiro produces a hierarchical task plan where each leaf task is small enough to execute in one sub-agent invocation. Crucially, every task carries a `_Requirements:` footer linking back to the specific acceptance criteria it satisfies.

![`tasks.md` preview — 'Implementation Plan: RAG Pipeline Reference' opens with the **Run all tasks** button at the top right and the three-phase tab strip showing Task list active](docs/images/Screenshot%202026-05-13%20at%202.58.33%20AM.png)

![Detail view of `tasks.md` — task 1.1 'Author pyproject.toml' lists every concrete sub-bullet (build system, runtime deps, console scripts, pytest markers) and ends with the `Requirements: 10.1, 10.2, ..., 10.9` traceability footer](docs/images/Screenshot%202026-05-13%20at%202.58.44%20AM.png)

Kiro also computes a **task dependency graph** at the bottom of `tasks.md`. That graph drives wave-based parallel execution in the next step — independent tasks (e.g. `models.py` and `errors.py`) run concurrently while dependent tasks (e.g. `pipeline.py`) wait for their prerequisites.

### Step 5 — Run the tasks

In Kiro's chat: **Run all tasks** (or run individual tasks one at a time for tighter review).

![Wave 0 dispatch — Kiro queues 25 tasks, marks four wave-0 tasks (1.1 pyproject.toml, 1.2 package skeleton, 1.3 tests tree, 14.1 sample_docs) as In Progress, and invokes a spec-task-execution subagent for each one in parallel](docs/images/Screenshot%202026-05-13%20at%203.02.39%20AM.png)

For this repo, the run looked like:

```
Wave 0: 1.1 (pyproject.toml), 1.2 (package skeleton), 1.3 (tests tree), 14.1 (sample_docs)
Wave 1: 2.1 (models.py), 2.2 (errors.py)
Wave 2: 2.3 (config.py), 3.1 (protocols.py), 4.1 (loader_fs.py), 5.1 (chunker_char.py),
        7.1 (vectorstore_chroma.py), 13.1 (ui/__init__.py)
Wave 3: 6.1 (embedder), 8.1 (retriever), 9.1 (generator), 10.1 (pipeline.py)
Wave 4: 10.2 (factory.py)
Wave 5: 10.3 (__init__.py public API)
Checkpoint: 11 (run unit tests, fix anything that broke)
Wave 6: 12.1, 12.2 (CLI), 13.2, 13.3 (Streamlit UI), 16.1 (README), 15.1 (live test)
Final checkpoint: 17 (full suite passes — 54 passed in 1.76 s)
```

Each wave dispatched its tasks in parallel as separate sub-agents — Kiro handles the orchestration. When a sub-agent surfaced an issue (e.g. the strict signature check in `pipeline.py` rejected forward-reference annotation strings), the orchestrator flagged it and we fixed the helper rather than papering over the symptom.

![After all 40 mandatory tasks finished, Kiro paused and asked which optional `*`-marked unit tests to run — 'Write all 7' vs 'Write only the core three (3.2 + 5.2 + 10.4)'](docs/images/Screenshot%202026-05-13%20at%2010.50.10%20AM.png)

![Final-checkpoint summary — 54 tests pass in 1.76 s, with the two 'Key fixes made during orchestration' (forward-reference annotations in `_assert_implements`, `ChromaVectorStore.query` return-type alignment) listed inline](docs/images/Screenshot%202026-05-28%20at%201.22.39%20PM.png)

### Step 6 — Iterate

The spec docs aren't read-only after tasks run. We hit two kinds of iteration on this build.

**Mid-spec — adding a Streamlit UI.** While `design.md` was being reviewed, we asked Kiro to also wire up a Streamlit frontend on top of the CLI. Kiro asked clarifying questions, then walked `requirements.md` → `design.md` → `tasks.md` forward together so all three stayed in sync.

![Mid-spec ask — after `design.md` is generated, the user asks Kiro to "also add a simple Streamlit frontend… ask me clarifying questions first," and Kiro replies it will update requirements first, then design, then regenerate tasks](docs/images/Screenshot%202026-05-13%20at%201.54.47%20AM.png)

![Spec-update summary — Requirements gained Req 14 (Streamlit UI) plus 12 acceptance criteria, Design gained an adapter-layer diagram, Tasks gained 13.1–13.4 covering `app.py` / `launcher.py` / `test_ui_app.py`, and the CLI is left untouched](docs/images/Screenshot%202026-05-13%20at%202.31.09%20AM.png)

**Post-implementation — runtime fixes.** When the Streamlit UI later failed at runtime with `ValidationException: ... on-demand throughput isn't supported. Retry your request with the ID or ARN of an inference profile`, we:

1. Improved the error path in [`stages/generator_bedrock.py`](src/rag_pipeline_reference/stages/generator_bedrock.py) so `GenerateError` carries the underlying Bedrock message, not just the code.
2. Added `RAG_GENERATOR_MODEL_ID` and `RAG_EMBEDDER_MODEL_ID` env vars to [`ui/app.py`](src/rag_pipeline_reference/ui/app.py) so users can switch to a cross-region inference profile (`us.anthropic.claude-sonnet-4-5-...`) without editing code.

Both changes were small precisely because the surrounding contracts were already pinned down by the spec.

### Tips that paid off

- **Use the Glossary aggressively.** Every domain noun (`Document`, `Chunk`, `Pipeline`, `Bedrock_Region`) should be defined once and used consistently. Kiro respects it.
- **Keep `*`-marked task sub-items.** Kiro marks optional test tasks with `*`. They take longer but enforce the test strategy from `requirements.md` Section 11. We did the three highest-signal ones (`test_protocols.py`, `test_chunker_char.py`, `test_pipeline.py`) and skipped the rest.
- **Always run the live test against real Bedrock once.** Mocks lie. The opt-in (`RAG_RUN_LIVE_TESTS=1`) keeps it out of CI but available on demand.
- **Read what Kiro writes.** When the orchestrator says "I noticed an issue with X" — listen. The signature-check fix above came from a sub-agent flag, not from a test failure.

---

The rest of this README is the user-facing manual for the reference itself.

## Prerequisites

- Python 3.11 or newer.
- Install from a local clone in editable mode:

  ```bash
  pip install -e ".[dev]"
  ```

- AWS credentials resolvable by the default AWS credential provider chain — `boto3` will pick up environment variables (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN`), the shared credentials file at `~/.aws/credentials`, an active SSO session, or an attached instance/role profile, in that order. No credentials are read from code.
- An AWS region. Set the `AWS_REGION` environment variable (for example `export AWS_REGION=us-west-2`) or pass `--region <name>` on every `rag-ref` invocation. The reference refuses to start when neither is set to a non-empty value.
- Bedrock model access must be enabled **in the chosen region** for both of the following model ids, exactly as written:
  - `amazon.titan-embed-text-v2:0` — used by the default Embedder
  - `anthropic.claude-sonnet-4-5-20250929-v1:0` — used by the default Generator

  Request access from the AWS Bedrock console under *Model access* before running `rag-ref ask`. Note that Claude Sonnet 4.5 only supports invocation through a cross-region inference profile id (e.g. `us.anthropic.claude-sonnet-4-5-20250929-v1:0`); set `RAG_GENERATOR_MODEL_ID` to override the default without code changes.

## How the stages connect

The six stage contracts live in `src/rag_pipeline_reference/protocols.py` as `typing.Protocol` classes. The default `Pipeline` is constructed by `build_default_pipeline(config)` in `src/rag_pipeline_reference/factory.py`, which wires exactly one default implementation per stage:

1. **Document_Loader** — `FilesystemDocumentLoader` in `src/rag_pipeline_reference/stages/loader_fs.py`. Recursively walks a directory (symlinks not followed), selects `.txt` and `.pdf` files case-insensitively, decodes text files as UTF-8 and extracts PDF pages via `pypdf`, and emits one `Document` per file.
2. **Chunker** — `CharacterSlidingChunker` in `src/rag_pipeline_reference/stages/chunker_char.py`. Splits each `Document` into overlapping fixed-size character windows (`chunk_size=1000`, `chunk_overlap=150` by default) and copies parent metadata onto every `Chunk`.
3. **Embedder** — `BedrockTitanV2Embedder` in `src/rag_pipeline_reference/stages/embedder_bedrock.py`. Calls Bedrock `InvokeModel` once per chunk against `amazon.titan-embed-text-v2:0`, returning 1024-dimension vectors; retries throttling errors with jittered exponential backoff.
4. **Vector_Store** — `ChromaVectorStore` in `src/rag_pipeline_reference/stages/vectorstore_chroma.py`. Persists `(chunk_id, vector, text, metadata)` tuples into a local Chroma collection (cosine space) under the configured `persist_dir`; upsert is idempotent and the collection is reused on restart.
5. **Retriever** — `TopKRetriever` in `src/rag_pipeline_reference/stages/retriever_top_k.py`. Embeds the question via `Embedder.embed_query`, asks the Vector_Store for the top `k` matches (default `k=4`), and returns them in the store's order without re-ranking.
6. **Generator** — `BedrockClaudeConverseGenerator` in `src/rag_pipeline_reference/stages/generator_bedrock.py`. Composes a grounded prompt labelled with `[source=... chunk_id=...]` for every retrieved passage, calls the Bedrock `Converse` API against `anthropic.claude-sonnet-4-5-20250929-v1:0`, and returns an `Answer` with one `SourceReference` per input match.

`Pipeline` (`src/rag_pipeline_reference/pipeline.py`) accepts all six stages as keyword-only constructor arguments, verifies each one satisfies its Protocol at construction, and exposes `ingest(paths)`, `ask(question)`, and `ask_with_matches(question)`.

## Swap a stage

Each stage is an independent `typing.Protocol` implementer, so replacing one is a matter of writing a class that matches the Protocol's method signatures and handing it to `Pipeline`. There are two usual ways to do this.

**Option 1 — build every stage yourself.** Construct all six stages (yours plus the five defaults you still want) and pass them to `Pipeline(...)` directly. This is the cleanest form when the swap is non-trivial, because every wiring decision is in one place.

**Option 2 — start from `build_default_pipeline()` and rewire.** Quick when you only want to override a single stage. The default `Pipeline` instance exposes its stages as underscore-prefixed attributes; they are implementation detail, not public API, so this pattern is intentionally small and local:

```python
from typing import Sequence

from rag_pipeline_reference import (
    Chunk,
    Document,
    Pipeline,
    build_default_pipeline,
)


class ParagraphChunker:
    """Alternate Chunker implementation: split on blank lines instead of fixed windows."""

    def split(self, document: Document) -> Sequence[Chunk]:
        ordinal = 0
        chunks: list[Chunk] = []
        for paragraph in document.text.split("\n\n"):
            text = paragraph.strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    id=f"{document.id}:{ordinal:04d}",
                    document_id=document.id,
                    ordinal=ordinal,
                    text=text,
                    source_path=document.source_path,
                    mime_type=document.mime_type,
                    page_count=document.page_count,
                )
            )
            ordinal += 1
        return tuple(chunks)


# Re-wire the default pipeline with only the chunker replaced.
default = build_default_pipeline()
pipeline: Pipeline = Pipeline(
    document_loader=default._loader,
    chunker=ParagraphChunker(),
    embedder=default._embedder,
    vector_store=default._store,
    retriever=default._retriever,
    generator=default._generator,
)
```

`Pipeline`'s constructor deep-checks each stage against its Protocol (method names, parameter names, parameter annotations, return annotation). If `ParagraphChunker.split` drifts from the `Chunker` Protocol — for example by renaming `document` or returning something other than a `Sequence[Chunk]` — construction raises `TypeError` immediately rather than failing later at ingest time.

## Run the reference

Set the region, install the package (`pip install -e ".[dev]"`), then ingest the shipped corpus and ask a question.

```bash
export AWS_REGION=us-west-2
rag-ref ingest sample_docs
```

Expected output (the exact chunk count `N` depends on the shipped corpus length but will be a non-zero integer):

```
Loaded 5 document(s); persisted N chunk(s).
```

```bash
rag-ref ask "Who founded the Meridian Coffee Cooperative?"
```

Expected output (Claude phrasing varies run to run; the source block is printed only when at least one source was retrieved):

```
The Meridian Coffee Cooperative was founded by Ivy Kelani in 2014.

Sources:
  - /.../sample_docs/overview.txt [chunk_id=...]
  - /.../sample_docs/members.txt [chunk_id=...]
```

For a browser-based alternative, launch the optional Streamlit UI. It reuses `build_default_pipeline(config)` and caches a single `Pipeline` instance for the session, so the same Prerequisites apply:

```bash
# Set a cross-region inference profile id for Claude Sonnet 4.5 (required —
# the bare anthropic.claude-sonnet-4-5-... id does not support on-demand throughput).
export RAG_GENERATOR_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
rag-ref-ui
```

This opens `http://localhost:8501` by default, where you can upload `.txt` / `.pdf` files, ingest them, ask a question, and inspect the retrieved passages alongside the answer.

![Streamlit UI first load — 'RAG Pipeline Reference' title, an 'Ingest documents' uploader with a Meridian Coffee history PDF queued, an 'Ingest uploaded files' button, and a 'Ask a question' input below](docs/images/Screenshot%202026-05-28%20at%209.02.17%20PM.png)

> **Note on the sample PDF.** `meridian_history_1965_2024.pdf` under `sample_docs/` is a 68-page synthetic corpus Kiro produced as a separate mini-spec, after we realised the original 4-page `harvest_2024.pdf` was too small to make retrieval differences visible. It packs sixty annual harvest reports (1965–2024) — each year carries different yields, weather, cupping scores, and top-scoring farms — so you can watch the retriever pull the right chunk per question. The generation script (`make_meridian_history_pdf.py`) is checked in with a fixed seed (`19650428`), so reruns are deterministic.

![Streamlit UI answer view — answer block with bolded citation, a 'Sources' list showing four chunk ids from `meridian_history_1965_2024.pdf`, and a 'Retrieved passages' panel exposing chunk_id, source path, and similarity score 0.5454](docs/images/Screenshot%202026-05-28%20at%209.13.52%20PM.png)

## Out of scope

Fine-tuning and model training are explicitly excluded from this reference. The repository ships no training loops, no fine-tuning scripts, and no training dependencies (no `transformers`, `peft`, `trl`, `torch`, `accelerate`, or `sagemaker`). The reference is about assembling RAG around pre-trained managed models on Amazon Bedrock, not about producing new model weights. Evaluation harnesses (Ragas, DeepEval, TruLens, LangSmith) are likewise out of scope; the single live end-to-end test under `tests/live/` is the only correctness check that contacts real Bedrock.

## Out of scope: deployment

This reference ships no deployment artifacts of any kind. There is no Dockerfile, no docker-compose file, no AWS SAM / CloudFormation template, no AWS CDK app, no Terraform module, no Serverless Framework manifest, and no Kubernetes manifest. That means none of Docker, AWS Lambda, ECS, or Kubernetes is wired up for you out of the box, and neither is any container registry, IAM role, networking, observability, or secrets-management story for those runtimes. The developer is responsible for choosing a deployment target, packaging the library accordingly, provisioning the underlying AWS resources, and managing credentials and network egress for the Bedrock runtime at the chosen target. The `rag-ref-ui` Streamlit UI follows the same rule: it is a local developer convenience launched via `rag-ref-ui`, not a hosted web service.

## License

MIT. See [`pyproject.toml`](pyproject.toml) for the canonical declaration; the shipped sample corpus is also released under MIT per [`sample_docs/LICENSE-CORPUS.md`](sample_docs/LICENSE-CORPUS.md).
