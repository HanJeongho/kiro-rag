# kiro-rag (한국어)

> [English](README.md) | **한국어**

> [Kiro](https://kiro.dev)의 스펙(Spec) 기반 워크플로로 처음부터 끝까지 만든, 실제로 동작하는 RAG(Retrieval-Augmented Generation) 레퍼런스 구현체.

이 저장소에는 두 가지가 함께 들어 있습니다.

- **바로 돌려볼 수 있는 RAG 레퍼런스 코드** (Python 3.11 이상) — 6개 스테이지(load → chunk → embed → store → retrieve → generate)를 명시적인 `typing.Protocol` 계약 뒤에 두고, 스테이지마다 기본 구현 하나씩(임베딩·생성은 Amazon Bedrock, 로컬 벡터 스토어는 Chroma)을 함께 제공합니다. `rag-ref` CLI와 선택 사항인 `rag-ref-ui` Streamlit UI도 포함됩니다.
- **Kiro가 이 코드를 어떻게 만들었는지에 대한 워크스루** — 모든 요구사항·설계 결정·구현 작업이 [`.kiro/specs/rag-pipeline-reference/`](.kiro/specs/rag-pipeline-reference) 아래에 그대로 남아 있습니다. 스펙을 처음부터 끝까지 읽고 나면, 각 항목이 `src/`의 어느 파일과 연결되는지 자연스럽게 따라옵니다.

같은 워크플로로 RAG(또는 다른 어떤 시스템이든) 직접 만들어 보고 싶다면, 아래 [Kiro로 직접 만들어 보기](#kiro로-직접-만들어-보기) 가이드북을 그대로 따라 하면 됩니다.

---

## 목차

- [저장소에 무엇이 들어 있나](#저장소에-무엇이-들어-있나)
- [스펙으로 만든 과정](#스펙으로-만든-과정)
- [Kiro로 직접 만들어 보기](#kiro로-직접-만들어-보기)
- [사전 준비](#사전-준비)
- [스테이지가 서로 연결되는 방식](#스테이지가-서로-연결되는-방식)
- [스테이지 교체하기](#스테이지-교체하기)
- [레퍼런스 실행하기](#레퍼런스-실행하기)
- [범위 외](#범위-외)
- [범위 외: 배포](#범위-외-배포)

---

## 저장소에 무엇이 들어 있나

```
.kiro/specs/rag-pipeline-reference/
  requirements.md     # EARS 형식 요구사항 14개 (244줄)
  design.md           # 아키텍처 + 데이터 모델 + 스테이지별 노트 (1,079줄)
  tasks.md            # 최상위 작업 17개, 요구사항으로 추적 가능 (248줄)

src/rag_pipeline_reference/
  protocols.py        # 6개의 typing.Protocol 계약 — 스테이지 사이의 이음매(seam)
  models.py           # frozen dataclass (Document, Chunk, ChunkMatch, Answer, ...)
  config.py           # PipelineConfig + resolve_region 헬퍼
  errors.py           # 타입드 예외 계층
  pipeline.py         # 생성 시점에 시그니처를 검증하는 Pipeline 오케스트레이터
  factory.py          # 6개 기본 구현을 한 번에 와이어링하는 build_default_pipeline(config)
  stages/             # Protocol마다 기본 구현 하나씩
  cli/                # rag-ref CLI 어댑터
  ui/                 # rag-ref-ui Streamlit 어댑터

tests/unit/           # 유닛 테스트 54개. AWS 자격 증명 없이 2초 안에 끝남
tests/live/           # RAG_RUN_LIVE_TESTS=1 일 때만 도는 엔드투엔드 테스트
sample_docs/          # 가상의 코퍼스 "Meridian Coffee Cooperative" (.txt 3 + .pdf 2)
```

`pyproject.toml`, 6개의 기본 스테이지, 그리고 아래의 README 섹션들 — 이 모든 필수 산출물이 스펙에서 그대로 도출된 결과물입니다.

## 스펙으로 만든 과정

저는 한 줄짜리 brief 하나만 던져 놓고 나머지는 Kiro에 맡겼습니다. Kiro 채팅창에 그대로 붙여넣은 brief는 다음과 같습니다(원문은 영어).

> RAG(Retrieval-Augmented Generation) 파이프라인을 처음부터 만들고 싶은 개발자에게 명확한 출발점이 될, 구체적인 레퍼런스 구현체를 만들고 싶습니다.
>
> 파이프라인은 다음 단계를 처음부터 끝까지 모두 다뤄야 합니다.
> 1. 문서 인제스트(Document ingestion)
> 2. 청킹(Chunking)
> 3. 임베딩(Embedding)
> 4. 벡터 저장(Vector storage)
> 5. 검색(Retrieval)
> 6. 답변 생성(Answer generation)
>
> 요구사항:
> - 각 스테이지마다 동작하는 코드를 제공하고, 스테이지가 어떻게 연결되는지 설명할 것.
> - 간단한 문서 집합(텍스트 파일이나 PDF 몇 개)으로 엔드투엔드 흐름을 시연할 것.
> - 가능한 한 프레임워크에 종속되지 않게 구현할 것. 각 스테이지는 명확한 인터페이스 뒤에서 교체 가능해야 함.
> - 범위 외(out of scope): 파인튜닝과 모델 학습. RAG 파이프라인에만 집중할 것.
>
> 이 기능에 대한 스펙을 만들어 봅시다. 요구사항부터 시작해 주세요. 요구사항 문서를 작성하기 전에 명확화 질문(언어, 임베딩 제공자, 벡터 스토어, LLM, 문서 셋, 런타임 환경 등)을 먼저 해 주세요.

이 한 통의 메시지로 Kiro의 스펙 기반 워크플로가 돌기 시작했고, **운영 코드를 한 줄도 작성하기 전에** 다음 세 문서가 작성·검토·수정을 거쳤습니다.

1. **[`requirements.md`](.kiro/specs/rag-pipeline-reference/requirements.md)** — [EARS](https://www.iaria.org/conferences2013/filesICCGI13/Tutorial_Mavin_EARS.pdf) 문법(`THE x SHALL y WHEN z`)으로 작성된 요구사항 14개. 각 요구사항은 번호가 붙은 테스트 가능한 수용 기준(acceptance criteria)으로 쪼개져 있고, `## Glossary`(용어집)는 도메인 용어를 한 번만 정의해 두고 모든 문서에서 같은 의미로 재사용합니다.
2. **[`design.md`](.kiro/specs/rag-pipeline-reference/design.md)** — 아키텍처 다이어그램, 모듈 레이아웃, frozen dataclass 필드까지 명시한 데이터 모델, 스테이지별 클래스 스케치(재시도 budget, 에러 시맨틱, 청크 슬라이싱 공식까지 포함), Pipeline 오케스트레이션, 그리고 `boto3`/`chromadb`/`pypdf`가 이음매(seam) 레이어로 새지 않게 막는 임포트 그래프 불변식.
3. **[`tasks.md`](.kiro/specs/rag-pipeline-reference/tasks.md)** — 최상위 작업 17개를 48개의 leaf 작업으로 분해. 각 작업에는 자신이 충족하는 수용 기준(`_Requirements: 4.1, 4.2, 4.3_`)이 명시되어 있어, 코드 → 작업 → 요구사항으로 이어지는 추적성이 자연스럽게 유지됩니다.

이 사이클은 진행될수록 효과가 누적됐습니다.

- 모호한 부분이 **구현 도중이 아니라 요구사항 단계에서** 드러났습니다. 예를 들어 Chroma 메타데이터에 `None`을 넣을 수 없다는 점은 설계 문서를 쓰던 시점에 이미 짚고 넘어갔습니다 — `page_count`의 sentinel을 `-1`로 쓰자는 결정이 테스트 디버깅 중이 아니라 설계 단계에서 내려졌다는 뜻입니다.
- [`pipeline.py`](src/rag_pipeline_reference/pipeline.py)의 시그니처 deep-check는 **어떤 스테이지 코드도 존재하기 전에** 명세에 박혀 있었습니다. 그래서 [`ChromaVectorStore.query`](src/rag_pipeline_reference/stages/vectorstore_chroma.py)가 Protocol의 `Sequence[ChunkMatch]` 대신 `tuple[ChunkMatch, ...]`를 반환하도록 잘못 선언했을 때, 첫 와이어링 시도에서 `TypeError`가 즉시 났습니다 — Req 1.6이 그렇게 동작해야 한다고 미리 못 박아 둔 그대로요.
- 모든 스테이지의 재시도 정책·에러 코드·종료 코드 계약이 작업 실행 전에 이미 글로 적혀 있었기 때문에, 각 구현 작업은 열린 설계 문제가 아니라 50~200줄짜리 집중된 편집으로 끝났습니다.

결과적으로 **유닛 테스트 54개가 2초 안에 통과**([`tests/unit/`](tests/unit))하고, 실제 Bedrock을 호출하는 엔드투엔드 테스트는 옵트인 환경 변수로만 동작([`tests/live/test_end_to_end.py`](tests/live/test_end_to_end.py))하며, 스펙에 등장한 모든 공개 심볼이 `import rag_pipeline_reference` 한 줄로 도달 가능합니다.

## Kiro로 직접 만들어 보기

이 가이드북은 `rag-pipeline-reference`를 만들 때 우리가 따라간 워크플로 그대로입니다. Kiro의 [Spec Driven Development](https://kiro.dev/docs/specs/) 기능에 그대로 매핑되며, RAG가 아닌 어떤 기능에든 똑같이 통합니다.

### Step 0 — Kiro 설치하고 워크스페이스 열기

[Kiro](https://kiro.dev/downloads/)를 설치하고, 작업할 프로젝트 디렉터리를 엽니다. Kiro의 스펙은 그 워크스페이스 안의 `.kiro/specs/<feature-name>/` 아래에 저장됩니다.

### Step 1 — 새 스펙을 만들고 워크플로 고르기

만들고 싶은 것을 한 줄로 요약해서 채팅창에 붙여넣습니다. 이 저장소에서 사용한 brief는 위쪽 [스펙으로 만든 과정](#스펙으로-만든-과정) 섹션에 그대로 있습니다 — 목표(RAG 레퍼런스), 6개 스테이지 이름, "교체 가능한 스테이지"라는 요구사항, 그리고 요구사항 문서를 쓰기 전에 명확화 질문부터 던져 달라는 요청까지 모두 한 메시지에 담았습니다.

Kiro는 시작 시점에 두 가지를 묻습니다.

- **Spec type** — *Feature*(새 기능), *Fix a Bug*(버그 수정), *Quick Plan* 중 선택. **Feature**를 고릅니다.
- **Workflow** — *Requirements first* 또는 *Technical Design first*. 원하는 결과는 분명한데 기술적 접근이 아직 모호하다면 **Requirements first**를 (이 저장소가 그 경우입니다). 아키텍처가 이미 잡혀 있고 요구사항만 형식화하면 된다면 *Design first*를 고릅니다.

선택이 끝나면 Kiro가 `.kiro/specs/<feature-name>/`을 만들고 요구사항 단계를 시작합니다.

![Kiro의 'Let's build' 진입 화면 — Vibe vs Spec 선택지와 입력창에 그대로 붙여넣은 RAG brief](docs/images/Screenshot%202026-05-13%20at%2012.25.41%20AM.png)

요구사항 초안을 작성하기 전에 Kiro는 주요 결정마다(언어, 임베딩 제공자, 벡터 스토어, LLM, 코퍼스 모양, 인터페이스 경계, 평가 전략, 패키징) 한 라운드씩 명확화 질문을 던집니다. 라운드마다 추천 기본값과 함께 구체적인 선택지를 보여 줍니다.

![Topic 2 of 8 — 임베딩 제공자 선택. 세 가지 구체적 옵션과 'Local: sentence-transformers'에 Recommended 배지](docs/images/Screenshot%202026-05-13%20at%2012.32.50%20AM.png)

### Step 2 — `requirements.md` 다듬기

Kiro는 입력한 설명을 토대로 초안을 만들어 줍니다. 요점은 **그 초안을 그대로 받아들이지 않는 것**입니다. 모든 수용 기준을 한 줄씩 읽으면서 Kiro에 다음을 요청해 보세요.

- 모호한 표현을 또렷하게 다듬기 (`THE Chunker SHALL split documents` → `THE Chunker SHALL split each Document into Chunk records using a character-count-based sliding window with a chunk_size and chunk_overlap defaulting to 1000 and 150`).
- 정량적 한계 명시 (`chunk_size`는 `[1, 100000]` 범위의 정수).
- 일관성 점검 (같은 용어가 모든 요구사항에서 같은 의미로 쓰이는지 — 이런 일관성을 잡아 주는 게 스펙의 `## Glossary`(용어집) 섹션입니다).
- Kiro 스펙 메뉴의 `Analyze Requirements`를 한 번 돌리기 — 누락된 디테일·모순·답해야 할 질문을 찾아내서 스펙을 단단하게 다져 줍니다.

![분할 화면 — 좌측 `requirements.md` 편집기, 우측 `Requirements Analysis` 패널이 Req 1.5에 대해 던진 9개의 명확화 질문 중 하나를 보여 줌](docs/images/Screenshot%202026-05-13%20at%201.05.13%20AM.png)

요구사항이 *완성됐다*는 신호는 다음과 같습니다. 모든 수용 기준이 테스트 가능하고, 용어집이 안에서 일관되며, 각 요구사항이 `src/`의 어느 파일에서 충족될지 대략 짐작이 갈 때.

![요구사항 단계 마지막의 Kiro 리뷰 요약 — 다음 액션으로 Generate Tech Design / Generate Task List / Analyze Requirements 세 가지를 제안](docs/images/Screenshot%202026-05-13%20at%201.35.33%20AM.png)

### Step 3 — `design.md` 생성하기

요구사항이 어느 정도 정리되면 Kiro UI에서 **Generate Tech Design**을 클릭합니다. Kiro는 요구사항을 입력으로 받아 다음을 만들어 줍니다.

- 개요 + 아키텍처 다이어그램 (이 저장소에서는 6단계 파이프라인을 ASCII 아트로 그려 줬습니다).
- 임포트 그래프 불변식이 명시적으로 표기된 모듈 레이아웃.
- 메서드 시그니처·재시도 정책·에러 시맨틱이 들어간 스테이지별 클래스 스케치.
- 각 설계 결정을 그것이 충족하는 요구사항으로 다시 매핑하는 traceability 표.

![`design.md` 미리보기 — 개요, 세 가지 driving constraint, 그리고 rag-ref CLI가 build_default_pipeline을 호출하는 high-level ASCII 다이어그램의 시작 부분](docs/images/Screenshot%202026-05-13%20at%201.46.38%20AM.png)

여기서도 같은 반복이 들어갑니다. 읽고, Kiro에 명확화를 요청하고, 말이 안 되는 부분은 다시 짚습니다. 설계는 이후 작업이 실행하게 될 계약이라서, 실수를 가장 싼 비용으로 잡을 수 있는 단계가 바로 이때입니다.

### Step 4 — `tasks.md` 생성하기

**Generate Task List**를 클릭합니다. Kiro는 leaf 작업 하나가 sub-agent 한 번 호출로 끝낼 만큼 잘게 쪼개진 계층형 작업 계획을 만들어 줍니다. 중요한 건, 각 작업에 자신이 충족하는 수용 기준을 가리키는 `_Requirements:` footer가 달려 있다는 점입니다.

![`tasks.md` 미리보기 — 'Implementation Plan: RAG Pipeline Reference'가 열리고 우측 상단에 **Run all tasks** 버튼, 상단 탭에서는 Task list 탭이 활성화됨](docs/images/Screenshot%202026-05-13%20at%202.58.33%20AM.png)

![`tasks.md` 디테일 뷰 — 작업 1.1 'Author pyproject.toml'의 모든 sub-bullet(빌드 시스템, 런타임 의존성, console scripts, pytest markers)이 나열되고 마지막에 `Requirements: 10.1, 10.2, ..., 10.9` traceability footer로 마무리](docs/images/Screenshot%202026-05-13%20at%202.58.44%20AM.png)

Kiro는 추가로 `tasks.md` 하단에 **task dependency graph**까지 같이 계산해 둡니다. 이 그래프가 다음 단계의 wave 기반 병렬 실행 순서를 결정합니다 — 서로 독립적인 작업(예: `models.py`, `errors.py`)은 동시에 실행되고, 의존성이 있는 작업(예: `pipeline.py`)은 선행 작업이 끝날 때까지 대기합니다.

### Step 5 — 작업 실행하기

Kiro 채팅창에서 **Run all tasks**를 누릅니다. 작업을 한 개씩 직접 돌리며 더 꼼꼼히 리뷰하는 것도 가능합니다.

![Wave 0 dispatch — Kiro가 25개 작업을 큐에 넣고, wave-0 작업 4개(1.1 pyproject.toml, 1.2 package skeleton, 1.3 tests tree, 14.1 sample_docs)를 In Progress로 표시한 뒤 각 작업을 spec-task-execution sub-agent로 동시에 dispatch](docs/images/Screenshot%202026-05-13%20at%203.02.39%20AM.png)

이 저장소에서는 실제로 다음과 같이 흘러갔습니다.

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

각 wave는 자신의 작업을 별도의 sub-agent로 동시에 dispatch합니다 — 오케스트레이션은 Kiro가 알아서 처리합니다. sub-agent가 이슈를 발견하면(예: `pipeline.py`의 strict signature check가 forward-reference annotation 문자열을 거부한 일) 오케스트레이터가 그 사실을 명확히 띄워 줬고, 우리는 증상만 가리는 대신 헬퍼 자체를 고쳤습니다.

![mandatory 작업 40개가 모두 끝난 뒤 Kiro가 잠깐 멈추고, 어떤 optional `*` 표시 단위 테스트를 돌릴지 묻는 프롬프트 — '7개 모두 작성' vs '핵심 3개만 작성 (3.2 + 5.2 + 10.4)'](docs/images/Screenshot%202026-05-13%20at%2010.50.10%20AM.png)

![Final-checkpoint 요약 — 54개 테스트가 1.76초에 통과, 그리고 'Key fixes made during orchestration' 두 건(`_assert_implements`의 forward-reference annotation 처리, `ChromaVectorStore.query` 반환 타입을 Protocol에 맞춤)이 인라인으로 함께 표시](docs/images/Screenshot%202026-05-28%20at%201.22.39%20PM.png)

### Step 6 — 반복하기(Iterate)

작업이 끝났다고 해서 스펙 문서를 더 이상 못 고치는 건 아닙니다. 이번 빌드에서도 두 번 다시 들춰볼 일이 생겼습니다.

**한창 스펙 작업 중에 — Streamlit UI 추가.** `design.md`를 리뷰하는 도중에, CLI 위에 Streamlit 프런트엔드까지 같이 얹어 달라고 Kiro에 요청했습니다. Kiro는 명확화 질문부터 던지고, 그다음 `requirements.md` → `design.md` → `tasks.md` 셋을 같이 한 칸씩 진행시키면서 세 문서가 항상 정합한 상태를 유지하게 만들어 줬습니다.

![중간 요청 — `design.md`가 막 생성된 뒤, 사용자가 "also add a simple Streamlit frontend… ask me clarifying questions first"라고 입력하자 Kiro가 먼저 requirements를 업데이트하고, 그다음 design을, 마지막에 tasks를 재생성하겠다고 답함](docs/images/Screenshot%202026-05-13%20at%201.54.47%20AM.png)

![스펙 업데이트 요약 — Requirements에 Req 14(Streamlit UI)와 12개의 수용 기준이 새로 추가, Design에는 어댑터 레이어 다이어그램이 추가, Tasks에는 `app.py` / `launcher.py` / `test_ui_app.py`를 다루는 13.1–13.4가 추가, CLI는 그대로 유지됨](docs/images/Screenshot%202026-05-13%20at%202.31.09%20AM.png)

**구현이 끝난 뒤 — 런타임 픽스.** 나중에 Streamlit UI가 런타임에서 `ValidationException: ... on-demand throughput isn't supported. Retry your request with the ID or ARN of an inference profile`로 실패했을 때는 다음 두 가지를 했습니다.

1. [`stages/generator_bedrock.py`](src/rag_pipeline_reference/stages/generator_bedrock.py)의 에러 경로를 손봐서 `GenerateError`가 코드뿐 아니라 Bedrock의 원본 메시지까지 함께 나르도록 만들었습니다.
2. [`ui/app.py`](src/rag_pipeline_reference/ui/app.py)에 `RAG_GENERATOR_MODEL_ID`와 `RAG_EMBEDDER_MODEL_ID` 환경 변수를 추가해, 사용자가 코드를 고치지 않고도 cross-region inference profile(`us.anthropic.claude-sonnet-4-5-...`)로 전환할 수 있게 했습니다.

두 변경 모두 작은 패치로 끝난 건, 주변 계약이 이미 스펙에 못 박혀 있었기 때문입니다.

### 효과를 본 팁(Tips that paid off)

- **Glossary를 적극적으로 활용하세요.** 모든 도메인 명사(`Document`, `Chunk`, `Pipeline`, `Bedrock_Region`)는 한 번만 정의해 두고 어디서나 같은 의미로 쓰세요. Kiro도 Glossary를 그대로 따라 줍니다.
- **`*` 표시된 sub-item을 살려 두세요.** Kiro는 optional 테스트 작업을 `*`로 표시합니다. 시간이 더 들지만 `requirements.md` Section 11의 테스트 전략까지 강제로 챙겨 줍니다. 우리는 효과가 가장 좋은 세 개(`test_protocols.py`, `test_chunker_char.py`, `test_pipeline.py`)만 고르고 나머지는 건너뛰었습니다.
- **한 번은 꼭 실제 Bedrock에 대고 live 테스트를 돌려 보세요.** 모킹은 거짓말합니다. 옵트인 환경 변수(`RAG_RUN_LIVE_TESTS=1`) 덕분에 CI에는 흘러들어가지 않으면서 필요할 때만 돌릴 수 있습니다.
- **Kiro가 적어 두는 메시지를 그냥 넘기지 마세요.** 오케스트레이터가 "I noticed an issue with X" 같은 말을 흘릴 때 — 일단 멈추고 따라가 보세요. 위에서 본 signature-check 픽스도 테스트 실패가 아니라 sub-agent가 먼저 띄워 준 플래그에서 시작됐습니다.

---

여기까지가 가이드북이고, 아래는 레퍼런스 자체를 사용하기 위한 사용자 매뉴얼입니다.

## 사전 준비

- Python 3.11 이상.
- 로컬 클론에서 editable 모드로 설치:

  ```bash
  pip install -e ".[dev]"
  ```

- AWS 자격 증명 — 기본 AWS credential provider chain으로 해결할 수 있는 형태여야 합니다. `boto3`는 환경 변수(`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN`), `~/.aws/credentials`의 공유 자격 파일, 활성 SSO 세션, 인스턴스/롤 프로파일을 이 순서대로 시도합니다. 자격 증명을 코드에서 직접 읽는 일은 없습니다.
- AWS 리전 — `AWS_REGION` 환경 변수를 설정(`export AWS_REGION=us-west-2`)하거나, 매 `rag-ref` 호출에 `--region <name>`을 붙입니다. 둘 다 비어 있으면 레퍼런스는 시작 자체를 거부합니다.
- 선택한 리전에서 Bedrock 모델 액세스가 활성화되어 있어야 합니다. 다음 두 모델 ID가 그대로 동작해야 합니다.
  - `amazon.titan-embed-text-v2:0` — 기본 Embedder가 사용
  - `anthropic.claude-sonnet-4-5-20250929-v1:0` — 기본 Generator가 사용

  AWS Bedrock 콘솔의 *Model access* 메뉴에서 액세스를 신청한 뒤 `rag-ref ask`를 실행하세요. 다만 Claude Sonnet 4.5는 cross-region inference profile id(예: `us.anthropic.claude-sonnet-4-5-20250929-v1:0`)로만 호출할 수 있으므로, 코드 수정 없이 기본값을 바꾸려면 `RAG_GENERATOR_MODEL_ID` 환경 변수를 설정하세요.

## 스테이지가 서로 연결되는 방식

여섯 개 스테이지의 계약은 `src/rag_pipeline_reference/protocols.py`에 `typing.Protocol` 클래스로 정의되어 있습니다. 기본 `Pipeline`은 `src/rag_pipeline_reference/factory.py`의 `build_default_pipeline(config)`이 만들고, 스테이지마다 기본 구현 하나씩을 정확히 와이어링합니다.

1. **Document_Loader** — `src/rag_pipeline_reference/stages/loader_fs.py`의 `FilesystemDocumentLoader`. 디렉터리를 재귀적으로 순회하면서(심볼릭 링크는 따라가지 않음) `.txt`/`.pdf` 파일을 대소문자 무관하게 골라내고, 텍스트는 UTF-8로 디코딩, PDF는 `pypdf`로 페이지 텍스트를 뽑아 파일당 `Document` 1개를 emit합니다.
2. **Chunker** — `src/rag_pipeline_reference/stages/chunker_char.py`의 `CharacterSlidingChunker`. 각 `Document`를 고정 크기 문자 슬라이딩 윈도우(기본 `chunk_size=1000`, `chunk_overlap=150`)로 나누고, 부모 메타데이터를 모든 `Chunk`에 그대로 복사합니다.
3. **Embedder** — `src/rag_pipeline_reference/stages/embedder_bedrock.py`의 `BedrockTitanV2Embedder`. 청크마다 한 번씩 `amazon.titan-embed-text-v2:0`으로 Bedrock `InvokeModel`을 호출해 1024차원 벡터를 받습니다. throttling 에러는 jittered exponential backoff으로 재시도합니다.
4. **Vector_Store** — `src/rag_pipeline_reference/stages/vectorstore_chroma.py`의 `ChromaVectorStore`. `(chunk_id, vector, text, metadata)` 튜플을 설정된 `persist_dir` 아래 로컬 Chroma 컬렉션(코사인 공간)에 영속화합니다. upsert는 idempotent하고, 재시작 후에도 같은 컬렉션을 그대로 이어 씁니다.
5. **Retriever** — `src/rag_pipeline_reference/stages/retriever_top_k.py`의 `TopKRetriever`. 질문을 `Embedder.embed_query`로 임베딩한 다음 Vector_Store에 top-`k`(기본 `k=4`)를 요청하고, 스토어가 돌려준 순서를 그대로(re-rank 없이) 반환합니다.
6. **Generator** — `src/rag_pipeline_reference/stages/generator_bedrock.py`의 `BedrockClaudeConverseGenerator`. 검색된 모든 passage에 `[source=... chunk_id=...]` 라벨을 붙인 grounded 프롬프트를 구성한 뒤 `anthropic.claude-sonnet-4-5-20250929-v1:0`으로 Bedrock `Converse` API를 호출하고, 입력 매치마다 `SourceReference` 한 개씩이 들어 있는 `Answer`를 반환합니다.

`Pipeline`(`src/rag_pipeline_reference/pipeline.py`)은 여섯 스테이지를 모두 keyword-only 생성자 인자로 받고, 생성 시점에 각 스테이지가 자신의 Protocol을 만족하는지 확인한 다음, `ingest(paths)`, `ask(question)`, `ask_with_matches(question)`을 노출합니다.

## 스테이지 교체하기

각 스테이지는 독립적인 `typing.Protocol` 구현체이므로, 교체는 Protocol의 메서드 시그니처에 맞는 클래스를 작성해 `Pipeline`에 넘겨주면 끝입니다. 보통 두 가지 방식이 있습니다.

**방식 1 — 여섯 스테이지를 직접 다 만들기.** 직접 만든 스테이지와 그대로 쓰고 싶은 다섯 개의 기본 스테이지를 모두 모아 `Pipeline(...)`에 직접 넘깁니다. 교체가 단순하지 않을 때 가장 깔끔합니다 — 모든 와이어링 결정이 한 곳에 모이기 때문입니다.

**방식 2 — `build_default_pipeline()`에서 시작해 일부만 다시 와이어링.** 한 스테이지만 덮어쓰면 충분할 때 빠릅니다. 기본 `Pipeline` 인스턴스는 자신의 스테이지를 underscore prefix가 붙은 속성으로 노출합니다. 이건 구현 세부 사항이지 공식 API가 아니므로, 이 패턴은 의도적으로 짧고 로컬한 형태로만 씁니다.

```python
from typing import Sequence

from rag_pipeline_reference import (
    Chunk,
    Document,
    Pipeline,
    build_default_pipeline,
)


class ParagraphChunker:
    """대안 Chunker 구현체: 고정 크기 윈도우 대신 빈 줄 기준으로 분할."""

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


# 기본 파이프라인을 그대로 가져와서 chunker 한 개만 교체.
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

`Pipeline` 생성자는 각 스테이지를 자신의 Protocol과 deep-check 합니다(메서드 이름, 파라미터 이름, 파라미터 어노테이션, 반환 어노테이션 모두 포함). `ParagraphChunker.split`이 `Chunker` Protocol에서 한 끗만 어긋나도 — 예컨대 `document` 파라미터 이름을 바꾸거나, `Sequence[Chunk]`가 아닌 다른 타입을 반환하면 — 인제스트 시점이 아니라 **생성 시점에 즉시 `TypeError`가 발생**합니다.

## 레퍼런스 실행하기

리전을 설정하고 패키지를 설치(`pip install -e ".[dev]"`)한 다음, 함께 들어 있는 코퍼스를 인제스트하고 질문을 던져 봅니다.

```bash
export AWS_REGION=us-west-2
rag-ref ingest sample_docs
```

기대 출력 (정확한 청크 개수 `N`은 코퍼스 길이에 따라 달라지지만 0이 아닌 정수입니다):

```
Loaded 5 document(s); persisted N chunk(s).
```

```bash
rag-ref ask "Who founded the Meridian Coffee Cooperative?"
```

기대 출력 (Claude의 표현은 매번 조금씩 달라집니다. source 블록은 retrieve된 source가 1개 이상 있을 때만 출력됩니다):

```
The Meridian Coffee Cooperative was founded by Ivy Kelani in 2014.

Sources:
  - /.../sample_docs/overview.txt [chunk_id=...]
  - /.../sample_docs/members.txt [chunk_id=...]
```

브라우저에서 써보고 싶다면, 선택 사항인 Streamlit UI를 띄우면 됩니다. 내부적으로 `build_default_pipeline(config)`을 그대로 재사용하고, 세션 동안 `Pipeline` 인스턴스 하나를 캐싱하므로 위와 동일한 사전 준비가 필요합니다.

```bash
# Claude Sonnet 4.5에 대한 cross-region inference profile id 설정 (필수 —
# 베어 anthropic.claude-sonnet-4-5-... id는 on-demand throughput을 지원하지 않음).
export RAG_GENERATOR_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
rag-ref-ui
```

기본적으로 `http://localhost:8501`이 열리고, `.txt` / `.pdf` 파일을 업로드해 인제스트한 다음 질문을 던지면 답변과 함께 retrieve된 passage를 같이 확인할 수 있습니다.

![Streamlit UI 첫 화면 — 'RAG Pipeline Reference' 타이틀, Meridian Coffee 히스토리 PDF가 큐에 올라가 있는 'Ingest documents' 업로더, 'Ingest uploaded files' 버튼, 그 아래 'Ask a question' 입력 박스](docs/images/Screenshot%202026-05-28%20at%209.02.17%20PM.png)

> **샘플 PDF에 대한 한마디.** `sample_docs/`에 같이 들어 있는 `meridian_history_1965_2024.pdf`는 68페이지짜리 합성 코퍼스입니다. 원래 들어 있던 4페이지 `harvest_2024.pdf` 한 장만으로는 RAG 검색 차이를 체감하기 어려워서, Kiro에 별도의 미니 스펙으로 부탁해서 만든 결과물입니다. 1965~2024년 60개 연차 리포트가 매년 다른 수확량·날씨·컵핑 점수·최고 점수 농장을 담고 있어서, retriever가 질문에 맞는 청크를 정확히 골라오는지 한눈에 보입니다. 생성 스크립트(`make_meridian_history_pdf.py`)는 고정 시드(`19650428`)로 체크인되어 있어 누가 다시 돌려도 같은 PDF가 나옵니다.

![Streamlit UI 답변 화면 — 굵은 인용이 들어간 답변 블록, `meridian_history_1965_2024.pdf`에서 가져온 chunk id 4개가 표시된 'Sources' 리스트, chunk_id / source path / 유사도 스코어 0.5454를 보여 주는 'Retrieved passages' 패널](docs/images/Screenshot%202026-05-28%20at%209.13.52%20PM.png)

## 범위 외

파인튜닝과 모델 학습은 이 레퍼런스에서 명시적으로 제외했습니다. 저장소에는 학습 루프도, 파인튜닝 스크립트도, 학습용 의존성(`transformers`·`peft`·`trl`·`torch`·`accelerate`·`sagemaker` 등)도 들어 있지 않습니다. 이 레퍼런스의 핵심은 Amazon Bedrock의 사전 학습된 managed 모델 주위에 RAG를 조립하는 것이지, 새 모델 가중치를 만드는 게 아닙니다. 평가 하니스(Ragas, DeepEval, TruLens, LangSmith) 역시 범위 외이며, `tests/live/` 아래의 단일 live 엔드투엔드 테스트가 실제 Bedrock에 닿는 유일한 정확성 점검입니다.

## 범위 외: 배포

이 레퍼런스는 어떤 종류의 배포 산출물도 함께 제공하지 않습니다. Dockerfile, docker-compose 파일, AWS SAM / CloudFormation 템플릿, AWS CDK 앱, Terraform 모듈, Serverless Framework manifest, Kubernetes manifest 모두 없습니다. 즉 Docker / AWS Lambda / ECS / Kubernetes 어떤 런타임도 박스에서 꺼내자마자 동작하지 않으며, 그에 딸린 컨테이너 레지스트리·IAM 롤·네트워킹·관측 가능성·시크릿 관리도 손대 두지 않았습니다. 배포 타깃을 고르고, 라이브러리를 거기에 맞게 패키징하고, 그에 따른 AWS 리소스를 프로비저닝하고, 선택한 런타임에서 Bedrock 호출을 위한 자격 증명·네트워크 송신을 관리하는 일은 모두 개발자 몫입니다. `rag-ref-ui` Streamlit UI도 같은 원칙을 따릅니다 — 호스팅된 웹 서비스가 아니라 `rag-ref-ui` 명령으로 띄우는 로컬 개발자 편의 도구일 뿐입니다.

## 라이선스

MIT. 정식 선언은 [`pyproject.toml`](pyproject.toml)에 있고, 함께 들어 있는 샘플 코퍼스도 MIT로 공개되어 있습니다([`sample_docs/LICENSE-CORPUS.md`](sample_docs/LICENSE-CORPUS.md)).
