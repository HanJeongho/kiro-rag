"""Live end-to-end test: build_default_pipeline -> ingest -> ask against real Bedrock.

Gated twice:
- ``@pytest.mark.live`` so unit runs that pass ``-m "not live"`` skip the whole module.
- Runtime ``RAG_RUN_LIVE_TESTS=1`` check so even ``pytest -m live`` skips without the env var.
"""
from __future__ import annotations

import os
from pathlib import Path

import botocore.exceptions
import pytest

from rag_pipeline_reference import PipelineConfig, build_default_pipeline

# Predeclared verbatim substrings that must appear in Answer.text. Each is
# length >= 3 and is present verbatim in the shipped sample_docs/ corpus.
_EXPECTED_SUBSTRINGS = ("Meridian", "Ivy Kelani", "2014")

# Bedrock model ids that MUST have access enabled in the chosen region.
_REQUIRED_MODEL_IDS = (
    "amazon.titan-embed-text-v2:0",
    "anthropic.claude-sonnet-4-5-20250929-v1:0",
)


@pytest.mark.live
def test_end_to_end_ingest_and_ask(tmp_path: Path) -> None:
    """Build -> ingest sample_docs -> ask; assert sources + known substring."""
    if os.environ.get("RAG_RUN_LIVE_TESTS") != "1":
        pytest.skip(
            "Live end-to-end test is opt-in. Require both the `live` marker "
            "(pytest -m live) and the RAG_RUN_LIVE_TESTS=1 environment variable."
        )

    config = PipelineConfig(persist_dir=tmp_path / ".rag_store")

    # Construction can raise when AWS credentials are missing. That's a test
    # prerequisite failure, not something to skip for.
    try:
        pipeline = build_default_pipeline(config)
    except botocore.exceptions.NoCredentialsError as exc:
        pytest.fail(
            f"AWS credentials are missing; required for live test: {exc}"
        )

    corpus = Path("sample_docs")
    assert corpus.is_dir(), f"sample_docs directory is missing at {corpus}"

    try:
        chunks_persisted = pipeline.ingest(corpus)
    except botocore.exceptions.ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in {"AccessDeniedException", "ValidationException"}:
            pytest.fail(
                f"Bedrock model access for {_REQUIRED_MODEL_IDS[0]} is not "
                f"enabled (error: {code}). Enable model access in the Bedrock "
                "console for the configured region."
            )
        raise

    assert chunks_persisted > 0, (
        f"Expected at least one chunk to be persisted from sample_docs/, "
        f"got {chunks_persisted}."
    )

    try:
        answer = pipeline.ask("Who founded the Meridian Coffee Cooperative?")
    except botocore.exceptions.ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in {"AccessDeniedException", "ValidationException"}:
            pytest.fail(
                f"Bedrock model access for {_REQUIRED_MODEL_IDS[1]} is not "
                f"enabled (error: {code}). Enable model access in the Bedrock "
                "console for the configured region."
            )
        raise

    assert len(answer.sources) >= 1, (
        f"Expected at least one source reference, got {len(answer.sources)}. "
        f"Answer: {answer.text!r}"
    )

    matched = [s for s in _EXPECTED_SUBSTRINGS if s in answer.text]
    assert matched, (
        f"Expected answer to contain at least one of "
        f"{_EXPECTED_SUBSTRINGS!r} verbatim; got: {answer.text!r}"
    )
