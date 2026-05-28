"""Command-line adapter for the ``rag-ref`` console script.

This module is the single place where the reference implementation maps
between command-line arguments / process-level concerns (argv, stdout,
stderr, exit codes) and the protocol-driven :class:`~rag_pipeline_reference.pipeline.Pipeline`
object. Both the CLI and the Streamlit UI adapter go through the same
:func:`~rag_pipeline_reference.factory.build_default_pipeline` factory —
this file never instantiates stage classes directly.

Scope boundaries
----------------
* This module is the **only** module in the package (alongside the UI
  launcher, which does not touch Bedrock) permitted to import
  ``botocore.exceptions``. The import is confined here so that the
  :class:`botocore.exceptions.NoCredentialsError` → exit-code-4 mapping
  required by Requirement 9.9 lives in exactly one readable place.
* The module does **not** import ``boto3`` directly (the Embedder and
  Generator own those imports), does **not** import ``chromadb`` (owned by
  the Vector_Store), and does **not** import ``pypdf`` (owned by the
  Document_Loader).
* :mod:`rag_pipeline_reference.config` is imported both for the
  :class:`PipelineConfig` dataclass and for :func:`resolve_region`. The
  CLI calls :func:`resolve_region` **before** :func:`build_default_pipeline`
  so an unset region fails fast with exit code 3 even when AWS credentials
  are also missing — this ordering matters for the unit tests in
  ``tests/unit/test_cli_errors.py`` which opt out of contacting Bedrock.

Exit-code contract
------------------
Every exit code falls in the [1, 125] range required by Requirements
9.8/9.9/9.10:

* ``0`` — success.
* ``1`` — generic fallback (for example no subcommand supplied).
* ``2`` — ``ingest`` path is missing, not a directory, or unreadable
  (Requirements 2.5, 9.10).
* ``3`` — AWS region could not be resolved from either ``--region`` or
  ``AWS_REGION`` (Requirements 9.7, 9.8).
* ``4`` — AWS credentials are missing
  (:class:`botocore.exceptions.NoCredentialsError`); stderr points the
  user to the README "Prerequisites" section (Requirement 9.9).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

import botocore.exceptions

from ..config import PipelineConfig, resolve_region
from ..errors import DocumentLoadError, RegionNotResolvedError
from ..factory import build_default_pipeline
from ..pipeline import Pipeline
from .output import format_ask_result, format_ingest_result


# ---------------------------------------------------------------------------
# Exit-code contract (every value is in [1, 125] per Requirements 9.8/9.9/9.10)
# ---------------------------------------------------------------------------

_EXIT_OK = 0
_EXIT_OTHER = 1
_EXIT_BAD_PATH = 2
_EXIT_REGION_UNRESOLVED = 3
_EXIT_NO_CREDENTIALS = 4


# Extensions accepted by the default :class:`FilesystemDocumentLoader`
# (Requirement 2.1). Kept in sync here so the CLI can short-circuit the
# empty-directory case (Requirement 2.6) WITHOUT constructing the pipeline
# or forcing AWS credentials for a trivially empty ingest run.
_ACCEPTED_EXTENSIONS = frozenset({".txt", ".pdf"})


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level :class:`argparse.ArgumentParser`.

    Exposes ``--persist-dir`` (default ``./.rag_store``, per Requirement
    9.6) and ``--region`` (consumed by :func:`resolve_region`, per
    Requirement 9.7) as top-level options, and two subcommands ``ingest``
    and ``ask`` (Requirement 9.1).
    """

    parser = argparse.ArgumentParser(
        prog="rag-ref",
        description="Reference RAG pipeline CLI (ingest and ask).",
    )
    parser.add_argument(
        "--persist-dir",
        default="./.rag_store",
        help=(
            "On-disk directory for the default Chroma vector store "
            "(default: ./.rag_store)."
        ),
    )
    parser.add_argument(
        "--region",
        default=None,
        help=(
            "AWS region for Bedrock clients. Overrides the AWS_REGION "
            "environment variable."
        ),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser(
        "ingest",
        help="Ingest documents from a directory.",
    )
    ingest_p.add_argument(
        "path",
        help="Directory containing .txt / .pdf files.",
    )

    ask_p = subparsers.add_parser(
        "ask",
        help="Ask a grounded question.",
    )
    ask_p.add_argument(
        "question",
        help="Question string.",
    )

    return parser


# ---------------------------------------------------------------------------
# Ingest path helpers
# ---------------------------------------------------------------------------


def _validate_ingest_path(path_str: str) -> Path:
    """Return a :class:`Path` for the ingest target, or raise.

    The CLI validates the ingest path before attempting to construct the
    Pipeline. This lets us surface a clear stderr message and exit code
    ``2`` (Requirements 2.5, 9.10) without triggering AWS client
    construction — callers whose only problem is a bad path never need
    valid AWS credentials.

    Raises:
        DocumentLoadError: When the path does not exist, is not a
            directory, or is not readable by the current process.
    """

    path = Path(path_str)
    if not path.exists():
        raise DocumentLoadError(f"input directory does not exist: {path}")
    if not path.is_dir():
        raise DocumentLoadError(f"input path is not a directory: {path}")
    if not os.access(path, os.R_OK):
        raise DocumentLoadError(f"input directory is not readable: {path}")
    return path


def _count_matching_files(directory: Path) -> int:
    """Count ``.txt`` / ``.pdf`` files beneath ``directory`` (case-insensitive).

    This mirrors the filter applied by the default
    :class:`FilesystemDocumentLoader` so the CLI can short-circuit the
    empty-directory case (Requirement 2.6) without constructing the
    Pipeline. Symlinks are not followed, matching the loader's contract
    (Requirement 2.1).
    """

    count = 0
    for _dirpath, _dirnames, filenames in os.walk(directory, followlinks=False):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in _ACCEPTED_EXTENSIONS:
                count += 1
    return count


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------


def _build_pipeline_or_exit(config: PipelineConfig) -> Pipeline | int:
    """Construct the default Pipeline, or return an exit code on failure.

    The helper is deliberately ordered so region resolution happens
    **before** any Bedrock client construction. That matters for two
    reasons:

    1. A missing region always surfaces as exit code ``3`` with a stderr
       message naming both resolution sources, regardless of whether
       credentials are also missing. This matches the unit test in
       ``tests/unit/test_cli_errors.py`` that covers the region-unset
       path without AWS credentials.
    2. :class:`botocore.exceptions.NoCredentialsError` is only raised when
       ``boto3.client`` cannot locate credentials during Bedrock client
       construction. Catching it here maps the error to exit code ``4``
       and a README pointer on stderr (Requirement 9.9).

    Returns:
        The constructed :class:`Pipeline` on success, or one of
        ``_EXIT_REGION_UNRESOLVED`` / ``_EXIT_NO_CREDENTIALS`` on failure.
        Callers must ``isinstance(result, int)`` before using the result
        as a Pipeline.
    """

    try:
        # Validate region FIRST so the "region unset" case exits with code 3
        # without any Bedrock client construction. ``build_default_pipeline``
        # would eventually trigger this same check inside the Embedder and
        # Generator constructors, but calling ``resolve_region`` here keeps
        # the failure mode ordering explicit and test-friendly.
        resolve_region(config.region)
        return build_default_pipeline(config)
    except RegionNotResolvedError as exc:
        print(str(exc), file=sys.stderr)
        return _EXIT_REGION_UNRESOLVED
    except botocore.exceptions.NoCredentialsError as exc:
        print(
            f"{exc}. See README 'Prerequisites' for AWS credential setup.",
            file=sys.stderr,
        )
        return _EXIT_NO_CREDENTIALS


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _run_ingest(args: argparse.Namespace, config: PipelineConfig) -> int:
    """Handle ``rag-ref ingest <path>``.

    Validation order:

    1. Path validation (Requirements 2.5, 9.10) — exits with ``2`` on
       failure without contacting AWS.
    2. Zero-matching-files short-circuit (Requirement 2.6) — prints the
       "0 matching files found" message to stdout and exits with ``0``
       WITHOUT constructing the Pipeline, so a user running ingest
       against an empty directory never needs AWS credentials.
    3. Pipeline construction via :func:`_build_pipeline_or_exit` (can exit
       with ``3`` or ``4``).
    4. ``pipeline.ingest(directory)`` — any exception propagates to
       :func:`main`'s top-level handler (generic exit code ``1``).
    """

    try:
        directory = _validate_ingest_path(args.path)
    except DocumentLoadError as exc:
        print(str(exc), file=sys.stderr)
        return _EXIT_BAD_PATH

    # Short-circuit an empty directory (Requirement 2.6) without
    # constructing the pipeline. This lets smoke tests that pass an empty
    # dir succeed without valid AWS credentials.
    if _count_matching_files(directory) == 0:
        print(f"0 matching files found under {directory}")
        return _EXIT_OK

    pipeline = _build_pipeline_or_exit(config)
    if isinstance(pipeline, int):
        return pipeline  # exit code already reported to stderr

    # ``Pipeline.ingest`` returns the chunk count only. The loader emits
    # exactly one ``Document`` per matching file (Requirement 2.2, 2.3),
    # so the file count is the document count — we report both to stdout
    # per Requirement 9.2.
    documents_loaded = _count_matching_files(directory)
    chunks_persisted = pipeline.ingest(directory)
    print(format_ingest_result(documents_loaded, chunks_persisted))
    return _EXIT_OK


def _run_ask(args: argparse.Namespace, config: PipelineConfig) -> int:
    """Handle ``rag-ref ask "<question>"``.

    Prints the :attr:`Answer.text` to stdout, followed by the source
    reference list only when non-empty (Requirements 9.3, 9.4, 9.5). The
    formatting is centralised in :func:`format_ask_result`.
    """

    pipeline = _build_pipeline_or_exit(config)
    if isinstance(pipeline, int):
        return pipeline

    answer = pipeline.ask(args.question)
    print(format_ask_result(answer))
    return _EXIT_OK


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``rag-ref`` console script.

    The function returns an integer exit code rather than calling
    :func:`sys.exit` directly so it remains unit-testable. The console
    script wrapper generated by setuptools wraps this call in
    ``sys.exit(main())``; the ``__main__`` block below does the same when
    the module is executed with ``python -m rag_pipeline_reference.cli.main``.

    Args:
        argv: Optional argument list used primarily by tests. When
            ``None`` (the normal case), :mod:`argparse` reads from
            :data:`sys.argv`.

    Returns:
        An exit code in the closed interval [0, 4] per the module-level
        contract.
    """

    parser = _build_parser()
    args = parser.parse_args(argv)

    config = PipelineConfig(
        persist_dir=Path(args.persist_dir),
        region=args.region,
    )

    if args.command == "ingest":
        return _run_ingest(args, config)
    if args.command == "ask":
        return _run_ask(args, config)

    # ``subparsers.add_subparsers(required=True)`` should make this branch
    # unreachable — argparse exits with its own error before we get here.
    # The fallback is preserved as defence in depth.
    parser.print_help(file=sys.stderr)
    return _EXIT_OTHER


if __name__ == "__main__":
    sys.exit(main())
