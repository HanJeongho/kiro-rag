"""Streamlit browser UI for the ``rag-pipeline-reference`` RAG pipeline.

This module is the Streamlit ``UI_App_Module`` referenced in the design.
It is deliberately thin: it *uses* the public package API
(``build_default_pipeline``, ``PipelineConfig``, ``Answer``,
``SourceReference``, ``ChunkMatch``) and never reaches into stage
internals, which keeps the import-graph invariant intact.

Import-graph invariant
----------------------
Module-level imports are limited to the Python standard library,
``streamlit``, and the public ``rag_pipeline_reference`` API.  The module
MUST NOT import ``boto3``, ``chromadb``, or ``pypdf`` directly
(Requirement 14.12).  ``RegionNotResolvedError`` is imported from the
package's ``errors`` submodule, which itself is SDK-free.

Runtime shape
-------------
* :func:`_get_pipeline` is decorated with ``@st.cache_resource`` so a
  single :class:`Pipeline` instance is constructed for the Streamlit
  process and reused across reruns (Requirement 14.2).
* :func:`main` guards pipeline construction with a top-level try/except.
  On :class:`RegionNotResolvedError` the UI renders an error naming
  ``AWS_REGION`` and halts before any upload or ask controls render
  (Requirement 14.3). Any other construction failure is surfaced via
  :func:`streamlit.exception` and the UI halts (defensive fallback that
  keeps Requirement 14.3's "no controls" property intact for unexpected
  failures too).
* :func:`_handle_ingest` stages uploaded bytes into a scoped
  :class:`tempfile.TemporaryDirectory` and calls ``pipeline.ingest`` with
  the temp dir path. The ``with`` block guarantees the temp dir is
  removed on both success and failure paths (Requirements 14.6, 14.7).
* :func:`_handle_ask` calls ``pipeline.ask_with_matches`` exactly once,
  renders the ``Answer.text`` and ``SourceReference`` list, and renders a
  collapsible ``Retrieved passages`` panel over the returned
  ``ChunkMatch`` tuple (Requirements 14.9, 14.10). On exception it
  renders via :func:`streamlit.exception` and does NOT render an answer
  or the panel (Requirement 14.11).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from rag_pipeline_reference import (
    Answer,
    ChunkMatch,
    PipelineConfig,
    SourceReference,
    build_default_pipeline,
)
from rag_pipeline_reference.errors import RegionNotResolvedError


# Default on-disk location for the persistent Chroma collection when the
# ``RAG_PERSIST_DIR`` environment variable is unset (Requirement 14.2).
_DEFAULT_PERSIST_DIR = "./.rag_store"

# Uploader extension allow-list, kept in sync with Requirement 14.5.
_ALLOWED_EXTENSIONS = {".txt", ".pdf"}


# ---------------------------------------------------------------------------
# Pipeline construction (cached for the Streamlit process).
# ---------------------------------------------------------------------------


@st.cache_resource
def _get_pipeline():
    """Build and cache the default :class:`Pipeline` for this Streamlit process.

    Configuration is resolved from environment variables per Requirement
    14.2:

    * ``RAG_PERSIST_DIR`` → :attr:`PipelineConfig.persist_dir`
      (falls back to ``./.rag_store``).
    * ``AWS_REGION`` → :attr:`PipelineConfig.region`
      (empty string is treated as "not set" so
      :func:`~rag_pipeline_reference.config.resolve_region` can raise
      :class:`RegionNotResolvedError` at stage construction).
    * ``RAG_GENERATOR_MODEL_ID`` → :attr:`PipelineConfig.generator_model_id`
      (use this to switch to a cross-region inference profile id such as
      ``us.anthropic.claude-sonnet-4-5-20250929-v1:0`` without editing
      code; required for models that do not support on-demand throughput).
    * ``RAG_EMBEDDER_MODEL_ID`` → :attr:`PipelineConfig.embedder_model_id`.

    The ``@st.cache_resource`` decorator guarantees that subsequent user
    interactions reuse the same Pipeline instance instead of rebuilding it
    (Requirement 14.2). Any exception raised here propagates to
    :func:`main`, which renders the appropriate error and halts.
    """

    defaults = PipelineConfig()
    config = PipelineConfig(
        persist_dir=Path(os.environ.get("RAG_PERSIST_DIR", _DEFAULT_PERSIST_DIR)),
        region=os.environ.get("AWS_REGION") or None,
        embedder_model_id=os.environ.get(
            "RAG_EMBEDDER_MODEL_ID", defaults.embedder_model_id
        ),
        generator_model_id=os.environ.get(
            "RAG_GENERATOR_MODEL_ID", defaults.generator_model_id
        ),
    )
    return build_default_pipeline(config)


# ---------------------------------------------------------------------------
# Upload-name sanitisation.
# ---------------------------------------------------------------------------


def _safe_filename(name: str) -> str:
    """Return a safe basename for an uploaded file, preserving its extension.

    The function:

    1. Reduces ``name`` to its basename via :func:`os.path.basename`, which
       strips any leading directory components. This prevents path
       traversal: a malicious upload named ``../../etc/passwd`` collapses
       to ``passwd`` before anything is written to disk.
    2. Rejects names that are empty or consist only of dots (e.g. ``.`` or
       ``..``) after whitespace trimming, because those would either clash
       with directory aliases or produce empty files.
    3. Rejects any extension outside :data:`_ALLOWED_EXTENSIONS`. This is a
       belt-and-braces check; Streamlit's ``file_uploader(type=...)``
       already restricts the upload dialog, but validating here keeps the
       Document_Loader's ``.txt``/``.pdf`` filter (Requirement 2.1) aligned
       with the uploader's behaviour (Requirement 14.5).

    Returns:
        The sanitised basename, suitable for use as a file name inside a
        scoped :class:`tempfile.TemporaryDirectory`.

    Raises:
        ValueError: If the name is empty, dotfile-only, or has an
            unsupported extension.
    """

    base = os.path.basename(name)
    if not base:
        raise ValueError(f"uploaded filename is empty: {name!r}")

    # Reject names that are purely dots / whitespace after trimming. Using
    # ``strip().lstrip(".")`` catches ``"."``, ``".."``, ``"   "``, and
    # ``".   "`` but preserves real dotfiles' extension bearing stems.
    if not base.strip().lstrip("."):
        raise ValueError(f"uploaded filename is invalid: {name!r}")

    _, ext = os.path.splitext(base)
    if ext.lower() not in _ALLOWED_EXTENSIONS:
        raise ValueError(
            f"uploaded filename has an unsupported extension: {name!r}"
        )

    return base


# ---------------------------------------------------------------------------
# Ingest / Ask handlers.
# ---------------------------------------------------------------------------


def _handle_ingest(pipeline, uploaded_files) -> None:
    """Handle an "Ingest uploaded files" button click.

    Writes the uploaded bytes into a freshly created temporary directory,
    invokes ``pipeline.ingest`` exactly once with that directory, renders
    the returned chunk count via :func:`streamlit.success`, and lets the
    ``with`` context delete the temp directory on both success and failure
    paths (Requirement 14.6).

    When ``uploaded_files`` is empty the function warns and returns
    without touching the pipeline.  When ``pipeline.ingest`` raises, the
    exception is rendered via :func:`streamlit.exception` and no partial
    state beyond what the Pipeline itself persisted before the exception
    is retained (Requirement 14.7).
    """

    if not uploaded_files:
        st.warning(
            "No files selected. Upload one or more .txt / .pdf files first."
        )
        return

    try:
        # ``TemporaryDirectory`` is a context manager that removes its
        # directory on exit, including on exception — this is what gives
        # Requirement 14.7 its "delete the temporary directory" guarantee
        # without any manual cleanup code.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for upload in uploaded_files:
                safe_name = _safe_filename(upload.name)
                out_path = tmp_path / safe_name
                # ``UploadedFile.getvalue()`` returns the entire upload as
                # bytes; Streamlit holds the full payload in memory anyway,
                # so a single write keeps the I/O straightforward.
                out_path.write_bytes(upload.getvalue())

            # ``ingest`` is called exactly once per click (Requirement 14.6).
            chunks_persisted = pipeline.ingest(tmp_path)

        st.success(f"Ingested {chunks_persisted} chunk(s).")
    except Exception as exc:  # noqa: BLE001 — surface any failure to the user
        st.exception(exc)


def _handle_ask(pipeline, question: str) -> None:
    """Handle an "Ask" button click.

    Invokes ``pipeline.ask_with_matches`` exactly once (Requirement 14.9),
    renders the answer text, renders the ``SourceReference`` list when
    non-empty, and renders a collapsible ``Retrieved passages`` panel
    listing every returned :class:`ChunkMatch` with its chunk id, source
    path, cosine similarity score (rounded to 4 decimal places), and full
    chunk text (Requirement 14.10).

    When the question is empty or whitespace-only the function warns and
    returns without calling the pipeline.  When ``ask_with_matches``
    raises, the exception is rendered via :func:`streamlit.exception` and
    **no** answer or ``Retrieved passages`` panel is rendered for this
    submission (Requirement 14.11).
    """

    if not question or not question.strip():
        st.warning("Enter a non-empty question.")
        return

    try:
        answer, matches = pipeline.ask_with_matches(question)
    except Exception as exc:  # noqa: BLE001 — surface any failure to the user
        # Requirement 14.11: on exception render the error and DO NOT
        # render an answer or the Retrieved passages panel. The early
        # return below is what gives that guarantee.
        st.exception(exc)
        return

    # ---- Answer text (Requirement 14.9a) --------------------------------
    st.markdown("### Answer")
    st.write(answer.text)

    # ---- Source references (Requirement 14.9b) --------------------------
    # Render the list only when it is non-empty. An empty ``sources``
    # tuple is the signal that the Generator answered with "no relevant
    # passages were retrieved" — showing an empty "Sources" heading in
    # that case would be misleading.
    if answer.sources:
        st.markdown("### Sources")
        for ref in answer.sources:
            # Display each entry's source_path and chunk_id verbatim
            # (Requirement 14.9b).
            st.markdown(
                f"- `{ref.source_path}` — chunk_id `{ref.chunk_id}`"
            )

    # ---- Retrieved passages (Requirement 14.10) -------------------------
    with st.expander("Retrieved passages"):
        if not matches:
            st.write("No passages were retrieved for this question.")
        else:
            for match in matches:
                chunk = match.chunk
                # Score is cosine similarity in [-1.0, 1.0]; rounding to 4
                # decimal places matches Requirement 14.10 verbatim.
                st.markdown(
                    f"**chunk_id** `{chunk.id}` — "
                    f"**source** `{chunk.source_path}` — "
                    f"**score** `{round(match.score, 4)}`"
                )
                st.write(chunk.text)


# ---------------------------------------------------------------------------
# Streamlit page entry point.
# ---------------------------------------------------------------------------


def main() -> None:
    """Render the Streamlit UI.

    The function is intentionally flat so it reads like the visual layout
    of the page:

    1. Page-level config (title, layout).
    2. Pipeline construction guarded by a try/except. On
       :class:`RegionNotResolvedError` the UI renders an error message
       naming ``AWS_REGION`` and halts, so the upload and ask controls
       never render (Requirement 14.3). Any other construction failure is
       surfaced via :func:`streamlit.exception` and the UI halts.
    3. A :func:`streamlit.file_uploader` restricted to ``.txt``/``.pdf``
       with multi-select (Requirement 14.5) and an "Ingest uploaded
       files" button wired to :func:`_handle_ingest` (Requirement 14.6).
    4. A :func:`streamlit.text_input` for the question plus an "Ask"
       button wired to :func:`_handle_ask` (Requirements 14.8, 14.9).
    """

    st.set_page_config(page_title="RAG Pipeline Reference", layout="wide")
    st.title("RAG Pipeline Reference")
    st.caption(
        "Upload .txt / .pdf documents, ingest them into the local vector "
        "store, and ask grounded questions."
    )

    # ---- Pipeline construction (Requirement 14.3, 14.4) ----------------
    try:
        pipeline = _get_pipeline()
    except RegionNotResolvedError:
        # Requirement 14.3: name ``AWS_REGION`` and do not render the
        # upload or ask controls. ``st.stop()`` halts script execution,
        # which in Streamlit means nothing below this line runs for this
        # rerun.
        st.error(
            "AWS_REGION is not set. See README 'Prerequisites'."
        )
        st.stop()
        return
    except Exception as exc:  # noqa: BLE001 — defensive fallback
        # Any other construction failure (for example missing AWS
        # credentials detected eagerly inside a stage constructor) is
        # surfaced here with the full exception details. A README pointer
        # helps users align their environment with the documented
        # prerequisites (Requirement 14.4 in spirit).
        st.exception(exc)
        st.info(
            "Check README section '## Prerequisites' for required AWS "
            "credentials and Bedrock model access."
        )
        st.stop()
        return

    # ---- Ingest controls (Requirements 14.5, 14.6) ---------------------
    st.subheader("1. Ingest documents")
    uploaded_files = st.file_uploader(
        "Upload .txt or .pdf files",
        # Streamlit's ``type`` argument already matches extensions
        # case-insensitively, satisfying Requirement 14.5's
        # "case-insensitive" clause for the uploader side.
        type=["txt", "pdf"],
        accept_multiple_files=True,
    )
    if st.button("Ingest uploaded files"):
        _handle_ingest(pipeline, uploaded_files)

    # ---- Ask controls (Requirements 14.8, 14.9) ------------------------
    st.subheader("2. Ask a question")
    question = st.text_input("Your question")
    if st.button("Ask"):
        _handle_ask(pipeline, question)


# When Streamlit runs this file via ``streamlit run app.py`` it executes
# the module top-to-bottom, so we dispatch to ``main`` at import time
# under the usual ``__main__`` guard.  Unit tests import the module
# without running ``main`` thanks to the guard.
if __name__ == "__main__":
    main()
