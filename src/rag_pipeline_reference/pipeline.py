"""Pipeline orchestration for the RAG reference implementation.

This module defines :class:`Pipeline`, the single class that wires the six
RAG stages together and exposes the ``ingest``/``ask`` entry points used by
the CLI adapter and the Streamlit UI adapter. It contains **no** third-party
imports — it depends only on :mod:`rag_pipeline_reference.protocols` and
:mod:`rag_pipeline_reference.models`, both of which are themselves
SDK-free. This preserves the import-graph invariant from the design:
``pipeline.py`` never imports ``boto3``, ``chromadb``, or ``pypdf``.

Protocol signature check
------------------------
At construction the :class:`Pipeline` runs :func:`_assert_implements` on
each of the six supplied stage instances. The helper combines two checks:

1. An :func:`isinstance` check against the runtime-checkable ``Protocol``
   to verify that the object exposes the attribute / method names declared
   by the contract.
2. A deeper :func:`inspect.signature` check that compares each Protocol
   method's parameter names and type annotations (and its return
   annotation) against the corresponding method on the supplied object.
   Because both the Protocols module and every default stage module use
   ``from __future__ import annotations``, annotations are stored as
   strings and compared via ``str(...)``.

Either failure raises :class:`TypeError` at construction, satisfying
Requirement 1.6 and Requirement 8.6 ("raise a type error at construction"
when a stage does not satisfy the Protocol).

``ingest``/``ask`` entry points
-------------------------------
* :meth:`Pipeline.ingest` accepts a single path-like value or an iterable
  of exactly one path-like value (longer iterables raise :class:`ValueError`
  with a message naming the received length). It drives Document_Loader,
  Chunker, Embedder, and Vector_Store in that order, skips documents where
  the Chunker raises :class:`ValueError` (the empty-document case from
  Requirement 3.10), and propagates Embedder/Vector_Store failures
  unchanged. Per Requirement 8.3, already-persisted chunks from prior
  successful per-document batches stay in the Vector_Store when a later
  batch fails.
* :meth:`Pipeline.ask_with_matches` centralises validation (non-string,
  empty / whitespace-only, or stripped length > 4000 raise
  :class:`ValueError` before the Retriever is called), invokes the
  Retriever exactly once, invokes the Generator exactly once, and returns
  a ``(Answer, tuple[ChunkMatch, ...])`` pair so callers like the
  Streamlit UI can render both the answer and the retrieved matches.
* :meth:`Pipeline.ask` is a thin delegator that calls
  :meth:`ask_with_matches` and returns only the answer, preserving the
  Requirement 8.2 contract for ``ask``.
"""

from __future__ import annotations

import inspect
import typing
from pathlib import Path
from typing import Iterable, Sequence

from .models import Answer, ChunkMatch
from .protocols import (
    Chunker,
    DocumentLoader,
    Embedder,
    Generator,
    Retriever,
    VectorStore,
)


# Maximum length of the stripped question string accepted by ``ask`` and
# ``ask_with_matches`` (Requirement 8.2).
_QUESTION_MAX_LENGTH = 4000


# ---------------------------------------------------------------------------
# Protocol signature helpers
# ---------------------------------------------------------------------------


# The set of Protocol methods that must be signature-matched for each stage.
# Kept as a module-level mapping so the check is trivially extensible if a
# new method is ever added to a Protocol (at which point this table, the
# Protocol itself, and the stage implementations all move together).
_PROTOCOL_METHODS: dict[type, tuple[str, ...]] = {
    DocumentLoader: ("load",),
    Chunker: ("split",),
    Embedder: ("embed", "embed_query"),
    VectorStore: ("upsert", "query"),
    Retriever: ("retrieve",),
    Generator: ("generate",),
}


def _expected_signature(protocol: type, method_name: str) -> inspect.Signature:
    """Return the Protocol's signature for ``method_name`` with ``self`` removed.

    :func:`inspect.signature` on an unbound Protocol method includes the
    implicit ``self`` parameter. The concrete implementation's bound method
    does not, so we strip it before comparing.
    """

    raw = inspect.signature(getattr(protocol, method_name))
    params = list(raw.parameters.values())
    if params and params[0].name == "self":
        params = params[1:]
    return raw.replace(parameters=params)


def _format_param(parameter: inspect.Parameter) -> str:
    """Render a parameter as ``name: annotation`` (or just ``name``) for errors."""

    if parameter.annotation is inspect.Parameter.empty:
        return parameter.name
    return f"{parameter.name}: {parameter.annotation!s}"


def _format_signature(signature: inspect.Signature) -> str:
    """Render a signature for error messages without leaking object reprs."""

    param_parts = ", ".join(_format_param(p) for p in signature.parameters.values())
    if signature.return_annotation is inspect.Signature.empty:
        return f"({param_parts})"
    return f"({param_parts}) -> {signature.return_annotation!s}"


def _resolved_hints(func: object) -> dict[str, object]:
    """Return ``typing.get_type_hints`` for ``func`` with forward refs resolved.

    ``func`` may be a bound method, an unbound function, or a Protocol's
    unbound method. Returns ``{}`` when the target lacks annotations or
    cannot be resolved; the caller treats absence the same as
    :data:`inspect.Parameter.empty`.
    """

    target = getattr(func, "__func__", func)
    try:
        return typing.get_type_hints(target)
    except Exception:
        return {}


def _normalise_annotation(
    param: inspect.Parameter,
    hints: dict[str, object],
) -> str:
    """Return a canonical string form of ``param``'s annotation.

    When ``hints`` contains a resolved type for the parameter name we
    render that (``repr``-equivalent) so ``pathlib.Path``, ``Path``, and
    the string ``"Path"`` all normalise to the same canonical output.
    """

    resolved = hints.get(param.name, inspect.Parameter.empty)
    if resolved is not inspect.Parameter.empty:
        return str(resolved)
    if param.annotation is inspect.Parameter.empty:
        return "<empty>"
    return str(param.annotation)


def _normalise_return(
    signature: inspect.Signature,
    hints: dict[str, object],
) -> str:
    """Return a canonical string form of the signature's return annotation."""

    resolved = hints.get("return", inspect.Signature.empty)
    if resolved is not inspect.Signature.empty:
        return str(resolved)
    if signature.return_annotation is inspect.Signature.empty:
        return "<empty>"
    return str(signature.return_annotation)


def _assert_implements(obj: object, protocol: type) -> None:
    """Assert that ``obj`` satisfies ``protocol`` at both the attribute and signature level.

    The helper performs two checks, both of which must succeed:

    1. ``isinstance(obj, protocol)`` — verifies that every method name
       declared on the ``runtime_checkable`` Protocol is present on
       ``obj``. This catches the "missing method" case cheaply.
    2. For every method listed in :data:`_PROTOCOL_METHODS` for the given
       Protocol, compare :func:`inspect.signature` on the concrete bound
       method against the Protocol's unbound method signature (with
       ``self`` removed). Parameter *names*, parameter *annotations*, and
       the return annotation must all match.

       Annotations are resolved via :func:`typing.get_type_hints` on both
       sides before comparison so that ``Path`` (imported in one module)
       and ``pathlib.Path`` (imported in another) and the string
       ``"Path"`` under ``from __future__ import annotations`` all
       compare equal. Parameters whose annotation is unresolvable or
       absent are normalised to ``"<empty>"`` and still compared, so a
       stage that drops a type annotation is NOT silently accepted when
       the Protocol declares one.

    Raises:
        TypeError: If either check fails. The message names the offending
            stage object (via ``repr``), the Protocol class name, and —
            for a signature mismatch — the expected and actual signatures.
    """

    # --- Step 1: runtime-checkable isinstance check --------------------------
    if not isinstance(obj, protocol):
        raise TypeError(
            f"stage {obj!r} does not satisfy Protocol {protocol.__name__}"
        )

    # --- Step 2: deep signature check ---------------------------------------
    method_names = _PROTOCOL_METHODS.get(protocol)
    if method_names is None:
        # Defensive fallback: an unknown Protocol is still guarded by the
        # ``isinstance`` check above. We intentionally do not silently pass
        # here — hitting this branch means ``_PROTOCOL_METHODS`` fell out of
        # sync with the Protocol surface, which is a bug to surface loudly.
        raise TypeError(
            f"no method list registered for Protocol {protocol.__name__}"
        )

    for method_name in method_names:
        expected_method = getattr(protocol, method_name)
        expected_sig = _expected_signature(protocol, method_name)
        expected_hints = _resolved_hints(expected_method)

        actual_method = getattr(obj, method_name)
        actual_sig = inspect.signature(actual_method)
        actual_hints = _resolved_hints(actual_method)

        expected_params = list(expected_sig.parameters.values())
        actual_params = list(actual_sig.parameters.values())

        # Parameter count must match. This is the cheapest rejection and
        # gives a clear, scoped error when the contract is off by one.
        if len(expected_params) != len(actual_params):
            raise TypeError(
                f"stage {obj!r} method {method_name!r} signature mismatch: "
                f"expected {_format_signature(expected_sig)}, "
                f"got {_format_signature(actual_sig)}"
            )

        for expected_param, actual_param in zip(expected_params, actual_params):
            # Parameter name must match exactly.
            if expected_param.name != actual_param.name:
                raise TypeError(
                    f"stage {obj!r} method {method_name!r} signature mismatch: "
                    f"expected {_format_signature(expected_sig)}, "
                    f"got {_format_signature(actual_sig)}"
                )
            # Compare annotations after resolving forward references on
            # both sides so ``Path`` and ``"Path"`` and ``pathlib.Path``
            # all normalise to the same canonical string.
            expected_ann = _normalise_annotation(expected_param, expected_hints)
            actual_ann = _normalise_annotation(actual_param, actual_hints)
            if expected_ann != actual_ann:
                raise TypeError(
                    f"stage {obj!r} method {method_name!r} signature mismatch: "
                    f"expected {_format_signature(expected_sig)}, "
                    f"got {_format_signature(actual_sig)}"
                )

        # Return annotation must match after forward-ref resolution.
        expected_ret = _normalise_return(expected_sig, expected_hints)
        actual_ret = _normalise_return(actual_sig, actual_hints)
        if expected_ret != actual_ret:
            raise TypeError(
                f"stage {obj!r} method {method_name!r} signature mismatch: "
                f"expected {_format_signature(expected_sig)}, "
                f"got {_format_signature(actual_sig)}"
            )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class Pipeline:
    """Wire the six RAG stages together and expose ``ingest``/``ask``.

    The constructor accepts every stage as a keyword-only argument so that
    call sites read as documentation (no positional-argument-order bugs
    when a developer swaps a stage).

    The constructor runs :func:`_assert_implements` on each stage and
    raises :class:`TypeError` when any stage is missing or does not match
    the corresponding Protocol's signatures, satisfying Requirement 1.6
    and Requirement 8.6.
    """

    def __init__(
        self,
        *,
        document_loader: DocumentLoader,
        chunker: Chunker,
        embedder: Embedder,
        vector_store: VectorStore,
        retriever: Retriever,
        generator: Generator,
    ) -> None:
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

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    def ingest(self, paths: Path | str | Iterable[Path | str]) -> int:
        """Ingest every supported document under ``paths`` and return the chunk count.

        ``paths`` may be a single path-like (``str`` or :class:`pathlib.Path`)
        or an iterable of path-like values. Per Requirement 8.1 the Pipeline
        accepts either shape and normalises the input internally. An iterable
        whose length is not exactly ``1`` raises :class:`ValueError` with a
        message naming the received length.

        For every loaded :class:`Document` the Chunker is invoked; documents
        where the Chunker raises :class:`ValueError` (the empty-document
        case from Requirement 3.10) are skipped silently and do not
        increment the return count. All other exceptions raised by the
        Chunker, Embedder, or Vector_Store propagate unchanged
        (Requirement 8.3).

        The per-document loop calls ``Embedder.embed`` and
        ``VectorStore.upsert`` once per document batch. When either raises,
        the exception propagates and the failing batch's chunks are NOT
        persisted; any batches that completed in prior iterations remain
        in the Vector_Store.

        Args:
            paths: Root directory to walk, or an iterable containing exactly
                one root directory.

        Returns:
            The total number of chunks persisted across all successful
            per-document batches during this call.

        Raises:
            ValueError: If ``paths`` is an iterable whose length is not
                exactly ``1``.
        """

        # Normalise the input shape (Requirement 8.1).
        if isinstance(paths, (str, Path)):
            directory = Path(paths)
        else:
            # Materialise the iterable so we can report the length if we
            # reject it, and so we do not accidentally consume a generator
            # twice in the error path.
            seq = list(paths)
            if len(seq) != 1:
                raise ValueError(
                    f"ingest accepts exactly one directory path, got {len(seq)}"
                )
            directory = Path(seq[0])

        documents = self._loader.load(directory)

        persisted = 0
        for document in documents:
            # Requirement 3.10: an empty document raises ``ValueError``
            # from the Chunker. The Pipeline skips such documents so a
            # single empty source file never aborts a whole ingest run.
            try:
                chunks = self._chunker.split(document)
            except ValueError:
                continue

            # Embedder and Vector_Store failures propagate unchanged
            # (Requirement 8.3). We intentionally do not wrap these calls
            # in try/except — the caller (CLI/UI adapter) decides how to
            # surface the failure.
            vectors = self._embedder.embed(chunks)
            self._store.upsert(chunks, vectors)
            persisted += len(chunks)

        return persisted

    # ------------------------------------------------------------------
    # Ask
    # ------------------------------------------------------------------

    def ask_with_matches(
        self,
        question: str,
    ) -> tuple[Answer, Sequence[ChunkMatch]]:
        """Answer ``question`` and return both the :class:`Answer` and retrieved matches.

        This method centralises question validation so :meth:`ask` can be a
        thin delegator. Requirement 8.2 requires that ``question`` be a
        string whose length after stripping surrounding whitespace is in
        ``[1, 4000]``. A failure at this point raises :class:`ValueError`
        **before** the Retriever or Generator is invoked, satisfying
        Requirement 8.4.

        When validation succeeds the Retriever is invoked exactly once and
        the Generator is invoked exactly once. Exceptions raised by either
        propagate unchanged (Requirement 8.5); no partial answer is ever
        returned.

        Returns:
            A tuple ``(answer, matches)`` where ``answer`` is the
            :class:`Answer` produced by the Generator and ``matches`` is a
            ``tuple`` of :class:`ChunkMatch` in the order returned by the
            Retriever. The Streamlit UI uses the match tuple to render its
            "Retrieved passages" panel.
        """

        # Validate type first so a non-string argument fails fast with a
        # clean message, independent of any ``.strip()`` call that would
        # otherwise raise ``AttributeError``.
        if not isinstance(question, str):
            raise ValueError(
                f"question must be a string, got {type(question).__name__}"
            )

        stripped = question.strip()
        if len(stripped) == 0:
            raise ValueError("question must not be empty or whitespace-only")
        if len(stripped) > _QUESTION_MAX_LENGTH:
            raise ValueError(
                "question length after stripping must be at most "
                f"{_QUESTION_MAX_LENGTH} characters, got {len(stripped)}"
            )

        matches = self._retriever.retrieve(question)
        answer = self._generator.generate(question, matches)
        return answer, tuple(matches)

    def ask(self, question: str) -> Answer:
        """Answer ``question`` and return only the :class:`Answer`.

        Thin delegator to :meth:`ask_with_matches` so all question
        validation lives in one place. The Requirement 8.2 contract for
        ``ask`` — return just the Generator's answer object — is preserved
        exactly by discarding the match tuple.
        """

        answer, _matches = self.ask_with_matches(question)
        return answer
