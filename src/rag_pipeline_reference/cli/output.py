"""Output formatters for the ``rag-ref`` CLI.

All functions here return strings; the CLI's ``main.py`` is responsible for
choosing stdout vs. stderr. Keeping formatting separated from I/O keeps the
CLI side easy to unit-test via ``subprocess.run`` (task 12.3).
"""

from __future__ import annotations

from ..models import Answer


def format_ingest_result(documents_loaded: int, chunks_persisted: int) -> str:
    """Format the successful ``rag-ref ingest`` output.

    Args:
        documents_loaded: Count of Documents the loader emitted.
        chunks_persisted: Count of Chunks persisted by the Vector_Store
            during this call (the return value of Pipeline.ingest).

    Returns:
        A short human-readable string.
    """
    return (
        f"Loaded {documents_loaded} document(s); "
        f"persisted {chunks_persisted} chunk(s)."
    )


def format_ask_result(answer: Answer) -> str:
    """Format the successful ``rag-ref ask`` output.

    Prints the answer text, followed by a ``Sources:`` section only when
    ``answer.sources`` is non-empty (Requirements 9.4, 9.5).

    Args:
        answer: The ``Answer`` returned by ``Pipeline.ask``.

    Returns:
        A single string suitable for printing to stdout. May contain
        newlines.
    """
    parts: list[str] = [answer.text]
    if answer.sources:
        parts.append("")
        parts.append("Sources:")
        for ref in answer.sources:
            parts.append(f"  - {ref.source_path} [chunk_id={ref.chunk_id}]")
    return "\n".join(parts)
