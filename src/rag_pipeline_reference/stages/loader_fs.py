"""Default :class:`DocumentLoader` implementation backed by the local filesystem.

This module implements :class:`FilesystemDocumentLoader`, which walks a
directory on disk and emits one :class:`~rag_pipeline_reference.models.Document`
per supported source file.  The loader satisfies Requirement 2 of the RAG
pipeline reference:

* **Req 2.1** — recursive walk without following symbolic links, filtering
  ``.txt`` and ``.pdf`` files via a case-insensitive extension match.
* **Req 2.2** — emits one :class:`Document` per ``.txt`` file, decoded as
  UTF-8, tagged with mime type ``text/plain``.
* **Req 2.3** — emits one :class:`Document` per ``.pdf`` file, extracting
  text from every page in ascending page order, joining with a single
  ``\\n``, tagging with mime type ``application/pdf``, and recording the
  total page count.
* **Req 2.4** — per-file decode/parse failures are logged at ``WARNING``
  level and skipped; the batch is never aborted for one bad file.
* **Req 2.5** — when the supplied directory does not exist, is not a
  directory, or is not readable by the current process, a
  :class:`DocumentLoadError` is raised.  The CLI adapter translates this
  to a non-zero exit code.

Alongside the Bedrock Embedder, the Bedrock Generator, and the Chroma
vector store, this module is the only one permitted to import a
third-party SDK — in this case, :mod:`pypdf`.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Sequence

import pypdf

from ..errors import DocumentLoadError
from ..models import Document


_TXT_EXTENSION = ".txt"
_PDF_EXTENSION = ".pdf"
_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({_TXT_EXTENSION, _PDF_EXTENSION})


def _doc_id(path: Path) -> str:
    """Return the stable :class:`Document` id for ``path``.

    The id is the first 16 hex characters of the SHA-1 digest of the
    absolute source path, matching the identity convention documented on
    :class:`rag_pipeline_reference.models.Document`.
    """

    absolute_source_path = str(path.resolve())
    return hashlib.sha1(absolute_source_path.encode("utf-8")).hexdigest()[:16]


class FilesystemDocumentLoader:
    """Load documents from a local directory tree.

    Parameters:
        logger: Optional :class:`logging.Logger` used to report per-file
            failures.  Defaults to ``logging.getLogger(__name__)``.

    The loader does not follow symbolic links (Requirement 2.1).  File
    paths are sorted lexicographically before processing so the emitted
    :class:`Document` sequence is deterministic across runs, which makes
    downstream chunk ids stable as well.
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger if logger is not None else logging.getLogger(__name__)

    def load(self, directory: Path) -> Sequence[Document]:
        """Return one :class:`Document` per supported file under ``directory``.

        Args:
            directory: Root directory to walk.

        Returns:
            A tuple of :class:`Document` records, one per successfully
            loaded file, in deterministic (lexicographic) path order.

        Raises:
            DocumentLoadError: If ``directory`` does not exist, is not a
                directory, or is not readable by the current process
                (Requirement 2.5).
        """

        directory = Path(directory)
        self._validate_directory(directory)

        file_paths = self._collect_supported_files(directory)

        documents: list[Document] = []
        for path in file_paths:
            extension = path.suffix.lower()
            try:
                if extension == _TXT_EXTENSION:
                    documents.append(self._read_txt(path))
                elif extension == _PDF_EXTENSION:
                    documents.append(self._extract_pdf(path))
                # Any other extension was already filtered out above.
            except Exception as exc:  # noqa: BLE001 - per-file failure isolation (Req 2.4)
                # Req 2.4: log the absolute path and the underlying error,
                # then continue so one bad file never aborts the batch.
                self._logger.warning(
                    "Failed to load %s: %s",
                    str(path.resolve()),
                    exc,
                )
                continue

        return tuple(documents)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _validate_directory(self, directory: Path) -> None:
        """Raise :class:`DocumentLoadError` when ``directory`` cannot be read.

        Checks existence, directory-ness, and readability in that order,
        and reports the first violation with a message naming both the
        offending path and the failure reason.
        """

        if not directory.exists():
            raise DocumentLoadError(
                f"input directory does not exist: {directory}"
            )
        if not directory.is_dir():
            raise DocumentLoadError(
                f"input path is not a directory: {directory}"
            )
        if not os.access(directory, os.R_OK):
            raise DocumentLoadError(
                f"input directory is not readable: {directory}"
            )

    def _collect_supported_files(self, directory: Path) -> list[Path]:
        """Return the sorted list of ``.txt`` / ``.pdf`` files under ``directory``.

        Uses ``os.walk(followlinks=False)`` per Requirement 2.1 so symbolic
        links are not traversed.  Extension matching is case-insensitive.
        The resulting list is sorted lexicographically by the resolved
        absolute path string so the emitted document order is deterministic.
        """

        collected: list[Path] = []
        for dirpath, _dirnames, filenames in os.walk(directory, followlinks=False):
            for filename in filenames:
                # Case-insensitive extension match (Req 2.1).
                suffix = os.path.splitext(filename)[1].lower()
                if suffix in _SUPPORTED_EXTENSIONS:
                    collected.append(Path(dirpath) / filename)

        collected.sort(key=lambda p: str(p))
        return collected

    def _read_txt(self, path: Path) -> Document:
        """Emit a :class:`Document` for a ``.txt`` file (Requirement 2.2)."""

        text = path.read_text(encoding="utf-8")
        absolute_source_path = str(path.resolve())
        return Document(
            id=_doc_id(path),
            source_path=absolute_source_path,
            text=text,
            mime_type="text/plain",
            page_count=None,
        )

    def _extract_pdf(self, path: Path) -> Document:
        """Emit a :class:`Document` for a ``.pdf`` file (Requirement 2.3).

        Every page is extracted via :meth:`pypdf.PageObject.extract_text`,
        coerced to an empty string when ``pypdf`` returns ``None``, and
        joined with a single ``\\n`` separator in ascending page order.
        The total page count is recorded on the emitted :class:`Document`.
        """

        reader = pypdf.PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages)
        absolute_source_path = str(path.resolve())
        return Document(
            id=_doc_id(path),
            source_path=absolute_source_path,
            text=text,
            mime_type="application/pdf",
            page_count=len(reader.pages),
        )
