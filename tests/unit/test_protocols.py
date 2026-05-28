"""AST-level and runtime checks on the package's SDK-free seam layer.

These tests enforce the import-graph invariant from the design: the
Protocol module plus the four seam-layer modules (models, config,
pipeline, factory) must NEVER import boto3, chromadb, or pypdf. Those
imports belong exclusively to the stage modules that own them.

Tests run offline; no AWS creds or Bedrock access required.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from rag_pipeline_reference.protocols import (
    Chunker,
    DocumentLoader,
    Embedder,
    Generator,
    Retriever,
    VectorStore,
)


_FORBIDDEN_MODULES = frozenset({"boto3", "botocore", "chromadb", "pypdf"})
_PACKAGE_ROOT = (
    Path(__file__).resolve().parent.parent.parent
    / "src"
    / "rag_pipeline_reference"
)

_SEAM_LAYER_FILES = [
    _PACKAGE_ROOT / "protocols.py",
    _PACKAGE_ROOT / "models.py",
    _PACKAGE_ROOT / "config.py",
    _PACKAGE_ROOT / "pipeline.py",
    _PACKAGE_ROOT / "factory.py",
]


def _imported_module_names(tree: ast.AST) -> set[str]:
    """Return every top-level module name imported anywhere in ``tree``.

    Covers both ``import X`` / ``import X.Y`` and ``from X import ...``
    / ``from X.Y import ...`` forms by returning only the leftmost
    dotted component.
    """

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:  # from . import X / from .mod import Y
                continue
            # Only flag absolute imports; relative imports (``level > 0``)
            # cannot target third-party packages.
            if node.level == 0:
                names.add(node.module.split(".", 1)[0])
    return names


@pytest.mark.parametrize("path", _SEAM_LAYER_FILES, ids=lambda p: p.name)
def test_seam_layer_does_not_import_vendor_sdks(path: Path) -> None:
    """protocols, models, config, pipeline, and factory must not import SDK libs."""
    assert path.exists(), f"expected seam-layer file missing: {path}"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = _imported_module_names(tree)
    forbidden = imported & _FORBIDDEN_MODULES
    assert not forbidden, (
        f"{path.name} imports forbidden vendor SDK(s): {sorted(forbidden)}"
    )


_PROTOCOL_METHODS = {
    DocumentLoader: {"load"},
    Chunker: {"split"},
    Embedder: {"embed", "embed_query"},
    VectorStore: {"upsert", "query"},
    Retriever: {"retrieve"},
    Generator: {"generate"},
}


@pytest.mark.parametrize(
    "protocol, expected_methods",
    _PROTOCOL_METHODS.items(),
    ids=lambda x: x.__name__ if isinstance(x, type) else "",
)
def test_protocol_is_runtime_checkable_with_expected_methods(
    protocol: type, expected_methods: set[str]
) -> None:
    """Every Protocol is runtime_checkable and exposes the expected methods."""
    # `runtime_checkable` sets the private ``_is_runtime_protocol`` attr.
    assert getattr(protocol, "_is_runtime_protocol", False), (
        f"{protocol.__name__} is not @runtime_checkable"
    )
    # Each method name must be a callable attribute on the Protocol class.
    for name in expected_methods:
        assert callable(getattr(protocol, name, None)), (
            f"{protocol.__name__} missing expected method {name!r}"
        )
