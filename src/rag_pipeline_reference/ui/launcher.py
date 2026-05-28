"""Launcher for the ``rag-ref-ui`` console script.

This module backs the ``rag-ref-ui`` entry point declared in ``pyproject.toml``
by rewriting ``sys.argv`` to ``streamlit run <path-to-app.py>`` and calling
``streamlit.web.cli.main()``. By default Streamlit binds to
``http://localhost:8501``. No arguments are forwarded from the invoker in
this reference implementation — users who want non-default bind addresses
or custom configuration can run ``streamlit run`` against ``app.py``
directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit.web.cli as stcli


def main() -> None:
    """Launch the Streamlit server against ``app.py``."""
    app_path = Path(__file__).parent / "app.py"
    sys.argv = ["streamlit", "run", str(app_path)]
    sys.exit(stcli.main())
