"""Shared pytest setup: src layout is wired via pyproject pythonpath."""

import sys
from pathlib import Path

# Belt-and-braces for running pytest without the pyproject config.
SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
