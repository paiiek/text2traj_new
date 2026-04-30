"""Top-level conftest: make the package importable without an editable install."""
from __future__ import annotations

import pathlib
import sys

_root = pathlib.Path(__file__).parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
