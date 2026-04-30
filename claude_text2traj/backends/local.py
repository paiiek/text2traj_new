"""LocalBackend — Phase 2 placeholder.

Implements the BackendInterface signature so callers can swap in a distilled local model
without changing the call site. v0 raises NotImplementedError on generate.
"""
from __future__ import annotations

from claude_text2traj.backends import BackendInterface


class LocalBackend(BackendInterface):
    def __init__(self, model_path: str = ""):
        self._model_path = model_path

    @property
    def name(self) -> str:
        return f"local:{self._model_path or 'unset'}"

    def generate(self, text: str) -> list[dict]:
        raise NotImplementedError("LocalBackend is a Phase 2 placeholder; v0 has no local model.")

    def generate_sources(self, text: str) -> list[dict]:
        raise NotImplementedError("LocalBackend does not support multi-source; Phase 5 placeholder.")


__all__ = ["LocalBackend"]
