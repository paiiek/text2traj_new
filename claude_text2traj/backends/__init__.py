"""Backend abstraction.

`BackendInterface` is the contract every backend implements. v0 ships:
  - ClaudeBackend     — Anthropic Sonnet 4.6 + tool_use (real, costs API calls)
  - RecordedBackend   — replays cassette JSON by content-hash (offline tests)
  - LocalBackend      — Phase 2 placeholder (raises NotImplementedError)
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class BackendInterface(ABC):
    @abstractmethod
    def generate(self, text: str) -> list[dict]:
        """Return a validated list of keyframe dicts for the given input text."""

    def generate_sources(self, text: str) -> list[dict]:
        """Return a validated list of {label, keyframes} source dicts.

        Backends that do not implement multi-source raise NotImplementedError by default.
        Override in concrete backends that support `emit_sources`.
        """
        raise NotImplementedError("backend does not support multi-source")

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable identifier used in eval logs (e.g., `'claude:claude-sonnet-4-6@tool_use'`)."""


__all__ = ["BackendInterface"]
