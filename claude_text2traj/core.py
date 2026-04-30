"""Core entry: `text_to_traj(text, backend=None) -> list[dict]`.

`_PROMPT_VERSION` participates in cache and cassette keys. Bump it whenever ANY of:
  - SYSTEM_PROMPT string in `backends/claude.py`
  - FEW_SHOT_EXAMPLES list in `backends/claude.py`
changes. Tool input_schema changes are tracked separately via `tool_def_version` (sha256-derived
in `schema.py`). Bumping `_PROMPT_VERSION` invalidates the prompt-cache and forces re-record of
all RecordedBackend cassettes.

v1 Phase 1.3: added metaphor + multi-source few-shots.
"""
from __future__ import annotations

import threading

from claude_text2traj.backends import BackendInterface

# Bump on SYSTEM_PROMPT or FEW_SHOT_EXAMPLES change. See module docstring above.
_PROMPT_VERSION = "2"

_DEFAULT_BACKEND: BackendInterface | None = None
_DEFAULT_BACKEND_LOCK = threading.Lock()


def _get_default_backend() -> BackendInterface:
    """Lazily instantiate (and cache) the default ClaudeBackend.

    Thread-safe: two concurrent first-callers race the lock, only one constructs the backend.
    Callers wanting per-call configuration must pass `backend=...` explicitly.
    """
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is not None:
        return _DEFAULT_BACKEND
    with _DEFAULT_BACKEND_LOCK:
        if _DEFAULT_BACKEND is None:
            from claude_text2traj.backends.claude import ClaudeBackend  # avoid import on import
            _DEFAULT_BACKEND = ClaudeBackend()
        return _DEFAULT_BACKEND


def text_to_traj(text: str, backend: BackendInterface | None = None) -> list[dict]:
    """Convert natural-language `text` into a validated keyframe list.

    Returns a list of dicts: `[{t, az, el, dist, gain}, ...]`.
      - Single-instant scenes → exactly one keyframe.
      - Time-evolving scenes  → multiple keyframes, `t` non-decreasing.

    Raises ValueError on empty/whitespace input. Backend exceptions propagate
    (`ClaudeTextToTrajError` and subclasses) — see `errors.py`.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text_to_traj requires non-empty text")
    if backend is None:
        backend = _get_default_backend()
    return backend.generate(text)


def text_to_sources(text: str, backend: BackendInterface | None = None) -> list[dict]:
    """Convert natural-language `text` into a list of labelled source trajectories.

    Returns: [{label: str, keyframes: [{t, az, el, dist, gain}, ...]}, ...]

    Raises ValueError on empty/whitespace input. Backend exceptions propagate.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text_to_sources requires non-empty text")
    if backend is None:
        backend = _get_default_backend()
    return backend.generate_sources(text)


def _reset_default_backend_for_tests() -> None:
    """Test hook: clear the lazy singleton so the next call constructs a fresh backend."""
    global _DEFAULT_BACKEND
    with _DEFAULT_BACKEND_LOCK:
        _DEFAULT_BACKEND = None


__all__ = ["text_to_traj", "text_to_sources", "_PROMPT_VERSION"]
