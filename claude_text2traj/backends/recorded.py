"""RecordedBackend — replays cassette JSON for offline deterministic tests.

Cassette key (iter3-#15): sha256(text || _PROMPT_VERSION || tool_def_version())[:16].
Mirrors the eval-cache key surface so prompt-surface edits invalidate stale cassettes.

Cassette schema (current):
  {
    "recorded_at": "2026-04-27T12:00:00Z",   # ISO timestamp (TTL policy: 30 days)
    "text": "<original prompt>",
    "messages_trace": [...],                 # optional: tool_use + tool_result(is_error=True)
    "keyframes": [{"t":..., "az":..., "el":..., "dist":..., "gain":...}, ...]
  }

Legacy plain-list cassettes (`[{...keyframe...}, ...]`) are also accepted.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

from claude_text2traj.backends import BackendInterface
from claude_text2traj.errors import BackendError


def cassette_key(text: str) -> str:
    """Derive the cassette filename hash from text + prompt-version + tool-def-version."""
    # Lazy imports to avoid a hard core <-> backends cycle at package import time.
    from claude_text2traj.core import _PROMPT_VERSION
    from claude_text2traj.schema import tool_def_version

    payload = f"{text}||{_PROMPT_VERSION}||{tool_def_version()}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class RecordedBackend(BackendInterface):
    def __init__(self, cassette_dir: str | pathlib.Path):
        self._dir = pathlib.Path(cassette_dir)

    @property
    def name(self) -> str:
        return f"recorded:{self._dir.name}"

    def generate(self, text: str) -> list[dict]:
        h = cassette_key(text)
        path = self._dir / f"{h}.json"
        if not path.exists():
            raise BackendError(
                f"no cassette for hash {h} (text={text!r}); "
                f"prompt-surface may have changed — re-record."
            )
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "keyframes" in data:
            return data["keyframes"]
        if isinstance(data, list):
            return data  # legacy plain-list format
        raise BackendError(f"cassette {path} has unrecognized schema: {type(data).__name__}")

    def generate_sources(self, text: str) -> list[dict]:
        """Look up cassette by the same key; expect {sources: [...]} or a top-level list of source dicts."""
        h = cassette_key(text)
        path = self._dir / f"{h}.json"
        if not path.exists():
            raise BackendError(
                f"no cassette for hash {h} (text={text!r}); "
                f"prompt-surface may have changed — re-record."
            )
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "sources" in data:
            return data["sources"]
        if isinstance(data, list) and all(isinstance(s, dict) and "label" in s for s in data):
            return data  # legacy top-level list-of-source-dicts
        raise BackendError(
            f"cassette {path} does not contain a 'sources' key or a list of source dicts"
        )


__all__ = ["RecordedBackend", "cassette_key"]
