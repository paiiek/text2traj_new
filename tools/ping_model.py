"""Step 0 — verify the configured Claude model id resolves before the rest of v0 runs.

Re-run on every SDK upgrade or model-id change. Exits 0 on pass, non-zero on assertion failure.

Usage:
    /home/seung/miniforge3/bin/python3 tools/ping_model.py            # default model id
    MODEL=claude-sonnet-4-5 /home/seung/miniforge3/bin/python3 tools/ping_model.py
"""
from __future__ import annotations

import os
import sys

DEFAULT_MODEL = "claude-sonnet-4-6"


def main() -> int:
    try:
        import anthropic
    except ImportError as e:
        print(f"FAIL: anthropic SDK not importable: {e}", file=sys.stderr)
        return 2

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("FAIL: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 3

    model = os.environ.get("MODEL", DEFAULT_MODEL)
    client = anthropic.Anthropic(timeout=30.0)
    try:
        r = client.messages.create(
            model=model,
            max_tokens=8,
            messages=[{"role": "user", "content": "ping"}],
        )
    except Exception as e:
        print(f"FAIL: messages.create raised: {type(e).__name__}: {e}", file=sys.stderr)
        return 4

    # `end_turn` (full response) and `max_tokens` (truncated by our 8-token cap) both prove the model is alive.
    assert r.stop_reason in {"end_turn", "max_tokens"}, f"unexpected stop_reason: {r.stop_reason}"
    assert r.model.startswith("claude-sonnet-4"), f"resolved to unexpected model: {r.model}"

    print(f"OK: requested={model} resolved={r.model} stop={r.stop_reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
