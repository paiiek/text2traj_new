"""CLI: `python -m claude_text2traj 'text'` -> JSON keyframe list to stdout.

Exit codes (also documented in README):
  0 — success; one valid JSON document on stdout.
  1 — invalid input (empty/whitespace text).
  2 — backend or schema error after the application-level retry.
  3 — auth/network failure (BackendError surfaced from the SDK).
  4 — unexpected internal error (any other exception).

stdout carries ONLY one JSON document. All logging goes to stderr.
"""
from __future__ import annotations

import json
import logging
import sys

from claude_text2traj.core import text_to_traj
from claude_text2traj.errors import (
    BackendError,
    ClaudeTextToTrajError,
)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(message)s")
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m claude_text2traj '<text>'", file=sys.stderr)
        return 1
    text = args[0]
    try:
        kfs = text_to_traj(text)
    except ValueError as e:
        print(f"input error: {e}", file=sys.stderr)
        return 1
    except BackendError as e:
        # Auth / network / SDK-shape failures
        msg = str(e).lower()
        if any(k in msg for k in ("auth", "credential", "unauthorized", "permission", "network", "timeout")):
            print(f"auth/network error: {e}", file=sys.stderr)
            return 3
        print(f"backend error: {e}", file=sys.stderr)
        return 2
    except ClaudeTextToTrajError as e:
        print(f"validation error after retry: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"unexpected error: {type(e).__name__}: {e}", file=sys.stderr)
        return 4

    json.dump(kfs, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
