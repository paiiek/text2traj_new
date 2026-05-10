"""AC-Tree2-D2 — UI accessibility verification.

Boots uvicorn with the run9 adapter, asserts:
  (a) GET /          -> 200 + HTML body bytes-equal to static/index.html
  (b) POST /generate -> 200 + JSON with `sources` key (round-trip works)

Emits a short evidence block to stdout, suitable for capture into
`docs/v2_closure_ui.txt`. Not a pytest. Cousin of `scripts/smoke_api_warm.py`.

Usage:
    CUDA_VISIBLE_DEVICES=1 python scripts/verify_ui.py \
        --adapter train/adapters/run9/final_epoch3 \
        > docs/v2_closure_ui.txt
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = REPO_ROOT / "static" / "index.html"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.URLError:
        return 0, b""
    except Exception:  # noqa: BLE001
        return -1, b""


def _http_post_json(url: str, payload: dict, timeout: float = 60.0) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8")
            return r.status, json.loads(body)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except json.JSONDecodeError as e:
        return -1, f"JSONDecodeError: {e!r}"


def main() -> int:
    p = argparse.ArgumentParser(description="UI verification (AC-Tree2-D2)")
    p.add_argument("--adapter", default="train/adapters/run9/final_epoch3")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--text", default="A car passes from left to right")
    p.add_argument("--warm-timeout", type=float, default=120.0)
    args = p.parse_args()

    if not INDEX_PATH.is_file():
        print(f"FATAL: {INDEX_PATH} missing", file=sys.stderr)
        return 1
    expected_html = INDEX_PATH.read_bytes()

    adapter = (REPO_ROOT / args.adapter).resolve()
    if not adapter.is_dir():
        print(f"FATAL: adapter not found: {adapter}", file=sys.stderr)
        return 1

    port = args.port or _free_port()
    base = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["T2T_ADAPTER_PATH"] = str(adapter)
    env["T2T_BASE_MODEL_ID"] = args.base_model
    env["PYTHONPATH"] = str(REPO_ROOT)

    log_path = REPO_ROOT / ".omc/state/d2_uvicorn.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w")
    cmd = [sys.executable, "-m", "uvicorn", "claude_text2traj.api.server:app",
           "--host", "127.0.0.1", "--port", str(port), "--log-level", "error"]
    proc = subprocess.Popen(cmd, env=env, cwd=str(REPO_ROOT),
                            stdout=log_fh, stderr=subprocess.STDOUT, text=True)
    start = time.monotonic()
    try:
        while time.monotonic() - start < args.warm_timeout:
            if proc.poll() is not None:
                log_fh.flush()
                tail = log_path.read_text(errors="replace")[-1500:]
                print(f"[verify] uvicorn died early; tail:\n{tail}", file=sys.stderr)
                return 2
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2.0) as r:
                    body = json.loads(r.read().decode("utf-8"))
                    if body.get("backend"):
                        break
            except urllib.error.URLError:
                pass
            time.sleep(2.0)
        else:
            print(f"[verify] FATAL: warm timeout {args.warm_timeout}s", file=sys.stderr)
            return 2
        warmup_s = time.monotonic() - start

        # (a) GET /
        s_index, body_index = _http_get(f"{base}/", timeout=10.0)
        index_match = (body_index == expected_html)
        index_size = len(body_index)
        # (b) POST /generate
        s_gen, body_gen = _http_post_json(f"{base}/generate", {"text": args.text})
        n_sources = (
            len(body_gen["sources"]) if isinstance(body_gen, dict)
            and isinstance(body_gen.get("sources"), list) else -1
        )

        print("# AC-Tree2-D2 — UI verification (run9 adapter, GPU1)")
        print(f"# date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"# adapter: {adapter}")
        print(f"# base: {args.base_model}")
        print(f"# port: {port}")
        print(f"# warmup_s: {warmup_s:.2f}")
        print()
        print("## (a) GET /")
        print(f"status:        {s_index}")
        print(f"body_size:     {index_size} bytes")
        print(f"bytes_eq_static_index_html: {index_match}")
        print(f"static/index.html: {len(expected_html)} bytes ({INDEX_PATH})")
        print()
        print("## (b) POST /generate")
        print(f"status:        {s_gen}")
        print(f"prompt:        {args.text!r}")
        print(f"n_sources:     {n_sources}")
        if isinstance(body_gen, dict) and "sources" in body_gen:
            sample = body_gen["sources"][0] if body_gen["sources"] else None
            print(f"sources[0] (truncated): {json.dumps(sample)[:400]}")
        else:
            print(f"body (truncated): {str(body_gen)[:400]}")
        print()
        ok = (s_index == 200 and index_match and s_gen == 200 and n_sources >= 1)
        print(f"## VERDICT: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 3
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        try:
            log_fh.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(main())
