"""AC-Tree2-D1 — warm-latency smoke for the FastAPI server.

Boots uvicorn in a subprocess with a real run9 LoRA adapter loaded, polls
/health until the backend reports loaded ("warm"), then times a single POST
/generate. Prints a single line `warm_latency_s=<float>` and exits 0.

Not a pytest. Not part of the regression suite. Single-shot AC-2 evidence.

Usage:
    CUDA_VISIBLE_DEVICES=1 python scripts/smoke_api_warm.py
    CUDA_VISIBLE_DEVICES=1 python scripts/smoke_api_warm.py \
        --adapter train/adapters/run9/final_epoch3 --port 8125

Exit codes:
    0   warm + /generate round-trip succeeded
    2   server failed to come up within --warm-timeout
    3   /generate non-200 or non-JSON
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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, dict | None]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.URLError:
        return 0, None
    except Exception:  # noqa: BLE001
        return -1, None


def _http_post(url: str, payload: dict, timeout: float = 120.0) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8")
            try:
                return r.status, json.loads(body)
            except json.JSONDecodeError:
                return r.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def main() -> int:
    p = argparse.ArgumentParser(description="Warm-latency smoke for /generate")
    p.add_argument("--adapter", default="train/adapters/run9/final_epoch3")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--port", type=int, default=0, help="0 = auto-pick free port")
    p.add_argument("--text", default="a car passes left")
    p.add_argument("--warm-timeout", type=float, default=300.0,
                   help="seconds to wait for /health backend!=null")
    p.add_argument("--gen-timeout", type=float, default=120.0)
    args = p.parse_args()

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

    cmd = [
        sys.executable, "-m", "uvicorn",
        "claude_text2traj.api.server:app",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--log-level", "error",
    ]
    print(f"[smoke] launching: {' '.join(cmd)}  CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES','<unset>')}", flush=True)
    server_log = REPO_ROOT / ".omc/state/d1_uvicorn.log"
    server_log.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(server_log, "w")
    proc = subprocess.Popen(
        cmd, env=env, cwd=str(REPO_ROOT),
        stdout=log_fh, stderr=subprocess.STDOUT, text=True,
    )

    start = time.monotonic()
    warm_at: float | None = None
    try:
        last_progress = 0.0
        while time.monotonic() - start < args.warm_timeout:
            if proc.poll() is not None:
                log_fh.flush()
                tail = server_log.read_text(errors="replace")[-2000:]
                print(f"[smoke] uvicorn died early; tail:\n{tail}", file=sys.stderr)
                return 2
            status, body = _http_get(f"{base}/health", timeout=2.0)
            if status == 200 and body and body.get("backend"):
                warm_at = time.monotonic()
                print(f"[smoke] warm: backend={body.get('backend')}  warmup_s={warm_at-start:.2f}", flush=True)
                break
            now = time.monotonic()
            if now - last_progress >= 15.0:
                print(f"[smoke] poll t={now-start:.1f}s status={status}", flush=True)
                last_progress = now
            time.sleep(2.0)
        else:
            log_fh.flush()
            tail = server_log.read_text(errors="replace")[-2000:]
            print(f"[smoke] FATAL: /health never reported backend!=null in {args.warm_timeout}s\n[smoke] uvicorn tail:\n{tail}", file=sys.stderr)
            return 2

        gen_start = time.monotonic()
        status, body = _http_post(
            f"{base}/generate", {"text": args.text}, timeout=args.gen_timeout
        )
        gen_elapsed = time.monotonic() - gen_start
        if status != 200:
            print(f"[smoke] /generate FAIL status={status} body={body!r}", file=sys.stderr)
            return 3
        if not isinstance(body, dict) or "sources" not in body:
            print(f"[smoke] /generate body missing 'sources': {body!r}", file=sys.stderr)
            return 3

        n_sources = len(body["sources"]) if isinstance(body["sources"], list) else 0
        print(f"warm_latency_s={gen_elapsed:.2f}")
        print(f"warmup_s={warm_at-start:.2f}")
        print(f"text={args.text!r}  n_sources={n_sources}")
        return 0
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
