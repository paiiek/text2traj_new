"""FastAPI server for claude_text2traj — Phase 4a scaffold.

Env vars:
    T2T_ADAPTER_PATH   — path to LoRA adapter; if unset, backend is not loaded
    T2T_BASE_MODEL_ID  — HuggingFace model id (default: Qwen/Qwen2.5-3B-Instruct)
"""
from __future__ import annotations

import os
import pathlib
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from claude_text2traj.backends.local import LocalBackend
from claude_text2traj.errors import BackendError, SchemaValidationError

_STATIC_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / "static"


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    text: str


class GenerateResponse(BaseModel):
    sources: list[Any]


class HealthResponse(BaseModel):
    status: str
    backend: str | None


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    adapter_path = os.environ.get("T2T_ADAPTER_PATH", "")
    base_model_id = os.environ.get("T2T_BASE_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")

    if adapter_path:
        backend = LocalBackend(
            adapter_path=adapter_path,
            base_model_id=base_model_id,
        )
        await run_in_threadpool(backend.load)
        app.state.backend = backend
    else:
        app.state.backend = None

    yield

    app.state.backend = None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="claude_text2traj", lifespan=lifespan)

if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(str(_STATIC_DIR / "index.html"))


@app.get("/health", response_model=HealthResponse)
async def health(request: Request):
    backend = getattr(request.app.state, "backend", None)
    return HealthResponse(
        status="ok",
        backend=backend.name if backend is not None else None,
    )


@app.post("/generate", response_model=GenerateResponse)
async def generate(body: GenerateRequest, request: Request):
    backend = getattr(request.app.state, "backend", None)
    if backend is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "backend not loaded; set T2T_ADAPTER_PATH"},
        )

    try:
        sources = await run_in_threadpool(backend.generate_sources, body.text)
    except (SchemaValidationError, BackendError) as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"detail": f"unexpected error: {exc}"})

    return GenerateResponse(sources=sources)
