# claude_text2traj v0 — Implementation Plan (rev. iter-3 post-Architect/Critic)

**Spec:** `/home/seung/mmhoa/claude_text2traj/.omc/specs/deep-interview-claude-text2traj.md` (final ambiguity 19.8%, PASSED). Source-of-truth, not modified here.
**Project root:** `/home/seung/mmhoa/claude_text2traj/`
**Python:** `/home/seung/miniforge3/bin/python3`
**Mode:** RALPLAN-DR short

---

## RALPLAN-DR Short Summary

### Principles
1. **Thin core, two surfaces.** Single `text_to_traj(text, backend=None) -> List[dict]` shared by Python import and `python -m`. CLI is a thin wrapper, never a parallel implementation.
2. **Schema is the contract, not the prose.** Every output passes JSON Schema validation before reaching the caller. Range/monotonic/finite checks are non-negotiable; LLM judgments are advisory.
3. **Backend is replaceable.** `BackendInterface.generate(text) -> List[dict]` (+ `name` property) is the only seam. Phase 2 distilled model swaps in without touching `core.py`, CLI, or tests of the public surface.
4. **Fail loudly with one application-level retry.** Schema/monotonicity/finite violations get one self-correction retry built from `tool_use` + `tool_result(is_error=True)` turns; transport/auth errors propagate immediately.
5. **Eval is layered.** Schema (must, automated) → LLM judge (should, batch, with statistical guard) → auditory probe (small-N, manual, non-blocking).

### Top 3 Decision Drivers
1. **Determinism of structured output** — must reliably get a parseable keyframe array, not free text.
2. **Future model swap with zero caller churn** — distilled local backend must drop in.
3. **Greenfield velocity** — empty repo, single dev, ICASSP-adjacent timeline.

### Viable Options

**D1. Structured output mechanism**
| Option | Pros | Cons |
|---|---|---|
| **A. tool_use with input_schema (CHOSEN)** | Anthropic's first-class structured-output path; tool-call training prior produces consistent shape; `tool_choice` forces invocation; clean parsing via `tool_use` block | Slightly more wiring (define tool, parse `content[i].input`); ties output to one tool name |
| B. JSON-mode prompt + post-parse | Simpler one-shot prompt; no tool plumbing | (a) loses the structural prior; (b) requires more system-prompt tokens to specify shape; (c) higher empirical invalid-rate on numeric ranges per community reports |

Decision: **A**. Honest rationale: tool_use produces consistently structured output via the model's tool-call training prior, AND `tool_choice` forces tool invocation. JSON-mode is rejected for the three reasons above — not because of "server-side enforcement" (the API does not strictly enforce input_schema; the model is *biased* toward it).

**D2. Backend abstraction shape**
| Option | Pros | Cons |
|---|---|---|
| **A. ABC with `generate(text) -> List[dict]` + `name` property (CHOSEN)** | Minimal surface; matches v0 + Phase 2; easy to mock; logs include backend identity | Returns `list[dict]` not typed `Keyframe`; mitigated by validator at boundary |
| B. Protocol + dataclass Keyframe in/out | Type-safe; IDE-friendly | More files (dataclass + ser/de); premature for v0 |
| C. Free function registry | Zero ABC ceremony | Harder to parametrize per-instance |

Decision: **A**.

**D3. Validation library**
| Option | Pros | Cons |
|---|---|---|
| **A. `jsonschema` (CHOSEN)** | Standard JSON-Schema semantics; validator schema is the strict contract | One extra dep |
| B. Hand-rolled checks | Zero deps | Drift between tool input_schema and validator |
| C. pydantic v2 | Great DX, fast; ships transitively with `anthropic` (zero net cost) | We chose `jsonschema` because `BackendInterface` returns `list[dict]` (interop); pydantic could wrap dicts at the boundary but adds no value when the contract is dict-based. Reject for v0; revisit if Phase 2 needs typed models |

Decision: **A**. Honest: cost argument for rejecting pydantic is weak (it ships transitively). Real reason: dict-based interop contract makes pydantic a wrapper, not a saver.

**D4. Few-shot strategy**
| Option | Pros | Cons |
|---|---|---|
| **A. System prompt with 4 mini-examples (CHOSEN)** | Cheap; deterministic; covers static / N=2 / N=3 / N=5 modes; spans dist range [0.1, 0.9] | Slightly increases input tokens |
| B. Zero-shot, schema-only | Cheapest input | Higher static-vs-trajectory mode-judgment error |
| C. Retrieval over fixture set | Adaptive | Massive overkill for v0 |

Decision: **A** with 4 examples (1 static near `dist=0.1`, 1 N=2 lateral, 1 N=3 mid-traj, 1 N=5 long with `dist=0.9` element) — see Step 6.

---

## Plan Body

### Requirements Summary
Python library + CLI that converts a natural-language prompt into a spatial-audio keyframe trajectory `List[{t, az, el, dist, gain}]` by calling Claude Sonnet 4.6 via Anthropic SDK `tool_use`. The LLM auto-decides static (1 keyframe) vs trajectory (N keyframes). All output is schema-validated, monotonic-checked, finite-checked; failures raise `ClaudeTextToTrajError` with one application-level self-correction retry on schema/monotonic/finite (none on transport). A `BackendInterface` lets a future distilled local model replace `ClaudeBackend`. Eval = schema (auto, ≥100 cases), LLM judge (≥30 cases, statistical guard), auditory probe (5–10 cases, manual, non-blocking). Out of scope: HRTF rendering, distillation training, multi-source, dB gain.

### Acceptance Criteria (11 total, all testable)

| # | Criterion | Concrete pass/fail command |
|---|---|---|
| AC1 | 100/100 *post-retry* outputs valid against `validation_schema()`; per-call retry counts logged separately to `eval/retry_log.jsonl` (raw, ephemeral); aggregate counts (total cases, retries triggered, retries succeeded) committed to `eval/retry_log.summary.md` | `pytest tests/test_schema_battery.py -m live` over both `tests/fixtures/static_prompts.json` and `tests/fixtures/trajectory_prompts.json` directly (no `all_prompts.json`); test asserts `len(passed) == 100` and writes `eval/retry_log.jsonl` (gitignored) **plus** `eval/retry_log.summary.md` (committed). If regression suspected, re-run AC1 to regenerate raw jsonl. |
| AC2 | `t` strictly monotonic ascending in every output | `validate.py::validate_keyframes` raises `MonotonicityError` if not; covered in AC1 battery |
| AC3 | Every fixture with `expected_mode == "static"` → exactly 1 keyframe | `pytest tests/test_mode_decision.py::test_static_yields_one -m live` |
| AC4 | Every fixture with `expected_mode == "trajectory"` → keyframe count in `[min_keyframes, max_keyframes]` | `pytest tests/test_mode_decision.py::test_trajectory_in_range -m live` |
| AC5 | `python -m claude_text2traj "..."` exits 0; stdout is exactly one valid JSON document; logging on stderr only | `python -m claude_text2traj "a bell rings" \| jq .` exits 0 with parsed array; `tests/test_cli.py::test_stdout_is_pure_json` |
| AC6 | Python import returns `List[dict]` | `tests/test_api_surface.py::test_function_returns_list_of_dicts` |
| AC7 | `LocalBackend` stub honors interface (`NotImplementedError` OK) | `tests/test_backend_interface.py::test_local_backend_signature_matches` |
| AC8 | LLM judge: lower 95% CI bound `mean - 1.96*std/sqrt(n) ≥ 6.5` AND ≥25/30 cases score ≥6.0; AND if trajectory subset has ≥10 cases, distribution check requires ≥3 distinct keyframe counts and no single count >50% — else `distribution_check: skipped` with warning | `python eval/run_judge.py --n 30 --out eval/results.json` then `python eval/check_ac8.py eval/results.json` (writes committed `eval/results.summary.md`; raw `results.json` is gitignored — see Step 10 reproducibility note) |
| AC9 | **Manual / not CI gate.** 5–10 auditory cases logged in `eval/auditory_log.md`. Marked `non_blocking: true` in results. | Manual entries; no automated check |
| AC10 | Errors raise `ClaudeTextToTrajError`; one application-level self-correction retry attempted on `SchemaValidationError` / `MonotonicityError` / `NonFiniteValueError`; transport errors propagate without retry | `tests/test_errors.py::test_invalid_then_valid_retries_once`, `::test_invalid_twice_raises`, `::test_transport_error_no_retry` |
| AC11 | For `direction="approaching"` fixtures (5): terminal `dist` < initial `dist` for ≥4 of 5. For `direction="receding"` (5): terminal > initial for ≥4 of 5. (One LLM-edge-case flake allowed per direction.) | `pytest tests/test_direction.py -m live` (10 fixtures total, 4-of-5 pass criterion per direction) |

### Implementation Steps

#### Step 0 — Model id verification (programmatic gate, iter3 #1)
Before any backend code, write `tools/ping_model.py` (≤30 lines) with **assertions**, exit code 0 on pass, non-zero on assertion failure:
```python
# tools/ping_model.py
# REMINDER: re-run this on every Anthropic SDK upgrade. The pin in pyproject.toml
# (anthropic>=0.39,<1.0) is a *safety net*, not a substitute for verifying the
# model id and tool_use surface still resolve as expected.
import anthropic, sys
client = anthropic.Anthropic(timeout=30.0)
r = client.messages.create(
    model="claude-sonnet-4-6", max_tokens=8,
    messages=[{"role": "user", "content": "ping"}],
)
assert r.stop_reason == "end_turn", f"unexpected stop_reason: {r.stop_reason}"
assert r.model.startswith("claude-sonnet-4"), f"resolved to unexpected model: {r.model}"
print(f"OK: model={r.model}")
```
- Run `python tools/ping_model.py`. Expected exit 0; output `OK: model=...`.
- If 404 or assertion fires, fix `DEFAULT_MODEL` in `claude.py` and document the alias.
- **Acceptance:** Step 0 documented in README; the script is committed; **must re-run on every SDK upgrade** (paste reminder lives in the script header above).

#### Step 1 — Repo skeleton + packaging
- `pyproject.toml`:
  ```toml
  [project]
  name = "claude_text2traj"
  version = "0.0.1"
  requires-python = ">=3.10"
  dependencies = [
    "anthropic>=0.39,<1.0",   # revisit pin on 1.0 release; verify with tools/ping_model.py
    "jsonschema>=4",
  ]

  [project.optional-dependencies]
  dev = ["pytest>=7", "pytest-mock", "jsonschema>=4", "hypothesis>=6"]

  [project.scripts]
  claude-text2traj = "claude_text2traj.__main__:main"

  [tool.pytest.ini_options]
  markers = ["live: hits Anthropic API; requires ANTHROPIC_API_KEY"]
  ```
- `README.md`: usage (function + CLI), env var note, **CLI exit-code table** (see Step 8), v0 vs Phase 2 scope, `tools/ping_model.py` instructions, cassette-freshness policy summary (link to `tests/cassettes/README.md`).
- `.gitignore`: `__pycache__`, `.pytest_cache`, `eval/results.json`, `eval/retry_log.jsonl`, `eval/cache.jsonl`, `tests/cassettes/`, `.env`, `dist/`, `*.egg-info`. **NOTE:** `eval/results.summary.md` and `eval/retry_log.summary.md` are *committed* (AC1/AC8 evidence).
- **Acceptance:** `pip install -e ".[dev]"` succeeds; `python -c "import claude_text2traj"` exits 0.

#### Step 2 — `claude_text2traj/schema.py` (two views)
```python
import math
_KEYFRAME_ITEM = {
    "type": "object",
    "required": ["t","az","el","dist","gain"],
    "properties": {
        "t":    {"type":"number","minimum":0.0},
        "az":   {"type":"number","minimum":-math.pi,    "maximum":math.pi},
        "el":   {"type":"number","minimum":-math.pi/2,  "maximum":math.pi/2},
        "dist": {"type":"number","minimum":0.0,"maximum":1.0},
        "gain": {"type":"number","minimum":0.0,"maximum":1.0},
    },
}
_ARRAY_BASE = {
    "type":"object","required":["keyframes"],
    "properties":{"keyframes":{"type":"array","minItems":1,"items":_KEYFRAME_ITEM}},
}
def tool_input_schema() -> dict:
    """Lenient: NO additionalProperties:false. Sent to Anthropic API."""
    import copy; return copy.deepcopy(_ARRAY_BASE)
def validation_schema() -> dict:
    """Strict: additionalProperties:false on object + items. Used by validate.py."""
    import copy; s = copy.deepcopy(_ARRAY_BASE)
    s["additionalProperties"] = False
    s["properties"]["keyframes"]["items"]["additionalProperties"] = False
    return s
TOOL_NAME = "emit_keyframes"
def tool_definition() -> dict:
    return {"name":TOOL_NAME,
            "description":"Emit the spatial-audio keyframe trajectory for the input text.",
            "input_schema": tool_input_schema()}
```
**Acknowledged:** `schema.py` has two views, not a single source of truth. The strict `validation_schema()` is the contract; `tool_input_schema()` is a structural hint to the model. (Why: Anthropic `additionalProperties:false` raises invalid-rate when the model wants to add an explanatory field.)
- **Acceptance:** `from claude_text2traj.schema import tool_definition, validation_schema`; both functions return JSON-serializable dicts; covered also by hypothesis property test (Step 9, iter3 #5).

#### Step 3 — `errors.py` + `validate.py`
- `errors.py`:
  ```python
  class ClaudeTextToTrajError(Exception): ...
  class BackendError(ClaudeTextToTrajError): ...   # auth/network/timeout/parse — NO retry
  class SchemaValidationError(ClaudeTextToTrajError): ...   # 1 app retry
  class MonotonicityError(ClaudeTextToTrajError): ...        # 1 app retry
  class NonFiniteValueError(ClaudeTextToTrajError): ...      # 1 app retry
  ```
- `validate.py::validate_keyframes(payload: dict) -> list[dict]`:
  1. `jsonschema.validate(payload, validation_schema())` → on fail, raise `SchemaValidationError(str(e))`.
  2. `t` strictly ascending → else raise `MonotonicityError`.
  3. For each numeric field in each keyframe: `math.isfinite(v)` else raise `NonFiniteValueError`.
  4. Return `payload["keyframes"]`.
- **Note (iter3 #14):** Python's `json.loads` accepts `NaN`/`Infinity` as numerics by default, and `jsonschema` numeric validation passes `Infinity`. Therefore the explicit `math.isfinite` check is the actual finiteness gate, not the schema. Document this as a comment above the isfinite loop in `validate.py`.
- **Acceptance:** unit tests for valid 1-frame, valid N-frame, out-of-range az, non-monotonic t, NaN/inf, missing field, **extra field** (must fail strict validator), **API-acceptable extra field** (lenient `tool_input_schema()` accepts).

#### Step 4 — `backends/__init__.py` (interface)
```python
from abc import ABC, abstractmethod
class BackendInterface(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...
    @abstractmethod
    def generate(self, text: str) -> list[dict]: ...
```
- **Acceptance:** `LocalBackend`, `ClaudeBackend`, `RecordedBackend` all subclass without abstract-method errors; eval logs include `backend.name` per case.

#### Step 5 — `backends/local.py` (stub) + `backends/recorded.py` (synthesis)
- `local.py`:
  ```python
  class LocalBackend(BackendInterface):
      def __init__(self, model_path: str | None = None):
          self.model_path = model_path
      @property
      def name(self) -> str: return f"local:{self.model_path}"
      def generate(self, text: str) -> list[dict]:
          raise NotImplementedError("LocalBackend is a Phase 2 placeholder.")
  ```
- `recorded.py` (≤40 lines, addresses Synthesis #20):
  ```python
  import hashlib, json, pathlib
  class RecordedBackend(BackendInterface):
      """Replays JSON outputs by sha256(text) from tests/cassettes/*.json.

      Cassette schema (flexible to support iter3 #8 retry shape):
        {
          "recorded_at": "2026-04-27T12:00:00Z",   # ISO timestamp (iter3 #6)
          "text": "<original prompt>",
          "messages_trace": [...],                 # optional: tool_use + tool_result(is_error=True) turns
          "keyframes": [...]                       # final validated payload
        }
      """
      def __init__(self, cassette_dir: str):
          self.dir = pathlib.Path(cassette_dir)
      @property
      def name(self) -> str: return f"recorded:{self.dir.name}"
      def generate(self, text: str) -> list[dict]:
          # Cassette key MUST mirror eval-cache key surface to avoid stale-replay drift
          # when SYSTEM_PROMPT/FEW_SHOT_EXAMPLES change. (iter3-#15, addresses Architect iter-3 finding.)
          from claude_text2traj.core import _PROMPT_VERSION
          from claude_text2traj.schema import tool_def_version
          key = f"{text}||{_PROMPT_VERSION}||{tool_def_version()}"
          h = hashlib.sha256(key.encode()).hexdigest()[:16]
          path = self.dir / f"{h}.json"
          if not path.exists():
              raise BackendError(f"no cassette for hash {h} (text={text!r}, prompt_version={_PROMPT_VERSION})")
          data = json.loads(path.read_text())
          return data["keyframes"] if isinstance(data, dict) and "keyframes" in data else data
  ```
  Use cases: AC1/AC3/AC4/AC11 deterministic offline tests, AC8 reruns offline, Phase 2 LocalBackend prototype.
  **Cassette key invariant (iter3-#15):** `RecordedBackend` lookup key must include `_PROMPT_VERSION` and `tool_def_version()` so prompt-surface edits invalidate stale cassettes (parity with `eval/cache.jsonl` key in Step 8).
- **Acceptance:** AC7 — both backends instantiate; LocalBackend raises NotImplementedError; RecordedBackend round-trips a fixture cassette (both legacy plain-list and new dict-with-`recorded_at` formats).

##### Cassette Freshness Policy (iter3 #6)
- Cassettes in `tests/cassettes/*.json` carry an ISO `recorded_at` timestamp.
- **Policy:** if any cassette is older than 30 days when `pytest -m live` is next run, the live suite SHOULD refresh them (re-record).
- `tools/check_cassette_freshness.py` exits non-zero if any cassette > 30 days old; runs as part of `pytest -m live` setup, **not blocking by default but logged loudly** (warning emitted to stderr; CI/local dev can opt-in to `--strict` later).
- Cassettes are NOT a substitute for live verification on model upgrades — `pytest -m live` + `tools/ping_model.py` remain the source of truth.
- A `tests/cassettes/README.md` documents the schema, freshness policy, and how to re-record (`python -m claude_text2traj "<text>" --record tests/cassettes/`, future tooling — for v0, manual edit OK).

#### Step 6 — `backends/claude.py` (the real backend)

Constructor:
```python
import os, anthropic
from .. import schema, validate, errors

DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_TIMEOUT = 30.0

class ClaudeBackend(BackendInterface):
    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 2048,
                 temperature: float = 0.0, schema_max_retries: int = 1,
                 api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT):
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise errors.BackendError("ANTHROPIC_API_KEY not set")
        # SDK transport retries (auth/network) — separate axis from app-level
        self._client = anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=2)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.schema_max_retries = schema_max_retries  # app-level (schema/mono/finite)
    @property
    def name(self) -> str: return f"claude:{self.model}@tool_use"
```

System prompt: locked string with conventions (radian, az right=+, el up=+, dist normalized [0,1], gain linear [0,1] default 1.0, t seconds ≥0 monotonic) and **4 few-shot pairs spanning dist [0.1, 0.9] and breaking the 1-or-5 bimodal prior**:
- N=1 close: `"the cat purrs in my lap"` → 1 keyframe `dist=0.10`
- N=2 lateral: `"a car passes from left to right over 2s"` → 2 keyframes
- N=3 mid (R7 fix): `"footsteps cross from front-left to behind me over 3s"` → 3 keyframes at t=0,1.5,3.0
- N=5 long + far: `"thunder rumbles on the horizon for 4s"` → 5 keyframes, `dist=0.90`

Initial call:
```python
messages = [{"role": "user", "content": user_text}]
resp = self._client.messages.create(
    model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
    system=SYSTEM_PROMPT,
    messages=messages,
    tools=[schema.tool_definition()],
    tool_choice={"type":"tool","name":schema.TOOL_NAME},
    disable_parallel_tool_use=True,
)
```

Parser (strict, no silent first-match):
```python
blocks = [b for b in resp.content if getattr(b,"type",None)=="tool_use"
          and getattr(b,"name",None)==schema.TOOL_NAME]
if len(blocks) != 1:
    raise errors.BackendError(
        f"Expected exactly one emit_keyframes tool_use block, got {len(blocks)}")
tool_use_block = blocks[0]
try:
    return validate.validate_keyframes(tool_use_block.input)
except (errors.SchemaValidationError, errors.MonotonicityError,
        errors.NonFiniteValueError) as e:
    if self.schema_max_retries < 1:
        raise
    return self._retry_with_tool_result(user_text, tool_use_block, e)
```

##### Retry semantics — Anthropic-idiomatic self-correction (iter3 #8)
On `SchemaValidationError` / `MonotonicityError` / `NonFiniteValueError`, the retry uses the **Anthropic-recommended self-correction shape**: replay the model's failed `tool_use` block as the assistant turn, then send a `tool_result` user turn with `is_error=True` carrying the validation error. **System prompt UNCHANGED across retry.**

```python
def _retry_with_tool_result(self, user_text, failed_tool_use, err):
    retry_messages = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": [
            # the failed tool_use block, replayed as-is
            {"type": "tool_use",
             "id": failed_tool_use.id,
             "name": failed_tool_use.name,
             "input": failed_tool_use.input},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result",
             "tool_use_id": failed_tool_use.id,
             "content": f"Validation failed: {err}. Re-emit corrected keyframes.",
             "is_error": True},
        ]},
    ]
    resp = self._client.messages.create(
        model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
        system=SYSTEM_PROMPT,                       # UNCHANGED
        messages=retry_messages,
        tools=[schema.tool_definition()],
        tool_choice={"type":"tool","name":schema.TOOL_NAME},
        disable_parallel_tool_use=True,
    )
    # parse + validate exactly as before; if still fails, propagate
    blocks = [b for b in resp.content if getattr(b,"type",None)=="tool_use"
              and getattr(b,"name",None)==schema.TOOL_NAME]
    if len(blocks) != 1:
        raise errors.BackendError(
            f"Retry: expected exactly one emit_keyframes tool_use block, got {len(blocks)}")
    return validate.validate_keyframes(blocks[0].input)
```

- `BackendError` (auth/network/timeout/parse/wrong-block-count) → propagate immediately, no application retry.
- SDK transport `max_retries=2` (default) handles 5xx/connection drops; orthogonal to application retry.
- **Cassette implication (iter3 #8 follow-on):** `RecordedBackend` cassette format MUST stay flexible enough to capture the `tool_result is_error=True` user turn when replaying retry-flow recordings. The `messages_trace` field (Step 5) is the carrier; cassettes for happy-path tests can omit it.

- **Acceptance:** Mocked client tests cover: success, 1-retry-then-success on each retryable error (asserting the retry payload contains the failed `tool_use` block + `tool_result is_error=True`), 2-fails-raises, BackendError no retry, missing API key, wrong tool block count, parallel tool-use disabled flag verified in call kwargs, system prompt identity across retry.

#### Step 7 — `core.py` (lazy default backend with thread-safety, iter3 #13)
```python
import threading
from .backends import BackendInterface
from .backends.claude import ClaudeBackend

# _PROMPT_VERSION = "1"
# Bump this constant when ANY of the following change (iter3 #11):
#   - SYSTEM_PROMPT string in backends/claude.py
#   - FEW_SHOT_EXAMPLES list in backends/claude.py
# Tool input_schema changes are tracked separately via tool_def_version
# (sha256-derived from json.dumps(tool_definition(), sort_keys=True)).
# Bumping _PROMPT_VERSION invalidates the prompt-cache and forces re-record
# of cassettes that depend on the prompt surface.
_PROMPT_VERSION = "1"

_DEFAULT_BACKEND: BackendInterface | None = None
_DEFAULT_BACKEND_LOCK = threading.Lock()

def text_to_traj(text: str, backend: BackendInterface | None = None) -> list[dict]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    global _DEFAULT_BACKEND
    if backend is None:
        # iter3 #13: lock the None-check + init to remove the multi-threaded footgun
        with _DEFAULT_BACKEND_LOCK:
            if _DEFAULT_BACKEND is None:
                _DEFAULT_BACKEND = ClaudeBackend()
            backend = _DEFAULT_BACKEND
    return backend.generate(text)
```
**Caveat documented in README:** callers wanting per-call config (e.g. different model, different `schema_max_retries`) MUST pass `backend=...` explicitly. The lazy singleton is a convenience for the default path only. Multi-threaded callers that rely on the default singleton are safe: the init is locked. Per-call config remains thread-safe by definition (no shared state).
- **Acceptance:** AC6 — returns `List[dict]`; passing `LocalBackend` and catching `NotImplementedError` confirms the seam; `_DEFAULT_BACKEND` not reinstantiated across calls (assert via `mocker.spy`); concurrent-call test (≥4 threads) asserts only one `ClaudeBackend.__init__` invocation.

#### Step 8 — `__init__.py` + `__main__.py` (exit codes, stdout cleanliness)
- `__init__.py`: `from .core import text_to_traj`; `from .errors import ClaudeTextToTrajError, BackendError, SchemaValidationError, MonotonicityError, NonFiniteValueError`; `__all__ = [...]`; `__version__ = "0.0.1"`.
- `__main__.py`:
  ```python
  import argparse, json, logging, sys
  from .core import text_to_traj
  from .errors import (ClaudeTextToTrajError, BackendError,
                       SchemaValidationError, MonotonicityError, NonFiniteValueError)

  logging.basicConfig(stream=sys.stderr, level=logging.WARNING)  # stderr only

  def main(argv=None) -> int:
      p = argparse.ArgumentParser(prog="python -m claude_text2traj")
      p.add_argument("text")
      args = p.parse_args(argv)
      try:
          out = text_to_traj(args.text)
      except ValueError as e:
          print(f"error: {e}", file=sys.stderr); return 1
      except (SchemaValidationError, MonotonicityError, NonFiniteValueError) as e:
          print(f"error: {e}", file=sys.stderr); return 2
      except BackendError as e:
          print(f"error: {e}", file=sys.stderr); return 3
      except ClaudeTextToTrajError as e:
          print(f"error: {e}", file=sys.stderr); return 2
      json.dump(out, sys.stdout); sys.stdout.write("\n"); return 0

  if __name__ == "__main__": sys.exit(main())
  ```
**Exit-code table (documented in README):**
| Code | Meaning |
|---|---|
| 0 | Success, JSON on stdout |
| 1 | Invalid input (empty/whitespace text) |
| 2 | Schema/monotonicity/finite error after retry |
| 3 | API auth/network/timeout failure |

- **Acceptance:** AC5 — `python -m claude_text2traj "a bell rings" | jq .` exits 0; stdout is *only* the JSON document; warnings/errors on stderr; `tests/test_cli.py::test_exit_codes` covers all four codes.

#### Step 9 — Tests (`tests/`)

Files (all under `/home/seung/mmhoa/claude_text2traj/tests/`):
- `conftest.py` — fixtures: `mock_anthropic_client`, canned tool_use blocks, fixture loaders.
- `cassettes/` — `RecordedBackend` JSON outputs keyed by `sha256(text || _PROMPT_VERSION || tool_def_version)[:16].json` (iter3-#15); `cassettes/README.md` explains schema + freshness policy + key derivation.
- `fixtures/static_prompts.json` — ≥10 entries.
- `fixtures/trajectory_prompts.json` — ≥10 entries; **must include 5 `direction="approaching"` and 5 `direction="receding"`** (10 directional cases for AC11, iter3 #7).
- `fixtures/conftest.py` — fixture self-consistency validator (iter3 #12).

**Fixture entry schema (Fix #23):**
```json
{
  "id": "static-01",
  "text": "a bell rings directly in front",
  "expected_mode": "static",                       // "static" | "trajectory"
  "direction": "none",                             // "approaching"|"receding"|"lateral"|"none"
  "min_keyframes": 1,
  "max_keyframes": 1
}
```
For trajectory entries: `min_keyframes ≥ 2`, `max_keyframes` is a soft upper bound (e.g. 8). AC3 = (`expected_mode=="static"` ⇒ `len(kf)==1`). AC4 = (`expected_mode=="trajectory"` ⇒ `min ≤ len(kf) ≤ max`). AC11 = direction check (4-of-5 per direction).

**Fixture self-consistency validator (`tests/fixtures/conftest.py`, iter3 #12):**
```python
# tests/fixtures/conftest.py
import json, pathlib, pytest

_FIXTURE_DIR = pathlib.Path(__file__).parent

def validate_fixture_entry(entry: dict) -> None:
    """Asserts internal consistency of a single fixture entry. Raises on violation."""
    mode = entry["expected_mode"]
    direction = entry["direction"]
    assert direction in {"approaching", "receding", "lateral", "none"}, \
        f"invalid direction: {direction}"
    if mode == "static":
        assert entry["min_keyframes"] == 1 and entry["max_keyframes"] == 1, \
            f"static entry must have min==max==1, got {entry}"
    elif mode == "trajectory":
        assert entry["min_keyframes"] >= 2, f"trajectory min_keyframes < 2: {entry}"
        assert entry["max_keyframes"] >= entry["min_keyframes"], \
            f"max < min: {entry}"
    else:
        raise AssertionError(f"invalid expected_mode: {mode}")

def pytest_collection_modifyitems(config, items):
    """Run at collection time: validate all fixture files."""
    for fp in _FIXTURE_DIR.glob("*.json"):
        for entry in json.loads(fp.read_text()):
            validate_fixture_entry(entry)
```
This runs at pytest collection, failing fast if any fixture entry is internally inconsistent (e.g. static with `min_keyframes=2`).

Test files:
- `test_schema.py` — direct validator tests (Step 3).
- `test_schema_invariant.py` — **hypothesis property test (iter3 #5):** ~30 LOC. Asserts `strict_validator.is_valid(payload) ⇒ lenient_validator.is_valid(payload)` over fuzzed keyframe payloads. Reference for R6 mitigation.
- `test_backend_interface.py` — AC7.
- `test_claude_backend.py` — mocked client; success, 1-retry-then-success per retryable error (asserts retry message shape: failed `tool_use` block replayed + `tool_result is_error=True`), 2-fails-raises, BackendError no retry, parser rejects 0/2 tool blocks, `disable_parallel_tool_use=True` asserted in call kwargs, missing API key, system prompt identity across retry.
- `test_recorded_backend.py` — round-trip cassette (both legacy plain-list and dict-with-`recorded_at` formats).
- `test_api_surface.py` — AC6.
- `test_cli.py` — AC5; exit codes 0/1/2/3; `test_stdout_is_pure_json` pipes through `json.loads`.
- `test_schema_battery.py` — AC1; loads BOTH fixture files directly (no `all_prompts.json`); writes `eval/retry_log.jsonl` (raw, gitignored) and `eval/retry_log.summary.md` (committed aggregate).
- `test_mode_decision.py` — AC3 + AC4; `pytest.mark.live`.
- `test_direction.py` — AC11; `pytest.mark.live`; 10 fixtures (5 approaching, 5 receding); 4-of-5-per-direction pass criterion.
- `test_errors.py` — AC10.
- **Acceptance:** `pytest -q` passes offline (mocked + recorded); `pytest -q -m live` runs live tests when `ANTHROPIC_API_KEY` set.

#### Step 10 — Eval (`eval/`)

- `eval/judge_prompt.md` — judge instructions: score 0–10 on direction, motion shape, duration, distance hint. Output JSON `{"score": int, "reason": str}` via tool_use.
- `eval/run_judge.py`:
  - Loads BOTH `tests/fixtures/static_prompts.json` and `tests/fixtures/trajectory_prompts.json` directly.
  - For each: calls `text_to_traj`, records output; calls Claude (sonnet-4-6 via tool_use score schema; **`temperature=0` for best-effort determinism**) on `(text, traj_json)`.
  - **Determinism honesty (iter3 #9):** Anthropic Messages API as of SDK 0.39 does **NOT** support a `seed` parameter (only OpenAI does). For AC8 we rely on `temperature=0` plus the statistical lower-CI guard. Results may drift slightly between runs; the lower-95%-CI gate (≥6.5) is designed to absorb this. **No `seed=42` is passed** to `messages.create`.
  - Cache key for `text_to_traj` outputs: `sha256(text || _PROMPT_VERSION || model_id || tool_def_version)` (Fix #18 / R4). `tool_def_version` = sha256 of `json.dumps(tool_definition(), sort_keys=True)`.
  - Each result record includes `backend_name` (Fix #12: `backend.name`) and `non_blocking: false` for AC8 cases.
  - Writes `eval/results.json` with `{cases:[{id,text,backend_name,traj,score,reason,retries,expected_mode}], n, mean, std, ci_lower, count_ge_6, keyframe_count_distribution, distribution_check}`.
  - CLI flags: `--n INT` (default 30), `--out PATH`, `--no-cache`.
- `eval/check_ac8.py` — loads `results.json`, asserts:
  1. `mean - 1.96*std/sqrt(n) ≥ 6.5`
  2. `count_ge_6 ≥ 25` (when n=30)
  3. **Distribution check (iter3 #4):** scope to trajectory cases only (`expected_mode == "trajectory"`). Assert `len(traj_cases) >= 10` first; if so, require `len(set(keyframe_counts)) ≥ 3` AND no single count >50% of trajectory cases. If `< 10`, emit a warning and set `distribution_check: skipped` in the summary; do NOT fail AC8 on this branch.
  Writes `eval/results.summary.md` (committed) with all three numerics.
- **Reproducibility note (iter3 #3, also at top of `eval/results.summary.md` template):**
  > This summary is the trusted artifact; the raw `results.json` it was derived from has been intentionally omitted from version control (`.gitignore`d). To re-verify AC8, re-run `python -m eval.run_judge --n 30` with the current API; numbers will drift slightly due to LLM stochasticity (no `seed` parameter on Anthropic Messages API; see iter3 #9). The lower-95%-CI gate is designed to absorb that drift.
- `eval/auditory_log.md` — manual table (case_id, text, traj, listener_verdict, notes), 5–10 entries; **marked "AC9 manual / non-blocking"** at top of file.
- `eval/retry_log.jsonl` (gitignored, raw): per-call records `{id, text, attempts, final_error}` for AC1.
- `eval/retry_log.summary.md` (committed, iter3 #2): aggregate counts written by `tests/test_schema_battery.py`. Template:
  ```markdown
  # AC1 Retry Log Summary (last AC1 run)
  - Run timestamp: 2026-04-27T...
  - Total cases: 100
  - Retries triggered: <int>
  - Retries succeeded: <int>
  - Retries failed (raised): 0  # else AC1 fails
  Raw per-call jsonl is at eval/retry_log.jsonl (gitignored, ephemeral).
  If regression suspected, re-run `pytest -m live tests/test_schema_battery.py`.
  ```
- **Acceptance:** AC8 — `python eval/run_judge.py --n 30 && python eval/check_ac8.py eval/results.json` exits 0; `results.summary.md` shows pass; `retry_log.summary.md` exists and is committed.

### Few-shot Prompt Sketch (used in Step 6)
```
SYSTEM:
You convert a natural-language description into a spatial-audio keyframe
trajectory. Always respond by invoking the tool `emit_keyframes`.

Conventions:
- t: seconds, ≥0, strictly increasing across keyframes
- az: radians, right of listener = positive, range (-π, π]
- el: radians, above horizon = positive, range [-π/2, π/2]
- dist: NORMALIZED [0,1] (0=very close, 1=very far)
- gain: linear [0,1], default 1.0
Use as many keyframes as needed to capture motion shape — N is not fixed.

EXAMPLES:
User: "the cat purrs in my lap"
Tool emit_keyframes: { "keyframes":
  [{"t":0,"az":0,"el":-0.3,"dist":0.10,"gain":1}] }

User: "a car passes from left to right over 2 seconds"
Tool emit_keyframes: { "keyframes": [
  {"t":0.0,"az":-1.4,"el":0,"dist":0.40,"gain":1},
  {"t":2.0,"az": 1.4,"el":0,"dist":0.40,"gain":1}
] }

User: "footsteps cross from front-left to behind me over 3 seconds"
Tool emit_keyframes: { "keyframes": [
  {"t":0.0,"az":-0.9,"el":0,"dist":0.50,"gain":1},
  {"t":1.5,"az":-2.2,"el":0,"dist":0.50,"gain":1},
  {"t":3.0,"az": 3.10,"el":0,"dist":0.55,"gain":1}
] }

User: "thunder rumbles on the horizon for 4 seconds"
Tool emit_keyframes: { "keyframes": [
  {"t":0.0,"az":-0.4,"el":0.05,"dist":0.90,"gain":1},
  {"t":1.0,"az":-0.2,"el":0.05,"dist":0.90,"gain":1},
  {"t":2.0,"az": 0.0,"el":0.05,"dist":0.90,"gain":1},
  {"t":3.0,"az": 0.2,"el":0.05,"dist":0.90,"gain":1},
  {"t":4.0,"az": 0.4,"el":0.05,"dist":0.90,"gain":1}
] }
```

### Risks + Mitigations
| # | Risk | Mitigation |
|---|---|---|
| R1 | LLM emits out-of-range radians (e.g. degrees, meters) | Strict `validation_schema()` enforces ranges; few-shot drives convention; 1 application self-correction retry with the validation error embedded as `tool_result is_error=True` |
| R2 | `tool_use` not supported by installed `anthropic` SDK | Pin `anthropic>=0.39,<1.0` (revisit on 1.0); verify with `tools/ping_model.py` (asserting Step 0); on `ImportError`/`AttributeError` raise `BackendError` with upgrade hint |
| R3 | `ANTHROPIC_API_KEY` missing in CI | **v0 has no CI workflow.** Live tests run locally only via `pytest -m live`. Phase 1.x may add `.github/workflows/test.yml` |
| R4 | Stale judge cache after prompt change | Cache key = `sha256(text \|\| _PROMPT_VERSION \|\| model_id \|\| tool_def_version)`; bump `_PROMPT_VERSION` on system-prompt edits (docstring trigger list above the constant, iter3 #11) |
| R5 | Claude refusal / empty response | `tool_choice={"type":"tool","name":"emit_keyframes"}`; if 0 or >1 tool_use blocks → `BackendError` (no retry — refusal is policy, retry is wasted spend) |
| R6 | Drift between `tool_input_schema()` (lenient) and `validation_schema()` (strict) | Both built from the same `_ARRAY_BASE` constant in `schema.py`; **`tests/test_schema_invariant.py` (hypothesis property test, iter3 #5) asserts `strict.is_valid(p) ⇒ lenient.is_valid(p)`** over fuzzed payloads |
| R7 | Few-shot bias toward 1 / 5 keyframe counts | Add N=3 example (`footsteps cross...`); rubric line "use as many keyframes as needed"; **AC8 enforces ≥3 distinct counts and no single count >50%** when trajectory subset ≥10 (else `distribution_check: skipped`) |
| R8 | Stale recorded cassettes mask model-upgrade regressions | Each cassette carries `recorded_at`; `tools/check_cassette_freshness.py` warns (loud, non-blocking) when any cassette > 30 days old; cassettes are NOT a substitute for live verification on model upgrades (Step 5 freshness section, iter3 #6) |

### Verification Steps (Concrete Commands)

Run from `/home/seung/mmhoa/claude_text2traj/`:

```bash
# Step 0 — programmatic gate (assertions enforce model id + stop_reason)
/home/seung/miniforge3/bin/python3 tools/ping_model.py
# exits 0 on pass; non-zero on assertion failure (iter3 #1)

# Setup
/home/seung/miniforge3/bin/python3 -m pip install -e ".[dev]"

# Cassette freshness (non-blocking warning, iter3 #6)
/home/seung/miniforge3/bin/python3 tools/check_cassette_freshness.py

# AC1, AC2, AC5, AC6, AC7, AC10 — offline (mocked + recorded) — must pass
# Includes test_schema_invariant.py (hypothesis property test, iter3 #5)
# Fixture self-consistency runs at collection time (iter3 #12)
/home/seung/miniforge3/bin/python3 -m pytest -q -m "not live"

# AC5 stdout cleanliness sanity check
/home/seung/miniforge3/bin/python3 -m claude_text2traj "a bell rings in front" | jq .

# AC1 (live, full schema battery on 100+ cases)
# Writes eval/retry_log.jsonl (gitignored) AND eval/retry_log.summary.md (committed, iter3 #2)
export ANTHROPIC_API_KEY=...
/home/seung/miniforge3/bin/python3 -m pytest -q -m live tests/test_schema_battery.py

# AC3, AC4, AC11 (live)
# AC11: 10 fixtures (5 approaching + 5 receding); pass criterion 4-of-5 per direction (iter3 #7)
/home/seung/miniforge3/bin/python3 -m pytest -q -m live tests/test_mode_decision.py tests/test_direction.py

# AC8 (judge eval with statistical guard + R7 distribution check)
# NOTE: no seed parameter passed — Anthropic API does not support it (iter3 #9)
# Distribution check skipped if trajectory subset < 10 (iter3 #4)
/home/seung/miniforge3/bin/python3 eval/run_judge.py --n 30 --out eval/results.json
/home/seung/miniforge3/bin/python3 eval/check_ac8.py eval/results.json
# → writes eval/results.summary.md (committed; reproducibility note inside, iter3 #3)
# → exits 0 iff (CI ≥6.5) AND (count_ge_6 ≥25) AND (distribution check passes OR is skipped)

# AC9 (manual, non-blocking)
# Render selected entries via vid2spatial_v2 binaural pipeline; log verdicts in eval/auditory_log.md
```

---

## Phase 2 / Out of Scope (do NOT implement in v0)
- `LocalBackend` real implementation (distillation, model loading).
- HRTF / FOA rendering inside this repo (lives in `vid2spatial_v2`).
- dB-unit `gain` (Phase 1.x).
- Multi-source simultaneous trajectories.
- Streaming / partial response.
- FastAPI / HTTP service wrapper.
- ICASSP demo backend wiring.
- Meter-unit dist conversion.
- CI workflow (`.github/workflows/test.yml`) — Phase 1.x.
- Strict-mode cassette freshness (`--strict` blocking) — Phase 1.x; v0 emits warnings only.

---

## File Inventory (v0 deliverable)
```
claude_text2traj/
├── pyproject.toml
├── README.md
├── .gitignore
├── tools/
│   ├── ping_model.py                      # iter3 #1 (assertion-based gate)
│   └── check_cassette_freshness.py        # iter3 #6 (30-day TTL warning)
├── claude_text2traj/
│   ├── __init__.py
│   ├── __main__.py
│   ├── core.py                            # iter3 #11 (_PROMPT_VERSION docstring), #13 (lock)
│   ├── schema.py
│   ├── validate.py                        # iter3 #14 (isfinite ordering note)
│   ├── errors.py
│   └── backends/
│       ├── __init__.py                    # BackendInterface (+ name property)
│       ├── claude.py                      # iter3 #8 (tool_result is_error=True retry)
│       ├── local.py                       # LocalBackend stub
│       └── recorded.py                    # iter3 #6 (recorded_at), #8 (messages_trace)
├── tests/
│   ├── conftest.py
│   ├── cassettes/
│   │   └── README.md                      # iter3 #6 (schema + freshness policy)
│   ├── fixtures/
│   │   ├── conftest.py                    # iter3 #12 (fixture self-consistency)
│   │   ├── static_prompts.json
│   │   └── trajectory_prompts.json        # iter3 #7 (5+5 directional fixtures)
│   ├── test_schema.py
│   ├── test_schema_invariant.py           # iter3 #5 (hypothesis property test)
│   ├── test_backend_interface.py
│   ├── test_claude_backend.py             # iter3 #8 (retry payload assertions)
│   ├── test_recorded_backend.py
│   ├── test_api_surface.py
│   ├── test_cli.py
│   ├── test_schema_battery.py             # iter3 #2 (writes retry_log.summary.md)
│   ├── test_mode_decision.py
│   ├── test_direction.py                  # iter3 #7 (4-of-5 per direction)
│   └── test_errors.py
└── eval/
    ├── judge_prompt.md
    ├── run_judge.py                       # iter3 #4 (scoped distribution check), #9 (no seed)
    ├── check_ac8.py
    ├── results.summary.md                 # COMMITTED (AC8 evidence, iter3 #3 reproducibility note)
    ├── retry_log.summary.md               # COMMITTED (AC1 evidence, iter3 #2)
    └── auditory_log.md                    # AC9 manual, non-blocking
```

---

## Changelog (Architect/Critic feedback applied)

### Iter-1/2 fixes (carried forward)
| # | Fix | Files affected |
|---|---|---|
| 1 | Drop `all_prompts.json`; consumers read both fixture files directly | `tests/test_schema_battery.py`, `eval/run_judge.py`, AC1 verification |
| 2 | `[project.optional-dependencies] dev = [...]`; pytest `live` marker registered | `pyproject.toml` |
| 3 | Disambiguate retry: `BackendError` no retry; schema/mono/finite → 1 fresh-call app retry; SDK `max_retries=2` orthogonal | `backends/claude.py`, `errors.py` |
| 4 | Drop `additionalProperties:false` from tool input_schema; keep in validator. Two functions: `tool_input_schema()` / `validation_schema()` | `schema.py`, `validate.py` |
| 5 | `tool_choice` + `disable_parallel_tool_use=True`; parser requires exactly one matching block | `backends/claude.py` |
| 6 | Step 0 model-id ping helper | `tools/ping_model.py`, `README.md` |
| 7 | SDK pin `anthropic>=0.39,<1.0` | `pyproject.toml` |
| 8 | AC1 wording: post-retry pass; per-call retry counts to `eval/retry_log.jsonl` | AC table, `tests/test_schema_battery.py` |
| 9 | Few-shot spans `dist` [0.1, 0.9]; adds N=3 example | `backends/claude.py` system prompt, plan §Few-shot |
| 10 | New AC11 direction check (approaching/receding) | AC table, `tests/fixtures/*.json`, `tests/test_direction.py` |
| 11 | Lazy module-level default backend | `core.py` |
| 12 | `BackendInterface.name` property; eval logs include backend name | `backends/__init__.py`, all backend impls, `eval/run_judge.py` |
| 13 | AC8 statistical guard (95% CI lower ≥6.5, ≥25/30 ≥6.0) | AC table, `eval/run_judge.py`, `eval/check_ac8.py` |
| 14 | AC9 marked manual / non-blocking | AC table, `eval/auditory_log.md` |
| 15 | CLI exit-code table (0/1/2/3) | `__main__.py`, `README.md` |
| 16 | D1 honest rationale (no false "server-side enforcement") | RALPLAN-DR §D1 |
| 17 | D2 honest rationale (pydantic transitively shipped; rejected for dict-interop, not cost) | RALPLAN-DR §D3 |
| 18 | Cache key includes `_PROMPT_VERSION` + `tool_def_version` | `core.py`, `eval/run_judge.py` |
| 19 | R7 measurable: AC8 keyframe-count distribution check | AC table, `eval/check_ac8.py` |
| 20 | `RecordedBackend` (cassette replay) | `backends/recorded.py`, `tests/test_recorded_backend.py` |
| 21 | "v0 has no CI workflow" declared explicitly | R3, Out-of-scope |
| 22 | `eval/results.summary.md` committed; raw `results.json` ignored | `.gitignore`, `eval/check_ac8.py` |
| 23 | Fixture entry schema with `expected_mode`/`direction`/`min`/`max` | `tests/fixtures/*.json`, AC3/AC4/AC11 |
| 24 | Anthropic client `timeout=30.0` | `backends/claude.py` |
| 25 | CLI stdout = exactly one JSON doc; logging on stderr | `__main__.py`, AC5 |
| 26 | `NonFiniteValueError` raised on non-finite numerics; sibling of MonotonicityError; triggers retry | `errors.py`, `validate.py`, retry semantics |

### Iter-3 fixes (this revision)
| # | Fix | Files affected |
|---|---|---|
| iter3-#1 | Step 0 programmatic gate: replace print-only with concrete `assert` on `stop_reason` and `model.startswith`; exit 0 on pass, non-zero on assertion failure; SDK-upgrade re-run reminder pasted in script header | `tools/ping_model.py`, Step 0, README |
| iter3-#2 | AC1 evidence — keep raw `eval/retry_log.jsonl` gitignored; ALSO write committed `eval/retry_log.summary.md` (total cases / retries triggered / retries succeeded). AC1 row + Verification Steps updated to state summary committed, raw ephemeral, re-run AC1 to regenerate raw | AC1 row, `tests/test_schema_battery.py`, `eval/retry_log.summary.md`, `.gitignore`, Verification Steps |
| iter3-#3 | `eval/results.summary.md` reproducibility note added at top of template + plan §Step 10: summary is the trusted artifact; raw `results.json` intentionally omitted; re-run `python -m eval.run_judge --n 30` to re-verify; numbers will drift due to LLM stochasticity | `eval/results.summary.md` template, Step 10, AC8 row |
| iter3-#4 | AC8 distribution check scoped to trajectory cases; assert `len(traj_cases) >= 10` first; if `< 10`, emit warning and set `distribution_check: skipped` (do not fail AC8) | `eval/check_ac8.py`, AC8 row, R7 |
| iter3-#5 | `tests/test_schema_invariant.py` (~30 LOC) using `hypothesis` to fuzz keyframe payloads; asserts `strict.is_valid(p) ⇒ lenient.is_valid(p)`. Add `hypothesis>=6` to `[project.optional-dependencies] dev`. Reference R6 mitigation | `tests/test_schema_invariant.py`, `pyproject.toml`, R6 row |
| iter3-#6 | Cassette freshness: ISO `recorded_at` per cassette; 30-day TTL policy; `tools/check_cassette_freshness.py` exits non-zero if any cassette > 30 days old; runs as part of `pytest -m live` setup, **not blocking by default but logged loudly**; cassettes are NOT a substitute for live verification on model upgrades. `tests/cassettes/README.md` documents schema + policy | `tools/check_cassette_freshness.py`, `tests/cassettes/README.md`, `backends/recorded.py`, R8 row |
| iter3-#7 | AC11 fixture count bumped 3→5 per direction (10 total); pass criterion ≥4 of 5 must satisfy boundary check per direction (allow 1 LLM-edge-case flake) | AC11 row, `tests/fixtures/trajectory_prompts.json`, `tests/test_direction.py`, Verification Steps |
| iter3-#8 | Retry message shape — Anthropic-idiomatic self-correction: `messages=[user, assistant(failed tool_use replayed), user(tool_result with is_error=True)]`; system prompt UNCHANGED across retry; `RecordedBackend` cassette format flexible to handle `tool_result is_error=True` user turns when replaying | Step 6 retry section, `backends/claude.py`, `backends/recorded.py`, `tests/test_claude_backend.py` |
| iter3-#9 | AC8 `seed` honesty: Anthropic Messages API as of SDK 0.39 does NOT support a `seed` parameter (only OpenAI does); rely on `temperature=0` + statistical lower-CI guard; results may drift slightly between runs; the lower-95%-CI gate (≥6.5) absorbs this; strike `seed=42` from code and AC8 verification command | Step 10, AC8 row, Verification Steps, `eval/run_judge.py`, Changelog row 13 (revised) |
| iter3-#10 | SDK pin comment updated: `# anthropic>=0.39,<1.0; revisit pin on 1.0 release.` Constraint unchanged for v0 | `pyproject.toml`, R2 row |
| iter3-#11 | `_PROMPT_VERSION` bump-trigger docstring added above the constant in `core.py` (covers SYSTEM_PROMPT changes, FEW_SHOT_EXAMPLES changes; tool input_schema changes tracked separately via `tool_def_version`); reflected in plan body | `core.py`, R4 row |
| iter3-#12 | Fixture self-consistency validator at load time: `tests/fixtures/conftest.py` with module-level `validate_fixture_entry` + `pytest_collection_modifyitems` hook; asserts static ⇒ min==max==1, trajectory ⇒ min≥2 ∧ max≥min, direction ∈ valid set; runs at collection time | `tests/fixtures/conftest.py`, Step 9 |
| iter3-#13 | Lazy `_DEFAULT_BACKEND` thread-safety: add `threading.Lock` around the None-check + init pattern; concurrent-call test asserts only one `ClaudeBackend.__init__` invocation | `core.py`, Step 7 acceptance |
| iter3-#14 | `NonFiniteValueError` ordering note: `validate.py` comment documents that `json.loads` accepts NaN/Infinity and `jsonschema` numeric validation passes `Infinity`, so the explicit `math.isfinite` check is the actual finiteness gate, not the schema | `validate.py`, Step 3 |
| iter3-#15 | `RecordedBackend` cassette key now includes `_PROMPT_VERSION` and `tool_def_version()` so prompt-surface edits invalidate stale cassettes (parity with eval-cache key in Step 8). Closes Architect iter-3 finding about asymmetric cache vs cassette key surface | `backends/recorded.py`, File Inventory, R4 row |

## Architecture Decision Record (ADR)

### Decision
Build `claude_text2traj` v0 as a Python library + CLI exposing one core function `text_to_traj(text) -> List[Keyframe]`, backed by Anthropic Claude Sonnet 4.6 via tool_use structured output. A `BackendInterface` ABC enables Phase 2 swap-in of a distilled local model and a `RecordedBackend` cassette replay for offline deterministic tests. Schema is enforced by a strict `validate.py` JSON Schema (single contract); the tool_use input schema is a deliberately lenient mirror to reduce LLM rejection rate. Eval is layered: schema/range validation (always) + LLM judge with statistical guard (most cases) + small manual auditory probe (non-blocking).

### Drivers
1. **Spec compliance** — single text→keyframes interface that the LLM auto-decides static (1) vs trajectory (N), no user-facing mode flag.
2. **Future model swap** — backend abstraction so a Phase 2 distilled local model can replace `ClaudeBackend` with no caller changes.
3. **Greenfield velocity** — minimum-surface v0 (function + CLI, ~13 source files) with executor-runnable verification commands per AC.

### Alternatives Considered
| Decision | Chosen | Alternatives | Why rejected |
|---|---|---|---|
| Structured output | tool_use + `tool_choice="emit_keyframes"` + `disable_parallel_tool_use=True` | JSON-mode prompt | Loses Anthropic's structured-output prior; higher empirical invalid-rate on numeric ranges; more system-prompt tokens. Note: tool_use is *not* server-side schema enforcement — this rationale is empirical, not dichotomous (iter2-revise) |
| Backend abstraction shape | `abc.ABC` with `generate(text) -> list[dict]` + `name` property | `typing.Protocol`; plugin registry | ABC keeps explicit `NotImplementedError`; Protocol is duck-typed and obscures Phase 2 stub semantics; registry over-engineered for v0 (only 3 backends) |
| Validation library | `jsonschema>=4` | `pydantic`; hand-rolled checks | `BackendInterface` returns `list[dict]` (interop contract). `pydantic` would wrap dicts with no value when callers consume dicts; transitive-cost argument is irrelevant — the real reason is contract-shape. Hand-rolled discards battle-tested error reporting |
| Few-shot strategy | 4 examples (N=1/2/3/5 keyframes; `dist` ∈ {0.10, 0.40, 0.50, 0.90}) | Zero-shot; retrieval-augmented | Zero-shot bimodal (1-or-many) bias hurt distribution. Retrieval is over-engineered for v0; revisit in Phase 1.x if AC8 distribution check fails |
| Retry message shape | Fresh `messages.create` with Anthropic-idiomatic `tool_result(is_error=True)` user-turn; system prompt unchanged | Multi-turn conversation; system-prompt mutation | Multi-turn complicates cassette format and retry idempotence. System-prompt mutation conflicts with prompt-cache and `_PROMPT_VERSION` versioning. The chosen shape is Anthropic's documented self-correction pattern |
| Eval determinism | `temperature=0` + lower-95%-CI gate (≥6.5) + ≥25/30 cases ≥6.0 | `seed=42` parameter; full reproducibility | Anthropic Messages API as of SDK 0.39 does NOT support `seed`. Statistical-guard absorbs residual stochasticity honestly |

### Why Chosen
- All AC rows (AC1–AC11) map to concrete pass/fail commands; nothing aspirational.
- Backend abstraction is thin (≤40 LOC for `RecordedBackend`, stub `LocalBackend`); Phase 2 cost-of-swap is a single new file.
- Schema split (lenient tool input vs strict validator) is acknowledged as deliberately non-single-source, with a hypothesis-based property test (`tests/test_schema_invariant.py`) ensuring `strict ⊆ lenient`.
- Cassette key now mirrors eval-cache key (iter3-#15) preventing prompt-edit drift.
- All 26 + 15 = 41 review findings (Architect iter-1 + Critic iter-1 + Architect iter-2 + Critic iter-2 + Architect iter-3 final) addressed with line-traceable evidence.

### Consequences
**Positive:**
- Executor can begin Step 0 (`tools/ping_model.py`) without further clarification.
- `RecordedBackend` halves AC8 iteration cost during prompt-tuning.
- 30-day cassette TTL warning prevents silent staleness.
- AC11 5+5 with 4-of-5 allowance absorbs ~14% per-case LLM flake rate.

**Negative / load-bearing assumptions:**
- Two schema views (lenient + strict) create a maintenance pair. Mitigated by `test_schema_invariant.py`. Bumping one without the other is the most likely defect class.
- `_PROMPT_VERSION` is manually bumped on SYSTEM_PROMPT/FEW_SHOT_EXAMPLES changes; forgetting to bump invalidates eval-cache parity. Documented but not auto-enforced (deliberate — automating would require AST-level diff).
- `disable_parallel_tool_use=True` is unverified against SDK 0.39 surface; Step 0 ping must catch a `TypeError` if the kwarg is missing. Phase 1.x check.
- `eval/results.summary.md` is the trusted AC8 artifact; raw JSON is gitignored. Re-verification requires fresh API calls (cost ~30 generations + 30 judges per AC8 run).
- Cassettes drift after 30 days; live runs (`pytest -m live`) remain the source of truth for model-upgrade regressions.

### Follow-ups (post-v0, Phase 1.x candidates)
- Move cassette refresh to a single command (`python -m claude_text2traj --record-fixtures`) instead of manual edit.
- Add `--strict` mode to `tools/check_cassette_freshness.py` so CI can opt into blocking when ready.
- Implement `LocalBackend` (Phase 2): distilled model trained on Claude-generated `(text, keyframes)` pairs.
- AC8 `seed` parameter — track Anthropic SDK changelog; if added in 0.4x, integrate.
- Optional gain unit override (linear vs dB) — out of v0, on user request.
- Public API surface (FastAPI / HTTP) once a downstream consumer asks for it.
- Multi-source trajectory (multiple simultaneous sources) — significant scope; separate plan.
- Hypothesis float strategy explicit constraints (`allow_nan=False, allow_infinity=False`) for `test_schema_invariant.py` — currently passes by accident; tighten for intentionality.
- Double-checked locking pattern for `_DEFAULT_BACKEND` — perf footgun under high QPS; v0 is single-thread CLI, acceptable for now.
- AC1 `len(passed) == 100` assertion: change to `len(passed) == len(fixtures)` when fixtures count stabilizes (open Critic question).
