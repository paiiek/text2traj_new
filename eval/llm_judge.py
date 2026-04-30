"""LLM-as-judge layer for Phase 5a §2.

A second-pass judge that scores model outputs (keyframe lists, source payloads)
against natural-language prompts using Claude Sonnet via the Anthropic SDK and
forced ``tool_use`` for structured emission.

Public surface
--------------
``llm_judge(prompt_meta, output, *, client=None, model=DEFAULT_MODEL,
            cache_path=None) -> LLMJudgeResult``
    Score one (prompt, output) pair on five 0–2 rubric items + a short
    rationale. ``score`` is computed server-side as the sum of the five
    rubric items so it is always consistent with the rubric.

``aggregate(results) -> AggregateStats``
    Mean / sample-std / lower 95% CI / pass-rate@6.0 over a list of
    ``LLMJudgeResult``. AC: lower-95-CI ≥ 6.5 AND pass_rate ≥ 0.80.

``judge_prompt_hash() -> str``
    sha256 of the system prompt + tool input_schema, used as part of the
    cache key so prompt-surface edits invalidate stale entries.

Retry shape (mirrors backends/claude.py): ONE application-level retry on
JSON-Schema validation failure. Re-sends the conversation with a
``tool_result(is_error=True)`` block that names the violation. NO retry on
transport errors.

Cache: append-only JSONL at ``eval/cache_llm_judge.jsonl`` (default).
Each line is ``{"key": <sha256>, "result": <result_dict>}``. Read-on-start
(build dict), append on miss. Cache key includes the prompt text, the
JSON-serialised model output, ``_PROMPT_VERSION``, and
``judge_prompt_hash()``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any

import jsonschema

from claude_text2traj.core import _PROMPT_VERSION
from claude_text2traj.errors import SchemaValidationError

DEFAULT_MODEL = "claude-sonnet-4-6"
TOOL_NAME = "emit_judgment"
DEFAULT_CACHE_PATH = pathlib.Path(__file__).resolve().parent / "cache_llm_judge.jsonl"

JUDGE_SYSTEM_PROMPT = """You are an audio-spatial judge. You score a generated keyframe trajectory against a natural-language prompt.

The prompt comes with expected metadata: expected_mode (static|trajectory), direction (none|approaching|receding|lateral), and a [min_keyframes, max_keyframes] band.

Rate FIVE criteria, each on a 0.0-2.0 scale (half-points allowed):
1. structural_validity: t monotonically ascending; az ∈ [-π, π]; el ∈ [-π/2, π/2]; dist, gain ∈ [0,1]; values finite (allow up to ±1e-6 slack on az/el bounds and ±1e-9 on dist/gain to tolerate model rounding). If anything fails this, give 0.0 and ALSO 0.0 to all other criteria.
2. count_in_band: number of keyframes vs the [min,max] band. Inside = 2.0; ±1 outside = 1.0; further = 0.0.
3. direction_coherence: trajectory matches the direction hint. For approaching: closest dist < start AND peak gain > start. For receding: max dist > start AND min gain < start. For lateral: az span > 0.5 OR el span > 0.25 = 2.0; partial = 1.0. For static (single kf): 2.0 unless implausibly placed.
4. dynamic_range: trajectory moves enough to be perceptible. Static: 2.0 if exactly 1 kf, else 0.0.
5. envelope_coherence: gain envelope is monotone in the expected direction (approach/recede) or has a gentle pass-by bump (lateral) without cliffs.

Important numeric constants: π ≈ 3.14159265 (az range: [-3.14159265, +3.14159265]), π/2 ≈ 1.5707963 (el range: [-1.5707963, +1.5707963]). Use these exact values when checking bounds — do not estimate. A value of 3.0 is within [-π, π] because 3.0 < 3.14159265. A value of 1.1 is within [-π/2, π/2] because 1.1 < 1.5707963.

Output via the `emit_judgment` tool. Provide a single short rationale string (under 60 words) explaining your scoring."""

_RUBRIC_FIELDS = (
    "structural_validity",
    "count_in_band",
    "direction_coherence",
    "dynamic_range",
    "envelope_coherence",
)


def _judge_tool_input_schema() -> dict[str, Any]:
    """Lenient JSON-Schema for the judge tool input.

    Five numeric properties (0–2 inclusive) plus a short ``rationale``
    string. Lenient (no ``additionalProperties: false``) following the same
    pattern as ``schema.tool_input_schema`` so auxiliary fields don't blow
    up retry rate.
    """
    numeric: dict[str, Any] = {
        "type": "number",
        "minimum": 0.0,
        "maximum": 2.0,
    }
    return {
        "type": "object",
        "properties": {
            "structural_validity": {**numeric, "description": "0–2: monotonicity, ranges, finiteness."},
            "count_in_band": {**numeric, "description": "0–2: keyframe count vs [min,max] band."},
            "direction_coherence": {**numeric, "description": "0–2: matches the direction hint."},
            "dynamic_range": {**numeric, "description": "0–2: moves enough to be perceptible."},
            "envelope_coherence": {**numeric, "description": "0–2: gain envelope shape."},
            "rationale": {
                "type": "string",
                "minLength": 8,
                "maxLength": 600,
                "description": "Short (<60 words) explanation.",
            },
        },
        "required": [
            "structural_validity",
            "count_in_band",
            "direction_coherence",
            "dynamic_range",
            "envelope_coherence",
            "rationale",
        ],
    }


def judge_prompt_hash() -> str:
    """sha256 of the system prompt + tool input_schema.

    Used as part of the cache key so prompt-surface edits (system prompt
    or tool schema) invalidate stale cache entries.
    """
    surface = {
        "system_prompt": JUDGE_SYSTEM_PROMPT,
        "tool_name": TOOL_NAME,
        "tool_input_schema": _judge_tool_input_schema(),
    }
    encoded = json.dumps(surface, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class LLMJudgeResult:
    score: float
    structural_validity: float
    count_in_band: float
    direction_coherence: float
    dynamic_range: float
    envelope_coherence: float
    rationale: str
    notes: list[str] = field(default_factory=list)

    def passed(self, threshold: float = 6.0) -> bool:
        return self.score >= threshold


@dataclass
class AggregateStats:
    n: int
    mean: float
    std: float
    lower_95_ci: float
    n_pass_60: int
    pass_rate_60: float
    ac_met: bool


# ---------------------------------------------------------------------------
# Cache helpers (append-only JSONL)
# ---------------------------------------------------------------------------


def _cache_key(prompt_text: str, output: Any) -> str:
    payload = (
        prompt_text
        + " "
        + json.dumps(output, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + " "
        + _PROMPT_VERSION
        + " "
        + judge_prompt_hash()
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Module-level memo: path -> (mtime, key->result dict). Avoids re-reading the
# JSONL cache on every llm_judge() call (was O(N²) at scale). Invalidated when
# the file's mtime changes; updated in-place on append-on-miss so the next call
# sees the new entry without a fresh read.
_cache_memo: dict[pathlib.Path, tuple[float, dict[str, dict]]] = {}


def _load_cache(path: pathlib.Path) -> dict[str, dict]:
    """Memoized loader. Returns the cache dict; treats missing file as empty."""
    try:
        mtime = os.path.getmtime(path)
    except FileNotFoundError:
        mtime = 0.0
    cached = _cache_memo.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    out: dict[str, dict] = {}
    if mtime != 0.0:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = rec.get("key")
                res = rec.get("result")
                if isinstance(key, str) and isinstance(res, dict):
                    out[key] = res
    _cache_memo[path] = (mtime, out)
    return out


def _append_cache(path: pathlib.Path, key: str, result: LLMJudgeResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(
            {"key": key, "result": asdict(result)},
            ensure_ascii=False,
            allow_nan=False,
        ))
        f.write("\n")
    # Refresh the memo so the next call sees this new entry without re-reading.
    existing = _cache_memo.get(path)
    updated = dict(existing[1]) if existing is not None else {}
    updated[key] = asdict(result)
    try:
        new_mtime = os.path.getmtime(path)
    except FileNotFoundError:  # pragma: no cover - file just written
        new_mtime = 0.0
    _cache_memo[path] = (new_mtime, updated)


def _result_from_cached(rec: dict) -> LLMJudgeResult:
    return LLMJudgeResult(
        score=float(rec["score"]),
        structural_validity=float(rec["structural_validity"]),
        count_in_band=float(rec["count_in_band"]),
        direction_coherence=float(rec["direction_coherence"]),
        dynamic_range=float(rec["dynamic_range"]),
        envelope_coherence=float(rec["envelope_coherence"]),
        rationale=str(rec.get("rationale", "")),
        notes=list(rec.get("notes", [])),
    )


# ---------------------------------------------------------------------------
# Prompt assembly + tool_use extraction
# ---------------------------------------------------------------------------


def _build_user_message(prompt_meta: dict, output: Any) -> str:
    """User message with prompt text + expected metadata + model output (≤ 4 KiB)."""
    expected = {
        "expected_mode": prompt_meta.get("expected_mode"),
        "direction": prompt_meta.get("direction"),
        "min_keyframes": prompt_meta.get("min_keyframes"),
        "max_keyframes": prompt_meta.get("max_keyframes"),
    }
    output_json = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
    # Soft-trim model output if it pushes past the 4 KiB envelope budget.
    max_output_chars = 3200
    if len(output_json) > max_output_chars:
        output_json = output_json[:max_output_chars] + "...[truncated]"
    return (
        "Prompt:\n"
        f"{prompt_meta.get('text', '')}\n\n"
        "Expected metadata (JSON):\n"
        f"{json.dumps(expected, ensure_ascii=False)}\n\n"
        "Model output (JSON):\n"
        f"{output_json}\n\n"
        "Score via the `emit_judgment` tool."
    )


def _extract_tool_use(response: Any) -> Any:
    """Return the single emit_judgment tool_use block; raise SchemaValidationError otherwise."""
    blocks = [
        b for b in (getattr(response, "content", None) or [])
        if getattr(b, "type", None) == "tool_use" and getattr(b, "name", None) == TOOL_NAME
    ]
    if len(blocks) != 1:
        stop = getattr(response, "stop_reason", "?")
        raise SchemaValidationError(
            f"expected exactly one {TOOL_NAME} tool_use block (got {len(blocks)}, "
            f"stop_reason={stop})"
        )
    return blocks[0]


def _validate_tool_input(tool_input: Any) -> dict:
    if not isinstance(tool_input, dict):
        raise SchemaValidationError(f"tool_use.input is not a dict: {type(tool_input).__name__}")
    schema = _judge_tool_input_schema()
    try:
        jsonschema.validate(tool_input, schema)
    except jsonschema.ValidationError as e:
        raise SchemaValidationError(f"judge tool_use.input failed schema: {e.message}") from e
    # Belt-and-braces finiteness check (jsonschema accepts NaN/Inf for "number").
    for key in _RUBRIC_FIELDS:
        v = tool_input[key]
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise SchemaValidationError(f"judge {key} not finite: {v!r}")
        if not (0.0 <= float(v) <= 2.0):
            raise SchemaValidationError(f"judge {key} out of [0,2]: {v}")
    return tool_input


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------


def _build_tools_param() -> list[dict[str, Any]]:
    return [
        {
            "name": TOOL_NAME,
            "description": "Emit a structured judgment of a generated keyframe trajectory.",
            "input_schema": _judge_tool_input_schema(),
        }
    ]


def _call_judge(client: Any, model: str, messages: list[dict[str, Any]]) -> Any:
    return client.messages.create(
        model=model,
        max_tokens=1024,
        system=JUDGE_SYSTEM_PROMPT,
        tools=_build_tools_param(),
        tool_choice={"type": "tool", "name": TOOL_NAME, "disable_parallel_tool_use": True},
        messages=messages,
    )


def _retry_messages(user_text: str, failed_block: Any, error_msg: str) -> list[dict[str, Any]]:
    """Anthropic-idiomatic self-correction shape: replay tool_use + tool_result(is_error=True).

    Two retry shapes are constructed depending on the failure mode:
      1. The model emitted a tool_use block whose input failed schema validation.
         We replay the assistant tool_use + a user tool_result(is_error=True)
         block so the model sees its own bad output and the validation error.
      2. The model failed to emit a tool_use block at all (text-only response,
         0 or >1 tool_use blocks). There's no prior tool_use_id to reference,
         so we instead append a plain user reminder that the tool MUST be
         called (handled by the caller via ``_retry_messages_no_tool_use``).
    """
    return [
        {"role": "user", "content": user_text},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": getattr(failed_block, "id", "toolu_judge_failed"),
                    "name": getattr(failed_block, "name", TOOL_NAME),
                    "input": getattr(failed_block, "input", {}),
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": getattr(failed_block, "id", "toolu_judge_failed"),
                    "is_error": True,
                    "content": (
                        f"Validation failed: {error_msg}. "
                        "Re-emit a corrected judgment via the emit_judgment tool. "
                        "Each rubric item must be a number in [0.0, 2.0]."
                    ),
                }
            ],
        },
    ]


def _retry_messages_no_tool_use(user_text: str, error_msg: str) -> list[dict[str, Any]]:
    """Retry shape when no prior tool_use block exists to reference.

    The first response was text-only or had 0 / >1 emit_judgment blocks, so we
    cannot construct a tool_result reply (no tool_use_id to bind). Instead, we
    re-send the original user message followed by a plain user reminder that
    the tool MUST be called. See ``_retry_messages`` for the schema-violation
    path that uses tool_result(is_error=True).
    """
    return [
        {"role": "user", "content": user_text},
        {
            "role": "user",
            "content": (
                f"Your previous response did not call the `{TOOL_NAME}` tool ({error_msg}). "
                f"You must call the `{TOOL_NAME}` tool with all five rubric scores in "
                "[0.0, 2.0] and a short rationale. Do not reply with text only."
            ),
        },
    ]


def _result_from_tool_input(tool_input: dict, *, retried: bool) -> LLMJudgeResult:
    rubric = {k: float(tool_input[k]) for k in _RUBRIC_FIELDS}
    score = sum(rubric.values())
    notes: list[str] = []
    if retried:
        notes.append("retry attempted")
    return LLMJudgeResult(
        score=score,
        rationale=str(tool_input.get("rationale", "")),
        notes=notes,
        **rubric,
    )


def _lazy_client(timeout: float = 30.0) -> Any:
    import anthropic  # local import — module is import-safe without API key
    return anthropic.Anthropic(timeout=timeout)


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def llm_judge(
    prompt_meta: dict,
    output: Any,
    *,
    client: Any = None,
    model: str = DEFAULT_MODEL,
    cache_path: pathlib.Path | None = None,
) -> LLMJudgeResult:
    """Score one (prompt, output) pair via an LLM judge call.

    Parameters
    ----------
    prompt_meta : dict
        Fixture entry with at minimum ``text``, ``expected_mode``,
        ``direction``, ``min_keyframes``, ``max_keyframes``.
    output : Any
        Backend output (keyframe list or sources payload). Stored in the
        cache key as JSON, so it must be JSON-serialisable.
    client : optional
        Pre-built Anthropic client (or stub). If ``None``, a real client is
        constructed lazily — module import does NOT require an API key.
    model : str
        Model id; defaults to ``claude-sonnet-4-6``.
    cache_path : pathlib.Path or None
        Append-only JSONL cache. Defaults to ``eval/cache_llm_judge.jsonl``
        next to this module.

    Notes
    -----
    Cache append assumes a single writer; concurrent runners may produce
    duplicate lines (last-write-wins on read).
    """
    cache_path = cache_path if cache_path is not None else DEFAULT_CACHE_PATH
    key = _cache_key(prompt_meta.get("text", ""), output)
    cache = _load_cache(cache_path)
    if key in cache:
        cached = _result_from_cached(cache[key])
        # Annotate cache hit but keep prior notes intact.
        if "cache hit" not in cached.notes:
            cached.notes.append("cache hit")
        return cached

    if client is None:
        client = _lazy_client()

    user_text = _build_user_message(prompt_meta, output)
    messages = [{"role": "user", "content": user_text}]

    response = _call_judge(client, model, messages)
    # Both tool_use extraction and input validation can raise
    # SchemaValidationError. Wrap both so 0-/multi-block responses also trigger
    # the single application-level retry (Fix M3).
    block: Any = None
    try:
        block = _extract_tool_use(response)
        tool_input = _validate_tool_input(block.input)
        result = _result_from_tool_input(tool_input, retried=False)
    except SchemaValidationError as first_err:
        # Two retry shapes (see _retry_messages / _retry_messages_no_tool_use):
        #   - schema-violation path: assistant tool_use + user tool_result(is_error=True)
        #   - no-prior-tool_use path: plain user reminder to call the tool
        if block is not None:
            retry_msgs = _retry_messages(user_text, block, str(first_err))
        else:
            retry_msgs = _retry_messages_no_tool_use(user_text, str(first_err))
        response2 = _call_judge(client, model, retry_msgs)
        block2 = _extract_tool_use(response2)
        tool_input2 = _validate_tool_input(block2.input)  # raises if still bad
        result = _result_from_tool_input(tool_input2, retried=True)

    _append_cache(cache_path, key, result)
    return result


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------


def aggregate(results: list[LLMJudgeResult]) -> AggregateStats:
    """Compute mean / sample-std / lower 95% CI / pass-rate @ 6.0.

    AC: ``lower_95_ci >= 6.5`` AND ``pass_rate_60 >= 0.80``. For ``n < 2``,
    sample std is undefined so we set ``std=0.0`` and ``lower_95_ci=mean``.
    """
    n = len(results)
    if n == 0:
        return AggregateStats(0, 0.0, 0.0, float("nan"), 0, 0.0, False)
    scores = [r.score for r in results]
    mean = statistics.mean(scores)
    if n >= 2:
        std = statistics.stdev(scores)
        lower_95_ci = mean - 1.96 * std / math.sqrt(n)
    else:
        std = 0.0
        lower_95_ci = mean
    n_pass = sum(1 for r in results if r.passed(6.0))
    pass_rate = n_pass / n
    ac_met = bool(lower_95_ci >= 6.5 and pass_rate >= 0.80)
    return AggregateStats(
        n=n,
        mean=mean,
        std=std,
        lower_95_ci=lower_95_ci,
        n_pass_60=n_pass,
        pass_rate_60=pass_rate,
        ac_met=ac_met,
    )


__all__ = [
    "DEFAULT_MODEL",
    "TOOL_NAME",
    "JUDGE_SYSTEM_PROMPT",
    "LLMJudgeResult",
    "AggregateStats",
    "llm_judge",
    "aggregate",
    "judge_prompt_hash",
]
