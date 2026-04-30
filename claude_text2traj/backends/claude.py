"""ClaudeBackend — Anthropic Sonnet 4.6 + tool_use structured output.

Retry shape (Anthropic-idiomatic self-correction): on SchemaValidationError,
MonotonicityError, or NonFiniteValueError, send a fresh `messages.create` with
  messages = [
    {role:"user",      content: <user text>},
    {role:"assistant", content: [<failed tool_use replayed>]},
    {role:"user",      content: [{type:"tool_result", tool_use_id, is_error:True, content:<error msg>}]},
  ]
The system prompt is UNCHANGED across retries. Exactly one application-level retry.
BackendError (auth/network/malformed shape) propagates immediately, never retried.
"""
from __future__ import annotations

import os
from typing import Any

from claude_text2traj.backends import BackendInterface
from claude_text2traj.errors import (
    BackendError,
    MonotonicityError,
    NonFiniteValueError,
    SchemaValidationError,
)
from claude_text2traj.schema import (
    MULTI_TOOL_NAME,
    TOOL_NAME,
    sources_tool_input_schema,
    tool_input_schema,
)
from claude_text2traj.validate import validate_keyframes, validate_sources

DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_TOKENS = 2048

SYSTEM_PROMPT = """You convert natural-language descriptions into spatial-audio keyframe trajectories.

Output ONE call to the `emit_keyframes` tool. Each keyframe is an object with:
  - t:    seconds, non-decreasing across keyframes (>= 0)
  - az:   azimuth in RADIANS; right = +, range (-pi, pi]
  - el:   elevation in RADIANS; up = +, range [-pi/2, pi/2]
  - dist: NORMALIZED distance in [0, 1] (0 = very close, 1 = very far). Do NOT use meters.
  - gain: linear gain in [0, 1].

Rules:
  - For a STATIC scene (single instant), emit exactly 1 keyframe.
  - For motion or any time-evolving scene, emit 2 to ~10 keyframes spanning the implied duration.
  - Choose the keyframe count by what the prompt implies — do not default to a fixed count.
  - Use the full dist range when the prompt suggests it (very-close → 0.05-0.15; very-far → 0.85-0.95).
  - Convert degrees mentally to radians (90 deg = ~1.5708, 45 deg = ~0.7854).
"""

# 4 few-shot examples spanning N = 1, 2, 3, 5 keyframes and dist ∈ {0.10, 0.40, 0.50, 0.90}.
FEW_SHOT_EXAMPLES: list[tuple[str, list[dict[str, float]]]] = [
    (
        "the cat purrs in my lap",  # N=1, very close
        [{"t": 0.0, "az": 0.0, "el": -0.2, "dist": 0.10, "gain": 0.8}],
    ),
    (
        "a car passes from left to right over two seconds",  # N=2, lateral, mid-distance
        [
            {"t": 0.0, "az": -1.4, "el": 0.0, "dist": 0.40, "gain": 0.7},
            {"t": 2.0, "az": 1.4, "el": 0.0, "dist": 0.40, "gain": 0.7},
        ],
    ),
    (
        "footsteps approach from behind, pause, then continue past on the right",  # N=3
        [
            {"t": 0.0, "az": 3.10, "el": 0.0, "dist": 0.70, "gain": 0.5},
            {"t": 1.5, "az": 1.57, "el": 0.0, "dist": 0.20, "gain": 0.85},
            {"t": 3.0, "az": 0.5, "el": 0.0, "dist": 0.50, "gain": 0.6},
        ],
    ),
    (
        "thunder rumbles on the horizon, drifting overhead, then fading to the front-left",  # N=5, dist 0.9
        [
            {"t": 0.0, "az": -0.3, "el": 0.05, "dist": 0.90, "gain": 0.55},
            {"t": 1.5, "az": -0.5, "el": 0.4, "dist": 0.70, "gain": 0.7},
            {"t": 3.0, "az": -0.7, "el": 1.0, "dist": 0.50, "gain": 0.85},
            {"t": 4.5, "az": -0.9, "el": 0.5, "dist": 0.70, "gain": 0.65},
            {"t": 6.0, "az": -1.0, "el": 0.1, "dist": 0.85, "gain": 0.45},
        ],
    ),
    # Phase 1.3: metaphor example — soul drifting from heavens to shoulder
    (
        "a soul drifting from the heavens, slowly settling onto my left shoulder",
        [
            {"t": 0.0, "az": 0.0,    "el": 1.047, "dist": 0.90, "gain": 0.30},  # overhead front, far
            {"t": 6.0, "az": -0.785, "el": 0.0,   "dist": 0.05, "gain": 0.70},  # left (-pi/4), ear-level, intimate
        ],
    ),
    # Phase 1.3: metaphor example — thunder rolling in from afar with lpf_hz distance cue
    (
        "thunder rolling in from afar",
        [
            {"t": 0.0, "az": -0.5, "el": 0.05, "dist": 0.95, "gain": 0.25, "lpf_hz": 400.0},
            {"t": 3.0, "az": -0.3, "el": 0.15, "dist": 0.65, "gain": 0.55, "lpf_hz": 1200.0},
            {"t": 6.0, "az": -0.1, "el": 0.30, "dist": 0.30, "gain": 0.85, "lpf_hz": 4000.0},
        ],
    ),
]

# Phase 1.3: multi-source few-shot examples for emit_sources tool.
# Each entry: (text, [{label, keyframes}, ...])
FEW_SHOT_SOURCES: list[tuple[str, list[dict]]] = [
    (
        "a car passes from left to right while a bird sings from a tree above",
        [
            {
                "label": "car",
                "keyframes": [
                    {"t": 0.0, "az": -1.4, "el": 0.0, "dist": 0.40, "gain": 0.75},
                    {"t": 3.0, "az":  1.4, "el": 0.0, "dist": 0.40, "gain": 0.75},
                ],
            },
            {
                "label": "bird",
                "keyframes": [
                    {"t": 0.0, "az": 0.524, "el": 1.047, "dist": 0.40, "gain": 0.50},
                ],
            },
        ],
    ),
]


SYSTEM_PROMPT_SOURCES = """You convert natural-language descriptions into multi-source spatial-audio trajectories.

Output ONE call to the `emit_sources` tool. The tool takes {sources: [{label, keyframes: [...]}, ...]}.
Each source has a human-readable label and a keyframes array. Keyframe fields:
  - t:    seconds, non-decreasing (>= 0)
  - az:   azimuth radians; right = +, range (-pi, pi]
  - el:   elevation radians; up = +, range [-pi/2, pi/2]
  - dist: normalized distance [0, 1] (0 = very close, 1 = very far)
  - gain: linear gain [0, 1]
  - lpf_hz: optional LPF cutoff Hz [20, 24000]; omit unless the prompt implies a tonal/distance filter

Rules:
  - Emit one source per distinct sound object. Sounds sharing the same trajectory may be merged.
  - Static sources → 1 keyframe; moving sources → 2–10 keyframes.
  - Use the full dist range when the prompt suggests it (very-close 0.05–0.15; very-far 0.85–0.95).
"""


def _few_shot_messages() -> list[dict[str, Any]]:
    """Render FEW_SHOT_EXAMPLES as user/assistant turns demonstrating the tool_use shape."""
    out: list[dict[str, Any]] = []
    for i, (text, kfs) in enumerate(FEW_SHOT_EXAMPLES):
        out.append({"role": "user", "content": text})
        out.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"toolu_fewshot_{i}",
                        "name": TOOL_NAME,
                        "input": {"keyframes": kfs},
                    }
                ],
            }
        )
        out.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_fewshot_{i}",
                        "content": "ok",
                    }
                ],
            }
        )
    return out


def _few_shot_sources_messages() -> list[dict[str, Any]]:
    """Render FEW_SHOT_SOURCES as user/assistant turns for the emit_sources tool."""
    out: list[dict[str, Any]] = []
    for i, (text, sources) in enumerate(FEW_SHOT_SOURCES):
        out.append({"role": "user", "content": text})
        out.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"toolu_fewshot_src_{i}",
                        "name": MULTI_TOOL_NAME,
                        "input": {"sources": sources},
                    }
                ],
            }
        )
        out.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_fewshot_src_{i}",
                        "content": "ok",
                    }
                ],
            }
        )
    return out


class ClaudeBackend(BackendInterface):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float = 30.0,
        api_key: str | None = None,
    ):
        try:
            import anthropic  # type: ignore
        except ImportError as e:
            raise BackendError(f"anthropic SDK not installed: {e}") from e
        self._anthropic = anthropic
        self._model = model
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            timeout=timeout,
        )

    @property
    def name(self) -> str:
        return f"claude:{self._model}@tool_use"

    # ------------------------------------------------------------------
    def _build_initial_messages(self, text: str) -> list[dict[str, Any]]:
        msgs = _few_shot_messages()
        msgs.append({"role": "user", "content": text})
        return msgs

    def _build_retry_messages(
        self,
        text: str,
        failed_block: Any,
        error_msg: str,
    ) -> list[dict[str, Any]]:
        """Anthropic self-correction shape: replay the failed tool_use + tool_result is_error=True."""
        msgs = _few_shot_messages()
        msgs.append({"role": "user", "content": text})
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": failed_block.id,
                        "name": failed_block.name,
                        "input": failed_block.input,
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": failed_block.id,
                        "is_error": True,
                        "content": (
                            f"Validation failed: {error_msg}. "
                            "Re-emit corrected keyframes via the emit_keyframes tool."
                        ),
                    }
                ],
            }
        )
        return msgs

    def _call_api(self, messages: list[dict[str, Any]]) -> Any:
        try:
            return self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                tools=[
                    {
                        "name": TOOL_NAME,
                        "description": "Emit a keyframe trajectory matching the user prompt.",
                        "input_schema": tool_input_schema(),
                    }
                ],
                tool_choice={"type": "tool", "name": TOOL_NAME, "disable_parallel_tool_use": True},
                messages=messages,
            )
        except self._anthropic.AnthropicError as e:  # auth/network/etc
            raise BackendError(f"Anthropic API error: {type(e).__name__}: {e}") from e
        except Exception as e:  # SDK shape/unsupported kwarg, etc
            raise BackendError(f"Anthropic call raised: {type(e).__name__}: {e}") from e

    @staticmethod
    def _extract_tool_use(response: Any) -> Any:
        """Return the single emit_keyframes tool_use block; raise BackendError otherwise."""
        blocks = [
            b for b in (response.content or [])
            if getattr(b, "type", None) == "tool_use" and getattr(b, "name", None) == TOOL_NAME
        ]
        if len(blocks) == 0:
            stop = getattr(response, "stop_reason", "?")
            raise BackendError(
                f"no {TOOL_NAME} tool_use in response (stop_reason={stop}); "
                f"content blocks: {[getattr(b, 'type', '?') for b in (response.content or [])]}"
            )
        if len(blocks) > 1:
            raise BackendError(f"expected exactly one {TOOL_NAME} tool_use, got {len(blocks)}")
        return blocks[0]

    @staticmethod
    def _payload_from_block(block: Any) -> list[dict]:
        inp = block.input
        if not isinstance(inp, dict) or "keyframes" not in inp:
            raise BackendError(f"tool_use.input missing 'keyframes' key: {inp!r}")
        kfs = inp["keyframes"]
        if not isinstance(kfs, list):
            raise BackendError(f"tool_use.input['keyframes'] is not a list: {type(kfs).__name__}")
        return kfs

    # ------------------------------------------------------------------
    def _call_sources_api(self, messages: list[dict[str, Any]]) -> Any:
        try:
            return self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT_SOURCES,
                tools=[
                    {
                        "name": MULTI_TOOL_NAME,
                        "description": "Emit a multi-source trajectory matching the user prompt.",
                        "input_schema": sources_tool_input_schema(),
                    }
                ],
                tool_choice={"type": "tool", "name": MULTI_TOOL_NAME, "disable_parallel_tool_use": True},
                messages=messages,
            )
        except self._anthropic.AnthropicError as e:
            raise BackendError(f"Anthropic API error: {type(e).__name__}: {e}") from e
        except Exception as e:
            raise BackendError(f"Anthropic call raised: {type(e).__name__}: {e}") from e

    @staticmethod
    def _extract_sources_tool_use(response: Any) -> Any:
        blocks = [
            b for b in (response.content or [])
            if getattr(b, "type", None) == "tool_use" and getattr(b, "name", None) == MULTI_TOOL_NAME
        ]
        if len(blocks) == 0:
            stop = getattr(response, "stop_reason", "?")
            raise BackendError(
                f"no {MULTI_TOOL_NAME} tool_use in response (stop_reason={stop})"
            )
        if len(blocks) > 1:
            raise BackendError(f"expected exactly one {MULTI_TOOL_NAME} tool_use, got {len(blocks)}")
        return blocks[0]

    @staticmethod
    def _payload_from_sources_block(block: Any) -> dict:
        inp = block.input
        if not isinstance(inp, dict) or "sources" not in inp:
            raise BackendError(f"tool_use.input missing 'sources' key: {inp!r}")
        if not isinstance(inp["sources"], list):
            raise BackendError(f"tool_use.input['sources'] is not a list: {type(inp['sources']).__name__}")
        return inp

    def generate_sources(self, text: str) -> list[dict]:
        msgs = list(_few_shot_sources_messages())
        msgs.append({"role": "user", "content": text})
        response = self._call_sources_api(msgs)
        block = self._extract_sources_tool_use(response)
        payload = self._payload_from_sources_block(block)
        try:
            validate_sources(payload)
        except (SchemaValidationError, MonotonicityError, NonFiniteValueError) as first_err:
            # ONE application-level retry with self-correction shape.
            retry_msgs = list(_few_shot_sources_messages())
            retry_msgs.append({"role": "user", "content": text})
            retry_msgs.append(
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}],
                }
            )
            retry_msgs.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "is_error": True,
                            "content": (
                                f"Validation failed: {first_err}. "
                                "Re-emit corrected sources via the emit_sources tool."
                            ),
                        }
                    ],
                }
            )
            response2 = self._call_sources_api(retry_msgs)
            block2 = self._extract_sources_tool_use(response2)
            payload2 = self._payload_from_sources_block(block2)
            validate_sources(payload2)
            return payload2["sources"]
        return payload["sources"]

    # ------------------------------------------------------------------
    def generate(self, text: str) -> list[dict]:
        # Initial attempt
        response = self._call_api(self._build_initial_messages(text))
        block = self._extract_tool_use(response)
        payload = self._payload_from_block(block)
        try:
            return validate_keyframes(payload)
        except (SchemaValidationError, MonotonicityError, NonFiniteValueError) as first_err:
            # ONE application-level retry with self-correction shape.
            retry_msgs = self._build_retry_messages(text, block, str(first_err))
            response2 = self._call_api(retry_msgs)
            block2 = self._extract_tool_use(response2)
            payload2 = self._payload_from_block(block2)
            return validate_keyframes(payload2)


__all__ = [
    "ClaudeBackend",
    "DEFAULT_MODEL",
    "SYSTEM_PROMPT",
    "SYSTEM_PROMPT_SOURCES",
    "FEW_SHOT_EXAMPLES",
    "FEW_SHOT_SOURCES",
]
