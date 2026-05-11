"""LocalBackend — Phase 5c §0: distilled Qwen2.5-1.5B-Instruct + LoRA adapter.

Heavy deps (torch, transformers, peft) are imported lazily so that
``import claude_text2traj`` works without the ``[distill]`` extra.

Prompt format matches train/data.py: ``User: {text}\\nAssistant: ``
The model is trained to emit a JSON object:
  - multi-source: ``{"sources": [{"label": ..., "keyframes": [...]}]}``
  - single-source fallback: a bare list ``[{...keyframe...}]``

Validation + retry logic mirrors ClaudeBackend: one self-correction
attempt on SchemaValidationError / MonotonicityError / NonFiniteValueError;
no retry on generation failures.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from claude_text2traj.backends import BackendInterface
from claude_text2traj.errors import BackendError

# Validation imports (pure-python, always available)
from claude_text2traj.validate import (
    validate_keyframes,
    validate_sources,
)
from claude_text2traj.errors import (
    SchemaValidationError,
    MonotonicityError,
    NonFiniteValueError,
)

_VALIDATION_ERRORS = (SchemaValidationError, MonotonicityError, NonFiniteValueError)

_SYSTEM_PROMPT = (
    "Output spatial audio trajectory JSON only. No text explanations.\n"
    'Required format: {"sources": [{"label": "name", "keyframes": '
    '[{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}]}]}\n'
    "az: azimuth radians [-π, π], el: elevation [-π/2, π/2], "
    "dist: [0,1], gain: [0,1], t: seconds ≥ 0, strictly increasing."
)


def _build_chat_prompt(tokenizer: Any, messages: list[dict]) -> str:
    """Build prompt string using tokenizer chat template when available."""
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    # Fallback for test stubs without chat template support
    user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
    return f"User: {user_msg}\nAssistant: "


def _repair_json(fragment: str) -> Any | None:
    """Close unclosed brackets and ignore mismatched closers in model output."""
    # Lenient pre-pass: strip non-ASCII garbage and stranded empty collections
    # that sometimes appear in run6 outputs (e.g. `]方}}]`, `][]}]}`).
    lenient = _strip_non_ascii_outside_strings(fragment)
    lenient = _strip_stranded_empty_collections(lenient)
    if lenient != fragment:
        try:
            return json.loads(lenient)
        except json.JSONDecodeError:
            fragment = lenient

    stack: list[str] = []
    in_str = False
    esc = False
    for ch in fragment:
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in ("{", "["):
            stack.append("}" if ch == "{" else "]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()
            # Mismatched closer (e.g. model emits "}" where "]" expected):
            # ignore — the stack tracks what we still need to close
    # Try common missing-bracket patterns (handles truncation AND mismatch)
    for attempt in [
        fragment,                        # already valid (no-op)
        fragment[:-1] + "]}",           # trailing } → ]} (main model error)
        fragment[:-2] + "]}",           # trailing }} → ]}
        fragment + "]}",                 # missing ]} at end
        fragment + "]",                  # missing ] at end
        fragment + "}",                  # missing } at end
    ]:
        try:
            result = json.loads(attempt)
            return result
        except json.JSONDecodeError:
            pass

    # Try removing mismatched closers and re-applying closing logic
    cleaned = _remove_mismatched_closers(fragment)
    if cleaned != fragment:
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        # Also try closing the cleaned fragment
        cleaned_stack: list[str] = []
        _in_str = _esc = False
        for _ch in cleaned:
            if _esc:
                _esc = False; continue
            if _ch == "\\" and _in_str:
                _esc = True; continue
            if _ch == '"':
                _in_str = not _in_str; continue
            if _in_str: continue
            if _ch in ("{", "["):
                cleaned_stack.append("}" if _ch == "{" else "]")
            elif _ch in ("}", "]"):
                if cleaned_stack and cleaned_stack[-1] == _ch:
                    cleaned_stack.pop()
        if cleaned_stack:
            closing2 = "".join(reversed(cleaned_stack))
            try:
                return json.loads(cleaned + closing2)
            except json.JSONDecodeError:
                pass

    if not stack:
        return None
    # Append the closers the stack says we need
    closing = "".join(reversed(stack))
    for attempt in [
        fragment + closing,
        fragment[:-1] + closing,
        fragment[:-2] + closing,
    ]:
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass
    # Last resort: strip back to last complete keyframe object (depth-aware)
    stripped = _strip_to_last_complete_object(fragment)
    if stripped and stripped != fragment:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    return None


def _strip_to_last_complete_object(fragment: str) -> str | None:
    """Find the last position where a JSON object closed at depth ≥ 2 and close from there."""
    last_close = -1
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(fragment):
        if esc:
            esc = False; continue
        if ch == "\\" and in_str:
            esc = True; continue
        if ch == '"':
            in_str = not in_str; continue
        if in_str: continue
        if ch in ("{", "["):
            depth += 1
        elif ch in ("}", "]"):
            depth -= 1
            if depth >= 2 and ch == "}":
                last_close = i
    if last_close == -1:
        return None
    # Trim after last complete inner object, then close remaining structure
    trimmed = fragment[:last_close + 1]
    # Recompute stack for trimmed portion
    stack2: list[str] = []
    in_str2 = esc2 = False
    for ch in trimmed:
        if esc2:
            esc2 = False; continue
        if ch == "\\" and in_str2:
            esc2 = True; continue
        if ch == '"':
            in_str2 = not in_str2; continue
        if in_str2: continue
        if ch in ("{", "["):
            stack2.append("}" if ch == "{" else "]")
        elif ch in ("}", "]"):
            if stack2 and stack2[-1] == ch:
                stack2.pop()
    if not stack2:
        return trimmed
    return trimmed + "".join(reversed(stack2))


def _remove_mismatched_closers(fragment: str) -> str:
    """Return fragment with mismatched closer characters removed."""
    stack: list[str] = []
    keep = []
    in_str = False
    esc = False
    for ch in fragment:
        if esc:
            esc = False
            keep.append(ch)
            continue
        if ch == "\\" and in_str:
            esc = True
            keep.append(ch)
            continue
        if ch == '"':
            in_str = not in_str
            keep.append(ch)
            continue
        if in_str:
            keep.append(ch)
            continue
        if ch in ("{", "["):
            stack.append("}" if ch == "{" else "]")
            keep.append(ch)
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()
                keep.append(ch)
            # else: mismatched closer — drop it
        else:
            keep.append(ch)
    return "".join(keep)


def _strip_non_ascii_outside_strings(fragment: str) -> str:
    """Drop non-ASCII chars that appear outside JSON string literals.

    Handles cases where the model leaks CJK/etc characters into the structural
    parts of the JSON (e.g. run6 emitted `]方}}]` for a Korean prompt).
    """
    out = []
    in_str = False
    esc = False
    for ch in fragment:
        if esc:
            out.append(ch); esc = False; continue
        if ch == "\\" and in_str:
            out.append(ch); esc = True; continue
        if ch == '"':
            out.append(ch); in_str = not in_str; continue
        if in_str:
            out.append(ch); continue
        if ord(ch) > 127:
            continue  # drop non-ASCII outside strings
        out.append(ch)
    return "".join(out)


def _strip_stranded_empty_collections(fragment: str) -> str:
    """Remove empty ``[]`` or ``{}`` directly preceded by ``]`` or ``}``.

    The model under run6 occasionally emits a stranded empty array or object
    after closing the keyframes array (``] []}]}`` instead of ``]}]}``),
    which is structurally valid token-level but produces invalid JSON because
    the empty collection appears at a position where a key or close is required.
    """
    out: list[str] = []
    in_str = False
    esc = False
    i = 0
    while i < len(fragment):
        ch = fragment[i]
        if esc:
            out.append(ch); esc = False; i += 1; continue
        if ch == "\\" and in_str:
            out.append(ch); esc = True; i += 1; continue
        if ch == '"':
            out.append(ch); in_str = not in_str; i += 1; continue
        if in_str:
            out.append(ch); i += 1; continue
        if ch in ("[", "{"):
            j = i + 1
            while j < len(fragment) and fragment[j] in " \t\n\r":
                j += 1
            close = "]" if ch == "[" else "}"
            if j < len(fragment) and fragment[j] == close:
                k = len(out) - 1
                while k >= 0 and out[k] in " \t\n\r":
                    k -= 1
                prev = out[k] if k >= 0 else ""
                if prev in ("]", "}"):
                    i = j + 1
                    continue
        out.append(ch); i += 1
    return "".join(out)


_NUM = r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?f?"
_EXPR_RE = re.compile(
    r"(?<=[:\[,\s])(" + _NUM + r")\s*([+\-*/])\s*(" + _NUM + r")(?=[,\}\]\s\n+\-*/])"
)
_MATH_CONSTS = [
    (re.compile(r"\bMath\.PI\b"), "3.141592653589793"),
    (re.compile(r"\bmath\.pi\b"), "3.141592653589793"),
    (re.compile(r"\bπ\b"), "3.141592653589793"),
]
_FLOAT_F_RE = re.compile(r"(-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)f\b")


def _eval_expr(m: re.Match) -> str:
    try:
        a = float(m.group(1).rstrip("f"))
        op = m.group(2)
        b = float(m.group(3).rstrip("f"))
        ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b != 0 else 0.0}
        return str(round(ops[op], 9))
    except Exception:
        return m.group(0)


def _preprocess(text: str) -> str:
    """Strip code fences, JS comments, and evaluate inline math expressions."""
    text = text.strip()
    # Strip ```json ... ``` or ``` ... ``` code fences
    if text.startswith("```"):
        end = text.rfind("```", 3)
        if end != -1:
            inner = text[3:end].strip()
            if inner.startswith("json"):
                inner = inner[4:].strip()
            text = inner
    # Replace known math constants
    for pattern, value in _MATH_CONSTS:
        text = pattern.sub(value, text)
    # Strip f-suffix from float literals (e.g. 0.785398268f → 0.785398268)
    text = _FLOAT_F_RE.sub(r"\1", text)
    # Evaluate simple binary numeric expressions (e.g. -3.14159 / 2 → -1.570795)
    for _ in range(4):  # up to 4 nested ops
        text2 = _EXPR_RE.sub(_eval_expr, text)
        if text2 == text:
            break
        text = text2
    # Remove JS line comments (// ...) — only outside strings
    lines = []
    for line in text.splitlines():
        in_str, esc, out = False, False, []
        i = 0
        while i < len(line):
            ch = line[i]
            if esc:
                esc = False; out.append(ch); i += 1; continue
            if ch == "\\" and in_str:
                esc = True; out.append(ch); i += 1; continue
            if ch == '"':
                in_str = not in_str; out.append(ch); i += 1; continue
            if not in_str and line[i:i+2] == "//":
                break  # rest of line is comment
            out.append(ch); i += 1
        lines.append("".join(out))
    text = "\n".join(lines)
    # Remove /* ... */ block comments
    result, i = [], 0
    in_str = False
    while i < len(text):
        if not in_str and text[i:i+2] == "/*":
            end = text.find("*/", i + 2)
            i = end + 2 if end != -1 else len(text)
        else:
            if text[i] == '"' and (i == 0 or text[i-1] != "\\"):
                in_str = not in_str
            result.append(text[i]); i += 1
    return "".join(result).strip()


def _extract_json(text: str) -> Any:
    """Extract the first JSON object or array from generated text."""
    text = _preprocess(text)
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Find the first { or [ and try to parse from there
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        idx = text.find(start_char)
        if idx == -1:
            continue
        # Walk to find balanced closing
        depth = 0
        in_str = False
        esc = False
        for j, ch in enumerate(text[idx:], idx):
            if esc:
                esc = False
                continue
            if ch == '\\' and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch in ('{', '['):
                depth += 1
            elif ch in ('}', ']'):
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[idx:j + 1])
                    except json.JSONDecodeError:
                        break
        # Balanced walk failed — try repairing the fragment from idx onward
        repaired = _repair_json(text[idx:])
        if repaired is not None:
            return repaired
    raise ValueError(f"no valid JSON found in: {text[:200]!r}")


import math as _math

_HALF_PI = _math.pi / 2
_DEG2RAD = _math.pi / 180.0


_KF_ALLOWED = {"t", "az", "el", "dist", "gain"}


def _repair_kf_angles(kf: dict) -> None:
    """Sanitize a single keyframe in place: drop extra fields, fix angles."""
    for k in list(kf):
        if k not in _KF_ALLOWED:
            del kf[k]
    az = kf.get("az")
    if isinstance(az, (int, float)) and abs(az) > _math.pi:
        kf["az"] = az * _DEG2RAD
    el = kf.get("el")
    if isinstance(el, (int, float)):
        if abs(el) > _math.pi:
            el = el * _DEG2RAD
        kf["el"] = max(-_HALF_PI, min(_HALF_PI, el))


def _repair_payload(payload: Any) -> Any:
    """Fix common model output errors in place before schema validation.

    - el clamped to [-π/2, π/2] (model confuses az range with el range)
    - el > π assumed to be degrees → converted to radians then clamped
    - nested ``{"sources": ...}`` inside sources array flattened
    """
    if isinstance(payload, dict) and "sources" in payload:
        flat: list[dict] = []
        for src in payload.get("sources", []):
            if isinstance(src, dict) and "sources" in src:
                # Model nested a sources object where a source object was expected
                flat.extend(src["sources"])
            else:
                flat.append(src)
        payload = {"sources": flat}
        for i, src in enumerate(payload["sources"]):
            if "label" not in src or not src["label"]:
                src["label"] = f"source_{i}"
            if "keyframes" not in src or not src["keyframes"]:
                src["keyframes"] = [{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}]
            for kf in src.get("keyframes", []):
                _repair_kf_angles(kf)
    elif isinstance(payload, list):
        for kf in payload:
            _repair_kf_angles(kf)
    return payload


def _validate_any(payload: Any) -> tuple[list[dict], dict | None]:
    """Try to validate payload as sources or keyframes.

    Returns (keyframes_list, sources_dict_or_None).
    Raises a validation error if neither form is valid.
    """
    payload = _repair_payload(payload)
    if isinstance(payload, dict) and "sources" in payload:
        validated = validate_sources(payload)
        kfs = [kf for src in validated["sources"] for kf in src["keyframes"]]
        return kfs, validated
    if isinstance(payload, list):
        validated = validate_keyframes(payload)
        return validated, None
    raise SchemaValidationError(
        f"expected a JSON object with 'sources' or a list; got {type(payload).__name__}"
    )


class LocalBackend(BackendInterface):
    """Distilled local model backend.

    Args:
        adapter_path: path to the LoRA adapter directory produced by Phase 5b §6.
            Pass ``""`` or ``None`` to use the base model without adapters
            (useful for smoke-testing the wiring).
        base_model_id: HuggingFace model id for the 4-bit quantized base.
        max_new_tokens: generation budget per call.
        device_map: passed to ``from_pretrained``; ``"auto"`` picks GPU/CPU.
    """

    def __init__(
        self,
        adapter_path: str | Path = "",
        base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_new_tokens: int = 1024,
        device_map: str = "auto",
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> None:
        self._adapter_path = str(adapter_path) if adapter_path else ""
        self._base_model_id = base_model_id
        self._max_new_tokens = max_new_tokens
        self._device_map = device_map
        self._do_sample = do_sample
        self._temperature = temperature
        self._top_p = top_p
        self._repetition_penalty = repetition_penalty
        # Lazy: model + tokenizer loaded on first call
        self._model: Any = None
        self._tokenizer: Any = None

    @property
    def name(self) -> str:
        suffix = Path(self._adapter_path).name if self._adapter_path else "base"
        return f"local:{self._base_model_id}@{suffix}"

    def load(self) -> None:
        """Public eager-load method for FastAPI lifespan warm-up."""
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import]
        except ImportError as e:
            raise BackendError(
                "transformers not installed; run: pip install claude_text2traj[distill]"
            ) from e

        import torch  # type: ignore[import]

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            self._base_model_id, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self._base_model_id,
            quantization_config=bnb_config,
            device_map=self._device_map,
            trust_remote_code=True,
        )
        if self._adapter_path:
            try:
                from peft import PeftModel  # type: ignore[import]
            except ImportError as e:
                raise BackendError(
                    "peft not installed; run: pip install claude_text2traj[distill]"
                ) from e
            model = PeftModel.from_pretrained(model, self._adapter_path)
            model = model.merge_and_unload()

        model.eval()
        model.config.use_cache = True
        self._model = model
        self._tokenizer = tokenizer
        self._torch = torch

    def _generate_text(self, prompt: str) -> str:
        self._load()
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        try:
            device = next(self._model.parameters()).device
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
        except StopIteration:
            pass

        with self._torch.no_grad():
            gen_kwargs: dict[str, Any] = dict(
                attention_mask=attention_mask,
                max_new_tokens=self._max_new_tokens,
                do_sample=self._do_sample,
                pad_token_id=self._tokenizer.eos_token_id,
            )
            if self._do_sample:
                gen_kwargs["temperature"] = self._temperature
                gen_kwargs["top_p"] = self._top_p
            if self._repetition_penalty > 1.0:
                gen_kwargs["repetition_penalty"] = self._repetition_penalty
            output_ids = self._model.generate(input_ids, **gen_kwargs)
        new_tokens = output_ids[0][input_ids.shape[-1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    # ------------------------------------------------------------------
    def generate_sources(self, text: str) -> list[dict]:
        """Generate a multi-source payload and return validated sources list.

        Returns ``[{"label": ..., "keyframes": [...]}]``.
        """
        self._load()
        base_messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        prompt = _build_chat_prompt(self._tokenizer, base_messages)
        raw = self._generate_text(prompt)

        try:
            payload = _extract_json(raw)
        except ValueError as e:
            raise BackendError(f"model output contained no JSON: {e}") from e

        try:
            kfs, sources = _validate_any(payload)
        except _VALIDATION_ERRORS as first_err:
            # One self-correction retry via multi-turn chat
            retry_messages = base_messages + [
                {"role": "assistant", "content": raw[:500]},
                {"role": "user", "content": (
                    f"Validation failed: {first_err}. "
                    "Re-emit corrected JSON only."
                )},
            ]
            retry_prompt = _build_chat_prompt(self._tokenizer, retry_messages)
            raw2 = self._generate_text(retry_prompt)
            try:
                payload2 = _extract_json(raw2)
            except ValueError as e:
                raise BackendError(f"retry output contained no JSON: {e}") from e
            kfs, sources = _validate_any(payload2)

        if sources is not None:
            return sources["sources"]
        # model emitted a bare keyframe list — use the validated kfs
        return [{"label": "source_0", "keyframes": kfs}]

    def generate(self, text: str) -> list[dict]:
        """Generate a single-source keyframe list."""
        sources = self.generate_sources(text)
        if sources:
            return sources[0]["keyframes"]
        raise BackendError("generate_sources returned empty list")


__all__ = ["LocalBackend"]
