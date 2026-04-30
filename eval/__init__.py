"""Evaluation harness — Phase 5a foundation.

Public surface
--------------
``rule_based_judge(prompt_meta, output) -> JudgeResult``
    Score a backend output (keyframe list or sources payload) against a fixture
    entry's expectations on a 0–10 scale, with per-criterion breakdown. Pure
    Python, no API calls, deterministic.

The rule-based judge is the *gate* layer of Phase 5a. The eventual LLM-as-judge
layer (Phase 5a §2) will run only on prompts that pass this gate, so its rubric
must be reproducible and cheap.
"""
from __future__ import annotations

from .judge import JudgeResult, rule_based_judge

__all__ = ["JudgeResult", "rule_based_judge"]
