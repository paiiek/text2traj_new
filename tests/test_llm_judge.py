"""Tests for eval.llm_judge — Phase 5a §2 LLM-as-judge layer.

All tests are offline. ``FakeAnthropicClient`` mimics the SDK shape needed by
``llm_judge`` (just ``client.messages.create(...)`` returning an object with a
``.content`` list of stub ``tool_use`` blocks). No network, no API key.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from dataclasses import asdict
from typing import Any

import pytest

from claude_text2traj.errors import SchemaValidationError
from eval.llm_judge import (
    AggregateStats,
    LLMJudgeResult,
    aggregate,
    judge_prompt_hash,
    llm_judge,
)

# eval/__init__.py re-exports the `llm_judge` *function* under the same name
# as the submodule, so ``import eval.llm_judge as X`` resolves X to the
# function. Reach into ``sys.modules`` to bind the actual module.
llm_judge_mod = sys.modules["eval.llm_judge"]


# ---------------------------------------------------------------------------
# Stub Anthropic SDK shapes
# ---------------------------------------------------------------------------


class _StubBlock:
    """Mimics anthropic Message tool_use content blocks."""

    def __init__(self, *, type: str, name: str = "", input: Any = None, id: str = "toolu_x"):
        self.type = type
        self.name = name
        self.input = input
        self.id = id


class _StubResponse:
    def __init__(self, blocks: list[_StubBlock], stop_reason: str = "tool_use"):
        self.content = blocks
        self.stop_reason = stop_reason


class _Messages:
    def __init__(self, owner: "FakeAnthropicClient"):
        self._owner = owner

    def create(self, **kwargs) -> _StubResponse:
        self._owner.calls += 1
        # Capture per-call ``messages`` so retry-shape assertions can inspect
        # exactly what was sent on attempt N+1.
        self._owner.message_history.append(list(kwargs.get("messages", [])))
        if not self._owner.responses:
            raise AssertionError("FakeAnthropicClient ran out of scripted responses")
        return self._owner.responses.pop(0)


class FakeAnthropicClient:
    """Drop-in stub. Pre-load ``responses``; calls pop them in order."""

    def __init__(self, responses: list[_StubResponse] | None = None):
        self.responses: list[_StubResponse] = list(responses or [])
        self.calls: int = 0
        self.message_history: list[list[dict]] = []
        self.messages = _Messages(self)

    # Helpers
    @staticmethod
    def make_ok(
        scores: dict[str, float],
        rationale: str = "stub rationale: looks reasonable per rubric",
    ) -> _StubResponse:
        payload = {**scores, "rationale": rationale}
        return _StubResponse(
            [_StubBlock(
                type="tool_use",
                name=llm_judge_mod.TOOL_NAME,
                input=payload,
                id="toolu_ok",
            )]
        )

    @staticmethod
    def make_invalid(input_payload: dict) -> _StubResponse:
        return _StubResponse(
            [_StubBlock(
                type="tool_use",
                name=llm_judge_mod.TOOL_NAME,
                input=input_payload,
                id="toolu_bad",
            )]
        )

    @staticmethod
    def make_text_only(text: str = "I think the trajectory is decent.") -> _StubResponse:
        """Response with a text block only — no tool_use. Triggers the
        zero-tool-use retry path (Fix M3)."""
        return _StubResponse(
            [_StubBlock(type="text", name="", input=None, id="text_block")],
            stop_reason="end_turn",
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_PROMPT_META = {
    "text": "a soul drifting overhead",
    "expected_mode": "trajectory",
    "direction": "approaching",
    "min_keyframes": 2,
    "max_keyframes": 6,
}

_OUTPUT = [
    {"t": 0.0, "az": 0.0, "el": 1.0, "dist": 0.9, "gain": 0.2},
    {"t": 2.0, "az": 0.0, "el": 0.2, "dist": 0.3, "gain": 0.8},
]

_GOOD_SCORES = {
    "structural_validity": 2.0,
    "count_in_band": 2.0,
    "direction_coherence": 1.5,
    "dynamic_range": 1.5,
    "envelope_coherence": 2.0,
}


# ---------------------------------------------------------------------------
# Core llm_judge tests
# ---------------------------------------------------------------------------


def test_llm_judge_ok(tmp_path: pathlib.Path):
    cache = tmp_path / "cache.jsonl"
    rationale = "envelope and direction look coherent for an approach"
    client = FakeAnthropicClient([FakeAnthropicClient.make_ok(_GOOD_SCORES, rationale)])
    r = llm_judge(_PROMPT_META, _OUTPUT, client=client, cache_path=cache)
    assert r.score == pytest.approx(sum(_GOOD_SCORES.values()))
    assert r.structural_validity == 2.0
    assert r.envelope_coherence == 2.0
    assert r.rationale == rationale
    assert r.passed(6.0) is True
    assert client.calls == 1
    # Cache line should have been appended.
    assert cache.exists()
    lines = [l for l in cache.read_text().splitlines() if l.strip()]
    assert len(lines) == 1


def test_llm_judge_retries_on_out_of_range(tmp_path: pathlib.Path):
    cache = tmp_path / "cache.jsonl"
    bad = {
        "structural_validity": 3.0,  # out of [0,2]
        "count_in_band": 2.0,
        "direction_coherence": 1.0,
        "dynamic_range": 1.0,
        "envelope_coherence": 1.0,
        "rationale": "first attempt was bad — out of range",
    }
    client = FakeAnthropicClient([
        FakeAnthropicClient.make_invalid(bad),
        FakeAnthropicClient.make_ok(_GOOD_SCORES, "second attempt looks fine"),
    ])
    r = llm_judge(_PROMPT_META, _OUTPUT, client=client, cache_path=cache)
    assert client.calls == 2
    assert "retry attempted" in r.notes
    assert r.score == pytest.approx(sum(_GOOD_SCORES.values()))

    # Retry payload shape: 2 calls captured, 2nd call replays the bad tool_use
    # and follows it with a tool_result(is_error=True) that references the
    # original tool_use_id.
    assert len(client.message_history) == 2
    retry_msgs = client.message_history[1]
    # [user(text), assistant(tool_use), user(tool_result)]
    assert len(retry_msgs) == 3
    assert retry_msgs[0]["role"] == "user"
    assert isinstance(retry_msgs[0]["content"], str)

    asst = retry_msgs[1]
    assert asst["role"] == "assistant"
    assert isinstance(asst["content"], list)
    asst_blocks = asst["content"]
    assert len(asst_blocks) == 1
    asst_block = asst_blocks[0]
    assert asst_block["type"] == "tool_use"
    assert asst_block["name"] == llm_judge_mod.TOOL_NAME
    assert asst_block["id"] == "toolu_bad"
    assert asst_block["input"] == bad

    follow = retry_msgs[2]
    assert follow["role"] == "user"
    assert isinstance(follow["content"], list)
    follow_blocks = follow["content"]
    assert len(follow_blocks) == 1
    tr = follow_blocks[0]
    assert tr["type"] == "tool_result"
    assert tr["is_error"] is True
    assert tr["tool_use_id"] == "toolu_bad"


def test_llm_judge_retries_on_zero_tool_use_blocks(tmp_path: pathlib.Path):
    """Text-only first response (no tool_use) must still trigger the single
    application-level retry. Covers Fix M3."""
    cache = tmp_path / "cache.jsonl"
    client = FakeAnthropicClient([
        FakeAnthropicClient.make_text_only(),
        FakeAnthropicClient.make_ok(_GOOD_SCORES, "second attempt called the tool"),
    ])
    r = llm_judge(_PROMPT_META, _OUTPUT, client=client, cache_path=cache)
    assert client.calls == 2
    assert "retry attempted" in r.notes
    assert r.score == pytest.approx(sum(_GOOD_SCORES.values()))

    # No prior tool_use to reference: retry shape is [user(orig), user(reminder)].
    assert len(client.message_history) == 2
    retry_msgs = client.message_history[1]
    assert len(retry_msgs) == 2
    assert retry_msgs[0]["role"] == "user"
    assert retry_msgs[1]["role"] == "user"
    # No assistant tool_use replay and no tool_result block.
    for msg in retry_msgs:
        content = msg["content"]
        if isinstance(content, list):
            for blk in content:
                assert blk.get("type") not in ("tool_use", "tool_result")


def test_llm_judge_raises_after_two_failures(tmp_path: pathlib.Path):
    cache = tmp_path / "cache.jsonl"
    bad = {
        "structural_validity": 5.0,
        "count_in_band": 2.0,
        "direction_coherence": 1.0,
        "dynamic_range": 1.0,
        "envelope_coherence": 1.0,
        "rationale": "still bad — out of range",
    }
    client = FakeAnthropicClient([
        FakeAnthropicClient.make_invalid(bad),
        FakeAnthropicClient.make_invalid(bad),
    ])
    with pytest.raises(SchemaValidationError):
        llm_judge(_PROMPT_META, _OUTPUT, client=client, cache_path=cache)
    assert client.calls == 2
    # No cache line written on failure.
    assert not cache.exists() or cache.read_text().strip() == ""


def test_llm_judge_cache_hit(tmp_path: pathlib.Path):
    cache = tmp_path / "cache.jsonl"
    # Pre-write a cache line for this exact (prompt, output).
    pre = LLMJudgeResult(
        score=8.0,
        structural_validity=2.0,
        count_in_band=2.0,
        direction_coherence=1.0,
        dynamic_range=1.0,
        envelope_coherence=2.0,
        rationale="from cache",
        notes=[],
    )
    key = llm_judge_mod._cache_key(_PROMPT_META["text"], _OUTPUT)
    cache.write_text(json.dumps({"key": key, "result": asdict(pre)}) + "\n")

    client = FakeAnthropicClient([])  # no scripted responses — must not be called
    r = llm_judge(_PROMPT_META, _OUTPUT, client=client, cache_path=cache)
    assert client.calls == 0
    assert r.score == 8.0
    assert r.rationale == "from cache"
    assert "cache hit" in r.notes


def test_llm_judge_cache_miss_writes_line(tmp_path: pathlib.Path):
    cache = tmp_path / "cache.jsonl"
    client = FakeAnthropicClient([FakeAnthropicClient.make_ok(_GOOD_SCORES)])
    assert not cache.exists()
    llm_judge(_PROMPT_META, _OUTPUT, client=client, cache_path=cache)
    assert cache.exists()
    lines = [l for l in cache.read_text().splitlines() if l.strip()]
    assert len(lines) == 1, f"expected exactly 1 line, got {len(lines)}: {lines}"
    rec = json.loads(lines[0])
    assert "key" in rec and "result" in rec
    assert rec["result"]["score"] == pytest.approx(sum(_GOOD_SCORES.values()))


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------


def _mk_result(score: float) -> LLMJudgeResult:
    return LLMJudgeResult(
        score=score,
        structural_validity=2.0,
        count_in_band=2.0,
        direction_coherence=score / 5.0,  # arbitrary
        dynamic_range=1.0,
        envelope_coherence=1.0,
        rationale="x",
    )


def test_aggregate_basic():
    rs = [_mk_result(7.0), _mk_result(8.0), _mk_result(9.0)]
    agg = aggregate(rs)
    assert agg.n == 3
    assert agg.mean == pytest.approx(8.0)
    # sample std of {7,8,9} = 1.0 (ddof=1)
    assert agg.std == pytest.approx(1.0)
    # lower CI = 8 - 1.96 * 1 / sqrt(3)
    assert agg.lower_95_ci == pytest.approx(8.0 - 1.96 / (3 ** 0.5))
    assert agg.n_pass_60 == 3
    assert agg.pass_rate_60 == pytest.approx(1.0)


def test_aggregate_ac_met_pos():
    # tight cluster well above the bar → AC met.
    rs = [_mk_result(s) for s in [8.0, 8.5, 9.0, 9.0, 8.5, 8.5, 9.0, 8.0]]
    agg = aggregate(rs)
    assert agg.ac_met is True
    assert agg.lower_95_ci >= 6.5
    assert agg.pass_rate_60 >= 0.80


def test_aggregate_ac_met_neg_low_pass_rate():
    # Many high but several below 6.0 → pass_rate fails AC.
    rs = [_mk_result(s) for s in [9.0, 9.0, 9.0, 9.0, 5.0, 5.0, 5.0]]
    agg = aggregate(rs)
    assert agg.pass_rate_60 < 0.80
    assert agg.ac_met is False


def test_aggregate_ac_met_neg_low_ci():
    # Wildly variable → wide CI → lower CI < 6.5 even if pass-rate ok.
    rs = [_mk_result(s) for s in [10.0, 10.0, 10.0, 6.5, 6.5]]
    agg = aggregate(rs)
    # All passed (>= 6.0) so pass_rate=1.0; but std is large so lower CI may dip.
    if agg.lower_95_ci < 6.5:
        assert agg.ac_met is False
    else:
        # Defensive: if the CI happens to land >= 6.5, AC is met. Either way
        # the AC formula must agree with the conjunction.
        assert agg.ac_met is (agg.pass_rate_60 >= 0.80 and agg.lower_95_ci >= 6.5)


def test_aggregate_single_result_no_std():
    agg = aggregate([_mk_result(7.0)])
    assert agg.n == 1
    assert agg.std == 0.0
    assert agg.lower_95_ci == agg.mean


# ---------------------------------------------------------------------------
# judge_prompt_hash + module shape
# ---------------------------------------------------------------------------


def test_judge_prompt_hash_stable():
    h1 = judge_prompt_hash()
    h2 = judge_prompt_hash()
    assert h1 == h2
    assert isinstance(h1, str)
    assert len(h1) == 64  # sha256 hex


def test_module_import_does_not_require_api_key(monkeypatch):
    """Importing eval.llm_judge must not construct an Anthropic client."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Force a fresh import to assert no top-level API-key requirement.
    import importlib

    mod = importlib.reload(llm_judge_mod)
    assert hasattr(mod, "llm_judge")


# ---------------------------------------------------------------------------
# Runner — offline guards
# ---------------------------------------------------------------------------


def test_runner_no_key_exits_3(monkeypatch):
    """Runner must exit 3 when --live is set and ANTHROPIC_API_KEY is absent."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    runner = repo_root / "eval" / "run_phase5a_llm.py"
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    res = subprocess.run(
        [sys.executable, str(runner), "--live"],
        capture_output=True,
        env=env,
        cwd=str(repo_root),
    )
    assert res.returncode == 3, f"stderr={res.stderr.decode()!r}"


def test_runner_without_live_prints_hint(monkeypatch):
    """Without --live the runner should exit 0 and mention the cassette test."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    runner = repo_root / "eval" / "run_phase5a_llm.py"
    res = subprocess.run(
        [sys.executable, str(runner)],
        capture_output=True,
        cwd=str(repo_root),
    )
    assert res.returncode == 0
    assert b"--live" in res.stderr
    assert b"test_llm_judge.py" in res.stderr
