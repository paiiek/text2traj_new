"""Tests for ``eval.dataset_synth`` — Phase 5b §1 synthesis runner.

Pure-python, offline. Uses FakeBackend stand-ins so no API key is needed.
"""
from __future__ import annotations

import json

import pytest

from claude_text2traj.backends.recorded import cassette_key
from eval.dataset_synth import SynthesisRecord, SynthesisReport, synthesize
from eval.synth import expand_seed


class FakeBackendGood:
    """Returns a valid 'approaching' trajectory — passes the rule-based judge."""

    @property
    def name(self) -> str:
        return "fake:good"

    def generate(self, text: str):
        raise NotImplementedError

    def generate_sources(self, text: str):
        return [
            {
                "label": "src",
                "keyframes": [
                    {"t": 0.0, "az": -0.5, "el": 0.0, "dist": 0.9, "gain": 0.2},
                    {"t": 2.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.6},
                    {"t": 4.0, "az": 0.5, "el": 0.0, "dist": 0.1, "gain": 1.0},
                ],
            }
        ]


class FakeBackendBad:
    """Static single-keyframe output — fails the trajectory direction gate."""

    @property
    def name(self) -> str:
        return "fake:bad"

    def generate(self, text: str):
        raise NotImplementedError

    def generate_sources(self, text: str):
        return [
            {
                "label": "src",
                "keyframes": [
                    {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.5},
                ],
            }
        ]


class FakeBackendError:
    """Raises on every call."""

    @property
    def name(self) -> str:
        return "fake:err"

    def generate(self, text: str):
        raise NotImplementedError

    def generate_sources(self, text: str):
        raise RuntimeError("simulated backend failure")


@pytest.fixture
def approaching_seed() -> dict:
    return {
        "id": "test-meta-01",
        "category": "metaphor",
        "text": "thunder rolling in",
        "expected_mode": "trajectory",
        "direction": "approaching",
        "min_keyframes": 2,
        "max_keyframes": 8,
    }


def test_happy_path_keeps_record(tmp_path, approaching_seed):
    expanded = expand_seed(approaching_seed, factor=0)
    out = tmp_path / "synth.jsonl"
    report, records = synthesize(
        expanded, FakeBackendGood(),
        judge_threshold=6.0, out_jsonl=out,
    )
    assert isinstance(report, SynthesisReport)
    assert report.total == 1
    assert report.kept == 1
    assert report.failed == 0
    assert report.skipped_low_quality == 0
    assert records[0].kept is True
    assert records[0].error is None
    assert records[0].judge_total >= 6.0
    assert records[0].id == "test-meta-01.v0"


def test_jsonl_appends_one_line_per_record(tmp_path, approaching_seed):
    expanded = expand_seed(approaching_seed, factor=2)
    out = tmp_path / "synth.jsonl"
    synthesize(expanded, FakeBackendGood(), out_jsonl=out)
    lines = out.read_text().strip().split("\n")
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["id"] == "test-meta-01.v0"
    assert parsed[1]["id"] == "test-meta-01.v1"
    assert parsed[2]["id"] == "test-meta-01.v2"
    for rec in parsed:
        assert rec["seed_id"] == "test-meta-01"
        assert rec["kept"] is True
        assert rec["prompt_version"]  # non-empty


def test_low_quality_filtered(approaching_seed):
    expanded = expand_seed(approaching_seed, factor=0)
    report, records = synthesize(
        expanded, FakeBackendBad(),
        judge_threshold=6.0,
    )
    assert report.kept == 0
    assert report.skipped_low_quality == 1
    assert report.failed == 0
    assert records[0].kept is False
    assert records[0].error is None
    # Mean score is over successful (non-error) records, so is well-defined.
    assert report.mean_score < 6.0


def test_backend_error_recorded_not_raised(approaching_seed):
    expanded = expand_seed(approaching_seed, factor=0)
    report, records = synthesize(expanded, FakeBackendError())
    assert report.failed == 1
    assert report.kept == 0
    assert records[0].error is not None
    assert "simulated backend failure" in records[0].error


def test_cassette_written_only_for_kept(tmp_path, approaching_seed):
    expanded = expand_seed(approaching_seed, factor=0)
    cas = tmp_path / "cassettes"
    synthesize(expanded, FakeBackendGood(), cassette_dir=cas)
    files = list(cas.glob("*.json"))
    assert len(files) == 1
    h = cassette_key(approaching_seed["text"])
    assert files[0].name == f"{h}.json"
    payload = json.loads(files[0].read_text())
    assert payload["text"] == approaching_seed["text"]
    assert "sources" in payload
    assert "recorded_at" in payload


def test_cassette_skipped_for_low_quality(tmp_path, approaching_seed):
    expanded = expand_seed(approaching_seed, factor=0)
    cas = tmp_path / "cassettes"
    synthesize(expanded, FakeBackendBad(), cassette_dir=cas)
    if cas.exists():
        assert list(cas.glob("*.json")) == []


def test_cassette_skipped_on_backend_error(tmp_path, approaching_seed):
    expanded = expand_seed(approaching_seed, factor=0)
    cas = tmp_path / "cassettes"
    synthesize(expanded, FakeBackendError(), cassette_dir=cas)
    # Directory may not even be created if no kept record was produced.
    if cas.exists():
        assert list(cas.glob("*.json")) == []


def test_report_by_category_split():
    seeds = [
        {"id": "m-1", "category": "metaphor", "text": "x",
         "expected_mode": "trajectory", "direction": "approaching",
         "min_keyframes": 2, "max_keyframes": 8},
        {"id": "p-1", "category": "poetic", "text": "y",
         "expected_mode": "trajectory", "direction": "approaching",
         "min_keyframes": 2, "max_keyframes": 8},
    ]
    report, _ = synthesize(seeds, FakeBackendGood())
    assert report.total == 2
    assert set(report.by_category.keys()) == {"metaphor", "poetic"}
    for c in ("metaphor", "poetic"):
        info = report.by_category[c]
        assert info["n"] == 1
        assert info["kept"] == 1
        assert info["failed"] == 0
        assert info["mean_score"] >= 6.0


def test_progress_callback_called_in_order(approaching_seed):
    expanded = expand_seed(approaching_seed, factor=2)
    seen: list[tuple[int, int, str]] = []

    def _cb(i: int, n: int, rec: SynthesisRecord) -> None:
        seen.append((i, n, rec.id))

    synthesize(expanded, FakeBackendGood(), progress=_cb)
    assert len(seen) == 3
    assert [t[0] for t in seen] == [1, 2, 3]
    assert all(t[1] == 3 for t in seen)
    assert seen[0][2] == "test-meta-01.v0"
    assert seen[2][2] == "test-meta-01.v2"


def test_record_metadata_provenance(approaching_seed):
    expanded = expand_seed(approaching_seed, factor=1)
    _, records = synthesize(expanded, FakeBackendGood())
    assert records[0].axis == 0
    assert records[1].axis == 1
    for r in records:
        assert r.seed_id == "test-meta-01"
        assert r.category == "metaphor"
        assert r.expected_mode == "trajectory"
        assert r.direction == "approaching"
        assert r.recorded_at.endswith("Z")
        assert r.prompt_version  # non-empty


def test_jsonl_truncates_existing_file(tmp_path, approaching_seed):
    out = tmp_path / "synth.jsonl"
    out.write_text('{"stale": "must-be-clobbered"}\n')
    expanded = expand_seed(approaching_seed, factor=0)
    synthesize(expanded, FakeBackendGood(), out_jsonl=out)
    lines = out.read_text().strip().split("\n")
    assert len(lines) == 1
    assert json.loads(lines[0])["id"] == "test-meta-01.v0"


def test_mixed_outcomes_are_all_recorded(approaching_seed):
    """Three seeds, three outcomes — kept, low-quality, error — must all land in records."""
    seeds = expand_seed(approaching_seed, factor=2)

    class _Mixed:
        def __init__(self):
            self._n = 0

        @property
        def name(self) -> str:
            return "fake:mixed"

        def generate(self, text):
            raise NotImplementedError

        def generate_sources(self, text):
            self._n += 1
            if self._n == 1:
                return FakeBackendGood().generate_sources(text)
            if self._n == 2:
                return FakeBackendBad().generate_sources(text)
            raise RuntimeError("third seed crashes")

    report, records = synthesize(seeds, _Mixed())
    assert report.total == 3
    assert report.kept == 1
    assert report.skipped_low_quality == 1
    assert report.failed == 1
    assert records[0].kept is True
    assert records[1].kept is False and records[1].error is None
    assert records[2].error is not None


def test_record_dataclass_round_trips_via_json(approaching_seed):
    from dataclasses import asdict

    expanded = expand_seed(approaching_seed, factor=0)
    _, records = synthesize(expanded, FakeBackendGood())
    blob = json.dumps(asdict(records[0]), ensure_ascii=False)
    parsed = json.loads(blob)
    assert parsed["id"] == "test-meta-01.v0"
    assert parsed["judge_passed"] is True


def test_synthesize_with_no_seeds_returns_empty_report():
    report, records = synthesize([], FakeBackendGood())
    assert report.total == 0
    assert report.kept == 0
    assert report.pass_rate == 0.0
    assert report.mean_score == 0.0
    assert report.by_category == {}
    assert records == []
