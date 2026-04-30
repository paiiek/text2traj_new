"""RecordedBackend — cassette-replay tests covering legacy plain-list AND dict-with-recorded_at."""
from __future__ import annotations

import json
import pathlib

import pytest

from claude_text2traj.backends.recorded import RecordedBackend, cassette_key
from claude_text2traj.errors import BackendError


KF = {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}


def _write_cassette(dir_: pathlib.Path, text: str, payload):
    h = cassette_key(text)
    (dir_ / f"{h}.json").write_text(json.dumps(payload))
    return h


def test_recorded_backend_replays_legacy_plain_list(tmp_path):
    text = "a cat purrs in my lap"
    _write_cassette(tmp_path, text, [KF])
    backend = RecordedBackend(tmp_path)
    assert backend.generate(text) == [KF]


def test_recorded_backend_replays_dict_with_recorded_at(tmp_path):
    text = "a car passes from left to right"
    payload = {
        "recorded_at": "2026-04-27T12:00:00Z",
        "text": text,
        "messages_trace": [],
        "keyframes": [KF, dict(KF, t=1.0, az=0.5)],
    }
    _write_cassette(tmp_path, text, payload)
    backend = RecordedBackend(tmp_path)
    assert backend.generate(text)[0] == KF
    assert backend.generate(text)[1]["t"] == 1.0


def test_recorded_backend_raises_on_missing_cassette(tmp_path):
    with pytest.raises(BackendError):
        RecordedBackend(tmp_path).generate("nothing recorded for this")


def test_recorded_backend_name(tmp_path):
    assert RecordedBackend(tmp_path).name.startswith("recorded:")


def test_recorded_backend_unknown_schema(tmp_path):
    text = "weird"
    h = cassette_key(text)
    (tmp_path / f"{h}.json").write_text(json.dumps("not a list or dict"))
    with pytest.raises(BackendError):
        RecordedBackend(tmp_path).generate(text)
