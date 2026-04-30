"""Tests for export.osc — .osc bundle file writer + (optional) live UDP streamer."""
from __future__ import annotations

import importlib.util
import pathlib
import struct

import pytest

from claude_text2traj.dsp import densify
from claude_text2traj.export import to_osc_file
from claude_text2traj.export.osc import OSC_BUNDLE_MARKER

_HAS_PYTHONOSC = importlib.util.find_spec("pythonosc") is not None


def _trivial_traj(n_kf: int = 5, dur: float = 1.0):
    kfs = [
        {"t": dur * i / max(n_kf - 1, 1), "az": 0.1 * i, "el": 0.0, "dist": 0.5, "gain": 0.8}
        for i in range(n_kf)
    ]
    return densify(kfs, fps=30.0)


def test_to_osc_file_creates_nonempty_binary(tmp_path: pathlib.Path):
    traj = _trivial_traj(n_kf=3, dur=1.0)
    p = tmp_path / "out.osc"
    to_osc_file(traj, p, source_id="src0")
    data = p.read_bytes()
    assert len(data) > 0
    assert data.startswith(OSC_BUNDLE_MARKER)


def test_to_osc_file_frames_count_matches_traj_length(tmp_path: pathlib.Path):
    traj = _trivial_traj(n_kf=2, dur=1.0)  # 31 frames @ 30 fps
    p = tmp_path / "frames.osc"
    to_osc_file(traj, p, source_id="src0")
    data = p.read_bytes()
    # Count #bundle\x00 occurrences
    assert data.count(OSC_BUNDLE_MARKER) == len(traj["t"])


def test_to_osc_file_message_addresses_present(tmp_path: pathlib.Path):
    traj = _trivial_traj(n_kf=2, dur=1.0)
    p = tmp_path / "addrs.osc"
    to_osc_file(traj, p, source_id="car")
    data = p.read_bytes()
    for fld in ("az", "el", "dist", "gain", "lpf_hz"):
        addr = f"/source/car/{fld}".encode()
        assert addr in data, f"address {addr!r} not found in OSC dump"


def test_to_osc_file_first_bundle_has_five_messages(tmp_path: pathlib.Path):
    traj = _trivial_traj(n_kf=2, dur=1.0)
    p = tmp_path / "first.osc"
    to_osc_file(traj, p, source_id="src0")
    data = p.read_bytes()
    # Skip the 8-byte #bundle marker + 8-byte timetag → first message size at offset 16
    cursor = 16
    msg_count = 0
    end_of_first_bundle = data.find(OSC_BUNDLE_MARKER, 8)  # second bundle starts here
    if end_of_first_bundle == -1:
        end_of_first_bundle = len(data)
    while cursor < end_of_first_bundle:
        (size,) = struct.unpack(">I", data[cursor:cursor + 4])
        cursor += 4 + size
        msg_count += 1
    assert msg_count == 5  # az, el, dist, gain, lpf_hz


@pytest.mark.skipif(_HAS_PYTHONOSC, reason="python-osc IS installed; this test verifies the missing-dep branch")
def test_stream_osc_raises_without_python_osc():
    from claude_text2traj.export.osc import stream_osc
    traj = _trivial_traj(n_kf=2, dur=0.1)
    with pytest.raises(ImportError, match="python-osc"):
        stream_osc(traj, "127.0.0.1", 9000, fps=30.0)
