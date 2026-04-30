"""OSC export — `.osc` bundle file (offline, stdlib only) or live UDP stream.

The bundle-file writer is a minimal hand-rolled OSC 1.0 serializer (struct-based,
no third-party dep). One bundle per output frame, each carrying 5 messages
(/source/{src}/az, /el, /dist, /gain, /lpf_hz) plus an NTP-style timetag = t[i].

The live UDP streamer requires `python-osc` and is a thin wrapper around it.
"""
from __future__ import annotations

import pathlib
import struct
import time

OSC_BUNDLE_MARKER = b"#bundle\x00"
NTP_EPOCH_OFFSET = 2208988800  # seconds between 1900-01-01 and 1970-01-01
_FIELDS = ("az", "el", "dist", "gain", "lpf_hz")


def _osc_string(s: str) -> bytes:
    b = s.encode("ascii") + b"\x00"
    pad = (4 - len(b) % 4) % 4
    return b + b"\x00" * pad


def _osc_message(addr: str, value: float) -> bytes:
    return _osc_string(addr) + _osc_string(",f") + struct.pack(">f", float(value))


def _ntp_timetag(t_seconds: float) -> bytes:
    secs = int(t_seconds)
    frac = int((t_seconds - secs) * (1 << 32)) & 0xFFFFFFFF
    return struct.pack(">II", NTP_EPOCH_OFFSET + secs, frac)


def _osc_bundle(timetag_seconds: float, messages: list[bytes]) -> bytes:
    body = b"".join(struct.pack(">I", len(m)) + m for m in messages)
    return OSC_BUNDLE_MARKER + _ntp_timetag(timetag_seconds) + body


def to_osc_file(
    traj_dict: dict,
    path: str | pathlib.Path,
    source_id: str = "src0",
) -> None:
    """Write a densified trajectory as a sequence of OSC bundles to a binary file.

    One bundle per frame. Each bundle has 5 float32 messages and a timetag = t[i].
    """
    n = len(traj_dict["t"])
    with open(path, "wb") as f:
        for i in range(n):
            messages = [
                _osc_message(f"/source/{source_id}/{fld}", float(traj_dict[fld][i]))
                for fld in _FIELDS
            ]
            bundle = _osc_bundle(float(traj_dict["t"][i]), messages)
            f.write(bundle)


def stream_osc(
    traj_dict: dict,
    host: str,
    port: int,
    fps: float = 30.0,
    source_id: str = "src0",
) -> None:
    """Send each frame as 5 OSC messages over UDP, sleeping 1/fps between frames.

    Requires `python-osc` (extras: ``pip install claude_text2traj[osc]``).
    """
    try:
        from pythonosc.udp_client import SimpleUDPClient
    except ImportError as e:
        raise ImportError(
            "python-osc is required for stream_osc; install via `pip install python-osc` "
            "or `pip install claude_text2traj[osc]`"
        ) from e

    client = SimpleUDPClient(host, port)
    n = len(traj_dict["t"])
    period = 1.0 / float(fps)
    for i in range(n):
        for fld in _FIELDS:
            client.send_message(
                f"/source/{source_id}/{fld}",
                float(traj_dict[fld][i]),
            )
        time.sleep(period)


__all__ = ["to_osc_file", "stream_osc", "OSC_BUNDLE_MARKER"]
