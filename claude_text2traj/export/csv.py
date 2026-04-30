"""CSV export — one row per output sample, importable by Reaper / Pro Tools / pandas."""
from __future__ import annotations

import csv
import pathlib

from claude_text2traj.dsp import densify

_HEADER = ["time", "source_id", "az", "el", "dist", "gain", "lpf_hz"]


def _write_rows(writer: csv.writer, traj: dict, source_id: str) -> None:
    n = len(traj["t"])
    for i in range(n):
        writer.writerow([
            f"{float(traj['t'][i]):.6f}",
            source_id,
            f"{float(traj['az'][i]):.6f}",
            f"{float(traj['el'][i]):.6f}",
            f"{float(traj['dist'][i]):.6f}",
            f"{float(traj['gain'][i]):.6f}",
            f"{float(traj['lpf_hz'][i]):.3f}",
        ])


def to_csv(traj_dict: dict, path: str | pathlib.Path, source_id: str = "src0") -> None:
    """Write a densified single-source trajectory to CSV.

    `traj_dict` is the output of `dsp.densify` (already at the desired fps).
    """
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(_HEADER)
        _write_rows(w, traj_dict, source_id)


def sources_to_csv(
    sources_payload: dict,
    path: str | pathlib.Path,
    fps: float = 30.0,
) -> None:
    """Write a multi-source payload to CSV. Each source is densified at `fps` and concatenated.

    sources_payload schema: ``{"sources": [{"label": str, "keyframes": [...]} , ...]}``.
    """
    sources = sources_payload["sources"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(_HEADER)
        for src in sources:
            label = src["label"]
            traj = densify(src["keyframes"], fps=fps)
            _write_rows(w, traj, label)


__all__ = ["to_csv", "sources_to_csv"]
