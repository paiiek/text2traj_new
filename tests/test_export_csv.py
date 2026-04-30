"""Tests for export.csv — single-source and multi-source CSV writers."""
from __future__ import annotations

import csv
import pathlib

import numpy as np

from claude_text2traj.dsp import densify
from claude_text2traj.export import sources_to_csv, to_csv


def _read(path: pathlib.Path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows


def test_to_csv_writes_header_and_rows(tmp_path: pathlib.Path):
    traj = densify([
        {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8},
        {"t": 1.0, "az": 0.5, "el": 0.0, "dist": 0.3, "gain": 0.9},
    ], fps=30.0)
    p = tmp_path / "out.csv"
    to_csv(traj, p, source_id="car")
    rows = _read(p)
    assert rows[0] == ["time", "source_id", "az", "el", "dist", "gain", "lpf_hz"]
    assert len(rows) == 1 + len(traj["t"])  # header + data
    # all data rows have source_id="car"
    for row in rows[1:]:
        assert row[1] == "car"


def test_sources_to_csv_one_source(tmp_path: pathlib.Path):
    payload = {"sources": [{
        "label": "car",
        "keyframes": [
            {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8},
            {"t": 1.0, "az": 1.0, "el": 0.0, "dist": 0.3, "gain": 0.9},
        ],
    }]}
    p = tmp_path / "src.csv"
    sources_to_csv(payload, p, fps=30.0)
    rows = _read(p)
    assert rows[0][1] == "source_id"
    # 30 fps × 1 s = 31 samples + header
    assert len(rows) == 1 + 31
    assert all(r[1] == "car" for r in rows[1:])


def test_sources_to_csv_multi_source(tmp_path: pathlib.Path):
    payload = {"sources": [
        {"label": "car",  "keyframes": [
            {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8},
            {"t": 1.0, "az": 1.0, "el": 0.0, "dist": 0.3, "gain": 0.9},
        ]},
        {"label": "bird", "keyframes": [
            {"t": 0.0, "az": 0.5, "el": 0.7, "dist": 0.4, "gain": 0.5},
        ]},
    ]}
    p = tmp_path / "multi.csv"
    sources_to_csv(payload, p, fps=30.0)
    rows = _read(p)
    # car: 31 samples, bird: 1 sample, + 1 header
    assert len(rows) == 1 + 31 + 1
    car_rows = [r for r in rows[1:] if r[1] == "car"]
    bird_rows = [r for r in rows[1:] if r[1] == "bird"]
    assert len(car_rows) == 31
    assert len(bird_rows) == 1


def test_to_csv_includes_lpf_when_present(tmp_path: pathlib.Path):
    traj = densify([
        {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8, "lpf_hz": 4000.0},
        {"t": 1.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8, "lpf_hz": 4000.0},
    ], fps=30.0)
    p = tmp_path / "lpf.csv"
    to_csv(traj, p)
    rows = _read(p)
    # lpf_hz is the last column
    for row in rows[1:]:
        assert abs(float(row[6]) - 4000.0) < 1e-3


def test_to_csv_lpf_falls_back_to_distance(tmp_path: pathlib.Path):
    # No explicit lpf_hz → densify computes via distance_to_lpf
    traj = densify([
        {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 1.0, "gain": 0.8},  # very far
        {"t": 1.0, "az": 0.0, "el": 0.0, "dist": 0.0, "gain": 0.8},  # very close
    ], fps=30.0)
    p = tmp_path / "fallback.csv"
    to_csv(traj, p)
    rows = _read(p)
    # First row: dist=1 → lpf=fmin=1200; last row: dist=0 → lpf=fmax=6000
    first_lpf = float(rows[1][6])
    last_lpf = float(rows[-1][6])
    assert abs(first_lpf - 1200.0) < 1e-3
    assert abs(last_lpf - 6000.0) < 1e-3


def test_to_csv_writes_to_str_path(tmp_path: pathlib.Path):
    # Path-as-string also accepted
    traj = densify([{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}], fps=30.0)
    p = tmp_path / "string.csv"
    to_csv(traj, str(p))
    assert p.exists()
