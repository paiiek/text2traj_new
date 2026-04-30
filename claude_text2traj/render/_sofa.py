"""Private helper: load KEMAR HRIRs from a SOFA file.

Tries python-sofa first; falls back to h5py direct read.

SOFA SimpleFreeFieldHRIR convention
------------------------------------
  SourcePosition[:, 0] = az  in degrees, 0=front, 90=left (CCW positive)
  SourcePosition[:, 1] = el  in degrees, 0=horizon, 90=up
  Data.IR shape: (M_meas, 2, N_taps)  — receiver 0=left, 1=right
  Data.SamplingRate: scalar Hz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_kemar_hrirs(path: str | Path) -> dict:
    """Load HRIRs from a SOFA file.

    Parameters
    ----------
    path : path to a SimpleFreeFieldHRIR SOFA file.

    Returns
    -------
    dict with keys:
      hrirs   : np.ndarray (M_meas, 2, N_taps), float64
      az_rad  : np.ndarray (M_meas,), azimuth in radians (SOFA convention: CCW, left=positive)
      el_rad  : np.ndarray (M_meas,), elevation in radians
      fs      : int, sampling rate in Hz

    Raises
    ------
    FileNotFoundError if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"SOFA file not found: {path}\n"
            "Set the correct path to the KEMAR SOFA file when calling render_binaural()."
        )

    # ── attempt python-sofa ────────────────────────────────────────────────────
    try:
        import sofa as psofa  # type: ignore[import]
        return _load_via_python_sofa(psofa, path)
    except ImportError:
        pass

    # ── fallback: h5py ────────────────────────────────────────────────────────
    return _load_via_h5py(path)


def _load_via_python_sofa(psofa, path: Path) -> dict:
    hrir_obj = psofa.read_sofa(str(path))
    hrirs = np.asarray(hrir_obj.Data_IR, dtype=np.float64)           # (M, 2, N)
    src_pos = np.asarray(hrir_obj.SourcePosition, dtype=np.float64)  # (M, 3)
    fs = int(hrir_obj.Data_SamplingRate)

    az_deg = src_pos[:, 0]
    el_deg = src_pos[:, 1]
    az_rad = np.deg2rad(az_deg)
    el_rad = np.deg2rad(el_deg)
    return {"hrirs": hrirs, "az_rad": az_rad, "el_rad": el_rad, "fs": fs}


def _load_via_h5py(path: Path) -> dict:
    import h5py  # type: ignore[import]

    with h5py.File(path, "r") as f:
        hrirs = f["Data.IR"][:].astype(np.float64)           # (M, 2, N)
        src_pos = f["SourcePosition"][:].astype(np.float64)  # (M, 3)
        fs_arr = f["Data.SamplingRate"][:]
        fs = int(np.asarray(fs_arr).ravel()[0])

    az_deg = src_pos[:, 0]
    el_deg = src_pos[:, 1]
    az_rad = np.deg2rad(az_deg)
    el_rad = np.deg2rad(el_deg)
    return {"hrirs": hrirs, "az_rad": az_rad, "el_rad": el_rad, "fs": fs}
