"""Renderer subpackage — convert dense trajectory + mono audio to multi-channel output.

Phase 3a shipped: Binaural HRTF (KEMAR-compatible SOFA, nearest-neighbor + overlap-add).
Phase 3b shipped: FOA (AmbiX ACN/SN3D, channel order [W, Y, Z, X]).
Phase 3c shipped: HOA (AmbiX ACN/SN3D, arbitrary order; order=1 == FOA within 1e-6).

`render_binaural` requires the `[binaural]` extras: ``pip install claude_text2traj[binaural]``.
`encode_hoa` requires scipy (also satisfied by the `[binaural]` extras).
"""
from __future__ import annotations

from .foa import encode_foa


def __getattr__(name: str):
    # Lazy-import optional renderers so `import claude_text2traj.render` does not
    # require scipy/h5py just to use FOA.
    if name == "render_binaural":
        from .binaural import render_binaural as _rb
        return _rb
    if name == "encode_hoa":
        from .hoa import encode_hoa as _eh
        return _eh
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["encode_foa", "render_binaural", "encode_hoa"]
