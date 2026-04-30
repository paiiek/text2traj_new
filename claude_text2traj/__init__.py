from claude_text2traj.core import text_to_sources, text_to_traj
from claude_text2traj.errors import (
    ClaudeTextToTrajError,
    BackendError,
    SchemaValidationError,
    MonotonicityError,
    NonFiniteValueError,
)
from claude_text2traj.dsp import (
    densify,
    distance_to_gain,
    distance_to_lpf,
    unwrap_az,
    wrap_to_pi,
    smooth_one_pole,
)
from claude_text2traj.export import sources_to_csv, stream_osc, to_csv, to_osc_file
from claude_text2traj.render import encode_foa

__all__ = [
    "text_to_traj",
    "text_to_sources",
    "ClaudeTextToTrajError",
    "BackendError",
    "SchemaValidationError",
    "MonotonicityError",
    "NonFiniteValueError",
    "densify",
    "distance_to_gain",
    "distance_to_lpf",
    "unwrap_az",
    "wrap_to_pi",
    "smooth_one_pole",
    "encode_foa",
    "to_csv",
    "sources_to_csv",
    "to_osc_file",
    "stream_osc",
]
__version__ = "0.2.0"
