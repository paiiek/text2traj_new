"""Exception hierarchy for claude_text2traj."""
from __future__ import annotations


class ClaudeTextToTrajError(Exception):
    """Base class for all claude_text2traj errors."""


class BackendError(ClaudeTextToTrajError):
    """Auth/network/API failure or malformed model response shape.

    Propagates immediately — never retried at the application layer.
    """


class SchemaValidationError(ClaudeTextToTrajError):
    """Model output failed JSON Schema validation. Triggers ONE application-level retry."""


class MonotonicityError(ClaudeTextToTrajError):
    """Keyframe `t` is not strictly non-decreasing. Triggers ONE application-level retry."""


class NonFiniteValueError(ClaudeTextToTrajError):
    """A numeric field is NaN or Infinity. Triggers ONE application-level retry.

    Note: jsonschema numeric validation passes Infinity, and json.loads accepts NaN/Infinity by
    default — `math.isfinite` is the actual finiteness gate, not the schema.
    """
