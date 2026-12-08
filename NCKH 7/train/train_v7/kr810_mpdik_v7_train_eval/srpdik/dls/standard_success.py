"""The single "standard" success definition for kr810_dls_v2 (see ``configs/standard.json``).

There is exactly one success tier in this package. A waypoint, a solver result, or a trajectory
is successful if and only if both the position error and the orientation error are finite and at
or below the locked standard thresholds:

    position_error_m <= 0.0001
    orientation_error_deg <= 0.1

This module never returns a multi-tier classification (no coarse/strict/paper/relaxed variants);
it exposes a single boolean predicate.
"""

import math

from srpdik.dls.locked_config import verify_standard_config

#: Loaded and verified once at import time -- a malformed or drifted configs/standard.json fails
#: the whole package at import, not silently at first use.
_STANDARD = verify_standard_config()

POSITION_THRESHOLD_M = float(_STANDARD["position_threshold_m"])
ORIENTATION_THRESHOLD_DEG = float(_STANDARD["orientation_threshold_deg"])


def standard_success_from_errors(position_error_m: float, orientation_error_deg: float) -> bool:
    """True iff both errors are finite and within the single locked standard.

    Args:
        position_error_m: Euclidean position error, meters.
        orientation_error_deg: SO(3) geodesic orientation error, degrees.
    """
    if not (math.isfinite(position_error_m) and math.isfinite(orientation_error_deg)):
        return False
    return bool(
        position_error_m <= POSITION_THRESHOLD_M
        and orientation_error_deg <= ORIENTATION_THRESHOLD_DEG
    )
