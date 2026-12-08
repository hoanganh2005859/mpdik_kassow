"""Coarse / standard / strict success classification from a solve's final pose errors.

The locked solver terminates on the *strict* tier (0.001 m / 1.0 deg), so ``DLSResult.success``
alone is not the "standard success" the paired reward and evaluation protocol are defined
against (design sections 11.2 and 18.2). Classification is done here, from the final errors,
using the thresholds recorded in ``configs/dls_locked.json`` -- the success definition is never
redefined per call site.
"""

from typing import Optional

import numpy as np

from srpdik.dls.locked_config import load_success_tiers
from srpdik.dls.solver import DLSResult

PRIMARY_TIER = "standard"


def pose_meets_tier(
    position_error_m: float,
    orientation_error_deg: float,
    tier_thresholds: dict,
) -> bool:
    """True when both errors are finite and within a tier's position/orientation thresholds."""
    if not (np.isfinite(position_error_m) and np.isfinite(orientation_error_deg)):
        return False
    return bool(
        position_error_m <= float(tier_thresholds["position_m"])
        and orientation_error_deg <= float(tier_thresholds["orientation_deg"])
    )


def classify_success(result: DLSResult, tiers: Optional[dict] = None) -> dict:
    """Return ``{"coarse": bool, "standard": bool, "strict": bool}`` for a solve result.

    A non-finite joint solution fails every tier regardless of the reported pose errors.
    """
    thresholds = tiers if tiers is not None else load_success_tiers()
    if not result.is_finite():
        return {name: False for name in thresholds}
    return {
        name: pose_meets_tier(result.position_error_m, result.orientation_error_deg, spec)
        for name, spec in thresholds.items()
    }


def standard_success(result: DLSResult, tiers: Optional[dict] = None) -> bool:
    """The primary success indicator used by the paired reward (``S_B`` / ``S_H``)."""
    return bool(classify_success(result, tiers)[PRIMARY_TIER])
