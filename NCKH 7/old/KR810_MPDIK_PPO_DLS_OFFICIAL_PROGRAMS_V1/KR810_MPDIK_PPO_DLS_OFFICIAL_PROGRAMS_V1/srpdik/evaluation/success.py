"""Recomputed success, waypoint partitioning and trajectory-identity grouping.

Success here is **recomputed from the recorded pose errors** against the one official tier for
this protocol (6 mm / 10 deg by default, from ``configs/evaluation/dataset_v2_dev_locked.json``).
It is deliberately not the locked solver's own ``DLSResult.success`` flag, which terminates on the
much tighter strict tier (1 mm / 1 deg): an artifact trained under any tier must still be scored on
the one tier the evaluation protocol is defined against, otherwise two artifacts are not
comparable.

Partitioning follows the design's split of the problem:

- **initialization** -- waypoint 0, a cold start from the trial's true ``q_initial``. There is no
  warm start to improve on, so a residual seed policy has a different job here.
- **warm_start** -- waypoints 1..399, where ``q_base,k = q_solution,k-1``. This is the problem the
  method actually targets and the headline number is reported over it.
- **all_waypoints** -- 0..399, reported for completeness.
"""

import math
import re
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

PARTITION_INITIALIZATION = "initialization"
PARTITION_WARM_START = "warm_start"
PARTITION_ALL = "all_waypoints"

#: ``core_<shape>_<anchor>_<orientation_mode>_<index>``
_CORE_TRAJECTORY_RE = re.compile(
    r"^core_(?P<shape>.+?)_(?P<anchor>variable_anchor|fixed_anchor)_"
    r"(?P<orientation>near_limit|near_singular|regular)_(?P<index>\d+)$"
)
#: ``challenge_<split>_<index>``
_CHALLENGE_TRAJECTORY_RE = re.compile(r"^challenge_(?P<split>[a-z]+)_(?P<index>\d+)$")

UNKNOWN_GROUP = "unknown"


def evaluate_success(
    position_error_m: Optional[float],
    orientation_error_deg: Optional[float],
    *,
    position_tolerance_m: float,
    orientation_tolerance_deg: float,
    require_finite: bool = True,
) -> bool:
    """The one official success predicate: both errors finite and within tolerance.

    A ``None`` or non-finite error is a failure, never a pass -- a solve that produced no
    interpretable pose cannot have met a tolerance.
    """
    if position_error_m is None or orientation_error_deg is None:
        return False
    position = float(position_error_m)
    orientation = float(orientation_error_deg)
    if not (math.isfinite(position) and math.isfinite(orientation)):
        return False
    if require_finite and not (position >= 0.0 and orientation >= 0.0):
        return False
    return bool(
        position <= float(position_tolerance_m)
        and orientation <= float(orientation_tolerance_deg)
    )


def orientation_error_deg_from_rad(orientation_error_rad: float) -> float:
    """Radians to degrees, preserving non-finite values rather than masking them."""
    value = float(orientation_error_rad)
    return value if not math.isfinite(value) else math.degrees(value)


@dataclass(frozen=True)
class TrajectoryIdentity:
    """The grouping facets a trajectory id encodes.

    Dataset v2 encodes shape, anchor class and orientation mode in the ``core_*`` trajectory
    names; the ``challenge_*`` trajectories are randomly generated and carry none of them, so they
    are reported as their own family rather than forced into a bucket they do not belong to.
    """

    trajectory_id: str
    family: str
    shape: str
    anchor_class: str
    orientation_mode: str

    def as_dict(self) -> dict:
        return {
            "trajectory_id": self.trajectory_id,
            "trajectory_family": self.family,
            "shape": self.shape,
            "anchor_class": self.anchor_class,
            "orientation_mode": self.orientation_mode,
        }


def parse_trajectory_identity(trajectory_id: str, family: str = "") -> TrajectoryIdentity:
    """Decompose a Dataset v2 trajectory id into its reporting facets."""
    text = str(trajectory_id)
    core = _CORE_TRAJECTORY_RE.match(text)
    if core:
        return TrajectoryIdentity(
            trajectory_id=text,
            family=family or "core",
            shape=core.group("shape"),
            anchor_class=core.group("anchor"),
            orientation_mode=core.group("orientation"),
        )
    challenge = _CHALLENGE_TRAJECTORY_RE.match(text)
    if challenge:
        return TrajectoryIdentity(
            trajectory_id=text,
            family=family or "random_challenge",
            shape="random_challenge",
            anchor_class=UNKNOWN_GROUP,
            orientation_mode=UNKNOWN_GROUP,
        )
    return TrajectoryIdentity(
        trajectory_id=text,
        family=family or UNKNOWN_GROUP,
        shape=UNKNOWN_GROUP,
        anchor_class=UNKNOWN_GROUP,
        orientation_mode=UNKNOWN_GROUP,
    )


def partition_for(waypoint_index: int, config) -> str:
    """``initialization`` for waypoint 0, ``warm_start`` for 1..399, per the locked partition."""
    if config.is_initialization_waypoint(waypoint_index):
        return PARTITION_INITIALIZATION
    if config.is_warm_start_waypoint(waypoint_index):
        return PARTITION_WARM_START
    return UNKNOWN_GROUP


def joint_step_metrics(
    q_current: np.ndarray,
    q_previous: Optional[np.ndarray],
    q_previous_2: Optional[np.ndarray],
    q_previous_3: Optional[np.ndarray],
) -> Dict[str, float]:
    """First, second and third joint-space differences plus the maximum single-joint jump.

    ``delta_q`` is the step the chain actually took at this waypoint; ``delta2_q`` and ``delta3_q``
    are its discrete acceleration and jerk. ``max_joint_jump_rad`` is the largest absolute
    per-joint change, which is what the continuity gate is defined against -- a norm can hide a
    single joint snapping while the others stay put.
    """
    nan = float("nan")
    out = {
        "delta_q_norm_rad": nan,
        "delta2_q_norm_rad": nan,
        "delta3_q_norm_rad": nan,
        "max_joint_jump_rad": nan,
    }
    if q_current is None:
        return out
    current = np.asarray(q_current, dtype=np.float64)
    if q_previous is None:
        return out
    previous = np.asarray(q_previous, dtype=np.float64)
    delta = current - previous
    out["delta_q_norm_rad"] = float(np.linalg.norm(delta))
    out["max_joint_jump_rad"] = float(np.max(np.abs(delta))) if delta.size else nan
    if q_previous_2 is None:
        return out
    previous_2 = np.asarray(q_previous_2, dtype=np.float64)
    delta_previous = previous - previous_2
    delta2 = delta - delta_previous
    out["delta2_q_norm_rad"] = float(np.linalg.norm(delta2))
    if q_previous_3 is None:
        return out
    previous_3 = np.asarray(q_previous_3, dtype=np.float64)
    delta2_previous = delta_previous - (previous_2 - previous_3)
    out["delta3_q_norm_rad"] = float(np.linalg.norm(delta2 - delta2_previous))
    return out
