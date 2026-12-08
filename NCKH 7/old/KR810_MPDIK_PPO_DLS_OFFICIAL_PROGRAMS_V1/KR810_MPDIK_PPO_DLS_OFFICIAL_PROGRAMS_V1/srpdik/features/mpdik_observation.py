"""The locked 18-D MPDIK observation (prompt section 5, paper's perception table + initial flag).

Field order is locked and must never be reordered:

    0:7   normalized_joint_angles       2*(q_j - q_min_j)/(q_max_j - q_min_j) - 1
    7:14  previous_action               the PPO action used on the previous decision (paper's
                                         "Action" field -- observation is built before the current
                                         action exists, so this is necessarily the previous one;
                                         see PAPER_COMPATIBILITY_NOTES.md #1)
    14:15 normalized_distance_error     DE / 0.85
    15:16 normalized_orientation_error  OE / 2.0
    16:17 normalized_target_step        min(step / max_step, 1)
    17:18 is_initial_state              1.0 only at the first policy decision after a true
                                         trial/task reset, 0.0 for every decision after that

Nothing else is in this schema: no target position/quaternion, no Jacobian, no sigma_min, no
joint-limit margins, no DLS probe, no q-reference, no future joint solution (prompt section 5).
This is a deliberately different, smaller schema than the legacy SR-PPO 62-D observation in
``srpdik.features.observation`` -- the two must never be loaded into each other's policy.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from srpdik.exceptions import ObservationError
from srpdik.kinematics.joint_limit_utils import normalize_joint_vector
from srpdik.kinematics.model_loader import ModelContext
from srpdik.mpdik_constants import (
    ACTION_DIM,
    DISTANCE_ERROR_NORMALIZATION_M,
    NUM_JOINTS,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    ORIENTATION_ERROR_NORMALIZATION,
)

OBSERVATION_FIELDS: Tuple[Tuple[str, int, int], ...] = (
    ("normalized_joint_angles", 0, 7),
    ("previous_action", 7, 14),
    ("normalized_distance_error", 14, 15),
    ("normalized_orientation_error", 15, 16),
    ("normalized_target_step", 16, 17),
    ("is_initial_state", 17, 18),
)
OBSERVATION_FIELD_NAMES = tuple(name for name, _, _ in OBSERVATION_FIELDS)

IDX_JOINT_ANGLES = slice(0, 7)
IDX_PREVIOUS_ACTION = slice(7, 14)
IDX_DISTANCE_ERROR = slice(14, 15)
IDX_ORIENTATION_ERROR = slice(15, 16)
IDX_TARGET_STEP = slice(16, 17)
IDX_IS_INITIAL_STATE = slice(17, 18)


def _validate_layout() -> None:
    cursor = 0
    for name, start, stop in OBSERVATION_FIELDS:
        if start != cursor:
            raise ObservationError(f"MPDIK observation field {name!r} starts at {start}, expected {cursor}")
        if stop <= start:
            raise ObservationError(f"MPDIK observation field {name!r} has non-positive width")
        cursor = stop
    if cursor != OBSERVATION_DIM:
        raise ObservationError(f"MPDIK observation layout covers {cursor} dims, expected {OBSERVATION_DIM}")


_validate_layout()


def slice_of(field_name: str) -> slice:
    for name, start, stop in OBSERVATION_FIELDS:
        if name == field_name:
            return slice(start, stop)
    raise ObservationError(f"unknown MPDIK observation field {field_name!r}")


@dataclass(frozen=True)
class MPDIKObservationConfig:
    """Validated normalization scales for the 18-D MPDIK observation."""

    distance_error_scale_m: float = DISTANCE_ERROR_NORMALIZATION_M
    orientation_error_scale: float = ORIENTATION_ERROR_NORMALIZATION
    max_target_step: int = 1000
    schema_version: str = OBSERVATION_SCHEMA_VERSION
    config_hash: str = ""


def build_mpdik_observation(
    model_context: ModelContext,
    q: np.ndarray,
    previous_action: np.ndarray,
    *,
    distance_error_m: float,
    orientation_error: float,
    target_step: int,
    is_initial_state: bool,
    config: MPDIKObservationConfig,
) -> np.ndarray:
    """Assemble the locked 18-D observation. Always ``(18,) float32`` and fully finite.

    Args:
        q: Current joint configuration, shape (7,), radians.
        previous_action: The PPO action from the previous decision (zeros at a true reset),
            shape (7,), already in ``[-1, 1]``.
        distance_error_m: Current DE in meters (prompt section 6.1).
        orientation_error: Current OE, the cosine-distance orientation error (prompt section 6.2).
        target_step: 0-based count of PPO-DLS cycles already spent on the current target.
        is_initial_state: True only at the first policy decision after a true trial/task reset.
        config: Normalization scales.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape != (NUM_JOINTS,):
        raise ObservationError(f"q must have shape ({NUM_JOINTS},), got {q_arr.shape}")
    if not np.all(np.isfinite(q_arr)):
        raise ObservationError("q contains non-finite values")

    prev_action_arr = np.asarray(previous_action, dtype=np.float64)
    if prev_action_arr.shape != (ACTION_DIM,):
        raise ObservationError(
            f"previous_action must have shape ({ACTION_DIM},), got {prev_action_arr.shape}"
        )
    if not np.all(np.isfinite(prev_action_arr)):
        raise ObservationError("previous_action contains non-finite values")

    obs = np.zeros(OBSERVATION_DIM, dtype=np.float64)
    obs[IDX_JOINT_ANGLES] = normalize_joint_vector(
        q_arr, model_context.operational_lower_rad, model_context.operational_upper_rad
    )
    obs[IDX_PREVIOUS_ACTION] = prev_action_arr
    obs[IDX_DISTANCE_ERROR] = float(distance_error_m) / config.distance_error_scale_m
    obs[IDX_ORIENTATION_ERROR] = float(orientation_error) / config.orientation_error_scale
    obs[IDX_TARGET_STEP] = float(np.clip(target_step / float(config.max_target_step), 0.0, 1.0))
    obs[IDX_IS_INITIAL_STATE] = 1.0 if is_initial_state else 0.0

    if not np.all(np.isfinite(obs)):
        bad = [
            name for name, start, stop in OBSERVATION_FIELDS if not np.all(np.isfinite(obs[start:stop]))
        ]
        raise ObservationError(f"MPDIK observation contains non-finite values in field(s) {bad}")

    observation = obs.astype(np.float32)
    if observation.shape != (OBSERVATION_DIM,):
        raise ObservationError(f"observation shape {observation.shape} != ({OBSERVATION_DIM},)")
    return observation
