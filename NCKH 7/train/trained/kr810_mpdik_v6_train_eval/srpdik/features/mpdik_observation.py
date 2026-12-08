"""The locked 20-D MPDIK-V6 target-aware observation (V6 spec section 5).

V5's 28-D observation carried the current joint reference, a signed pose-error vector, the target
position, the target orientation, the previous rescue attempt's bounded action and how far into
the current rescue's 1000-attempt budget this attempt was. V6 drops the last two fields entirely
-- there is no ``previous_ppo_action`` and no ``attempt_progress`` anywhere in this module, under
any name. Field order is locked and must never be reordered::

    0:7    normalized_current_q               2*(q_j - q_min_j)/(q_max_j - q_min_j) - 1
    7:10   signed_position_error_world        clip((p_target - p_current(current_q)) / 0.85, -1, 1)
    10:13  signed_orientation_error_world     clip(Log(R_target @ R_current.T)^vee / pi, -1, 1)
    13:16  normalized_target_position         clip(target_position / 0.85, -1, 1)
    16:20  canonical_target_quaternion_wxyz   normalized, sign-canonicalized so w >= 0

``current_q`` (V6 spec section 5.2) is:

    - at a rescue's first attempt, ``q_waypoint_start`` (the waypoint's own starting seed --
      never the failed baseline's own joint result, which is discarded outright);
    - after a finite rescue attempt failure, that attempt's own final ``result.q_solution``
      (never a ``q_best_iterate``, and never only the best-so-far candidate: literally the most
      recent attempt's own result);
    - after a non-finite rescue attempt (non-finite action or non-finite DLS result), unchanged
      from the previous attempt's ``current_q``.

It is never a successful solution (rescue stops the instant one is found).

Position and orientation errors use fixed physical scales (0.85 m, pi rad), never dataset
mean/std, so there is no data-leakage channel from the evaluation task set into normalization.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from srpdik.exceptions import ObservationError
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.joint_limit_utils import normalize_joint_vector
from srpdik.kinematics.model_loader import ModelContext
from srpdik.kinematics.pose_error import (
    orientation_error_vector_world,
    position_error_vector,
)
from srpdik.kinematics.quaternion_utils import (
    normalize_quaternion_wxyz,
    quaternion_wxyz_to_matrix,
)
from srpdik.mpdik_constants import (
    NUM_JOINTS,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    ORIENTATION_ERROR_NORMALIZATION_RAD,
    POSITION_ERROR_SCALE_M,
    TARGET_POSITION_SCALE_M,
)

OBSERVATION_FIELDS: Tuple[Tuple[str, int, int], ...] = (
    ("normalized_current_q", 0, 7),
    ("signed_position_error_world", 7, 10),
    ("signed_orientation_error_world", 10, 13),
    ("normalized_target_position", 13, 16),
    ("canonical_target_quaternion_wxyz", 16, 20),
)
OBSERVATION_FIELD_NAMES = tuple(name for name, _, _ in OBSERVATION_FIELDS)

IDX_CURRENT_Q = slice(0, 7)
IDX_POSITION_ERROR = slice(7, 10)
IDX_ORIENTATION_ERROR = slice(10, 13)
IDX_TARGET_POSITION = slice(13, 16)
IDX_TARGET_QUATERNION = slice(16, 20)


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
    """Validated normalization scales for the 20-D target-aware observation."""

    position_error_scale_m: float = POSITION_ERROR_SCALE_M
    target_position_scale_m: float = TARGET_POSITION_SCALE_M
    orientation_error_scale_rad: float = ORIENTATION_ERROR_NORMALIZATION_RAD
    schema_version: str = OBSERVATION_SCHEMA_VERSION
    config_hash: str = ""


def canonicalize_quaternion_wxyz_w_nonneg(q: np.ndarray) -> np.ndarray:
    """Normalize, then flip sign so ``w >= 0``. ``q`` and ``-q`` map to the same output."""
    unit = normalize_quaternion_wxyz(q)
    return -unit if unit[0] < 0.0 else unit


def build_mpdik_observation(
    model_context: ModelContext,
    current_q: np.ndarray,
    target_position: np.ndarray,
    target_quaternion_wxyz: np.ndarray,
    *,
    config: MPDIKObservationConfig,
) -> np.ndarray:
    """Assemble the locked 20-D target-aware observation. Always ``(20,) float32``, finite.

    Args:
        current_q: The joint configuration this observation is built from (V6 spec section 5.2):
            ``q_waypoint_start`` at a rescue's first attempt, or the previous finite rescue
            attempt's own ``result.q_solution``, shape (7,).
        target_position: World-frame target position, shape (3,), meters.
        target_quaternion_wxyz: World-frame target orientation, shape (4,), wxyz, as stored in
            Dataset V5.
        config: Fixed normalization scales.
    """
    q_arr = np.asarray(current_q, dtype=np.float64)
    if q_arr.shape != (NUM_JOINTS,):
        raise ObservationError(f"current_q must have shape ({NUM_JOINTS},), got {q_arr.shape}")
    if not np.all(np.isfinite(q_arr)):
        raise ObservationError("current_q contains non-finite values")

    target_position_arr = np.asarray(target_position, dtype=np.float64)
    if target_position_arr.shape != (3,):
        raise ObservationError(f"target_position must have shape (3,), got {target_position_arr.shape}")
    if not np.all(np.isfinite(target_position_arr)):
        raise ObservationError("target_position contains non-finite values")

    target_quaternion_arr = np.asarray(target_quaternion_wxyz, dtype=np.float64)
    if target_quaternion_arr.shape != (4,):
        raise ObservationError(
            f"target_quaternion_wxyz must have shape (4,), got {target_quaternion_arr.shape}"
        )
    if not np.all(np.isfinite(target_quaternion_arr)):
        raise ObservationError("target_quaternion_wxyz contains non-finite values")

    target_rotation = quaternion_wxyz_to_matrix(target_quaternion_arr)

    data = model_context.new_data()
    current_pose = forward_kinematics(model_context, q_arr, data=data)

    position_error = position_error_vector(target_position_arr, current_pose.position)
    orientation_error = orientation_error_vector_world(target_rotation, current_pose.rotation_matrix)
    canonical_quaternion = canonicalize_quaternion_wxyz_w_nonneg(target_quaternion_arr)

    obs = np.zeros(OBSERVATION_DIM, dtype=np.float64)
    obs[IDX_CURRENT_Q] = normalize_joint_vector(
        q_arr, model_context.operational_lower_rad, model_context.operational_upper_rad
    )
    obs[IDX_POSITION_ERROR] = np.clip(
        position_error / config.position_error_scale_m, -1.0, 1.0
    )
    obs[IDX_ORIENTATION_ERROR] = np.clip(
        orientation_error / config.orientation_error_scale_rad, -1.0, 1.0
    )
    obs[IDX_TARGET_POSITION] = np.clip(
        target_position_arr / config.target_position_scale_m, -1.0, 1.0
    )
    obs[IDX_TARGET_QUATERNION] = canonical_quaternion

    if not np.all(np.isfinite(obs)):
        bad = [
            name for name, start, stop in OBSERVATION_FIELDS if not np.all(np.isfinite(obs[start:stop]))
        ]
        raise ObservationError(f"MPDIK observation contains non-finite values in field(s) {bad}")

    observation = obs.astype(np.float32)
    if observation.shape != (OBSERVATION_DIM,):
        raise ObservationError(f"observation shape {observation.shape} != ({OBSERVATION_DIM},)")
    return observation
