"""The locked 62-D observation (design section 8, Table 1).

Field order is locked and must never be reordered -- a trained policy's weights are meaningless
under a different layout. The slice constants below are the single source of truth: the schema
declared in ``configs/observation.json`` is checked against them at config-load time, and
``tests/test_observation.py`` pins each field to its index range.

Every observation is ``(62,) float32`` and fully finite. Non-finite intermediates (an ``inf``
condition number at a singularity, a failed probe) are mapped to finite sentinels *here*, at the
boundary where the meaning is known, and the occurrence is reported in ``info`` -- never
silently swallowed further down.

Leakage: this module receives only ``q_base``, target poses and this episode's own solver
history. It has no access to a dataset record, so a protected joint reference cannot reach an
observation even by mistake.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from srpdik.constants import NUM_JOINTS, OBSERVATION_DIM, OBSERVATION_SCHEMA_VERSION
from srpdik.dls.probe import ProbeResult, probe_direction
from srpdik.exceptions import ObservationError
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.jacobian import geometric_jacobian_world
from srpdik.kinematics.joint_limit_utils import fractional_limit_margins, normalize_joint_vector
from srpdik.kinematics.model_loader import ModelContext
from srpdik.kinematics.pose_error import (
    orientation_error_vector_world,
    position_error_vector,
)
from srpdik.kinematics.rotation_utils import so3_log
from srpdik.kinematics.singularity_metrics import condition_number as safe_condition_number
from srpdik.kinematics.singularity_metrics import minimum_singular_value

#: (name, start, stop) for every field, in locked order. Sums to exactly 62.
OBSERVATION_FIELDS: Tuple[Tuple[str, int, int], ...] = (
    ("normalized_joint_state", 0, 7),
    ("normalized_position_error", 7, 10),
    ("normalized_orientation_error", 10, 13),
    ("lower_joint_margin", 13, 20),
    ("upper_joint_margin", 20, 27),
    ("sigma_min", 27, 28),
    ("log1p_condition_number", 28, 29),
    ("dls_probe_direction", 29, 36),
    ("previous_joint_delta", 36, 43),
    ("previous_joint_acceleration", 43, 50),
    ("target_linear_tangent", 50, 53),
    ("target_angular_tangent", 53, 56),
    ("trajectory_progress", 56, 57),
    ("previous_standard_success", 57, 58),
    ("previous_normalized_iterations", 58, 59),
    ("previous_normalized_position_error", 59, 60),
    ("previous_normalized_orientation_error", 60, 61),
    ("is_trial_start", 61, 62),
)

OBSERVATION_FIELD_NAMES = tuple(name for name, _, _ in OBSERVATION_FIELDS)

#: Named slice constants, for call sites that prefer them over the table.
IDX_JOINT_STATE = slice(0, 7)
IDX_POSITION_ERROR = slice(7, 10)
IDX_ORIENTATION_ERROR = slice(10, 13)
IDX_LOWER_MARGIN = slice(13, 20)
IDX_UPPER_MARGIN = slice(20, 27)
IDX_SIGMA_MIN = slice(27, 28)
IDX_LOG_CONDITION = slice(28, 29)
IDX_PROBE_DIRECTION = slice(29, 36)
IDX_PREVIOUS_DELTA = slice(36, 43)
IDX_PREVIOUS_ACCELERATION = slice(43, 50)
IDX_LINEAR_TANGENT = slice(50, 53)
IDX_ANGULAR_TANGENT = slice(53, 56)
IDX_PROGRESS = slice(56, 57)
IDX_PREVIOUS_SUCCESS = slice(57, 58)
IDX_PREVIOUS_ITERATIONS = slice(58, 59)
IDX_PREVIOUS_POSITION_ERROR = slice(59, 60)
IDX_PREVIOUS_ORIENTATION_ERROR = slice(60, 61)
IDX_IS_TRIAL_START = slice(61, 62)


def slice_of(field_name: str) -> slice:
    """The locked slice for a named observation field."""
    for name, start, stop in OBSERVATION_FIELDS:
        if name == field_name:
            return slice(start, stop)
    raise ObservationError(f"unknown observation field {field_name!r}")


def _validate_layout() -> None:
    cursor = 0
    for name, start, stop in OBSERVATION_FIELDS:
        if start != cursor:
            raise ObservationError(f"observation field {name!r} starts at {start}, expected {cursor}")
        if stop <= start:
            raise ObservationError(f"observation field {name!r} has a non-positive width")
        cursor = stop
    if cursor != OBSERVATION_DIM:
        raise ObservationError(f"observation layout covers {cursor} dims, expected {OBSERVATION_DIM}")


_validate_layout()


@dataclass
class StepHistory:
    """Per-episode solver/joint history feeding observation indices 36:50 and 57:61.

    All fields are zero at reset. ``reset()`` rebuilds the state in place, and the environment
    calls it on every ``reset()`` so nothing can leak across episodes.
    """

    q_previous: Optional[np.ndarray] = None
    q_previous_2: Optional[np.ndarray] = None
    q_previous_3: Optional[np.ndarray] = None
    previous_delta: np.ndarray = field(default_factory=lambda: np.zeros(NUM_JOINTS))
    previous_acceleration: np.ndarray = field(default_factory=lambda: np.zeros(NUM_JOINTS))
    previous_success: float = 0.0
    previous_iterations: float = 0.0
    previous_position_error_m: float = 0.0
    previous_orientation_error_rad: float = 0.0
    steps_recorded: int = 0

    def reset(self) -> None:
        """Clear every history field back to the reset state (design section 8.1)."""
        self.q_previous = None
        self.q_previous_2 = None
        self.q_previous_3 = None
        self.previous_delta = np.zeros(NUM_JOINTS)
        self.previous_acceleration = np.zeros(NUM_JOINTS)
        self.previous_success = 0.0
        self.previous_iterations = 0.0
        self.previous_position_error_m = 0.0
        self.previous_orientation_error_rad = 0.0
        self.steps_recorded = 0

    def is_empty(self) -> bool:
        return self.steps_recorded == 0

    def record(
        self,
        q_state: np.ndarray,
        *,
        standard_success: bool,
        iterations: int,
        position_error_m: float,
        orientation_error_rad: float,
    ) -> None:
        """Fold one completed waypoint into the history.

        The joint differences are computed against the *previous* states, so the first recorded
        step leaves ``previous_delta``/``previous_acceleration`` at zero rather than inventing a
        difference against a state that does not exist.
        """
        q_state = np.asarray(q_state, dtype=np.float64).copy()

        if self.q_previous is None:
            self.previous_delta = np.zeros(NUM_JOINTS)
            self.previous_acceleration = np.zeros(NUM_JOINTS)
        else:
            self.previous_delta = q_state - self.q_previous
            if self.q_previous_2 is None:
                self.previous_acceleration = np.zeros(NUM_JOINTS)
            else:
                self.previous_acceleration = q_state - 2.0 * self.q_previous + self.q_previous_2

        self.q_previous_3 = self.q_previous_2
        self.q_previous_2 = self.q_previous
        self.q_previous = q_state

        self.previous_success = 1.0 if standard_success else 0.0
        self.previous_iterations = float(iterations)
        self.previous_position_error_m = (
            float(position_error_m) if np.isfinite(position_error_m) else 0.0
        )
        self.previous_orientation_error_rad = (
            float(orientation_error_rad) if np.isfinite(orientation_error_rad) else 0.0
        )
        self.steps_recorded += 1

    def joint_differences(self, q_current: np.ndarray) -> dict:
        """First/second/third joint differences at ``q_current`` (design eq. 44-46).

        Each entry is ``None`` when the required history does not exist yet, so a caller can
        gate a smoothness term on availability instead of scoring a fabricated zero.
        """
        q_current = np.asarray(q_current, dtype=np.float64)
        d1 = d2 = d3 = None
        if self.q_previous is not None:
            d1 = q_current - self.q_previous
        if self.q_previous is not None and self.q_previous_2 is not None:
            d2 = q_current - 2.0 * self.q_previous + self.q_previous_2
        if (
            self.q_previous is not None
            and self.q_previous_2 is not None
            and self.q_previous_3 is not None
        ):
            d3 = (
                q_current
                - 3.0 * self.q_previous
                + 3.0 * self.q_previous_2
                - self.q_previous_3
            )
        return {"delta1": d1, "delta2": d2, "delta3": d3}


@dataclass(frozen=True)
class ObservationDiagnostics:
    """Raw quantities behind an observation, for ``info`` and for the safety/reward layers."""

    position_error_m: float
    orientation_error_rad: float
    sigma_min: float
    condition_number: float
    minimum_margin: float
    probe_valid: bool
    probe_failure_reason: Optional[str]
    non_finite_repaired: tuple


class ObservationBuilder:
    """Builds the locked 62-D observation.

    Stateless with respect to the episode: all history is supplied by the caller through
    ``StepHistory``, so two builders on the same state always produce the same vector.
    """

    def __init__(self, model_context: ModelContext, observation_config) -> None:
        self.model_context = model_context
        self.config = observation_config
        self.schema_version = OBSERVATION_SCHEMA_VERSION

    def _clip(self, values: np.ndarray) -> np.ndarray:
        limit = self.config.clip_absolute
        return np.clip(values, -limit, limit)

    def build(
        self,
        q_base: np.ndarray,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
        *,
        probe: ProbeResult,
        history: StepHistory,
        waypoint_index: int,
        num_waypoints: int,
        is_trial_start: bool,
        next_target: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, ObservationDiagnostics]:
        """Assemble the observation and its diagnostics.

        Args:
            q_base: The current sequential base seed, shape (7,).
            target_position/target_rotation: This waypoint's target pose.
            probe: A one-step micro-probe already run from ``q_base`` toward this target.
            history: This episode's history (never shared across episodes).
            waypoint_index: Absolute waypoint index on the trajectory.
            num_waypoints: Trajectory length, for absolute progress.
            is_trial_start: True only at ``k == 0`` of a real trial -- never for the first step
                of a mid-trajectory tracking window (design section 7.3).
            next_target: ``(position, rotation)`` of waypoint ``k+1``, for the target tangents.
                At the final waypoint this is None and the tangents are zero.
        """
        mc = self.model_context
        q = np.asarray(q_base, dtype=np.float64)
        if q.shape != (NUM_JOINTS,):
            raise ObservationError(f"q_base must have shape ({NUM_JOINTS},), got {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ObservationError("q_base contains non-finite values")

        scales = self.config.scales
        repaired = []

        obs = np.zeros(OBSERVATION_DIM, dtype=np.float64)

        # 0:7 normalized joint state (eq. 23)
        obs[IDX_JOINT_STATE] = self._clip(
            normalize_joint_vector(q, mc.operational_lower_rad, mc.operational_upper_rad)
        )

        # 7:13 pose error, world frame, same convention as the locked solver
        data = mc.new_data()
        fk = forward_kinematics(mc, q, data=data)
        target_rotation = np.asarray(target_rotation, dtype=np.float64)
        e_p = position_error_vector(target_position, fk.position)
        e_o = orientation_error_vector_world(target_rotation, fk.rotation_matrix)
        obs[IDX_POSITION_ERROR] = self._clip(e_p / scales["position_scale_m"])
        obs[IDX_ORIENTATION_ERROR] = self._clip(e_o / scales["orientation_scale_rad"])

        # 13:27 joint-limit margins (eq. 24-25), normalized by the full joint range
        lower_margin, upper_margin = fractional_limit_margins(
            q, mc.operational_lower_rad, mc.operational_upper_rad
        )
        obs[IDX_LOWER_MARGIN] = self._clip(lower_margin)
        obs[IDX_UPPER_MARGIN] = self._clip(upper_margin)

        # 27:29 conditioning
        J = geometric_jacobian_world(mc, q, data=data)
        sigma_min = minimum_singular_value(J)
        condition = safe_condition_number(J)
        obs[IDX_SIGMA_MIN] = self._clip(np.array([sigma_min / scales["sigma_min_scale"]]))
        if np.isfinite(condition):
            log_condition = float(np.log1p(condition))
        else:
            # At (numerically) exact rank deficiency the condition number is +inf by design.
            # Saturate to the clip ceiling rather than emit a non-finite observation; the raw
            # value is preserved in the diagnostics.
            log_condition = self.config.clip_absolute * scales["log_condition_scale"]
            repaired.append("condition_number")
        obs[IDX_LOG_CONDITION] = self._clip(
            np.array([log_condition / scales["log_condition_scale"]])
        )

        # 29:36 one-step DLS probe direction (feature only, never applied)
        obs[IDX_PROBE_DIRECTION] = self._clip(
            probe_direction(probe, scales["probe_direction_scale_rad"])
        )
        if not probe.valid:
            repaired.append("dls_probe")

        # 36:50 motion history -- exactly zero at reset
        obs[IDX_PREVIOUS_DELTA] = self._clip(
            history.previous_delta / scales["joint_delta_scale_rad"]
        )
        obs[IDX_PREVIOUS_ACCELERATION] = self._clip(
            history.previous_acceleration / scales["joint_acceleration_scale_rad"]
        )

        # 50:56 local target tangents
        if next_target is not None:
            next_position, next_rotation = next_target
            linear_tangent = (
                np.asarray(next_position, dtype=np.float64)
                - np.asarray(target_position, dtype=np.float64)
            ) / scales["linear_tangent_scale_m"]
            angular_tangent = (
                so3_log(np.asarray(next_rotation, dtype=np.float64) @ target_rotation.T)
                / scales["angular_tangent_scale_rad"]
            )
            obs[IDX_LINEAR_TANGENT] = self._clip(linear_tangent)
            obs[IDX_ANGULAR_TANGENT] = self._clip(angular_tangent)

        # 56 absolute trajectory progress
        denominator = max(int(num_waypoints) - 1, 1)
        obs[IDX_PROGRESS] = float(np.clip(waypoint_index / denominator, 0.0, 1.0))

        # 57:61 previous-solve summary
        obs[IDX_PREVIOUS_SUCCESS] = float(history.previous_success)
        obs[IDX_PREVIOUS_ITERATIONS] = float(
            np.clip(history.previous_iterations / scales["iteration_scale"], 0.0, 1.0)
        )
        obs[IDX_PREVIOUS_POSITION_ERROR] = self._clip(
            np.array(
                [history.previous_position_error_m / scales["previous_position_error_scale_m"]]
            )
        )
        obs[IDX_PREVIOUS_ORIENTATION_ERROR] = self._clip(
            np.array(
                [
                    history.previous_orientation_error_rad
                    / scales["previous_orientation_error_scale_rad"]
                ]
            )
        )

        # 61 mode flag: true trial start only
        obs[IDX_IS_TRIAL_START] = 1.0 if is_trial_start else 0.0

        if not np.all(np.isfinite(obs)):
            bad = [
                name
                for name, start, stop in OBSERVATION_FIELDS
                if not np.all(np.isfinite(obs[start:stop]))
            ]
            raise ObservationError(
                f"observation contains non-finite values in field(s) {bad}; refusing to emit"
            )

        observation = obs.astype(np.float32)
        if observation.shape != (OBSERVATION_DIM,):
            raise ObservationError(f"observation shape {observation.shape} != ({OBSERVATION_DIM},)")

        diagnostics = ObservationDiagnostics(
            position_error_m=float(np.linalg.norm(e_p)),
            orientation_error_rad=float(np.linalg.norm(e_o)),
            sigma_min=float(sigma_min),
            condition_number=float(condition),
            minimum_margin=float(np.min(np.minimum(lower_margin, upper_margin))),
            probe_valid=bool(probe.valid),
            probe_failure_reason=probe.failure_reason,
            non_finite_repaired=tuple(repaired),
        )
        return observation, diagnostics
