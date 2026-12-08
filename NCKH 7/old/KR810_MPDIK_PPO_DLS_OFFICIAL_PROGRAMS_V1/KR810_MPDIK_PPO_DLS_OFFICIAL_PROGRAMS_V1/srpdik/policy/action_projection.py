"""Residual action mapping and hard joint-limit projection (design section 9).

This is the *one* official mapping from a 7-D action to a candidate seed:

    delta_q_raw = beta(mode) * (q_max - q_min) * a          (eq. 27)
    delta_q     = clip(delta_q_raw, -cap(mode), +cap(mode))
    q_candidate = q_base + delta_q
    q_projected = clip(q_candidate, q_min, q_max)           (hard limits only)

Zero-action identity (eq. 28) is structural, not approximate: every operation above is
multiplicative in ``a`` or an idempotent clip, so ``a == 0`` gives ``delta_q == 0`` and
``q_candidate == q_base`` exactly. The projection deliberately enforces only the hard
operational limits -- it never pushes a seed toward an interior safety margin, because that
would move the seed under a zero action and destroy the identity that makes "no intervention"
equal to the pure-DLS baseline (design section 9.1). Margin protection is the safety filter's
job, as a *gate*, not as a displacement.

No noise is ever added here. Exploration belongs to the PPO policy.
"""

from dataclasses import dataclass

import numpy as np

from srpdik.constants import KNOWN_MODES, NUM_JOINTS
from srpdik.exceptions import SRPDIKConfigError
from srpdik.kinematics.model_loader import ModelContext


@dataclass(frozen=True)
class ResidualMapping:
    """The result of mapping one action, with every intermediate kept for diagnostics."""

    action: np.ndarray
    delta_q_raw: np.ndarray
    delta_q: np.ndarray
    q_base: np.ndarray
    q_candidate: np.ndarray
    q_projected: np.ndarray
    projection_distance: float
    beta: float
    mode: str
    finite: bool
    cap_active: bool

    @property
    def action_norm(self) -> float:
        return float(np.linalg.norm(self.action))

    @property
    def residual_norm(self) -> float:
        return float(np.linalg.norm(self.delta_q))


def map_action_to_seed(
    model_context: ModelContext,
    q_base: np.ndarray,
    action: np.ndarray,
    mode: str,
    action_config,
) -> ResidualMapping:
    """Map a raw actor output to a projected candidate seed.

    The action is clipped to [-1, 1] first: an actor that emits out-of-range values gets a
    bounded residual, and the raw (pre-clip) values stay available to the action penalty so the
    policy still pays for them.

    Non-finite input is not an exception here -- it is reported via ``finite=False`` and left
    for the safety filter to reject with the proper reason, so every rejection path produces one
    consistent decision record.
    """
    if mode not in KNOWN_MODES:
        raise SRPDIKConfigError(f"unknown mode {mode!r}; expected one of {sorted(KNOWN_MODES)}")

    q = np.asarray(q_base, dtype=np.float64)
    a_raw = np.asarray(action, dtype=np.float64).reshape(-1)

    if a_raw.shape != (NUM_JOINTS,) or q.shape != (NUM_JOINTS,):
        raise SRPDIKConfigError(
            f"action and q_base must both have shape ({NUM_JOINTS},); got action "
            f"{a_raw.shape}, q_base {q.shape}"
        )

    beta = action_config.beta_for(mode)
    cap = action_config.cap_for(mode)

    inputs_finite = bool(np.all(np.isfinite(a_raw)) and np.all(np.isfinite(q)))
    if not inputs_finite:
        zeros = np.zeros(NUM_JOINTS)
        return ResidualMapping(
            action=a_raw,
            delta_q_raw=np.full(NUM_JOINTS, np.nan),
            delta_q=np.full(NUM_JOINTS, np.nan),
            q_base=q,
            q_candidate=np.full(NUM_JOINTS, np.nan),
            q_projected=np.full(NUM_JOINTS, np.nan),
            projection_distance=float("inf"),
            beta=beta,
            mode=mode,
            finite=False,
            cap_active=False,
        )

    a = np.clip(a_raw, -1.0, 1.0)
    joint_range = model_context.joint_range

    delta_q_raw = beta * joint_range * a
    delta_q = np.clip(delta_q_raw, -cap, cap)
    cap_active = bool(np.any(np.abs(delta_q_raw) > cap))

    q_candidate = q + delta_q
    q_projected = np.clip(
        q_candidate, model_context.operational_lower_rad, model_context.operational_upper_rad
    )
    projection_distance = float(np.linalg.norm(q_projected - q_candidate))

    finite = bool(
        np.all(np.isfinite(delta_q))
        and np.all(np.isfinite(q_candidate))
        and np.all(np.isfinite(q_projected))
    )

    return ResidualMapping(
        action=a_raw,
        delta_q_raw=delta_q_raw,
        delta_q=delta_q,
        q_base=q,
        q_candidate=q_candidate,
        q_projected=q_projected,
        projection_distance=projection_distance,
        beta=beta,
        mode=mode,
        finite=finite,
        cap_active=cap_active,
    )
