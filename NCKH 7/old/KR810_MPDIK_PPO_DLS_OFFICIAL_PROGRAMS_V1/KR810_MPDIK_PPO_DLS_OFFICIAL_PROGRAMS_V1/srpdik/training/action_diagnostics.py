"""Per-joint action-distribution diagnostics (session 3).

The safety filter's summary (``SafetyDecision.as_info``) reports scalar distances -- projection
distance, seed displacement, probe scores -- because that is what a per-step training log needs.
Diagnosing *why* the policy saturates or gets rejected needs the intermediate vectors themselves,
one row per joint, not one scalar per step: the raw actor output before clipping, the bounded
action after clipping, the residual it produces, the projected candidate, and the seed that was
actually used. ``SRPPODLSEnv.step`` now publishes exactly those vectors under
``info["action_projection"]``; this module turns a collection of such rows (as produced by
:mod:`srpdik.training.paired_evaluation`) into the per-joint table and the rejection-reason
breakdown asked for in session 3.

Nothing here recomputes the projection -- it only aggregates what the environment already
computed, so a diagnostic can never silently disagree with the value that drove the actual
safety decision.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np

from srpdik.constants import NUM_JOINTS

ACTION_DISTRIBUTION_COLUMNS = (
    "joint_index",
    "mean_raw_action",
    "std_raw_action",
    "mean_bounded_action",
    "std_bounded_action",
    "learned_log_std",
    "learned_sigma",
    "fraction_abs_raw_gt_0_95",
    "fraction_clipped",
    "mean_residual_magnitude_rad",
    "std_residual_magnitude_rad",
    "mean_projection_shift_rad",
    "num_samples",
)

SAFETY_REJECTION_COLUMNS = (
    "reason",
    "count",
    "fraction_of_rejections",
    "fraction_of_all_steps",
    "mean_action_norm",
    "mean_projection_distance",
)


def _projection_arrays(rows: Sequence[dict]) -> List[dict]:
    """Rows carrying a populated ``_action_projection`` payload (present whenever a step ran)."""
    return [row for row in rows if row.get("_action_projection")]


def per_joint_statistics(
    rows: Sequence[dict], *, learned_log_std: Optional[Sequence[float]] = None
) -> List[dict]:
    """One row per joint: raw/bounded action moments, saturation and clipping fractions.

    ``learned_log_std`` is the policy's own per-joint log-std (state-independent for a
    ``DiagGaussianDistribution``), reported alongside so a reader never has to cross-reference the
    model separately. It is ``None`` for the zero-action method, where there is no policy.
    """
    usable = _projection_arrays(rows)
    if not usable:
        return [
            {
                "joint_index": j,
                "mean_raw_action": float("nan"),
                "std_raw_action": float("nan"),
                "mean_bounded_action": float("nan"),
                "std_bounded_action": float("nan"),
                "learned_log_std": (
                    float(learned_log_std[j]) if learned_log_std is not None else float("nan")
                ),
                "learned_sigma": (
                    float(np.exp(learned_log_std[j])) if learned_log_std is not None else float("nan")
                ),
                "fraction_abs_raw_gt_0_95": float("nan"),
                "fraction_clipped": float("nan"),
                "mean_residual_magnitude_rad": float("nan"),
                "std_residual_magnitude_rad": float("nan"),
                "mean_projection_shift_rad": float("nan"),
                "num_samples": 0,
            }
            for j in range(NUM_JOINTS)
        ]

    raw = np.array([row["_action_projection"]["raw_action"] for row in usable], dtype=np.float64)
    bounded = np.array(
        [row["_action_projection"]["bounded_action"] for row in usable], dtype=np.float64
    )
    delta_q = np.array([row["_action_projection"]["delta_q"] for row in usable], dtype=np.float64)
    q_candidate = np.array(
        [row["_action_projection"]["q_candidate"] for row in usable], dtype=np.float64
    )
    q_projected = np.array(
        [row["_action_projection"]["q_projected"] for row in usable], dtype=np.float64
    )
    projection_shift = np.abs(q_projected - q_candidate)

    results = []
    for j in range(NUM_JOINTS):
        results.append(
            {
                "joint_index": j,
                "mean_raw_action": float(np.mean(raw[:, j])),
                "std_raw_action": float(np.std(raw[:, j])),
                "mean_bounded_action": float(np.mean(bounded[:, j])),
                "std_bounded_action": float(np.std(bounded[:, j])),
                "learned_log_std": (
                    float(learned_log_std[j]) if learned_log_std is not None else float("nan")
                ),
                "learned_sigma": (
                    float(np.exp(learned_log_std[j])) if learned_log_std is not None else float("nan")
                ),
                "fraction_abs_raw_gt_0_95": float(np.mean(np.abs(raw[:, j]) > 0.95)),
                "fraction_clipped": float(np.mean(np.abs(raw[:, j]) > 1.0)),
                "mean_residual_magnitude_rad": float(np.mean(np.abs(delta_q[:, j]))),
                "std_residual_magnitude_rad": float(np.std(delta_q[:, j])),
                "mean_projection_shift_rad": float(np.mean(projection_shift[:, j])),
                "num_samples": int(raw.shape[0]),
            }
        )
    return results


def learned_log_std(model) -> List[float]:
    """The policy's per-joint log-std. State-independent for SB3's default Gaussian policy."""
    log_std = model.policy.log_std.detach().cpu().numpy().reshape(-1)
    return [float(v) for v in log_std]


def safety_rejection_breakdown(rows: Sequence[dict]) -> List[dict]:
    """Rejection-reason distribution, plus the action statistics conditioned on each reason.

    Includes the accepted ("accepted") reason too, so accepted-vs-rejected action norms are
    directly comparable in the same table.
    """
    total_steps = len(rows)
    by_reason: Dict[str, List[dict]] = {}
    for row in rows:
        reason = row.get("safety_reason") or "unknown"
        by_reason.setdefault(reason, []).append(row)

    total_rejections = sum(len(v) for k, v in by_reason.items() if k != "accepted")

    out = []
    for reason, group in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        norms = [r["action_norm"] for r in group if np.isfinite(r.get("action_norm", float("nan")))]
        projections = [
            r["_action_projection"] for r in group if r.get("_action_projection") is not None
        ]
        projection_distances = []
        for row, proj in zip(group, projections):
            if proj is None:
                continue
            candidate = np.asarray(proj["q_candidate"])
            projected = np.asarray(proj["q_projected"])
            projection_distances.append(float(np.linalg.norm(projected - candidate)))

        out.append(
            {
                "reason": reason,
                "count": len(group),
                "fraction_of_rejections": (
                    len(group) / total_rejections
                    if reason != "accepted" and total_rejections
                    else 0.0
                ),
                "fraction_of_all_steps": len(group) / total_steps if total_steps else 0.0,
                "mean_action_norm": float(np.mean(norms)) if norms else float("nan"),
                "mean_projection_distance": (
                    float(np.mean(projection_distances)) if projection_distances else float("nan")
                ),
            }
        )
    return out
