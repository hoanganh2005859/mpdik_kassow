#!/usr/bin/env python
"""Point-IK DLS diagnostic (no PPO, no sequential propagation) for MPDIK-V6 (V5 spec section 20).

Runs the locked DLS solver directly from each waypoint's own trial ``q_initial`` (never a
PPO-proposed seed, and never the previous waypoint's own solution) on a fixed set of real
Dataset V5 waypoints, to prove the solver itself can succeed on this robot/dataset pair before any
PPO result is trusted. If this also shows zero successes, the fault is in the
DLS/config/target-conversion path, not in PPO -- and V6 must not be declared working.

This is a **point-IK** probe only: every case is solved independently from the trial's own
``q_initial``, never from the previous waypoint's *selected* solution. It therefore cannot be used
to estimate a trajectory's real baseline-failure rate (V6 prompt section 4.5) -- for that, use
``scripts/sequential_dls_baseline_census.py``, which propagates ``q_seed,k+1 = q_solution,k``
sequentially across all 200 waypoints of all 630 trials, exactly like the training/evaluation
baseline does.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np


def main() -> int:
    from srpdik.dls.locked_config import load_locked_dls_config
    from srpdik.dls.solver import solve_dls_until_converged
    from srpdik.kinematics.model_loader import load_model_context
    from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix
    from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
    from kr810_mpdik.dataset_v5_loader import load_dataset_v5

    model_context = load_model_context()
    dls_config = load_locked_dls_config()
    dataset = load_dataset_v5(resolve_dataset_path(None))

    # 10 waypoints spanning 5 different trials (waypoints 0 and 1 of trials 0, 100, 200, 300, 400),
    # each solved from that trial's own q_initial -- exactly what "pure DLS, no PPO" means: the
    # seed is the dataset's own q_initial, not anything derived from a policy.
    cases = [(trial, wp) for trial in (0, 100, 200, 300, 400) for wp in (0, 1)]

    print("=" * 100)
    print("MPDIK-V6 point-IK DLS diagnostic (no PPO, no sequential propagation) -- solving each "
          "case independently from its trial's own q_initial")
    print("=" * 100)
    print(f"{'trial':>6} {'wp':>4} {'success':>8} {'iters':>6} {'pos_err_mm':>12} {'orient_err_deg':>15} {'reason':>18}")

    successes = 0
    for trial_index, waypoint_index in cases:
        q_initial = np.asarray(dataset.q_initial[trial_index], dtype=np.float64)
        target_position = np.asarray(dataset.target_position[trial_index, waypoint_index], dtype=np.float64)
        target_quaternion = np.asarray(
            dataset.target_quaternion_wxyz[trial_index, waypoint_index], dtype=np.float64
        )
        target_rotation = quaternion_wxyz_to_matrix(target_quaternion)

        result = solve_dls_until_converged(
            model_context, q_initial, target_position, target_rotation, dls_config
        )
        if result.success:
            successes += 1
        print(
            f"{trial_index:6d} {waypoint_index:4d} {str(result.success):>8} {result.iterations:6d} "
            f"{result.position_error_m * 1000.0:12.6f} {result.orientation_error_deg:15.6f} "
            f"{str(result.failure_reason):>18}"
        )

    print("=" * 100)
    print(f"successes: {successes}/{len(cases)}")
    if successes == 0:
        print(
            "FAIL: pure DLS produced zero successes on real Dataset V5 waypoints. Do not trust "
            "any PPO result until the DLS/config/target-conversion path is audited."
        )
        return 1
    print("PASS: the DLS solver can converge on this robot/dataset pair independent of PPO.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
