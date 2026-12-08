"""MPDIK-PPO-DLS trajectory-tracking evaluation CLI.

    python -m srpdik.cli.evaluate_mpdik_trajectory --dataset-root <DATASET_ROOT> \
        --split validation --authorized-validation --mode mpdik_trained \
        --model runs/mpdik/train_600k/models/final_model.zip --output runs/mpdik/eval_trajectory

Runs every trial's trajectory warm-start (each waypoint continues from the previous waypoint's
final state, exactly ``srpdik.envs.mpdik_ppo_dls_env.MPDIKTrajectoryEnv``'s reset-once,
step-per-cycle contract) and reports Tier 2-4 pose-error statistics plus MPDIK-specific cycle
metrics (prompt section 9.2 / 12). ``pure_dls`` mode runs the full locked-DLS warm-start chain
(``solve_dls_until_converged`` once per waypoint) as the paired comparison baseline -- this is
evaluation-only, never used to shape MPDIK's training reward.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from srpdik.exceptions import SRPDIKError
from srpdik.mpdik_constants import KNOWN_EVAL_MODES, METHOD_NAME

EXIT_OK = 0
EXIT_REFUSED = 2

_TIERS = {
    "coarse": {"position_m": 0.006, "orientation_deg": 5.0},
    "standard": {"position_m": 0.003, "orientation_deg": 2.0},
    "strict": {"position_m": 0.001, "orientation_deg": 1.0},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.evaluate_mpdik_trajectory",
        description=f"Evaluate {METHOD_NAME} on Dataset v2 trajectory tracking (warm-start).",
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", default="development", choices=["development", "validation"])
    parser.add_argument("--authorized-validation", action="store_true")
    parser.add_argument("--mode", required=True, choices=sorted(KNOWN_EVAL_MODES))
    parser.add_argument("--model", type=Path, default=None, help="Required for mpdik_trained.")
    parser.add_argument("--config", default="mpdik_ppo_paper.json")
    parser.add_argument("--observation-config", default="mpdik_observation_18d.json")
    parser.add_argument("--action-config", default="mpdik_action_absolute.json")
    parser.add_argument("--reward-config", default="mpdik_reward_paper.json")
    parser.add_argument("--env-config", default="mpdik_env.json")
    parser.add_argument("--trial-limit", type=int, default=None, help="Evaluate only the first N trials.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _classify(position_error_m: float, theta_deg: float) -> dict:
    return {
        name: bool(
            np.isfinite(position_error_m)
            and np.isfinite(theta_deg)
            and position_error_m <= tier["position_m"]
            and theta_deg <= tier["orientation_deg"]
        )
        for name, tier in _TIERS.items()
    }


def _run_pure_dls_trial(model_context, dls_config, dataset, trial_id):
    from srpdik.dls.solver import solve_dls_until_converged

    trial = dataset.trial(trial_id)
    targets = dataset.trajectory(trial.trajectory_id)
    q = trial.q_initial.copy()
    rows = []
    for waypoint_index in range(targets.num_waypoints):
        target_position, target_rotation = targets.target(waypoint_index)
        start = time.perf_counter()
        result = solve_dls_until_converged(model_context, q, target_position, target_rotation, dls_config)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        q = result.q_solution if np.all(np.isfinite(result.q_solution)) else q
        rows.append(
            {
                "trial_id": trial_id,
                "waypoint": waypoint_index,
                "position_error_m": result.position_error_m,
                "orientation_error_deg": result.orientation_error_deg,
                "mpdik_cycles": result.iterations,
                "timeout": result.failure_reason == "max_iterations",
                "dls_executed": True,
                "ppo_only_success": False,
                "runtime_ms": elapsed_ms,
                **_classify(result.position_error_m, result.orientation_error_deg),
            }
        )
    return rows


def _run_env_trial(model_context, config, dataset_root, trial_id, *, policy_fn):
    from srpdik.envs.mpdik_ppo_dls_env import MPDIKTrajectoryEnv

    env = MPDIKTrajectoryEnv(dataset_root, config=config, model_context=model_context)
    observation, info = env.reset(options={"trial_id": trial_id, "start_waypoint": 0})
    rows = []
    cycles_this_waypoint = 0
    dls_needed = False
    ppo_only_ok_seen = False
    terminated = truncated = False
    while not (terminated or truncated):
        start = time.perf_counter()
        action = policy_fn(observation)
        observation, reward, terminated, truncated, step_info = env.step(action)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        cycles_this_waypoint += 1
        if step_info.get("dls_executed"):
            dls_needed = True
        if step_info.get("ppo_only_success"):
            ppo_only_ok_seen = True

        if step_info.get("waypoint_completed") or step_info.get("waypoint_failed") or truncated:
            rows.append(
                {
                    "trial_id": trial_id,
                    "waypoint": step_info.get("current_waypoint"),
                    "position_error_m": step_info.get("DE_final", float("inf")),
                    "orientation_error_deg": step_info.get("theta_deg_final", float("inf")),
                    "mpdik_cycles": cycles_this_waypoint,
                    "timeout": bool(step_info.get("waypoint_failed", False)),
                    "dls_executed": dls_needed,
                    "ppo_only_success": ppo_only_ok_seen,
                    "runtime_ms": elapsed_ms,
                    **_classify(
                        step_info.get("DE_final", float("inf")), step_info.get("theta_deg_final", float("inf"))
                    ),
                }
            )
            cycles_this_waypoint = 0
            dls_needed = False
            ppo_only_ok_seen = False
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.mode in ("ppo_only", "mpdik_trained") and args.model is None:
            raise SRPDIKError(f"--model is required for --mode {args.mode}")

        from srpdik.data.dataset_v2 import DatasetV2
        from srpdik.dls.locked_config import load_locked_dls_config
        from srpdik.kinematics.model_loader import load_model_context
        from srpdik.mpdik_config import load_mpdik_full_config

        config = load_mpdik_full_config(
            observation_path=args.observation_config,
            action_path=args.action_config,
            reward_path=args.reward_config,
            env_path=args.env_config,
            ppo_path=args.config,
        )
        dataset = DatasetV2(
            args.dataset_root,
            split=args.split,
            training_mode=(args.split == "development"),
            validation_authorized=args.authorized_validation,
        )
        model_context = load_model_context()
        dls_config = load_locked_dls_config()
    except SRPDIKError as exc:
        print(f"[REFUSED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    trial_ids = dataset.trial_ids()
    if args.trial_limit:
        trial_ids = trial_ids[: args.trial_limit]

    rng = np.random.default_rng(args.seed)
    policy_fn = None
    if args.mode in ("ppo_only", "mpdik_trained"):
        from srpdik.training.mpdik_ppo_factory import load_mpdik_ppo, predict_action

        model = load_mpdik_ppo(args.model, device="cpu")
        policy_fn = lambda obs: predict_action(model, obs, deterministic=True)  # noqa: E731
    elif args.mode == "mpdik_untrained":
        policy_fn = lambda obs: rng.uniform(-1.0, 1.0, size=7).astype(np.float32)  # noqa: E731

    print(f"method: {METHOD_NAME}  mode: {args.mode}  split: {dataset.split}  n_trials={len(trial_ids)}")
    all_rows = []
    for trial_id in trial_ids:
        if args.mode == "pure_dls":
            all_rows.extend(_run_pure_dls_trial(model_context, dls_config, dataset, trial_id))
        else:
            all_rows.extend(
                _run_env_trial(model_context, config, args.dataset_root, trial_id, policy_fn=policy_fn)
            )

    args.output.mkdir(parents=True, exist_ok=True)
    import csv

    fieldnames = sorted({key for row in all_rows for key in row})
    with open(args.output / "trajectory_waypoint_results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    pos_errors = [r["position_error_m"] for r in all_rows if np.isfinite(r["position_error_m"])]
    ori_errors = [r["orientation_error_deg"] for r in all_rows if np.isfinite(r["orientation_error_deg"])]
    cycles = [r["mpdik_cycles"] for r in all_rows]

    def _stats(values):
        if not values:
            return {"rmse": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "rmse": float(np.sqrt(np.mean(arr ** 2))),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }

    summary = {
        "method": METHOD_NAME,
        "mode": args.mode,
        "split": dataset.split,
        "n_trials": len(trial_ids),
        "n_waypoints": len(all_rows),
        "position_error_m": _stats(pos_errors),
        "orientation_error_deg": _stats(ori_errors),
        "waypoint_success_rate": {
            t: float(np.mean([r[t] for r in all_rows])) if all_rows else 0.0 for t in _TIERS
        },
        "mpdik_cycles_per_target": {
            "mean": float(np.mean(cycles)) if cycles else 0.0,
            "median": float(np.median(cycles)) if cycles else 0.0,
            "p95": float(np.percentile(cycles, 95)) if cycles else 0.0,
            "max": float(np.max(cycles)) if cycles else 0.0,
        },
        "fraction_success_after_ppo_only": (
            float(np.mean([r["ppo_only_success"] for r in all_rows])) if all_rows else 0.0
        ),
        "fraction_requiring_dls_step": (
            float(np.mean([r["dls_executed"] for r in all_rows])) if all_rows else 0.0
        ),
        "target_timeout_rate": float(np.mean([r["timeout"] for r in all_rows])) if all_rows else 0.0,
        "runtime_ms": {
            "mean": float(np.mean([r["runtime_ms"] for r in all_rows])) if all_rows else 0.0,
            "p95": float(np.percentile([r["runtime_ms"] for r in all_rows], 95)) if all_rows else 0.0,
        },
    }

    from srpdik.utils.json_io import dump_json

    dump_json(args.output / "trajectory_summary.json", summary)

    print(f"standard waypoint success_rate: {summary['waypoint_success_rate']['standard']:.4f}")
    print(f"strict waypoint success_rate:   {summary['waypoint_success_rate']['strict']:.4f}")
    print(f"target_timeout_rate:            {summary['target_timeout_rate']:.4f}")
    print(f"results:                        {args.output / 'trajectory_waypoint_results.csv'}")
    print(f"summary:                        {args.output / 'trajectory_summary.json'}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
