"""MPDIK-PPO-DLS Point-IK evaluation CLI.

    python -m srpdik.cli.evaluate_mpdik --dataset-root <DATASET_ROOT> --split validation \
        --authorized-validation --mode mpdik_trained --model runs/mpdik/train_600k/models/final_model.zip \
        --output runs/mpdik/eval_point_ik

Four independent modes (prompt section 12), never mixed in one run:

- ``pure_dls``: full locked DLS solve from the sample's ``q_initial`` (baseline; uses
  ``solve_dls_until_converged``, never a training-time call).
- ``ppo_only``: the PPO policy's absolute-joint-target action repeated up to the step budget,
  with no DLS step at all (ablation).
- ``mpdik_untrained``: a random (unseeded-policy) action + one DLS update per step -- what MPDIK
  looks like before any training.
- ``mpdik_trained``: the trained policy driving the full MPDIK env.

Reports success at the paper threshold (0.1 mm / 0.001 deg) *and* the Dataset v2 coarse/
standard/strict tiers, broken down by difficulty. ``validation`` requires ``--authorized-validation``
and is never used to keep tuning after that; ``frozen_test`` is always refused by the split guard.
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
    "paper": {"position_m": 0.0001, "orientation_deg": 0.001},
    "coarse": {"position_m": 0.006, "orientation_deg": 5.0},
    "standard": {"position_m": 0.003, "orientation_deg": 2.0},
    "strict": {"position_m": 0.001, "orientation_deg": 1.0},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.evaluate_mpdik",
        description=f"Evaluate {METHOD_NAME} on the Dataset v2 Point-IK split.",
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
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N samples.")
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


def _evaluate_sample_pure_dls(model_context, dls_config, sample):
    from srpdik.dls.solver import solve_dls_until_converged
    from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix

    target_rotation = quaternion_wxyz_to_matrix(sample.target_quaternion_wxyz)
    start = time.perf_counter()
    result = solve_dls_until_converged(
        model_context, sample.q_initial, sample.target_position, target_rotation, dls_config
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "sample_id": sample.sample_id,
        "difficulty_id": sample.difficulty_id,
        "mpdik_steps": result.iterations,
        "position_error_m": result.position_error_m,
        "orientation_error_deg": result.orientation_error_deg,
        "timeout": (not result.success) and result.failure_reason == "max_iterations",
        "runtime_ms": elapsed_ms,
        **_classify(result.position_error_m, result.orientation_error_deg),
    }


def _evaluate_sample_env(model_context, config, sample, *, policy_fn, dataset_root):
    from srpdik.envs.mpdik_ppo_dls_env import MPDIKPointIKEnv

    env = MPDIKPointIKEnv(dataset_root, config=config, model_context=model_context)
    observation, info = env.reset(options={"sample_id": sample.sample_id})
    start = time.perf_counter()
    steps = 0
    terminated = truncated = False
    final_info = info
    while not (terminated or truncated):
        action = policy_fn(observation)
        observation, reward, terminated, truncated, final_info = env.step(action)
        steps += 1
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "sample_id": sample.sample_id,
        "difficulty_id": sample.difficulty_id,
        "mpdik_steps": steps,
        "position_error_m": final_info.get("DE_final", float("inf")),
        "orientation_error_deg": final_info.get("theta_deg_final", float("inf")),
        "timeout": bool(final_info.get("waypoint_failed", False)),
        "fatal": bool(final_info.get("fatal", False)),
        "dls_executed": bool(final_info.get("dls_executed", False)),
        "ppo_only_success": bool(final_info.get("ppo_only_success", False)),
        "runtime_ms": elapsed_ms,
        **_classify(
            final_info.get("DE_final", float("inf")), final_info.get("theta_deg_final", float("inf"))
        ),
    }


def _evaluate_sample_ppo_only(model_context, config, sample, *, policy_fn):
    from srpdik.features.mpdik_observation import MPDIKObservationConfig, build_mpdik_observation
    from srpdik.kinematics.forward_kinematics import forward_kinematics
    from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix
    from srpdik.policy.mpdik_action import map_action_to_joint_target
    from srpdik.policy.mpdik_reward import (
        distance_error,
        is_target_complete,
        orientation_error_from_rotations,
    )

    obs_config = MPDIKObservationConfig(
        distance_error_scale_m=config.observation.distance_error_scale_m,
        orientation_error_scale=config.observation.orientation_error_scale,
        max_target_step=config.observation.max_target_step,
    )
    target_rotation = quaternion_wxyz_to_matrix(sample.target_quaternion_wxyz)
    q = sample.q_initial.copy()
    previous_action = np.zeros(7)
    start = time.perf_counter()
    de = theta_deg = float("inf")
    steps = 0
    max_steps = config.reward.max_mpdik_steps_per_target
    for step in range(max_steps):
        fk = forward_kinematics(model_context, q)
        de = distance_error(sample.target_position, fk.position)
        oe, _theta_rad, theta_deg = orientation_error_from_rotations(target_rotation, fk.rotation_matrix)
        observation = build_mpdik_observation(
            model_context, q, previous_action,
            distance_error_m=de, orientation_error=oe, target_step=step,
            is_initial_state=(step == 0), config=obs_config,
        )
        steps = step + 1
        if is_target_complete(de, theta_deg):
            break
        action = policy_fn(observation)
        mapping = map_action_to_joint_target(model_context, action)
        q = mapping.q_target
        previous_action = mapping.bounded_action
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "sample_id": sample.sample_id,
        "difficulty_id": sample.difficulty_id,
        "mpdik_steps": steps,
        "position_error_m": de,
        "orientation_error_deg": theta_deg,
        "timeout": steps >= max_steps and not is_target_complete(de, theta_deg),
        "runtime_ms": elapsed_ms,
        **_classify(de, theta_deg),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.mode in ("ppo_only", "mpdik_trained") and args.model is None:
            raise SRPDIKError(f"--model is required for --mode {args.mode}")

        from srpdik.data.point_ik_dataset import PointIKDatasetV2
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
        dataset = PointIKDatasetV2(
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

    sample_ids = dataset.sample_ids()
    if args.limit:
        sample_ids = sample_ids[: args.limit]
    samples = [dataset.sample(sid) for sid in sample_ids]

    rng = np.random.default_rng(args.seed)
    policy_fn = None
    if args.mode in ("ppo_only", "mpdik_trained"):
        from srpdik.training.mpdik_ppo_factory import load_mpdik_ppo, predict_action

        model = load_mpdik_ppo(args.model, device="cpu")
        policy_fn = lambda obs: predict_action(model, obs, deterministic=True)  # noqa: E731
    elif args.mode == "mpdik_untrained":
        policy_fn = lambda obs: rng.uniform(-1.0, 1.0, size=7).astype(np.float32)  # noqa: E731

    results = []
    print(f"method:  {METHOD_NAME}  mode: {args.mode}  split: {dataset.split}  n_samples={len(samples)}")
    for sample in samples:
        if args.mode == "pure_dls":
            row = _evaluate_sample_pure_dls(model_context, dls_config, sample)
        elif args.mode == "ppo_only":
            row = _evaluate_sample_ppo_only(model_context, config, sample, policy_fn=policy_fn)
        else:
            row = _evaluate_sample_env(
                model_context, config, sample, policy_fn=policy_fn, dataset_root=args.dataset_root
            )
        results.append(row)

    args.output.mkdir(parents=True, exist_ok=True)
    import csv

    fieldnames = sorted({key for row in results for key in row})
    with open(args.output / "point_ik_results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    tier_names = list(_TIERS)
    summary = {
        "method": METHOD_NAME,
        "mode": args.mode,
        "split": dataset.split,
        "n_samples": len(results),
        "success_rate": {t: float(np.mean([r[t] for r in results])) if results else 0.0 for t in tier_names},
        "mpdik_steps": {
            "mean": float(np.mean([r["mpdik_steps"] for r in results])) if results else 0.0,
            "p50": float(np.percentile([r["mpdik_steps"] for r in results], 50)) if results else 0.0,
            "p95": float(np.percentile([r["mpdik_steps"] for r in results], 95)) if results else 0.0,
            "max": float(np.max([r["mpdik_steps"] for r in results])) if results else 0.0,
        },
        "timeout_rate": float(np.mean([r["timeout"] for r in results])) if results else 0.0,
        "runtime_ms": {
            "mean": float(np.mean([r["runtime_ms"] for r in results])) if results else 0.0,
            "p95": float(np.percentile([r["runtime_ms"] for r in results], 95)) if results else 0.0,
        },
        "by_difficulty": {},
    }
    for difficulty_id in sorted({r["difficulty_id"] for r in results}):
        subset = [r for r in results if r["difficulty_id"] == difficulty_id]
        summary["by_difficulty"][str(difficulty_id)] = {
            t: float(np.mean([r[t] for r in subset])) for t in tier_names
        }

    from srpdik.utils.json_io import dump_json

    dump_json(args.output / "point_ik_summary.json", summary)

    print(f"paper-threshold success_rate: {summary['success_rate']['paper']:.4f}")
    print(f"strict success_rate:          {summary['success_rate']['strict']:.4f}")
    print(f"timeout_rate:                 {summary['timeout_rate']:.4f}")
    print(f"results:                      {args.output / 'point_ik_results.csv'}")
    print(f"summary:                      {args.output / 'point_ik_summary.json'}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
