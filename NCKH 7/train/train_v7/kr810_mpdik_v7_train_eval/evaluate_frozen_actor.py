#!/usr/bin/env python
"""CLI: evaluate a forward-only KR810-MPDIK-V7 actor bundle on Dataset V5 (V6 prompt section 8).

Runs the exact same V6 DLS-first / PPO-rescue-on-failure trajectory algorithm as
``evaluate_mpdik.py``, but the "PPO" side is a frozen forward-only actor loaded from an
``export_frozen_actor.py`` bundle (TorchScript by default, or the actor-only state_dict) instead
of a live ``stable_baselines3.PPO`` checkpoint:

    1. load the real dataset;
    2. load the robot/DLS/config (the same locked stack ``evaluate_mpdik.py`` uses);
    3. load ``<prefix>_deterministic.ts`` (default) or ``<prefix>_state_dict.pt`` from
       ``--model-dir``, after verifying the bundle's own ``inference_manifest.json`` locked
       hashes (dataset/DLS/robot/PPO/training/reward/standard config + code-manifest) against
       this run's own resolved config and dataset;
    4. in ``--actor-mode torchscript`` (the default), ``stable_baselines3`` is never imported at
       all, anywhere in this process -- checked at the end of ``main()``;
    5. never calls ``.learn()`` or touches an optimizer;
    6. DLS baseline first; the frozen actor only runs a forward pass when the baseline fails;
       action -> absolute DLS seed -> one full ``solve_dls_until_converged``; up to 1000
       attempts; reward is computed for logging only (it never influences which action is taken,
       since the actor is frozen); one ``q_selected`` per waypoint; sequential propagation across
       all 200 waypoints of a trial, never a rollback;
    7. writes the same report set ``evaluate_mpdik.py`` writes, plus
       ``attempts_histogram.csv``, ``source_counts.json`` and ``evaluation_manifest.json``.

    python evaluate_frozen_actor.py \\
        --model-dir models/best_model \\
        --dataset-path data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0 \\
        --output-dir outputs/frozen_actor_eval

Subset flags (``--trials``/``--waypoints``) are smoke-only, exactly like ``evaluate_mpdik.py``.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np


def _index_list(spec, limit):
    if spec is None:
        return None
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, stop = part.split("-", 1)
            out.extend(range(int(start), int(stop) + 1))
        else:
            out.append(int(part))
    for value in out:
        if not (0 <= value < limit):
            raise SystemExit(f"index {value} out of range [0, {limit})")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate_frozen_actor.py",
        description="Evaluate a forward-only KR810-MPDIK-V7 actor bundle (TorchScript or "
                     "actor-only state_dict) with the full DLS-first/PPO-rescue method.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-dir", required=True,
        help="Directory produced by scripts/export_frozen_actor.py (holds inference_manifest.json, "
             "*_deterministic.ts / *_state_dict.pt, actor_architecture.json, ...).",
    )
    parser.add_argument(
        "--dataset-path", default=None,
        help="Extracted KR810_Frozen630_MPDIK_Dataset_v5.0.0 directory or frozen_trials_630.npz. "
             "Default: the packaged data_trajectory/ location.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for the evaluation reports.")
    parser.add_argument(
        "--actor-mode", default="torchscript", choices=["torchscript", "state_dict"],
        help="Load the TorchScript module (default, PyTorch-only) or the raw state_dict "
             "(needs kr810_mpdik.frozen_actor, still no stable_baselines3).",
    )
    parser.add_argument("--trials", default=None,
                        help="Smoke only: subset of trials, e.g. '0,315,629'. Default: all 630.")
    parser.add_argument("--waypoints", default=None,
                        help="Smoke only: subset of waypoints, e.g. '0-4'. Default: all 200.")
    parser.add_argument("--smoke", action="store_true",
                        help="Mark the run as a smoke evaluation in the manifest.")
    parser.add_argument(
        "--skip-hash-verification", action="store_true",
        help="Skip verifying inference_manifest.json's locked hashes against this run's own "
             "config/dataset. Only for debugging a deliberately-mismatched bundle.",
    )
    return parser


class _FrozenActorPredictor:
    """Adapts a loaded frozen actor (TorchScript module or ``FrozenPPOActor``) to the same
    ``.predict(observation, deterministic=True) -> (action, state)`` interface
    ``kr810_mpdik.evaluate.resolve_waypoint`` calls on an SB3 model -- so the exact same
    rescue-attempt/candidate-ranking/reward code path runs for both evaluators (V6 prompt section
    8/12: training and evaluation, and now forward-only evaluation, share one algorithm).
    """

    def __init__(self, actor) -> None:
        self._actor = actor

    def predict(self, observation, deterministic: bool = True):
        import torch

        del deterministic  # the frozen actor has no stochastic mode; it is always deterministic
        with torch.no_grad():
            obs_tensor = torch.from_numpy(np.asarray(observation, dtype=np.float32))
            action_tensor = self._actor(obs_tensor)
        return action_tensor.numpy().astype(np.float64), None


def _verify_inference_manifest_hashes(model_dir: Path, *, dataset, config, skip: bool) -> dict:
    from srpdik.dls.locked_config import locked_config_hash
    from srpdik.paths import config_path
    from srpdik.utils.checksum import sha256_file
    from kr810_mpdik.frozen_actor import compute_algorithm_code_manifest_sha256

    manifest_path = model_dir / "inference_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"inference_manifest.json not found under {model_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("observation_dim") != 20 or manifest.get("action_dim") != 7:
        raise ValueError(
            "inference bundle schema mismatch: expected observation_dim=20, action_dim=7; got "
            f"observation_dim={manifest.get('observation_dim')}, action_dim={manifest.get('action_dim')} "
            "-- a V5 (28-D) or V3 (18-D) forward-only bundle must never be evaluated as V6."
        )

    if skip:
        return manifest

    checks = {
        "dataset_sha256": dataset.npz_sha256,
        "dls_config_sha256": locked_config_hash(),
        "robot_config_sha256": sha256_file(config_path("robot.json")),
        "training_config_sha256": sha256_file(config_path("mpdik_training_v7.json")),
        "reward_config_sha256": sha256_file(config_path("mpdik_reward_v7.json")),
        "standard_config_sha256": sha256_file(config_path("standard.json")),
        "code_manifest_sha256": compute_algorithm_code_manifest_sha256(),
    }
    mismatches = []
    for key, expected in checks.items():
        actual = manifest.get(key)
        if actual != expected:
            mismatches.append(f"{key}: bundle={actual!r} != resolved={expected!r}")
    if mismatches:
        raise ValueError(
            "inference bundle hash verification failed (V6 prompt section 14):\n  "
            + "\n  ".join(mismatches)
        )
    return manifest


def evaluate_frozen_actor(
    model_dir,
    *,
    output_dir=None,
    dataset_path=None,
    actor_mode: str = "torchscript",
    trials=None,
    waypoints=None,
    smoke: bool = False,
    skip_hash_verification: bool = False,
) -> dict:
    from srpdik.dls.locked_config import load_locked_dls_config
    from srpdik.kinematics.model_loader import load_model_context
    from srpdik.mpdik_config import load_mpdik_full_config

    from kr810_mpdik.checkpoint import MPDIK_STEP_PIPELINE, MPDIK_STEP_SEMANTICS, PACKAGE_NAME, PACKAGE_VERSION
    from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
    from kr810_mpdik.dataset_v5_loader import load_dataset_v5
    from kr810_mpdik.evaluate import (
        build_overall_metrics,
        evaluate_checkpoint_records,
        load_source_trajectory_mapping,
    )
    from kr810_mpdik.reporting import (
        TRAJECTORY_SOLUTIONS_NPZ_FILENAME,
        utc_now,
        write_csv,
        write_evaluation_reports,
        write_json,
        write_trajectory_solutions_npz,
    )
    from kr810_mpdik.smoke_guard import assert_subset_requires_smoke, evaluation_scope_fields

    assert_subset_requires_smoke(trials, waypoints, smoke=smoke)
    scope_fields = evaluation_scope_fields(trials, waypoints, smoke=smoke)

    model_dir = Path(model_dir)
    config = load_mpdik_full_config()
    config.assert_standard_consistency()
    dataset = load_dataset_v5(resolve_dataset_path(dataset_path))
    trajectory_map = load_source_trajectory_mapping(dataset.dataset_directory)
    model_context = load_model_context()
    dls_config = load_locked_dls_config()

    inference_manifest = _verify_inference_manifest_hashes(
        model_dir, dataset=dataset, config=config, skip=skip_hash_verification
    )

    if actor_mode == "torchscript":
        import torch

        ts_candidates = sorted(model_dir.glob("*_deterministic.ts"))
        if not ts_candidates:
            raise FileNotFoundError(f"no *_deterministic.ts file found under {model_dir}")
        actor = torch.jit.load(str(ts_candidates[0]))
        actor.eval()
        actor_source = str(ts_candidates[0])
    else:
        from kr810_mpdik.frozen_actor import load_frozen_actor

        actor = load_frozen_actor(model_dir)
        actor_source = str(model_dir)

    predictor = _FrozenActorPredictor(actor)

    started_perf = __import__("time").time()
    records = evaluate_checkpoint_records(
        predictor, dataset, config, trials=trials, waypoints=waypoints, deterministic=True,
        model_context=model_context, dls_config=dls_config, trajectory_map=trajectory_map,
    )
    runtime_seconds = __import__("time").time() - started_perf

    waypoints_per_trial = int(config.environment.waypoints_per_trial)
    waypoints_expected = waypoints_per_trial if waypoints is None else len(list(waypoints))
    metrics = build_overall_metrics(
        records, waypoints_per_trial=waypoints_expected, evaluation_runtime_seconds=runtime_seconds,
        trajectory_map=trajectory_map,
    )
    metrics.update({
        "actor_mode": actor_mode, "actor_source": actor_source, **scope_fields,
    })

    evaluation_manifest = {
        "package": PACKAGE_NAME,
        "package_version": PACKAGE_VERSION,
        "method": "KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D-FORWARD-ONLY",
        "mpdik_step_semantics": MPDIK_STEP_SEMANTICS,
        "mpdik_step_pipeline": list(MPDIK_STEP_PIPELINE),
        "evaluation_runs_full_mpdik": True,
        "forward_only": True,
        "actor_mode": actor_mode,
        "actor_source": actor_source,
        "stable_baselines3_used": False,
        "dls_solver": "locked DLS solver (configs/dls_locked.json), parameters unchanged from V1-V5",
        "smoke": bool(smoke),
        **scope_fields,
        "trials_requested": len(list(trials)) if trials is not None else int(config.environment.num_trials),
        "waypoints_per_trial_requested": waypoints_expected,
        "num_trials_in_dataset": int(config.environment.num_trials),
        "waypoints_per_trial_in_dataset": waypoints_per_trial,
        "max_ppo_attempts_per_failed_waypoint": int(config.environment.max_ppo_attempts_per_failed_waypoint),
        "quaternion_convention": config.environment.quaternion_convention,
        "standard_name": config.standard["name"],
        "standard_position_threshold_m": config.standard["position_threshold_m"],
        "standard_orientation_threshold_deg": config.standard["orientation_threshold_deg"],
        "comparison_operator": "<=",
        "success_requires_both": True,
        "inference_manifest": inference_manifest,
        **dataset.as_dict(),
        "generated_utc": utc_now(),
    }

    result = {"records": records, "metrics": metrics, "manifest": evaluation_manifest, "reports": {}}
    if output_dir is None:
        return result

    output_dir = Path(output_dir)
    reports = write_evaluation_reports(
        output_dir, records, waypoints_per_trial=waypoints_expected, metrics=metrics,
        manifest=evaluation_manifest, trajectory_map=trajectory_map,
    )

    # --- section-8-specific extras: attempts_histogram.csv, source_counts.json ------------------
    attempts_used = [int(r.get("ppo_attempts_used", 0)) for r in records]
    histogram: dict = {}
    for count in attempts_used:
        bucket = (
            "0" if count == 0 else
            "1-10" if count <= 10 else
            "11-50" if count <= 50 else
            "51-100" if count <= 100 else
            "101-300" if count <= 300 else
            "301-999" if count < 1000 else
            "1000"
        )
        histogram[bucket] = histogram.get(bucket, 0) + 1
    histogram_rows = [{"attempts_bucket": bucket, "waypoint_count": n} for bucket, n in sorted(histogram.items())]
    reports["attempts_histogram.csv"] = str(
        write_csv(output_dir / "attempts_histogram.csv", ["attempts_bucket", "waypoint_count"], histogram_rows)
    )

    source_counts: dict = {}
    for r in records:
        source = str(r.get("waypoint_source", "unknown"))
        source_counts[source] = source_counts.get(source, 0) + 1
    reports["source_counts.json"] = str(write_json(output_dir / "source_counts.json", source_counts))

    reports["evaluation_manifest.json"] = str(
        write_json(output_dir / "evaluation_manifest.json", evaluation_manifest)
    )

    # trajectory_summary_<N>.csv (V6 prompt section 8's own name for the per-trial summary)
    from kr810_mpdik.reporting import summarize_trials

    trial_rows = summarize_trials(records, waypoints_expected, trajectory_map)
    trajectory_summary_name = f"trajectory_summary_{len(trial_rows)}.csv"
    reports[trajectory_summary_name] = str(
        write_csv(
            output_dir / trajectory_summary_name,
            list(trial_rows[0].keys()) if trial_rows else [],
            trial_rows,
        )
    )

    if trials is None and waypoints is None:
        npz_path = write_trajectory_solutions_npz(
            output_dir / TRAJECTORY_SOLUTIONS_NPZ_FILENAME, records,
            num_trials=int(config.environment.num_trials), waypoints_per_trial=waypoints_per_trial,
        )
        reports[TRAJECTORY_SOLUTIONS_NPZ_FILENAME] = str(npz_path)

    result["reports"] = reports
    return result


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    trials = _index_list(args.trials, 630)
    waypoints = _index_list(args.waypoints, 200)

    result = evaluate_frozen_actor(
        args.model_dir,
        output_dir=args.output_dir,
        dataset_path=args.dataset_path,
        actor_mode=args.actor_mode,
        trials=trials,
        waypoints=waypoints,
        smoke=args.smoke,
        skip_hash_verification=args.skip_hash_verification,
    )

    if args.actor_mode == "torchscript" and "stable_baselines3" in sys.modules:
        raise RuntimeError(
            "stable_baselines3 was imported during a --actor-mode torchscript evaluation -- this "
            "must never happen (V6 prompt section 8 item 4)."
        )

    print(json.dumps(result["metrics"], indent=2, sort_keys=True, ensure_ascii=False))
    print("\nreports:")
    for name, path in result["reports"].items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
