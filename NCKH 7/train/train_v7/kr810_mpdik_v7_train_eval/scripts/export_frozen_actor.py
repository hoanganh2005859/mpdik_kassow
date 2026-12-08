#!/usr/bin/env python
"""Export a forward-only PPO actor bundle from an MPDIK V7 checkpoint (V6 prompt section 7).

Produces, under ``--output-dir``:

    <prefix>_state_dict.pt          actor-only weights (policy_net + action_net), no critic
    <prefix>_deterministic.ts       TorchScript module, PyTorch-only at load time
    actor_architecture.json
    observation_schema_20d.json
    action_mapping_absolute_seed7d.json
    inference_manifest.json
    model_checksums.sha256
    forward_parity_report.json
    robot.json, standard.json, dls_locked.json, mpdik_reward_v7.json   (copied verbatim)
    README_FORWARD_ONLY.md

``<prefix>`` defaults to ``best_actor``; pass ``--prefix smoke_actor`` for a smoke/non-official
export so the files are never named as if they were the official best-model release.

Parity (V6 prompt section 7.3) is checked against >= 100 finite observations built from the real
dataset before anything is written as "passing" -- ``max_abs_diff(SB3, frozen_actor) <= 1e-6`` and
``max_abs_diff(SB3, TorchScript) <= 1e-6``, every action finite and within ``[-1, 1]^7``. If parity
fails, the script exits non-zero and does **not** write ``inference_bundle.zip``.

``--build-inference-bundle`` additionally writes ``inference_bundle.zip`` (root ``best_model/``),
self-contained for forward-only actor + DLS inference without any training code. Only meaningful
for an official best-model export -- never pass it for a smoke export.
"""

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_frozen_actor.py",
        description="Export a forward-only PPO actor bundle (state_dict + TorchScript) from an "
                     "MPDIK V7 checkpoint, with a 100-observation parity check against SB3.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Checkpoint zip / manifest / directory.")
    parser.add_argument("--output-dir", required=True, help="Directory for the exported bundle.")
    parser.add_argument(
        "--dataset-path", default=None,
        help="Extracted KR810_Frozen630_MPDIK_Dataset_v5.0.0 directory or frozen_trials_630.npz. "
             "Default: the packaged data_trajectory/ location.",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument(
        "--prefix", default="best_actor",
        help="Filename prefix for the state_dict/TorchScript files. Default: best_actor. Use "
             "e.g. 'smoke_actor' for a non-official export.",
    )
    parser.add_argument(
        "--parity-observations", type=int, default=120,
        help="Number of real dataset observations used for the forward-parity check. Default: 120 (>= 100).",
    )
    parser.add_argument(
        "--build-inference-bundle", action="store_true",
        help="Also write inference_bundle.zip (root best_model/). Only for an official export.",
    )
    parser.add_argument(
        "--official", action="store_true",
        help="Mark this export's inference_manifest.json as an official (not smoke) export.",
    )
    return parser


def _gather_real_observations(dataset, model_context, obs_config, count: int) -> np.ndarray:
    """>= ``count`` finite 20-D observations built from real Dataset V5 (trial, waypoint) pairs,
    using each pair's own ``q_initial`` as ``current_q`` -- a legitimate, finite, real observation
    per V6 prompt section 7.3 (it need not come from a live rescue to be a real dataset observation).
    """
    from srpdik.features.mpdik_observation import build_mpdik_observation

    observations = []
    num_trials = int(dataset.num_trials)
    waypoints_per_trial = int(dataset.waypoints_per_trial)
    trial_index = 0
    waypoint_index = 0
    while len(observations) < count:
        q_initial = np.asarray(dataset.q_initial[trial_index], dtype=np.float64)
        target_position = np.asarray(
            dataset.target_position[trial_index][waypoint_index], dtype=np.float64
        )
        target_quaternion = np.asarray(
            dataset.target_quaternion_wxyz[trial_index][waypoint_index], dtype=np.float64
        )
        obs = build_mpdik_observation(
            model_context, q_initial, target_position, target_quaternion, config=obs_config
        )
        if np.all(np.isfinite(obs)):
            observations.append(obs)
        waypoint_index += 7  # spread across the trial instead of just 0..N-1 in lockstep
        if waypoint_index >= waypoints_per_trial:
            waypoint_index = 0
            trial_index = (trial_index + 1) % num_trials
        if trial_index == 0 and waypoint_index == 0 and len(observations) < count:
            # dataset exhausted the (trial, waypoint) sweep without enough finite observations
            break
    return np.stack(observations, axis=0)


def run_forward_parity_check(model, actor, scripted_actor, observations: np.ndarray) -> dict:
    import torch

    sb3_actions = []
    frozen_actions = []
    ts_actions = []
    for obs in observations:
        sb3_action, _ = model.predict(obs, deterministic=True)
        sb3_actions.append(np.asarray(sb3_action, dtype=np.float64))

        obs_tensor = torch.from_numpy(np.asarray(obs, dtype=np.float32))
        with torch.no_grad():
            frozen_actions.append(actor(obs_tensor).numpy().astype(np.float64))
            ts_actions.append(scripted_actor(obs_tensor).numpy().astype(np.float64))

    sb3_actions = np.stack(sb3_actions, axis=0)
    frozen_actions = np.stack(frozen_actions, axis=0)
    ts_actions = np.stack(ts_actions, axis=0)

    max_abs_diff_frozen = float(np.max(np.abs(sb3_actions - frozen_actions)))
    max_abs_diff_ts = float(np.max(np.abs(sb3_actions - ts_actions)))
    all_finite = bool(
        np.all(np.isfinite(sb3_actions)) and np.all(np.isfinite(frozen_actions))
        and np.all(np.isfinite(ts_actions))
    )
    in_bounds = bool(
        np.all(frozen_actions >= -1.0 - 1e-9) and np.all(frozen_actions <= 1.0 + 1e-9)
        and np.all(ts_actions >= -1.0 - 1e-9) and np.all(ts_actions <= 1.0 + 1e-9)
    )

    passed = (
        max_abs_diff_frozen <= 1e-6 and max_abs_diff_ts <= 1e-6 and all_finite and in_bounds
    )
    return {
        "num_observations": int(observations.shape[0]),
        "max_abs_diff_sb3_vs_frozen_actor": max_abs_diff_frozen,
        "max_abs_diff_sb3_vs_torchscript": max_abs_diff_ts,
        "all_actions_finite": all_finite,
        "all_actions_within_bounds": in_bounds,
        "tolerance": 1e-6,
        "passed": bool(passed),
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    import torch

    from srpdik.dls.locked_config import load_locked_dls_config, locked_config_hash
    from srpdik.kinematics.model_loader import load_model_context
    from srpdik.mpdik_config import load_mpdik_full_config
    from srpdik.mpdik_constants import (
        ACTION_HIGH, ACTION_LOW, DISTANCE_ERROR_THRESHOLD_M, MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,
        OBSERVATION_DIM, ORIENTATION_ERROR_THRESHOLD_DEG, REWARD_SCHEMA_VERSION,
    )
    from srpdik.features.mpdik_observation import OBSERVATION_FIELDS, MPDIKObservationConfig
    from srpdik.paths import config_path
    from srpdik.utils.checksum import sha256_file

    from kr810_mpdik.checkpoint import MPDIKCheckpointManifest, assert_mpdik_v7_compatible, resolve_checkpoint
    from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
    from kr810_mpdik.dataset_v5_loader import load_dataset_v5
    from kr810_mpdik.frozen_actor import build_frozen_actor_from_sb3, export_torchscript
    from kr810_mpdik.reporting import write_json

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_mpdik_full_config()
    config.assert_standard_consistency()
    model_context = load_model_context()
    load_locked_dls_config()
    dataset = load_dataset_v5(resolve_dataset_path(args.dataset_path))

    model_path, manifest_path = resolve_checkpoint(args.model)
    manifest = MPDIKCheckpointManifest.load(manifest_path)
    assert_mpdik_v7_compatible(
        manifest, config=config, dataset_npz_sha256=dataset.npz_sha256, model_path=model_path,
        require_ppo_config_match=False,
    )
    print(f"loaded + verified checkpoint: {model_path}")

    from srpdik.training.mpdik_ppo_factory import load_mpdik_ppo

    model = load_mpdik_ppo(model_path, env=None, device=args.device)

    actor = build_frozen_actor_from_sb3(model)
    print(f"built FrozenPPOActor: {actor.architecture_dict()}")

    state_dict_path = output_dir / f"{args.prefix}_state_dict.pt"
    torch.save(actor.state_dict(), state_dict_path)
    print(f"wrote {state_dict_path}")

    ts_path = output_dir / f"{args.prefix}_deterministic.ts"
    export_torchscript(actor, ts_path)
    print(f"wrote {ts_path}")

    # Reload both, in a way that never imports stable_baselines3, to prove the saved artifacts
    # are self-sufficient before running parity against them.
    from kr810_mpdik.frozen_actor import FrozenPPOActor

    reloaded_actor = FrozenPPOActor(
        observation_dim=actor.observation_dim, action_dim=actor.action_dim,
        hidden_layers=actor.hidden_layers, activation=actor.activation,
        action_low=actor.action_low, action_high=actor.action_high,
    )
    reloaded_actor.load_state_dict(torch.load(state_dict_path, map_location="cpu", weights_only=True))
    reloaded_actor.eval()
    scripted_actor = torch.jit.load(str(ts_path))
    scripted_actor.eval()

    architecture = actor.architecture_dict()
    write_json(output_dir / "actor_architecture.json", architecture)

    obs_config = MPDIKObservationConfig(
        position_error_scale_m=config.observation.position_error_scale_m,
        target_position_scale_m=config.observation.target_position_scale_m,
        orientation_error_scale_rad=config.observation.orientation_error_scale_rad,
        schema_version=config.observation.schema_version,
        config_hash=config.observation.config_hash,
    )
    observation_schema = {
        "observation_dim": OBSERVATION_DIM,
        "schema_version": config.observation.schema_version,
        "quaternion_order": "wxyz",
        "vecnormalize_used": False,
        "dataset_mean_std_used": False,
        "fields": [
            {"name": name, "slice": f"{start}:{stop}"} for name, start, stop in OBSERVATION_FIELDS
        ],
        "position_error_scale_m": config.observation.position_error_scale_m,
        "target_position_scale_m": config.observation.target_position_scale_m,
        "orientation_error_scale_rad": config.observation.orientation_error_scale_rad,
        "config_hash": config.observation.config_hash,
    }
    write_json(output_dir / "observation_schema_20d.json", observation_schema)

    action_mapping = {
        "action_dim": 7,
        "action_low": list(np.asarray(ACTION_LOW, dtype=float).tolist()) if hasattr(ACTION_LOW, "__len__") else float(ACTION_LOW),
        "action_high": list(np.asarray(ACTION_HIGH, dtype=float).tolist()) if hasattr(ACTION_HIGH, "__len__") else float(ACTION_HIGH),
        "mapping": "absolute_dls_seed",
        "mapping_formula": "q_seed_j = q_min_j + (a_j + 1) / 2 * (q_max_j - q_min_j), then clip to operational limits",
        "operational_lower_rad": np.asarray(model_context.operational_lower_rad, dtype=float).tolist(),
        "operational_upper_rad": np.asarray(model_context.operational_upper_rad, dtype=float).tolist(),
        "not_residual_not_delta_not_alpha_scaled": True,
        "note": "The action is an absolute DLS seed for one full solve_dls_until_converged call; "
                "it is never added to q_current, never a delta, and never alpha-scaled.",
    }
    write_json(output_dir / "action_mapping_absolute_seed7d.json", action_mapping)

    # --- forward parity (>= 100 real observations), computed before anything is declared valid --
    observations = _gather_real_observations(
        dataset, model_context, obs_config, max(100, int(args.parity_observations))
    )
    parity = run_forward_parity_check(model, reloaded_actor, scripted_actor, observations)
    write_json(output_dir / "forward_parity_report.json", parity)
    print(json.dumps(parity, indent=2, sort_keys=True))

    if not parity["passed"]:
        print("\nFORWARD PARITY FAILED -- refusing to write the inference bundle / official README.")
        return 1

    # --- config files copied verbatim, plus the locked hashes an inference bundle must verify ---
    for name in ("robot.json", "standard.json", "dls_locked.json", "mpdik_reward_v7.json"):
        shutil.copyfile(config_path(name), output_dir / name)

    dls_hash = locked_config_hash()
    robot_hash = sha256_file(config_path("robot.json"))
    ppo_hash = sha256_file(config_path("mpdik_ppo_v7.json"))
    training_hash = sha256_file(config_path("mpdik_training_v7.json"))
    reward_hash = sha256_file(config_path("mpdik_reward_v7.json"))
    standard_hash = sha256_file(config_path("standard.json"))

    from kr810_mpdik.frozen_actor import compute_algorithm_code_manifest_sha256

    code_manifest_hash = compute_algorithm_code_manifest_sha256()

    inference_manifest = {
        "package": "KR810-MPDIK-V7",
        "official_result": bool(args.official),
        "observation_dim": OBSERVATION_DIM,
        "observation_schema": config.observation.schema_version,
        "action_dim": 7,
        "action_mapping": "absolute_dls_seed",
        "reward_schema": REWARD_SCHEMA_VERSION,
        "max_attempts": MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,
        "position_threshold_m": DISTANCE_ERROR_THRESHOLD_M,
        "orientation_threshold_deg": ORIENTATION_ERROR_THRESHOLD_DEG,
        "dataset_sha256": dataset.npz_sha256,
        "dls_config_sha256": dls_hash,
        "robot_config_sha256": robot_hash,
        "ppo_config_sha256": ppo_hash,
        "training_config_sha256": training_hash,
        "reward_config_sha256": reward_hash,
        "standard_config_sha256": standard_hash,
        "code_manifest_sha256": code_manifest_hash,
        "seed": 11,
        "vecnormalize_used": False,
        "dataset_mean_std_used": False,
        "quaternion_order": "wxyz",
        "source_checkpoint_path": str(model_path),
        "source_checkpoint_sha256": manifest.model_sha256,
        "source_checkpoint_timestep": int(manifest.global_timestep),
        "actor_state_dict_filename": state_dict_path.name,
        "actor_torchscript_filename": ts_path.name,
        "forward_parity": parity,
    }
    write_json(output_dir / "inference_manifest.json", inference_manifest)

    # --- checksums of everything just written (excluding the checksum file itself) --------------
    checksum_lines = []
    for path in sorted(p for p in output_dir.rglob("*") if p.is_file() and p.name != "model_checksums.sha256"):
        checksum_lines.append(f"{sha256_file(path)}  {path.relative_to(output_dir).as_posix()}")
    (output_dir / "model_checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    readme = f"""# Forward-only inference -- {args.prefix}

This directory holds everything needed to run the trained PPO actor **forward only** (no
training code, no critic, no optimizer) plus the locked DLS solver, exactly reproducing the V7
DLS-first / PPO-rescue-on-failure trajectory algorithm.

## Files

- `{state_dict_path.name}` -- actor-only weights (`policy_net` + `action_net`). Load with
  `kr810_mpdik.frozen_actor.load_frozen_actor(this_directory)`.
- `{ts_path.name}` -- TorchScript module. Needs only PyTorch: `torch.jit.load("{ts_path.name}")`.
- `actor_architecture.json` -- the exact layer shapes/activation used above.
- `observation_schema_20d.json` -- field order and fixed physical scales (`vecnormalize_used:
  false`, `dataset_mean_std_used: false`).
- `action_mapping_absolute_seed7d.json` -- the absolute DLS-seed action mapping formula and the
  robot's own operational joint limits used by it.
- `inference_manifest.json` -- locked hashes (dataset/DLS/robot/PPO/training/reward/standard
  config + a code-manifest hash) that must all match before trusting this bundle for evaluation.
- `forward_parity_report.json` -- the >= 100-observation parity check against the source SB3
  checkpoint (`max_abs_diff <= 1e-6` for both the state_dict actor and the TorchScript actor).
- `robot.json`, `standard.json`, `dls_locked.json`, `mpdik_reward_v7.json` -- copied verbatim.
- `model_checksums.sha256` -- SHA-256 of every file in this directory.

## Forward-only usage

```python
from kr810_mpdik.frozen_actor import load_frozen_actor
import torch

actor = load_frozen_actor("{output_dir.as_posix()}")
observation_20d = torch.zeros(20)  # replace with a real observation
action_7d = actor(observation_20d)  # deterministic, clipped to [-1, 1]^7
```

or, TorchScript-only (no `kr810_mpdik` import needed):

```python
import torch
actor = torch.jit.load("{ts_path.as_posix()}")
action_7d = actor(torch.zeros(20))
```

Use `evaluate_frozen_actor.py` to run the full V7 DLS-first / PPO-rescue trajectory evaluation
with this actor instead of the SB3 checkpoint.
"""
    (output_dir / "README_FORWARD_ONLY.md").write_text(readme, encoding="utf-8")

    if args.build_inference_bundle:
        bundle_path = output_dir / "inference_bundle.zip"
        if bundle_path.is_file():
            bundle_path.unlink()
        with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(output_dir.rglob("*")):
                if path.is_file() and path.name != "inference_bundle.zip":
                    zf.write(path, f"best_model/{path.relative_to(output_dir).as_posix()}")
        print(f"wrote {bundle_path}")

    print("\nFORWARD PARITY PASSED. Bundle written to:", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
