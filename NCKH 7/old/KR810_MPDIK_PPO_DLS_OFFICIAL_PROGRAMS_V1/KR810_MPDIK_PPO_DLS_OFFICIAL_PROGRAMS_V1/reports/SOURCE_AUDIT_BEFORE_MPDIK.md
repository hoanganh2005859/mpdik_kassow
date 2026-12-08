# Source Audit Before MPDIK Migration

Date: 2026-08-01
Auditor: automated source audit (per `PROMPT_CHUYEN_SRPPO_SANG_MPDIK_PPO_DLS.md`)
Git HEAD at audit time: `b46d3f70a8f61111adcb5a76b40214278169d00d` (branch `main`)
Backup snapshot: `backups/pre_mpdik_20260801T025954Z/` (copies of `srpdik/`, `configs/`, `tests/`,
`pyproject.toml`, `requirements.txt`, `README.md` as they stood before any MPDIK change).

## 1. Two required ZIPs — located and inspected

Both ZIPs named in the prompt exist under `evaluate_train/kaggle_inputs/`:

| ZIP | Path | Files | Notes |
|---|---|---|---|
| `SRPPO_DLS_EVALUATE_TRAIN_SOURCE_V1_1.zip` | `evaluate_train/kaggle_inputs/` | 111 | Also present, byte-identical when extracted, as `evaluate_train/source/` (already unpacked; 72 files under `srpdik/`, matches zip exactly — 0 diffs). |
| `KR810_DATASET_V2_TRAIN_EVAL.zip` | `evaluate_train/kaggle_inputs/` | 153 | Also present, already unpacked, as `evaluate_train/dataset_v2_kaggle/KR810_Dataset_v2_TrainEval/` (153 files, same tree). |

An older `SRPPO_DLS_EVALUATE_TRAIN_SOURCE.zip` (no `_V1_1` suffix) also exists in the same
folder; it was **not** used — the prompt names the `_V1_1` file explicitly.

## 2. Source root selection: live repo root chosen over the ZIP snapshot

Per prompt section 1 ("đối chiếu SOURCE_PACKAGE_MANIFEST.json, checksum và chọn bản đầy
đủ/mới nhất làm nền"), three candidate source trees were compared file-by-file (SHA-256):

- ZIP `SRPPO_DLS_EVALUATE_TRAIN_SOURCE_V1_1.zip` → `srpdik/`: **72 files**
- `evaluate_train/source/srpdik/` (pre-extracted copy of the same zip): **72 files, identical
  hashes to the zip — confirmed a clean, unmodified extraction**
- **`D:\data\hoang_anh\srpdik_kassow\srpdik\` (the live git repo root)**: **81 files**

Diff (live repo root vs. the ZIP):

- **9 files only in the live repo root** (added after the ZIP was cut): `cli/evaluate_dataset_v2_model.py`,
  `cli/sweep_log_std.py`, `cli/train_multiseed.py`, `evaluation/__init__.py`, `evaluation/artifact.py`,
  `evaluation/benchmark.py`, `evaluation/config.py`, `evaluation/engine.py`, `evaluation/gates.py`,
  `evaluation/metrics.py`, `evaluation/outputs.py`, `evaluation/report.py`, `evaluation/runner.py`,
  `evaluation/statistics.py`, `evaluation/success.py`, `training/exploration_sweep.py`, `training/multiseed.py`.
- **8 files only in the ZIP** (superseded/removed on the live branch): `cli/export_inference_bundle.py`,
  `cli/final_validation.py`, `cli/run_curriculum_pipeline.py`, `training/final_validation.py`,
  `training/model_selection.py`, `training/plots.py`, `training/trajectory_metadata.py`,
  `training/validation_ledger.py`.
- **11 files present in both but changed** (live repo root is newer): `constants.py`,
  `training/callbacks.py`, `training/config.py`, `training/curriculum.py`, `training/evaluation.py`,
  `training/logging_io.py`, `training/metrics.py`, `training/paired_evaluation.py`,
  `training/paired_evaluation_report.py`, `training/run_state.py`.

**Decision: the live git repo root (`D:\data\hoang_anh\srpdik_kassow\`) is the base for the
MPDIK work**, not the ZIP or `evaluate_train/source/`. It is both fuller and newer (matches
`git log`, most recent commit 2026-07-31, working tree has further uncommitted work from
2026-08-01 unrelated to this task — see §5). Nothing from the ZIP/`evaluate_train/source/` needed
to be pulled forward; the live tree is a strict superset for every file MPDIK touches (DLS
solver, kinematics, dataset loader, split guard, config loader).

The dataset root used is `evaluate_train/dataset_v2_kaggle/KR810_Dataset_v2_TrainEval/`
(structurally identical to the ZIP; `VERSION` = `2.0.0`, `DATASET_MANIFEST.json` present,
`tier1_point_ik/{development,validation}.npz`, `trials/{development,validation}.npz`,
`trajectories/{development,validation}/*.npz`, `trajectories/public_trajectory_manifest.csv`).

## 3. Dataset structure actually found (Dataset v2, schema `kr810-dataset-v2-trainval-schema-1.0.0`)

From `metadata/DATASET_SCHEMA.json`:

- `tier1_point_ik/{split}.npz` — **1200 samples/split**, keys: `content_hash`, `difficulty_id`,
  `initial_position`, `initial_quaternion_wxyz`, `initial_sigma_min`,
  `minimum_initial_limit_margin_normalized`, `orientation_distance_rad`, `position_distance_m`,
  `q_initial` (1200,7), `sample_id`, `source_seed`, `split_id`, `target_position` (1200,3),
  `target_quaternion_wxyz` (1200,4). **No `q_target_reference`/reconstruction fields present** —
  safe to read fully as public.
- `trials/{split}.npz` — 210 trials/split, keys as already consumed by
  `srpdik.data.dataset_v2.DatasetV2` (`q_initial`, `trajectory_id`, `difficulty`, …).
- `trajectories/{split}/{trajectory_id}.npz` — 400-waypoint pose sequences, keys
  `target_position`, `target_quaternion`, `waypoint_id`, plus public curvature/arclength metadata.
- `trajectories/public_trajectory_manifest.csv` — per-trajectory content hash manifest.

No frozen-test split is present in this ZIP (only `development`/`validation`), consistent with
the prompt's statement that this dataset excludes frozen-test.

## 4. Existing CLIs, configs, tests found in the live source (`srpdik/`)

**CLIs** (`srpdik/cli/`): `build_baseline_cache.py`, `evaluate_dataset_v2_model.py`,
`paired_eval.py`, `preflight.py`, `sweep_log_std.py`, `train.py`, `train_multiseed.py`,
`train_preflight.py`.

**Config files** (`configs/`): `action.json`, `base.json`, `curriculum.json`,
`dls_locked.json` (locked pure-DLS snapshot, immutable), `observation.json` (62-D schema),
`ppo_base.json` + several PPO variants (`ppo_dev_candidate.json`, `ppo_kaggle_locked.json`,
`ppo_smoke.json`, `ppo_sweep_base.json`), `reward.json` (paired SR-PPO reward),
`robot.json`, `safety.json` (two-layer safety filter), `smoke_env.json`, `train.json`,
`VALIDATION_PROTOCOL.json`, plus an `evaluation/` sub-directory (new Dataset-v2 evaluation
harness, unrelated to this task).

**Tests** (`tests/`, 22 files): `test_dls_regression.py` (the pinned bit-for-bit DLS regression
suite — **must keep passing unmodified**), `test_action_and_safety.py`, `test_observation.py`,
`test_reward.py`, `test_environment.py`, `test_baseline_cache.py`, `test_checkpoint.py`,
`test_normalization.py`, `test_sampler.py`, `test_curriculum.py`, `test_training_config.py`,
`test_ppo_policy.py`, `test_preflight_cli.py`, `test_train_cli.py`, `test_training_preflight.py`,
`test_dataset.py`, `test_candidate_selection.py`, `test_paired_evaluation.py`,
`test_action_diagnostics.py`, `test_exploration_sweep.py`, `test_kaggle_pipeline.py`,
`test_independence.py`.

**Core modules identified as the reusable foundation** (kept as-is, imported by the new MPDIK
code, never modified):

- `srpdik/dls/solver.py` — `dls_single_update` (one DLS step — this is the primitive MPDIK
  calls) and `solve_dls_until_converged` (full solve — kept only for pure-DLS baseline/eval).
- `srpdik/dls/locked_config.py`, `srpdik/dls/success_tiers.py` — locked snapshot loader,
  coarse/standard/strict tiers (6mm/5°, 3mm/2°, 1mm/1°) — reused verbatim for MPDIK evaluation.
- `srpdik/kinematics/*` — `model_loader.py` (`ModelContext`, KR810 MJCF), `forward_kinematics.py`,
  `jacobian.py`, `pose_error.py` (`position_error_norm`, `orientation_geodesic_angle`,
  world-frame SO(3) log convention), `rotation_utils.py` (`rotation_geodesic_angle` already
  implements the exact `arccos(clip((tr(R1ᵀR2)-1)/2,-1,1))` formula the paper's §6.2 needs),
  `joint_limit_utils.py` (`normalize_joint_vector` already implements the exact
  `2*(q-lo)/(hi-lo)-1` formula needed for the 18-D observation), `quaternion_utils.py`.
- `srpdik/data/dataset_v2.py` (`DatasetV2`, `TrialRecord`, `TrajectoryTargets` — trajectory/trial
  loader, reused unchanged for MPDIK trajectory tracking) and `srpdik/data/split_guard.py`
  (`assert_split_access_allowed` — fail-closed split guard, reused unchanged; `frozen_test` is
  always denied, `validation` requires explicit authorization, training mode is pinned to
  `development`).
- `srpdik/data/discovery.py` — dataset root validation/discovery, reused unchanged.
- `srpdik/utils/{checksum,json_io,seeding}.py`, `srpdik/paths.py`, `srpdik/exceptions.py` —
  generic infra, reused unchanged.

**SR-PPO-only components that MPDIK must NOT use** (kept in place, becoming legacy, not deleted):
`srpdik/envs/srppo_dls_env.py`, `srpdik/features/observation.py` (62-D schema),
`srpdik/policy/action_projection.py` (residual `beta_init`/`beta_track` mapping),
`srpdik/policy/safety_filter.py` (two-layer accept/fallback), `srpdik/policy/reward.py` (paired
SR-PPO reward with rescue/degradation/smoothness/margin/sigma terms), `srpdik/envs/recovery.py`
(kept as read reference for the recovery-policy pattern; MPDIK implements its own equivalent
scoped to its own env module rather than importing this one, since its `advance()` is typed
against `DLSResult`, not an MPDIK waypoint-cycle result), `srpdik/training/ppo_factory.py`
(hardcoded to the 62-D/7-D residual spaces via `assert_spaces`), `srpdik/training/config.py`
`PPOConfig`/`parse_ppo_block` (hardcoded `OBSERVATION_DIM=62` check), `srpdik/training/checkpoint.py`
(hardcoded 62-D manifest fields), `srpdik/training/env_factory.py`, `srpdik/training/trainer.py`,
`srpdik/constants.py` (`OBSERVATION_DIM=62`, `ACTION_DIM=7`, `METHOD_NAME="srpdik"`).

## 5. Plan: file disposition for the MPDIK change

- **Kept unchanged** (foundation, per §4 reuse list above).
- **New** (added, never overwriting an SR-PPO file): `srpdik/mpdik_constants.py`,
  `srpdik/mpdik_config.py`, `srpdik/data/point_ik_dataset.py`,
  `srpdik/features/mpdik_observation.py`, `srpdik/policy/mpdik_action.py`,
  `srpdik/policy/mpdik_reward.py`, `srpdik/envs/mpdik_ppo_dls_env.py`,
  `srpdik/training/mpdik_ppo_factory.py`, `srpdik/training/mpdik_trainer.py`,
  `srpdik/training/mpdik_checkpoint.py`, `srpdik/cli/train_mpdik.py`,
  `srpdik/cli/evaluate_mpdik.py`, `srpdik/cli/evaluate_mpdik_trajectory.py`, new
  `configs/mpdik_*.json`, new `tests/test_mpdik_*.py`, `scripts/windows/0*_*.bat`,
  `README_MPDIK_KR810.md`, `reports/*`.
- **Legacy, not deleted, no longer default**: everything under §4's "SR-PPO-only components" list.
  A short legacy notice is added to each file's module docstring and to `README.md`, and the
  MPDIK checkpoint loader explicitly refuses to load an SR-PPO 62-D/residual checkpoint (and
  vice versa) by checking `observation_dim`/`action_semantics`/`method` fields in the manifest.
- **Not touched at all**: `srpdik/dls/**`, `srpdik/kinematics/**`, `srpdik/data/dataset_v2.py`,
  `srpdik/data/split_guard.py`, `srpdik/data/discovery.py`, `assets/**`, `srpdik/evaluation/**`
  (unrelated in-flight Dataset-v2 evaluation work — out of scope for this task), and everything
  under `tests/test_dls_regression.py`'s dependency graph.

## 6. Note on unrelated in-flight work in the working tree

At audit time `git status` showed uncommitted changes unrelated to this task (notebook build
script, `configs/evaluation/`, `docs/H8_SEED11_*`, `srpdik/cli/evaluate_dataset_v2_model.py`,
`srpdik/evaluation/`) — this is a separate, already in-progress evaluation-harness effort. It was
left untouched; none of it is read or modified by the MPDIK work.
