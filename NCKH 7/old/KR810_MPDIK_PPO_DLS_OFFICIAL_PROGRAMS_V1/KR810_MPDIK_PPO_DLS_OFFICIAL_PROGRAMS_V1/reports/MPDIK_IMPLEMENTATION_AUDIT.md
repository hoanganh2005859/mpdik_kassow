# MPDIK-PPO-DLS Implementation Audit

Companion to `reports/SOURCE_AUDIT_BEFORE_MPDIK.md` (pre-change state) and
`reports/PAPER_COMPATIBILITY_NOTES.md` (paper ambiguity decisions). This report is the
post-change record of what was actually built, where, and why it does not disturb the locked DLS
math or the legacy SR-PPO-DLS method.

## 1. Files added (all new; nothing below overwrites an SR-PPO-DLS file)

```
srpdik/mpdik_constants.py                    locked MPDIK constants (method name/version, dims,
                                              schema versions, paper thresholds/scales)
srpdik/mpdik_config.py                       fail-closed loader/validator for every mpdik_*.json
srpdik/data/point_ik_dataset.py              tier1_point_ik/{split}.npz public loader
srpdik/features/mpdik_observation.py         locked 18-D observation builder
srpdik/policy/mpdik_action.py                absolute joint-target action mapping
srpdik/policy/mpdik_reward.py                paper reward: Reward = TCR + TPR
srpdik/envs/mpdik_ppo_dls_env.py             run_mpdik_cycle + MPDIKPointIKEnv + MPDIKTrajectoryEnv
srpdik/training/mpdik_ppo_factory.py         SB3 PPO construction, pinned to 18-D/7-D spaces
srpdik/training/mpdik_trainer.py             vec-env assembly + training loop + checkpoint write
srpdik/training/mpdik_checkpoint.py          checkpoint manifest + resume guard (refuses legacy)
srpdik/cli/train_mpdik.py                    training CLI
srpdik/cli/evaluate_mpdik.py                 Point-IK evaluation CLI (4 modes)
srpdik/cli/evaluate_mpdik_trajectory.py      trajectory-tracking evaluation CLI (4 modes)
configs/mpdik_observation_18d.json
configs/mpdik_action_absolute.json
configs/mpdik_reward_paper.json
configs/mpdik_env.json
configs/mpdik_ppo_paper.json
configs/mpdik_train_600k.json
tests/test_mpdik_action_absolute.py
tests/test_mpdik_observation_18d.py
tests/test_mpdik_reward_paper.py
tests/test_mpdik_step_order.py
tests/test_mpdik_point_ik_env.py
tests/test_mpdik_trajectory_env.py
tests/test_mpdik_flag_semantics.py
tests/test_mpdik_checkpoint_compatibility.py
tests/test_mpdik_config.py
scripts/windows/_env.bat                     shared project-root/python/dataset-root resolution
scripts/windows/01_preflight_mpdik.bat
scripts/windows/02_train_mpdik_600k.bat
scripts/windows/03_evaluate_point_ik_validation.bat
scripts/windows/04_evaluate_trajectory_validation.bat
scripts/windows/05_export_official_package.bat
scripts/build_mpdik_package.py               official ZIP/manifest/checksum builder
verify_source_package.py                     post-extraction verifier (new, package root)
README_MPDIK_KR810.md
reports/SOURCE_AUDIT_BEFORE_MPDIK.md
reports/MPDIK_IMPLEMENTATION_AUDIT.md         (this file)
reports/PAPER_COMPATIBILITY_NOTES.md
reports/TEST_RESULTS_MPDIK.md
reports/PACKAGE_CONTENTS_MPDIK.md
```

## 2. Files touched: none

No existing file under `srpdik/`, `configs/`, or `tests/` was edited. `srpdik.constants`
(`OBSERVATION_DIM=62`, `ACTION_DIM=7`, `METHOD_NAME="srpdik"`) is untouched;
`srpdik.mpdik_constants` is a parallel, non-overlapping module (`METHOD_NAME="MPDIK-PPO-DLS"`,
`OBSERVATION_DIM=18`). Nothing in the new code imports `srpdik.config`, `srpdik.features.observation`,
`srpdik.policy.action_projection`, `srpdik.policy.safety_filter`, `srpdik.policy.reward`,
`srpdik.envs.srppo_dls_env`, `srpdik.envs.recovery`, `srpdik.training.ppo_factory`,
`srpdik.training.config.PPOConfig`, or `srpdik.training.checkpoint` -- the two methods share only
the foundation layer (kinematics, DLS solver, dataset loaders, split guard, seeding, JSON/checksum
utilities), never each other's method-specific code.

## 3. Reused, unmodified foundation

- `srpdik.dls.solver.dls_single_update` -- called exactly once per MPDIK cycle when the PPO-only
  state has not already reached the target; never modified, never wrapped, never re-implemented.
- `srpdik.dls.solver.solve_dls_until_converged` -- used only for (a) trajectory tracking-window
  burn-in from a trial's true `q_initial` (never inside a training step) and (b) the `pure_dls`
  evaluation mode. `tests/test_mpdik_step_order.py::test_solve_dls_until_converged_is_never_called_inside_one_cycle`
  monkeypatches it to fail the test if it is ever called from `run_mpdik_cycle`.
- `srpdik.dls.locked_config`, `srpdik.dls.success_tiers` -- the locked snapshot and
  coarse/standard/strict tiers, read as-is.
- `srpdik.kinematics.*` -- `ModelContext`/`load_model_context`, `forward_kinematics`,
  `geometric_jacobian_world` (used only inside `dls_single_update`, never directly by MPDIK
  observation/reward code), `orientation_geodesic_angle`/`position_error_norm`
  (`srpdik.kinematics.pose_error`), `rotation_geodesic_angle` (`srpdik.kinematics.rotation_utils`
  -- already implements the paper's clamped-trace `arccos` formula exactly), and
  `normalize_joint_vector` (`srpdik.kinematics.joint_limit_utils` -- already implements the
  paper's `2*(q-lo)/(hi-lo)-1` formula exactly, so the 18-D observation's joint-angle field calls
  it directly rather than re-deriving the same arithmetic).
- `srpdik.data.dataset_v2.DatasetV2`/`TrialRecord`/`TrajectoryTargets` -- trajectory/trial loader,
  reused unchanged by `MPDIKTrajectoryEnv`.
- `srpdik.data.split_guard.assert_split_access_allowed` -- reused unchanged by both
  `PointIKDatasetV2` and `DatasetV2`; `frozen_test` is always denied and `validation` always
  requires `validation_authorized=True`, regardless of which method is asking.
- `srpdik.data.discovery.validate_dataset_root` -- reused unchanged.
- `srpdik.utils.{checksum,json_io,seeding}`, `srpdik.paths`, `srpdik.exceptions` -- reused
  unchanged; MPDIK-specific errors subclass the existing `SRPDIKError` hierarchy rather than
  introducing a parallel one.

## 4. Invariants checked and preserved

- **Locked DLS math**: `tests/test_dls_regression.py` (11 cases, bit-for-bit against the recorded
  `mpdik_kassow` fixture) passes unmodified alongside the full new suite -- see
  `reports/TEST_RESULTS_MPDIK.md`.
- **No protected data as observation/action/reward/target**: `PointIKDatasetV2` applies the same
  forbidden-field-substring screen as `DatasetV2` (`srpdik.mpdik_constants.FORBIDDEN_FIELD_SUBSTRINGS`,
  mirroring `srpdik.constants.FORBIDDEN_FIELD_SUBSTRINGS`); neither the Point-IK nor the trajectory
  env reads a `q_reference`/`q_target_reference` field at any point, and the 18-D observation
  schema has no slice for target pose, Jacobian, sigma, margins, or a DLS probe (asserted directly
  in `tests/test_mpdik_observation_18d.py::test_no_forbidden_fields_present`).
- **`frozen_test` never used for anything**: refused by `assert_split_access_allowed` before any
  path is built, for both dataset loaders; the Dataset v2 package used
  (`KR810_Dataset_v2_TrainEval`) does not even contain a `frozen_test` split.
- **Legacy SR-PPO-DLS not deleted, not default**: every legacy module remains importable
  (`verify_source_package.py::package_imports` checks both method's modules import cleanly in the
  same interpreter); MPDIK's checkpoint manifest schema and CLI entry points are entirely new
  names (`train_mpdik`/`evaluate_mpdik`/`evaluate_mpdik_trajectory`), so nothing about running
  MPDIK changes what `python -m srpdik.cli.train` (the legacy CLI) does.
- **Auditability**: every MPDIK config carries a `method: "MPDIK-PPO-DLS"` marker the loader
  checks before reading anything else (`srpdik.mpdik_config._check_method`), every config and the
  composed run both produce a stable SHA-256 hash, and every checkpoint's manifest binds method,
  observation schema/dim, action semantics, reward schema, PPO config hash, environment config
  hash, dataset fingerprint/version, and split -- a resume that disagrees on any of those is
  refused with a specific, itemized error (`srpdik.training.mpdik_checkpoint.assert_mpdik_resumable`).
