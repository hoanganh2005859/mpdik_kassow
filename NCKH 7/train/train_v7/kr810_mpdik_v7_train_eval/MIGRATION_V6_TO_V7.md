# MIGRATION_V6_TO_V7.md

V7 is a **reward-only** revision of `kr810_mpdik_v6`. This document lists, exhaustively, what
changed and what did not.

## Identity

| field | V6 | V7 |
| --- | --- | --- |
| `package_name` | `kr810_mpdik_v6` | `kr810_mpdik_v7` |
| `package_version` | `6.0.0` | `7.0.0` |
| `method` | `KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D` | `KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D` |
| `method_version` | `6.0.0-mpdik-v6-dls-first-rescue-20d` | `7.0.0-mpdik-v7-reward-only-20d` |
| `reward_schema_version` | `kr810_mpdik_v6_paper_tcr_tpr_reward_v1.0.0` | `kr810_mpdik_v7_bounded_normalized_reward_v1.0.0` |
| `observation_schema_version` | `kr810_mpdik_v6_target_aware_20d` | `kr810_mpdik_v6_target_aware_20d` (**unchanged value** -- observation did not change) |
| `action_schema_version` | `mpdik-v6-absolute-seed7d-v1.0.0` | `mpdik-v6-absolute-seed7d-v1.0.0` (**unchanged value** -- action did not change) |
| checkpoint `manifest_version` | `mpdik-checkpoint-v6.0.0` | `mpdik-checkpoint-v7.0.0` |

## The reward: old vs. new

| | V6 | V7 |
| --- | --- | --- |
| formula | `TCR + TPR` | `TCR_bounded + TPR_normalized + r_attempt + r_continuity` |
| error basis | raw meters/degrees combined into `EF = DE*(1+OE)+OE` | normalized: `ep = DE/0.0001`, `eo = theta_deg/0.1` |
| success term | `3.0 + (ET - EF) * 1e6` (unbounded) | `5.0 + 2.0 * (1 - clip(E, 0, 1))`, bounded to `[5.0, 7.0]` |
| orientation weight | `0.425` (position weighted `1.0`) | `1.0` (equal to position) |
| proximity anchor | fixed `MDE=0.85` m / `MOE=2.0` at every rescue start | `min(error at q_waypoint_start, error of the failed baseline)`, computed per waypoint |
| per-attempt cost | `-0.003` folded into `TCR` when not done | `-0.003` as its own term `r_attempt`, `0.0` on success |
| continuity term | none | `r_continuity = -0.2 * continuity_metric`, bounded `[-0.2, 0]` |
| late-attempt penalty | none | none (`use_late_penalty: false`, explicit) |
| RMSE in reward | never | never (`use_rmse_in_reward: false`, explicit) |
| timeout override | `-3.0` at `attempt_index >= 1000` and not done | unchanged: `-3.0` at `attempt_index >= 1000` and not done |

See `REWARD_V7.md` for why each of these changed.

## Files changed from V6

- `srpdik/mpdik_constants.py` -- `METHOD_NAME`/`METHOD_VERSION`/`REWARD_SCHEMA_VERSION` updated;
  V6's reward constants (`DEFAULT_INCOMPLETE_TCR`, `SUCCESS_BASE=3.0`, `SUCCESS_SCALE`,
  `REGRESSION_DAMPING` value kept but repurposed, `ORIENTATION_WEIGHT`, `PROXIMITY_DIVISOR`,
  `INITIAL_MDE_M`, `INITIAL_MOE`) replaced by V7's own (`SUCCESS_BASE=5.0`,
  `SUCCESS_PRECISION_BONUS`, `POSITION_PROGRESS_WEIGHT`, `ORIENTATION_PROGRESS_WEIGHT`,
  `PROGRESS_CLIP`, `INCOMPLETE_ATTEMPT_PENALTY`, `CONTINUITY_WEIGHT`, `CONTINUITY_CLIP`).
  Everything else (dataset/DLS/observation/action/PPO constants) unchanged in name and value.
- `srpdik/policy/mpdik_reward.py` -- fully rewritten (V7 formula); old function names
  (`error_final`, `orientation_error_from_theta_rad`, `orientation_error_from_rotations`,
  `target_proximity_reward`, `task_completion_reward` with the old signature, `update_minima`,
  `new_target_minima`) removed and replaced with the V7 equivalents documented in `REWARD_V7.md`.
- `srpdik/policy/__init__.py` -- exports updated to match the rewritten reward module.
- `srpdik/mpdik_config.py` -- `TRAINING_CONFIG_FILENAME`/`REWARD_CONFIG_FILENAME`/
  `PPO_CONFIG_FILENAME` point at the `_v7.json` files; `MPDIKRewardConfig` and
  `load_mpdik_reward_config` rewritten for the V7 reward schema (rejects any V6-only key at the
  top level).
- `srpdik/envs/mpdik_ppo_dls_env.py` -- `_RescueState.mde`/`.moe` renamed to `.best_ep`/`.best_eo`
  and now seeded in `_init_rescue` from `q_waypoint_start` + the failed baseline's own errors
  (never a fixed constant); every `compute_mpdik_reward` call site updated to the V7 signature
  (`q_eval`, `q_waypoint_start`, `joint_lower`, `joint_upper` added). `pose_errors_of` now returns
  `(DE, theta_deg)` -- the `OE` cosine-distance value is no longer used anywhere and was dropped.
  The rescue pipeline itself (baseline-first, discard-on-failure, one-attempt-one-solve,
  1000-attempt cap, candidate pool) is untouched.
- `kr810_mpdik/checkpoint.py` -- `PACKAGE_NAME`/`PACKAGE_VERSION`/`CHECKPOINT_MANIFEST_VERSION`
  updated; `assert_mpdik_v6_compatible` renamed to `assert_mpdik_v7_compatible` (same checks, same
  fail-closed behavior -- it now also refuses a V6 checkpoint via the `method_version`/
  `reward_schema_version`/`package_name` mismatch).
- `kr810_mpdik/train.py`, `kr810_mpdik/evaluate.py` -- package identity strings updated to V7;
  reward-anchor initialization mirrors the env's; console trajectory-progress logging added
  (`_TrainingLogCallback` trajectory lines, `EvalProgressLogger`) -- purely additive, read-only
  observers over the same records, never changing the scheduler, rollout, or any metric.
- `kr810_mpdik/checkpoint_evaluator.py`, `kr810_mpdik/model_selection.py`,
  `kr810_mpdik/artifact_packaging.py` -- package identity strings / artifact filename updated to
  V7. Ranking logic, selection logic, and artifact contents unchanged.
- `kr810_mpdik/reporting.py` -- two small shared helpers added
  (`format_duration_hhmmss`, `format_clock_hhmmss`) for the new console logging; every existing
  report-writing function (CSV/JSON schema, RMSE computation, checksum manifest) unchanged.
- `train_mpdik.py`, `evaluate_mpdik.py` -- `--trajectory-log-every` added to both;
  `--waypoint-log` added to `evaluate_mpdik.py`; CLI descriptions updated to V7. Every other flag
  (dataset path, output, timesteps, checkpoint interval, device, resume, trials, waypoints, smoke)
  unchanged in name and meaning.
- `scripts/preflight_v7.py` (new, replaces `scripts/preflight_v6.py`) -- extended with checks for
  the V7 reward schema, action_dim, PPO config, dataset SHA-256, and V6-checkpoint rejection, on
  top of every V6 preflight check.
- `scripts/export_frozen_actor.py`, `scripts/sequential_dls_baseline_census.py` -- package
  identity strings updated to V7; forward-only export/baseline-census logic unchanged (neither
  reads the reward).
- `evaluate_frozen_actor.py`, `kr810_mpdik/__init__.py` -- identity strings updated to V7.
- `configs/mpdik_reward_v7.json` (new, replaces `mpdik_reward_v6.json`) -- the V7 reward schema;
  every V6-only key (`success_scale`, `orientation_weight`, `proximity_divisor`, `initial_mde`,
  `initial_moe`, `incomplete_tcr`) removed from the runtime schema (recorded only under
  `_deprecated_v6_keys_not_used_at_runtime` for backward audit).
- `configs/mpdik_training_v7.json`, `configs/mpdik_ppo_v7.json` (new filenames, replacing the
  `_v6.json` files) -- **identical values** to V6's, only the `method` field and filename changed.
- `ALGORITHM_V7.md`, `REWARD_V7.md`, `MIGRATION_V6_TO_V7.md`, `IMPLEMENTATION_REPORT_V7.md` (new).
- `README.md` -- rewritten for V7 identity, the new reward, and the new console logging.
- `requirements.txt` -- header comment updated; **no dependency added or removed**.
- `tests/` (new) -- full pytest suite for the V7 reward and the unchanged algorithm invariants
  (V6's `kr810_mpdik_v6` distribution has its own `tests/`, not shipped in the `_train_eval`
  compact distribution; V7's compact distribution ships its own).
- `MANIFEST.json`, `CHECKSUMS.sha256` -- regenerated for the V7 package contents.

## Files unchanged from V6 (byte-identical or behavior-identical)

- `assets/` (KR810 MJCF + meshes)
- `configs/robot.json`, `configs/standard.json`, `configs/dls_locked.json`,
  `configs/dataset_path.json`
- `data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0/` (byte-identical dataset, same SHA-256)
- `srpdik/dls/` (`solver.py`, `locked_config.py`, `standard_success.py`) -- math, adaptive
  damping, stagnation window, failure reasons: untouched
- `srpdik/kinematics/` (forward kinematics, Jacobian, pose error, quaternions, rotations, joint
  limits, model loader, singularity metrics, adaptive damping)
- `srpdik/features/mpdik_observation.py` -- the 20-D observation, byte/semantic-identical
- `srpdik/policy/mpdik_action.py` -- the absolute-DLS-seed action mapping, unchanged formula
- `srpdik/mpdik_candidate_ranking.py` -- the rescue candidate ranking key, unchanged formula
- `srpdik/mpdik_error_metrics.py` -- kept only for the DLS solver's own internal best-iterate
  tracking, as in V6; not read by the reward or the candidate pool in either version
- `kr810_mpdik/dataset_path_resolver.py`, `kr810_mpdik/dataset_v5_loader.py`,
  `kr810_mpdik/deterministic_trial_scheduler.py`, `kr810_mpdik/trajectory_coordinator.py`,
  `kr810_mpdik/checkpoint_callback.py`, `kr810_mpdik/frozen_actor.py`, `kr810_mpdik/ranking.py`,
  `kr810_mpdik/smoke_guard.py`
- `srpdik/training/mpdik_ppo_factory.py`
- `OBSERVATION_20D.md`
- `scripts/point_ik_dls_diagnostic.py`, `scripts/verify_forward_parity.py`

## Invariants explicitly NOT changed (V7 spec constraint list)

Dataset (630 trials, 200 waypoints/trial, trial order, `q_initial`), the MuJoCo KR810 model, the
DLS solver and its adaptive damping/stagnation logic, `dls_max_iterations = 300`, the position
threshold (`0.0001 m`) and orientation threshold (`0.1 deg`), the `AND`-of-both success condition,
the 20-D observation (content and field order), the 7-D absolute-seed action and its joint-limit
mapping, the PPO architecture (`[512, 512]`, `tanh`) and every PPO hyperparameter
(`n_envs=4`, `n_steps=512`, `batch_size=1024`, `n_epochs=3`, `gamma=0.99`, `gae_lambda=0.99`,
`clip_range=0.3`, `ent_coef=0.001`, `learning_rate=0.0002`, `seed=11`), the deterministic
fixed-partition scheduler (`158/158/157/157`), the DLS-first baseline / PPO-only-after-baseline-
failure pipeline, the maximum of 1000 PPO rescue attempts, one PPO attempt == one absolute seed +
one full DLS solve, stopping at the first successful rescue attempt, the rescue candidate ranking,
the failure-propagation policy, and `q_best_finite_failure`. **No failure-propagation gate was
added.**

## Checkpoint compatibility

**A V6 checkpoint cannot be resumed by a V7 run, and a V7 checkpoint cannot be resumed by a V6
run.** `kr810_mpdik.checkpoint.assert_mpdik_v7_compatible` refuses a V6-shaped manifest outright
(mismatched `package_name`, `manifest_version`, `method_version`, and `reward_schema_version` --
see `tests/test_checkpoint_compat_v7.py`). **V7 always trains from scratch by default.** There is
no automatic V6-to-V7 weight migration or partial-resume path; this is intentional, since a policy
trained under V6's reward has no defined relationship to V7's reward scale.

## Dataset and algorithm

Unchanged. Dataset V5's SHA-256 is identical between V6 and V7 (same files, byte-for-byte).
