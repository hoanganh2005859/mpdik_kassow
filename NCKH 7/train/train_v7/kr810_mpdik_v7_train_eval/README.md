# kr810_mpdik_v7 (train/eval compact distribution)

This is the **tinned-down train/eval/forward-only-export runtime** built from `kr810_mpdik_v6` as a
**reward-only revision**: `tests/`, `scripts/preflight_v7.py`, `ALGORITHM_V7.md`, `REWARD_V7.md`,
and `MIGRATION_V6_TO_V7.md` are new; every other retained file keeps V6's role
(training/evaluation/checkpoint/forward-inference/configuration/dataset/robot-runtime/preflight).

**KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D** (full name: **DLS-First Multi-Attempt
PPO-Seeded Full-DLS Rescue, 20-D Target-Aware Observation, Reward-Only Revision of V6**) for the
**Kassow KR810** 7-DOF arm on **Dataset V5** (`KR810_Frozen630_MPDIK_Dataset_v5.0.0`): 630
trial-runs x 200 ordered waypoints.

V7 keeps V6's DLS-first, multi-attempt PPO-seeded rescue pipeline **byte/semantic-identical** --
**every waypoint always runs a full DLS baseline solve first; PPO is only ever consulted after that
baseline fails**, proposing an absolute joint seed for one full-DLS rescue attempt at a time (up to
1000 attempts), stopping the instant one succeeds -- and changes exactly **one** thing:

- **Reward**: V6's unbounded paper `TCR + TPR` formula (fixed `MDE=0.85`/`MOE=2.0` anchor,
  `success_scale=1e6`, `orientation_weight=0.425`) is replaced by a **bounded, normalized**
  `TCR_bounded + TPR_normalized + r_attempt + r_continuity` formula: errors normalized by the same
  0.1 mm / 0.1 deg completion thresholds, success bounded to `[5.0, 7.0]`, position/orientation
  weighted equally, the TPR anchor seeded from the actual pre-rescue state (not a fixed constant),
  and a new bounded continuity term. See `REWARD_V7.md` for the full rationale and
  `MIGRATION_V6_TO_V7.md` for the exact file-by-file diff from V6.

The observation (20-D), the action (7-D absolute DLS seed), the DLS solver, the rescue candidate
ranking, the PPO hyperparameters, and the failure-propagation policy are **all unchanged from V6**,
in both formula and value. A rescue's first observation is built from the waypoint's own starting
seed (`q_waypoint_start`); after each finite rescue failure, `q_current` is updated to that
attempt's own `result.q_solution` to build the next observation. Each individual DLS solve itself
starts from the absolute seed PPO just produced for that attempt -- never from `q_waypoint_start`
and never from the failed baseline's own joint result, which is discarded outright. See
`ALGORITHM_V7.md` for the full specification and `OBSERVATION_20D.md` for the observation layout
(unchanged from V6).

This distribution is training-ready: code, configs, robot assets, and the validated Dataset V5 are
bundled. The default command uses the dataset under `data_trajectory/`; `--dataset-path` remains
available only as an explicit override. **V7 always trains from scratch** by default and refuses to
`--resume` a V6 (or older) checkpoint, because the reward schema differs -- see section 10.

---

## 1. What the method is

One episode = one Dataset V5 trial-run (200 waypoints). PPO only ever sees a **rescue attempt** as
an environment step -- baseline-success waypoints are resolved and recorded internally, never as a
PPO transition:

```
q_seed = q_initial
Q = []

for each waypoint k:
    q_waypoint_start = q_seed.copy()
    baseline = solve_dls_until_converged(q_seed=q_waypoint_start, target=T[k], max_iterations=300)
    if baseline succeeds:
        q_selected = baseline.q_solution         # PPO is NEVER called; no PPO timestep consumed
    else:
        # baseline failed -> discarded outright; rescue's first observation uses q_waypoint_start
        q_current = q_waypoint_start.copy()
        best_ep, best_eo = initial_best_errors(q_waypoint_start, baseline)   # V7 reward anchor only
        best_candidate = None
        for attempt in 1..1000:
            observation (20-D, target-aware -- no previous action, no attempt progress)
              -> PPO-Clip action (7-D, [-1, 1])
              -> absolute action-to-seed mapping (same affine formula as V1-V6)
              -> q_seed_ppo
              -> solve_dls_until_converged(q_seed_ppo, target)   -- one FULL solve, <= 300 iterations
              -> V7 bounded/normalized reward (TCR_bounded + TPR_normalized + r_attempt + r_continuity)
            if this attempt succeeds:
                q_selected = result.q_solution; STOP (no search for a "better" seed)
                break
            elif result finite:
                q_current = result.q_solution     # this attempt's OWN result, not just "if better"
                best_candidate updated if this attempt's final q_solution ranks better
            # else (non-finite): q_current unchanged; reward from q_current's own errors
        else:
            q_selected = best_candidate.q if best_candidate is not None else q_waypoint_start
    Q.append(q_selected)
    q_seed = q_selected

assert Q.shape == (200, 7)
```

* a waypoint's mandatory baseline is never skipped, never scored by PPO, and its own joint result
  is discarded outright on failure -- it never becomes a candidate and never propagates (its own
  errors DO seed the V7 reward's TPR anchor, but that is a reward-only detail; see `REWARD_V7.md`);
* exactly one PPO action and one full DLS solve per rescue *attempt* -- there is no per-attempt
  cycle budget and `srpdik.dls.solver.dls_single_update` is never called from the environment;
* **only the PPO actor and critic are trained.** The DLS solver's parameters are locked in
  `configs/dls_locked.json` and are never optimized;
* it is never PPO-only, never a residual seed, never an alpha-scaled search step, never
  ground-truth-labeled, and rescue never keeps searching after its first success;
* a waypoint appends exactly **one** selected 7-D solution -- never the internal DLS iterations,
  never a rejected rescue attempt, never more than one row per waypoint;
* there is no rollback to an earlier waypoint and no reset to `q_initial` mid-trial;
* no failure-propagation gate is added in V7 -- the unresolved-waypoint candidate propagation
  policy is byte-identical to V6's, so any behavioral difference between V6 and V7 can only come
  from the reward.

### The single success standard

```
position_error_m      <= 0.0001    (0.1 mm)
orientation_error_deg <= 0.1
```

Both must hold, both compared with `<=`. It is defined once in `configs/standard.json` and used
identically for the DLS baseline, every rescue attempt, waypoint success, trial completion,
checkpoint evaluation and best-model evaluation. **No CLI can change it.** Unchanged from V6.

A trial is a complete trajectory run only at **200/200** successful waypoints; every trial still
runs to all 200 waypoints even when some stay unresolved, as long as trajectory state stays finite.

---

## 2. Dataset V5 location

The validated dataset is already included at:

```
kr810_mpdik_v7/
└── data_trajectory/
    └── KR810_Frozen630_MPDIK_Dataset_v5.0.0/
        ├── frozen_trials_630.npz
        ├── MANIFEST.json
        ├── CHECKSUMS.sha256
        ├── README.md
        └── audit/source_mapping.csv
```

Do not rename or modify `frozen_trials_630.npz`. This dataset is a **fixed training and
evaluation task set** used for controlled DLS-vs-MPDIK comparison -- it is never described as
held-out, unseen, or a generalization test anywhere in this package. It is byte-identical to V6's
copy (same SHA-256); V7 does not regenerate, resample, or reorder it. Its own directory name keeps
the `v5.0.0` dataset-build tag; that tag names the frozen dataset, not the MPDIK method version.

### How the dataset is chosen

The **path is the only selector** (unchanged from V1-V6):

1. `--dataset-path <path>` if given -- either the extracted dataset directory or the npz file;
2. otherwise `<PACKAGE_ROOT>/data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0/frozen_trials_630.npz`.

Every run validates the dataset before PPO is constructed: exact shapes and dtypes, `trial_index
== 0..629`, no NaN/Inf, quaternion norm error `<= 1e-8`. Quaternions are `wxyz` and used exactly
as stored. `allow_pickle=False` always.

---

## 3. Commands

### Preflight (always run this first; no training)

```bash
python scripts/preflight_v7.py
```

Loads the real dataset (and verifies its SHA-256), verifies the 20-D observation shape/layout and
the 7-D action, verifies the V7 reward config schema, finds a real baseline-success and
baseline-failure waypoint, runs several rescue attempts with fixed (not trained) PPO-shaped actions
through the production `execute_rescue_attempt`/reward machinery, prints the full V7 reward
breakdown per attempt (and asserts every term stays finite), verifies the exact attempt-count
timeout (and the literal runtime `max_ppo_attempts == 1000`) with a test double, confirms a trial's
output can be stored as `(200, 7)`, and confirms a V6-shaped checkpoint manifest is refused. Exits
non-zero on any failed check.

### Train (dataset in `data_trajectory/`)

```bash
python train_mpdik.py \
  --dataset-path data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0 \
  --output KR810_MPDIK_V7_TRAINING \
  --device cpu
```

`--total-timesteps` defaults to `400000` (actual `401408`, because SB3 finishes the
2048-transition rollout it started) -- kept at V6's default so a V6-vs-V7 comparison isolates the
reward's effect only. One PPO timestep is one rescue attempt on a waypoint whose DLS baseline
already failed -- never a whole waypoint. `--smoke` shrinks only the timestep budget (never a
research result); it never accepts a trial/waypoint subset flag. `--trajectory-log-every N` prints
one compact console line every N completed 200-waypoint trajectories (default 1); see section 11.

### Resume (V7 checkpoints only)

```bash
python train_mpdik.py \
  --output KR810_MPDIK_V7_TRAINING \
  --resume KR810_MPDIK_V7_TRAINING/checkpoints/checkpoint_0204800_steps.zip \
  --device cpu
```

A V6 (or older) checkpoint passed to `--resume` is rejected with an explicit reward-schema-mismatch
error -- **V7 always trains a new model from scratch by default**, exactly because its reward
schema differs from every earlier version's.

### Select the best model (official: full 630x200, no `--smoke`)

```bash
python select_best_mpdik.py --training-output KR810_MPDIK_V7_TRAINING
```

Publishes `models/best_model.zip` + `official_best_model.json` -- only ever from a full-dataset,
non-smoke selection. A `--smoke` or subset selection publishes `models/smoke_model/` instead and
never touches those two official files. Ranking criteria are unchanged from V6 (section 10).

### Final evaluation

```bash
python evaluate_mpdik.py \
  --checkpoint KR810_MPDIK_V7_TRAINING/models/best_model.zip \
  --output KR810_MPDIK_V7_TRAINING/best_model_evaluation \
  --waypoint-log failures --trajectory-log-every 1
```

`--waypoint-log` is `none` / `failures` (default) / `all`; a per-trial summary line always prints
regardless of this setting. See section 11.

### Export a forward-only actor (state_dict + TorchScript) and check parity

```bash
python scripts/export_frozen_actor.py \
  --model KR810_MPDIK_V7_TRAINING/models/best_model.zip \
  --output-dir KR810_MPDIK_V7_TRAINING/models/best_model \
  --prefix best_actor --build-inference-bundle --official
```

Writes `best_actor_state_dict.pt`, `best_actor_deterministic.ts`, `actor_architecture.json`,
`observation_schema_20d.json`, `action_mapping_absolute_seed7d.json`, `inference_manifest.json`,
`forward_parity_report.json` (>= 100 real observations, `max_abs_diff <= 1e-6` vs. SB3), and
`inference_bundle.zip` (root `best_model/`) -- refuses to proceed if parity fails. Unaffected by
the reward change (forward-only export never reads the reward).

### Forward-only evaluation (no `stable_baselines3` import in `--actor-mode torchscript`)

```bash
python evaluate_frozen_actor.py \
  --model-dir KR810_MPDIK_V7_TRAINING/models/best_model \
  --dataset-path data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0 \
  --output-dir outputs/frozen_actor_eval
```

### Whole pipeline (train -> select -> evaluate -> package)

```bash
python run_train_select_evaluate.py \
  --output KR810_MPDIK_V7_TRAINING \
  --total-timesteps 400000 \
  --checkpoint-interval-timesteps 51200 \
  --device cpu
```

### Other diagnostics (no training, PPO never used)

```bash
python scripts/point_ik_dls_diagnostic.py                    # point-IK DLS-only, 10 real waypoints
python scripts/sequential_dls_baseline_census.py --smoke      # sequential baseline (PPO off); drop --smoke for the full 630x200
```

---

## 4. Observation -- 20-D, target-aware, no rescue context (unchanged from V6)

| slice | field |
| --- | --- |
| 0:7 | `normalized_current_q` |
| 7:10 | `signed_position_error_world` |
| 10:13 | `signed_orientation_error_world` |
| 13:16 | `normalized_target_position` |
| 16:20 | `canonical_target_quaternion_wxyz` |

`current_q` is `q_waypoint_start` at a rescue's first attempt, and thereafter each finite rescue
attempt's own final `q_solution` (never a `q_best_iterate`, never only the best-so-far candidate).
There is **no** `previous_ppo_action` field and **no** `attempt_progress` field. Full formulas and
rationale in `OBSERVATION_20D.md`. Fixed physical scales only (0.85 m position, pi rad orientation)
-- never dataset mean/std, and never the same scale the V7 reward normalizes by (the reward
normalizes by the 0.1 mm / 0.1 deg completion thresholds instead).

## 5. Action -- absolute DLS seed (unchanged mapping)

```
q_seed_j = q_min_j + (a_j + 1) / 2 * (q_max_j - q_min_j),  then clip to operational limits
```
Same affine formula as V1-V6; the mapped vector seeds exactly one full DLS solve of one PPO rescue
attempt. No residual seed, no alpha-scaled search step.

## 6. Reward -- V7 bounded, normalized (reward-only revision of V6's paper `TCR + TPR`)

```
ep = distance_error_m / 0.0001; eo = orientation_error_deg / 0.1     # normalized errors
done = (ep <= 1 and eo <= 1)

best_ep, best_eo = initial_best_errors(q_waypoint_start, failed_baseline)   # NOT a fixed constant

position_progress    = (best_ep - ep) / max(best_ep, 1.0)
orientation_progress = (best_eo - eo) / max(best_eo, 1.0)
shape(p) = clip(p, 0, 1) if p >= 0 else 0.25 * clip(p, -1, 0)
TPR_normalized = 1.0 * shape(position_progress) + 1.0 * shape(orientation_progress)   # [-0.5, 2.0]
best_ep <- min(best_ep, ep); best_eo <- min(best_eo, eo)     # updated AFTER TPR, never before

E = max(ep, eo)
TCR_bounded = 5.0 + 2.0 * (1 - clip(E, 0, 1))   if done   else   0.0      # [5.0, 7.0] on success
r_attempt   = 0.0                               if done   else   -0.003

continuity_metric = clip(RMS((q_eval - q_waypoint_start) / joint_range), 0, 1)
r_continuity = -0.2 * continuity_metric                                   # [-0.2, 0]

total_reward = TCR_bounded + TPR_normalized + r_attempt + r_continuity
             = -3.0   if attempt_index >= 1000 and not done   (never overrides a success)
```

Applied **only** to PPO rescue attempts, after that attempt's own full DLS solve; a
baseline-success waypoint never produces a reward or a PPO transition at all -- unchanged from V6.
Position and orientation get **equal** progress weight (V6 weighted orientation by 0.425). RMSE is
never read by the reward. Full formulas in `ALGORITHM_V7.md` section "Reward"; full rationale for
every design choice in `REWARD_V7.md`.

---

## 7. Seeds: locked, internal, not a selector

Unchanged from V1-V6. No `--seed` flag, no multi-seed runner. `reproducibility_seed = 11` seeds
only actor/critic init, PyTorch, NumPy, Gymnasium and PPO's action sampling -- never the dataset,
never a trajectory subset, never `q_initial`, never an output directory, never model ranking.

---

## 8. The fixed trial schedule

Unchanged from V1-V6. `n_envs = 4`, fixed partition, never shuffled, never randomly sampled:

| env | trials | count |
| --- | --- | --- |
| 0 | 0, 4, 8, ..., 628 | 158 |
| 1 | 1, 5, 9, ..., 629 | 158 |
| 2 | 2, 6, 10, ..., 626 | 157 |
| 3 | 3, 7, 11, ..., 627 | 157 |

Because one PPO environment step is one rescue attempt (never a whole waypoint),
`requested_total_timesteps=400000` (`actual=401408`) is spent exclusively on waypoints the DLS
baseline could not solve alone. The training summary reports `processed_waypoints`,
`baseline_successful_waypoints`, `rescue_rate` and related fields, computed at runtime, never
hard-coded.

---

## 9. PPO configuration -- not retuned from V6

| parameter | value |
| --- | --- |
| policy | `MlpPolicy`, actor/critic `[512, 512]`, `tanh` |
| learning_rate | 0.0002 |
| n_steps / n_envs / batch_size | 512 / 4 / 1024 |
| gamma / gae_lambda | 0.99 / 0.99 |
| clip_range / ent_coef | 0.3 / 0.001 |
| n_epochs | 3 |
| requested_total_timesteps | 400000 (actual 401408) |
| max_ppo_attempts_per_failed_waypoint | 1000 |
| observation_dim / action_dim | 20 / 7 |
| device | `cpu` (default; never auto-enables CUDA) |

`rollout_size = 2048`, `minibatches_per_epoch = 2`, `optimizer_updates_per_rollout = 6` -- all
identical to V6. Nothing in this table changed from V6; the default `total_timesteps` is
deliberately NOT raised to 600000/800000, so a V6-vs-V7 comparison isolates the reward's effect.

---

## 10. Checkpoints, resume, selection

Periodic checkpoints every **51200** timesteps, same directory layout as V6
(`checkpoints/checkpoint_XXXXXXX_steps.zip` + manifest, `models/final_model.zip`,
`models/best_model.zip`). Every manifest now declares `manifest_version =
"mpdik-checkpoint-v7.0.0"`, `package_name = "kr810_mpdik_v7"`, `reward_schema_version =
"kr810_mpdik_v7_bounded_normalized_reward_v1.0.0"`, `observation_dim = 20`,
`max_ppo_attempts_per_failed_waypoint = 1000`, `dls_full_solve_per_ppo_attempt = true`, and the
same `mpdik_step_semantics` describing the DLS-first rescue pipeline as V6 (see
`kr810_mpdik/checkpoint.py::MPDIK_STEP_SEMANTICS`). A V6, V5 (28-D), V4, or V3 checkpoint is
rejected outright -- a V6 checkpoint specifically by its `reward_schema_version`/`method_version`
mismatch (byte-identical observation, different reward), all others by observation-schema
mismatch.

### How the best model is chosen (`ALGORITHM_V7.md` / `kr810_mpdik/ranking.py`) -- unchanged from V6

1. `complete_trajectory_runs` larger
2. `successful_waypoints` larger
3. `ppo_rescued_waypoints` larger
4. `ppo_unresolved_waypoints` smaller
5. `mean_attempt_to_success` smaller
6. `overall_position_rmse_mm` smaller
7. `overall_orientation_rmse_deg` smaller
8. `evaluation_runtime_seconds` smaller
9. `checkpoint_timestep` smaller (tie-break only)

Training reward, losses, entropy, "the last checkpoint" and the seed play **no** part. The winner
is copied byte-identically to `models/best_model.zip`, then packaged as the single portable
artifact `KR810_MPDIK_V7_BEST_MODEL_ARTIFACT.zip` (`best_model.zip` + manifests + configs +
`SHA256SUMS.txt`) once selection finishes; periodic checkpoints are deleted after that, unless
`--keep-intermediates` is passed.

---

## 11. Console logging (new in V7 -- logging only, never changes a result)

**Training** prints one compact line every time an env finishes a 200-waypoint trajectory:

```
[train | env 2 | trial 156/630 | traj challenge_frozen_test_052] wp_success=191/200 | baseline=184 | rescued=7 | unresolved=9 | mean_attempts_failed=624.55 | reward_sum=-12.493 | timesteps=153600 | elapsed=02:31:14
```

controlled by `--trajectory-log-every N` (default 1). **Evaluation** prints one compact summary
line per completed trial:

```
[eval 156/630 | traj challenge_frozen_test_052] success=191/200 | complete=NO | baseline=184 | rescued=7 | unresolved=9 | mean_attempts_failed=624.55 | pos_rmse=3.284511 mm | ori_rmse=0.214382 deg | elapsed=98.42 s | total_elapsed=04:18:10 | ETA=13:06:42
```

plus, controlled by `--waypoint-log` (`none` / `failures` default / `all`), one line per
unresolved (or every) waypoint:

```
[trial 156 | traj challenge_frozen_test_052 | wp 018] FAIL source=ppo_rescue_best_finite_failure | pos=1.405817 mm | ori=0.038872 deg | base_iter=7 | attempts=1000 | solver=94488.197 ms | wall=98597.093 ms
```

Neither logger ever prints per-PPO-attempt output, and neither changes the scheduler, the rollout,
or any metric -- see `kr810_mpdik/train.py::_TrainingLogCallback` and
`kr810_mpdik/evaluate.py::EvalProgressLogger`.

---

## 12. Final evaluation output (unchanged from V6)

`best_model_evaluation/` contains:

```
evaluation_summary.csv
overall_summary.json
trial_rmse_630.csv
trajectory_run_rmse_630.csv
unique_trajectory_rmse_210.csv
successful_trajectory_runs.csv
failed_trajectory_runs.csv
waypoint_results_126000.csv
failure_reason_summary.csv
rescue_attempt_summary.csv
run_manifest.json
README_RESULTS.md
CHECKSUMS.sha256
```

`waypoint_results_126000.csv` carries `baseline_dls_iterations`, `baseline_position_error_mm`,
`ppo_rescue_used`, `ppo_attempts_used`, `ppo_rescue_success`, `successful_attempt_index`,
`q_solution` (plus separate `q1..q7` columns), `waypoint_source`, `best_candidate_attempt_index`,
`best_candidate_primary_score`, `q_best_candidate` and `non_finite_attempts` per waypoint -- RMSE
is computed directly over the full 126000 rows, never averaged from per-trial RMSEs, and never read
from (or fed back into) the reward.

Solve-time fields are one-meaning-per-field, never one ambiguous field for several different
things: `baseline_dls_solve_time_ms` (the discarded baseline's own solve time),
`rescue_last_dls_solve_time_ms` (the resolving/last rescue attempt's own solve time, `None` when no
rescue ran), `rescue_total_dls_solve_time_ms` (summed over every rescue attempt that reached a full
DLS solve, `0.0` when no rescue ran) and `waypoint_total_solver_time_ms` (baseline + every rescue
attempt -- the total solver wall time this waypoint cost). `dls_solve_time_ms` is kept as a
back-compat alias of `waypoint_total_solver_time_ms`.

A full-dataset run can also be exported as `trajectory_joint_solutions_630x200x7.npz`, holding
`q_solution (630,200,7)`, `waypoint_success (630,200)`, `waypoint_source (630,200)` and
`attempts_used (630,200)` (see `ALGORITHM_V7.md`). `run_manifest.json` additionally carries
`reward_schema_version` so a V7 evaluation report is never mistaken for a V6 one.

---

## 13. Package layout

```
kr810_mpdik_v7_train_eval/
├── assets/                  KR810 MJCF + meshes (unchanged from V6)
├── configs/                 robot, standard, dls_locked, dataset_path (unchanged);
│                            mpdik_training_v7.json, mpdik_ppo_v7.json (same values as V6, method
│                            string updated), mpdik_reward_v7.json (new: bounded/normalized schema)
├── data_trajectory/         Dataset V5, bundled (unchanged, byte-identical to V6's copy)
├── srpdik/                  kinematics/DLS (formulation unchanged) + srpdik/features (20-D
│                            observation, unchanged), srpdik/policy (V7 bounded/normalized reward;
│                            unchanged action mapping), srpdik/mpdik_candidate_ranking.py
│                            (unchanged), srpdik/envs (rescue env, reward call sites updated)
├── kr810_mpdik/             dataset resolution, scheduler (unchanged) + train/eval/checkpoint/
│                            ranking/reporting/frozen_actor/smoke_guard (identity + reward-call
│                            sites + console logging updated for V7)
├── scripts/                 preflight_v7.py (mandatory, new), point_ik_dls_diagnostic.py,
│                            sequential_dls_baseline_census.py, export_frozen_actor.py,
│                            verify_forward_parity.py
├── tests/                   pytest suite for the V7 reward + unchanged algorithm invariants (new)
├── train_mpdik.py, evaluate_mpdik.py, evaluate_frozen_actor.py, select_best_mpdik.py,
│                            run_train_select_evaluate.py
├── select_best_mpdik.py     also packages KR810_MPDIK_V7_BEST_MODEL_ARTIFACT.zip
├── ALGORITHM_V7.md, REWARD_V7.md, MIGRATION_V6_TO_V7.md, IMPLEMENTATION_REPORT_V7.md (new)
├── OBSERVATION_20D.md       (unchanged from V6 -- observation schema did not change)
├── requirements.txt, README.md, MANIFEST.json, CHECKSUMS.sha256
```

Not present, by design: `.git/`, `__pycache__/`, `.pytest_cache/`, the dataset zip, the V6/V5/V3/
DLS-V2 source zips, the research PDF, multi-seed code, build tools, old training
outputs/checkpoints, coverage reports, temporary logs, a duplicate dataset copy, or Windows `.bat`
launchers.
