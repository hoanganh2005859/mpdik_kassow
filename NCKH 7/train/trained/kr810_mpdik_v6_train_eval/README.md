# kr810_mpdik_v6 (train/eval compact distribution)

This is the **tinned-down train/eval/forward-only-export runtime** built from `kr810_mpdik_v6`
for Kaggle/Linux use: same algorithm, code and config identity as the full `kr810_mpdik_v6_fixed`
distribution, minus `tests/`, migration-history docs, and Windows `.bat` launchers (Linux/Kaggle
shell only). See `RUNTIME_FILE_AUDIT.json` for every retained file's role(s) in
training/evaluation/checkpoint/forward-inference/configuration/dataset/robot-runtime/preflight.

**KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D** (full name: **DLS-First Multi-Attempt PPO-Seeded
Full-DLS Rescue, 20-D Target-Aware Observation**) for the **Kassow KR810** 7-DOF arm on
**Dataset V5** (`KR810_Frozen630_MPDIK_Dataset_v5.0.0`): 630 trial-runs x 200 ordered waypoints.

V6 keeps V5's DLS-first, multi-attempt PPO-seeded rescue pipeline unchanged in shape -- **every
waypoint always runs a full DLS baseline solve first; PPO is only ever consulted after that
baseline fails**, proposing an absolute joint seed for one full-DLS rescue attempt at a time (up
to 1000 attempts), stopping the instant one succeeds -- but changes two things:

1. **Observation**: V5's 28-D rescue observation (which added the previous PPO action and the
   attempt's progress through the 1000-attempt budget) is replaced by a **20-D** observation. Those
   two rescue-context fields are removed entirely, not renamed.
2. **Reward**: V5's rescue-only progress/precision/continuity/duplicate-action reward is replaced
   by the **V3 / paper `TCR + TPR` formula** -- same coefficients and formula as `kr810_mpdik_v3`,
   executed by a refactored V6 module with added finite-safety (not a byte-identical file copy).

A rescue's first observation is built from the waypoint's own starting seed (`q_waypoint_start`);
after each finite rescue failure, `q_current` is updated to that attempt's own `result.q_solution`
to build the next observation. Each individual DLS solve itself starts from the absolute seed PPO
just produced for that attempt -- never from `q_waypoint_start` and never from the failed
baseline's own joint result, which is discarded outright. See
`ALGORITHM_V6.md` for the full specification and `OBSERVATION_20D.md` for the observation layout.
(`MIGRATION_V5_TO_V6.md` -- the V5-vs-V6 change history -- is not part of this compact
distribution; see the full `kr810_mpdik_v6_fixed` distribution for it.)

This distribution is training-ready: code, configs, robot assets, and the validated Dataset V5 are
bundled. The default command uses the dataset under `data_trajectory/`; `--dataset-path` remains
available only as an explicit override.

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
        best_candidate = None
        for attempt in 1..1000:
            observation (20-D, target-aware -- no previous action, no attempt progress)
              -> PPO-Clip action (7-D, [-1, 1])
              -> absolute action-to-seed mapping (same affine formula as V1-V5)
              -> q_seed_ppo
              -> solve_dls_until_converged(q_seed_ppo, target)   -- one FULL solve, <= 300 iterations
              -> TCR + TPR reward (V3 / paper formula)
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
  is discarded outright on failure -- it never becomes a candidate and never propagates;
* exactly one PPO action and one full DLS solve per rescue *attempt* -- there is no per-attempt
  cycle budget and `srpdik.dls.solver.dls_single_update` is never called from the environment;
* **only the PPO actor and critic are trained.** The DLS solver's parameters are locked in
  `configs/dls_locked.json` and are never optimized;
* it is never PPO-only, never a residual seed, never an alpha-scaled search step, never
  ground-truth-labeled, and rescue never keeps searching after its first success;
* a waypoint appends exactly **one** selected 7-D solution -- never the internal DLS iterations,
  never a rejected rescue attempt, never more than one row per waypoint;
* there is no rollback to an earlier waypoint and no reset to `q_initial` mid-trial.

### The single success standard

```
position_error_m      <= 0.0001    (0.1 mm)
orientation_error_deg <= 0.1
```

Both must hold, both compared with `<=`. It is defined once in `configs/standard.json` and used
identically for the DLS baseline, every rescue attempt, waypoint success, trial completion,
checkpoint evaluation and best-model evaluation. **No CLI can change it.**

A trial is a complete trajectory run only at **200/200** successful waypoints; every trial still
runs to all 200 waypoints even when some stay unresolved, as long as trajectory state stays finite.

---

## 2. Dataset V5 location

The validated dataset is already included at:

```
kr810_mpdik_v6/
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
held-out, unseen, or a generalization test anywhere in this package. Its own directory name keeps
the `v5.0.0` dataset-build tag; that tag names the frozen dataset, not the MPDIK method version.

### How the dataset is chosen

The **path is the only selector** (unchanged from V1-V5):

1. `--dataset-path <path>` if given -- either the extracted dataset directory or the npz file;
2. otherwise `<PACKAGE_ROOT>/data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0/frozen_trials_630.npz`.

Every run validates the dataset before PPO is constructed: exact shapes and dtypes, `trial_index
== 0..629`, no NaN/Inf, quaternion norm error `<= 1e-8`. Quaternions are `wxyz` and used exactly
as stored. `allow_pickle=False` always.

---

## 3. Commands

### Preflight (always run this first; no training)

```bash
python scripts/preflight_v6.py
```

Loads the real dataset, verifies the 20-D observation shape/layout, finds a real baseline-success
and baseline-failure waypoint, runs several rescue attempts with fixed (not trained) PPO-shaped
actions through the production `execute_rescue_attempt`/reward machinery, prints the full reward
breakdown per attempt, verifies the exact attempt-count timeout (and the literal runtime
`max_ppo_attempts == 1000`) with a test double, and confirms a trial's output can be stored as
`(200, 7)`. Exits non-zero on any failed check.

### Train (dataset in `data_trajectory/`)

```bash
python train_mpdik.py \
  --dataset-path data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0 \
  --output KR810_MPDIK_V6_TRAINING \
  --device cpu
```

`--total-timesteps` defaults to `400000` (actual `401408`, because SB3 finishes the
2048-transition rollout it started). One PPO timestep is one rescue attempt on a waypoint whose
DLS baseline already failed -- never a whole waypoint. `--smoke` shrinks only the timestep budget
(never a research result); it never accepts a trial/waypoint subset flag.

### Resume

```bash
python train_mpdik.py \
  --output KR810_MPDIK_V6_TRAINING \
  --resume KR810_MPDIK_V6_TRAINING/checkpoints/checkpoint_0204800_steps.zip \
  --device cpu
```

A V5 checkpoint (`observation_dim=28`) passed to `--resume` is rejected with an explicit
observation-schema-mismatch error -- V6 always trains a new model from scratch.

### Select the best model (official: full 630x200, no `--smoke`)

```bash
python select_best_mpdik.py --training-output KR810_MPDIK_V6_TRAINING
```

Publishes `models/best_model.zip` + `official_best_model.json` -- only ever from a full-dataset,
non-smoke selection. A `--smoke` or subset selection publishes `models/smoke_model/` instead and
never touches those two official files (V6 prompt sections 4.3/9.1/9.3).

### Final evaluation

```bash
python evaluate_mpdik.py \
  --checkpoint KR810_MPDIK_V6_TRAINING/models/best_model.zip \
  --output KR810_MPDIK_V6_TRAINING/best_model_evaluation
```

### Export a forward-only actor (state_dict + TorchScript) and check parity

```bash
python scripts/export_frozen_actor.py \
  --model KR810_MPDIK_V6_TRAINING/models/best_model.zip \
  --output-dir KR810_MPDIK_V6_TRAINING/models/best_model \
  --prefix best_actor --build-inference-bundle --official
```

Writes `best_actor_state_dict.pt`, `best_actor_deterministic.ts`, `actor_architecture.json`,
`observation_schema_20d.json`, `action_mapping_absolute_seed7d.json`, `inference_manifest.json`,
`forward_parity_report.json` (>= 100 real observations, `max_abs_diff <= 1e-6` vs. SB3), and
`inference_bundle.zip` (root `best_model/`) -- refuses to proceed if parity fails.

### Forward-only evaluation (no `stable_baselines3` import in `--actor-mode torchscript`)

```bash
python evaluate_frozen_actor.py \
  --model-dir KR810_MPDIK_V6_TRAINING/models/best_model \
  --dataset-path data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0 \
  --output-dir outputs/frozen_actor_eval
```

### Whole pipeline (train -> select -> evaluate -> package)

```bash
python run_train_select_evaluate.py \
  --output KR810_MPDIK_V6_TRAINING \
  --total-timesteps 400000 \
  --checkpoint-interval-timesteps 51200 \
  --device cpu
```

(No `.bat` wrappers in this compact, Linux/Kaggle-targeted distribution -- see
`kr810_mpdik_v6_fixed` for those.)

### Other diagnostics (no training, PPO never used)

```bash
python scripts/point_ik_dls_diagnostic.py                    # point-IK DLS-only, 10 real waypoints
python scripts/sequential_dls_baseline_census.py --smoke      # sequential baseline (PPO off); drop --smoke for the full 630x200
```

---

## 4. Observation -- 20-D, target-aware, no rescue context

| slice | field |
| --- | --- |
| 0:7 | `normalized_current_q` |
| 7:10 | `signed_position_error_world` |
| 10:13 | `signed_orientation_error_world` |
| 13:16 | `normalized_target_position` |
| 16:20 | `canonical_target_quaternion_wxyz` |

`current_q` is `q_waypoint_start` at a rescue's first attempt, and thereafter each finite rescue
attempt's own final `q_solution` (never a `q_best_iterate`, never only the best-so-far candidate).
There is **no** `previous_ppo_action` field and **no** `attempt_progress` field -- V5's two
rescue-context fields are removed, not renamed. Full formulas and rationale in
`OBSERVATION_20D.md`. Fixed physical scales only (0.85 m position, pi rad orientation) -- never
dataset mean/std.

## 5. Action -- absolute DLS seed (unchanged mapping)

```
q_seed_j = q_min_j + (a_j + 1) / 2 * (q_max_j - q_min_j),  then clip to operational limits
```
Same affine formula as V1-V5; the mapped vector seeds exactly one full DLS solve of one PPO rescue
attempt. No residual seed, no alpha-scaled search step.

## 6. Reward -- V3 / paper `TCR + TPR`

```
DE = position error (m); theta = SO(3) geodesic angle; OE = 1 - cos(theta/2)
EF = DE * (1 + OE) + OE
OET = 1 - cos(radians(0.1) / 2); ET = 0.0001 * (1 + OET) + OET

TCR = 3.0 + (ET - EF) * 1.0e6         if done
TCR = -0.003                          if not done

DPR = MDE_prev - DE                   if DE  < MDE_prev  else  0.25 * (MDE_prev - DE)
OPR = MOE_prev - OE                   if OE  < MOE_prev  else  0.25 * (MOE_prev - OE)
TPR = (DPR + 0.425 * OPR) / 10.0

reward = TCR + TPR                    (forced to -3.0 if attempt_index >= 1000 and not done)
```

Applied **only** to PPO rescue attempts; a baseline-success waypoint never produces a reward or a
PPO transition at all. MDE/MOE start at 0.85 / 2.0 for every new waypoint's rescue and are updated
*after* TCR/TPR are computed, never before. Full formulas in `ALGORITHM_V6.md` section 9.

---

## 7. Seeds: locked, internal, not a selector

Unchanged from V1-V5. No `--seed` flag, no multi-seed runner. `reproducibility_seed = 11` seeds
only actor/critic init, PyTorch, NumPy, Gymnasium and PPO's action sampling -- never the dataset,
never a trajectory subset, never `q_initial`, never an output directory, never model ranking.

---

## 8. The fixed trial schedule

Unchanged from V1-V5. `n_envs = 4`, fixed partition, never shuffled, never randomly sampled:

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

## 9. PPO configuration -- not retuned from V5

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
| observation_dim / action_dim | **20** / 7 |
| device | `cpu` (default; never auto-enables CUDA) |

`rollout_size = 2048`, `minibatches_per_epoch = 2`, `optimizer_updates_per_rollout = 6` -- all
identical to V5. Only `dimensions.observation_dim` changed (28 -> 20).

---

## 10. Checkpoints, resume, selection

Periodic checkpoints every **51200** timesteps, same directory layout as V5
(`checkpoints/checkpoint_XXXXXXX_steps.zip` + manifest, `models/final_model.zip`,
`models/best_model.zip`). Every manifest now declares `manifest_version =
"mpdik-checkpoint-v6.0.0"`, `package_name = "kr810_mpdik_v6"`, `observation_dim = 20`,
`max_ppo_attempts_per_failed_waypoint = 1000`, `dls_full_solve_per_ppo_attempt = true`, and
`mpdik_step_semantics` describing the DLS-first rescue pipeline, where each rescue attempt maps
its own absolute PPO seed to one full DLS solve and `q_current` is updated from that attempt's
`q_solution` after every finite failure (see `kr810_mpdik/checkpoint.py::MPDIK_STEP_SEMANTICS`). A
V5 (28-D), V4, or V3 checkpoint is rejected outright with an explicit
observation-schema-mismatch message.

### How the best model is chosen (`ALGORITHM_V6.md` / `kr810_mpdik/ranking.py`)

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
artifact `KR810_MPDIK_V6_BEST_MODEL_ARTIFACT.zip` (`best_model.zip` + manifests + configs +
`SHA256SUMS.txt`) once selection finishes; periodic checkpoints are deleted after that, unless
`--keep-intermediates` is passed.

---

## 11. Final evaluation output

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
is computed directly over the full 126000 rows, never averaged from per-trial RMSEs.

Solve-time fields are one-meaning-per-field (V6 prompt section 4.7), never one ambiguous field for
several different things: `baseline_dls_solve_time_ms` (the discarded baseline's own solve time),
`rescue_last_dls_solve_time_ms` (the resolving/last rescue attempt's own solve time, `None` when no
rescue ran), `rescue_total_dls_solve_time_ms` (summed over every rescue attempt that reached a full
DLS solve, `0.0` when no rescue ran) and `waypoint_total_solver_time_ms` (baseline + every rescue
attempt -- the total solver wall time this waypoint cost). `dls_solve_time_ms` is kept as a
back-compat alias of `waypoint_total_solver_time_ms`; it used to silently mean "the baseline's own
solve time" even for a rescue-resolved waypoint, which this release corrects.

A full-dataset run can also be exported as `trajectory_joint_solutions_630x200x7.npz`, holding
`q_solution (630,200,7)`, `waypoint_success (630,200)`, `waypoint_source (630,200)` and
`attempts_used (630,200)` (see `ALGORITHM_V6.md` section 12).

---

## 12. Package layout

```
kr810_mpdik_v6_train_eval/
├── assets/                  KR810 MJCF + meshes (unchanged)
├── configs/                 robot, standard, dls_locked, dataset_path (unchanged);
│                            mpdik_training_v6.json, mpdik_ppo_v6.json, mpdik_reward_v6.json (new)
├── data_trajectory/         Dataset V5, bundled (unchanged, byte-identical to V5)
├── srpdik/                  kinematics/DLS (formulation unchanged) + srpdik/features (20-D
│                            observation), srpdik/policy (V3 TCR+TPR reward, unchanged action
│                            mapping), srpdik/mpdik_candidate_ranking.py (new), srpdik/envs (V6
│                            rescue env)
├── kr810_mpdik/             dataset resolution, scheduler (unchanged) + train/eval/checkpoint/
│                            ranking/reporting/frozen_actor/smoke_guard (updated/new for V6)
├── scripts/                 preflight_v6.py (mandatory), point_ik_dls_diagnostic.py,
│                            sequential_dls_baseline_census.py, export_frozen_actor.py,
│                            verify_forward_parity.py
├── train_mpdik.py, evaluate_mpdik.py, evaluate_frozen_actor.py, select_best_mpdik.py,
│                            run_train_select_evaluate.py    (Linux/Kaggle shell only -- no .bat)
├── select_best_mpdik.py     also packages KR810_MPDIK_V6_BEST_MODEL_ARTIFACT.zip
├── ALGORITHM_V6.md, OBSERVATION_20D.md
├── KR810_MPDIK_V6_20D_TRAIN_EVAL_KAGGLE.ipynb
├── KAGGLE_QUICKSTART.md, requirements.txt, README.md, MANIFEST.json, CHECKSUMS.sha256,
│                            RUNTIME_FILE_AUDIT.json
```

Not present, by design (V6 prompt section 12): `tests/`, `MIGRATION_V5_TO_V6.md`, the dataset zip,
the V5/V3/DLS-V2 source zips, the research PDF, multi-seed code, build tools, old training
outputs/checkpoints, coverage reports, `.git/`, `__pycache__/`, `.pytest_cache/`, temporary logs,
a duplicate dataset copy, or Windows `.bat` launchers (this distribution targets Kaggle/Linux).
