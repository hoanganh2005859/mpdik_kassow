# MPDIK-PPO-DLS Test Results

Environment: `D:\data\hoang_anh\srpdik_kassow\.venv` (Python 3.11.9, numpy 2.4.6, mujoco 3.10.0,
gymnasium 1.3.0, stable-baselines3 2.9.0, torch present). `SRPDIK_DATASET_ROOT` set to
`evaluate_train/dataset_v2_kaggle/KR810_Dataset_v2_TrainEval` for the whole run.

## 1. `python -m pytest -q` (full repo)

```
478 passed in 77.87s (0:01:17)
```

Every test in the repository ran on CPU; none were skipped and none failed. Breakdown:

- **Legacy SR-PPO-DLS + shared infrastructure suite: 382 passed** (unchanged from before this
  change; includes `tests/test_dls_regression.py`).
- **New MPDIK-PPO-DLS suite: 96 passed**, by file:

| File | Tests | Result |
|---|---:|---|
| `tests/test_mpdik_action_absolute.py` | 11 | pass |
| `tests/test_mpdik_observation_18d.py` | 11 | pass |
| `tests/test_mpdik_reward_paper.py` | 21 | pass |
| `tests/test_mpdik_step_order.py` | 5 | pass |
| `tests/test_mpdik_point_ik_env.py` | 12 | pass |
| `tests/test_mpdik_trajectory_env.py` | 10 | pass |
| `tests/test_mpdik_flag_semantics.py` | 4 | pass |
| `tests/test_mpdik_checkpoint_compatibility.py` | 6 | pass |
| `tests/test_mpdik_config.py` | 16 | pass |
| **Total** | **96** | **pass** |

## 2. DLS regression, isolated (bit-for-bit invariant)

```
python -m pytest -q tests/test_dls_regression.py -v
tests\test_dls_regression.py ...........                                 [100%]
11 passed in 1.50s
```

`dls_single_update`, `solve_dls_until_converged`, adaptive damping, the stagnation rule, failure
reason strings and the locked config snapshot are all unmodified — MPDIK calls
`dls_single_update` directly and never redefines any of this math (`test_solve_dls_until_converged_is_never_called_inside_one_cycle`
in `test_mpdik_step_order.py` asserts this at the call-site level with a monkeypatch that fails
the test if the full iterative solver is ever invoked inside one training step).

## 3. Smoke commands actually run (not merely described)

All of the following were executed for real against
`evaluate_train/dataset_v2_kaggle/KR810_Dataset_v2_TrainEval` (development split) and produced
real artifacts under `runs/mpdik/smoke/`:

1. **Preflight-equivalent (dry run)**:
   ```
   python -m srpdik.cli.train_mpdik --dataset-root <root> --config configs/mpdik_ppo_paper.json \
       --output runs/mpdik/smoke/train --dry-run
   ```
   Result: configuration and dataset validated, printed method/observation/PPO hashes, exited 0.

2. **Reset + many Point-IK steps** (ad hoc script, 5 random-action steps against the real MuJoCo
   model and locked DLS): observation shape `(18,) float32`, `is_initial_state` correctly `1.0`
   on reset and `0.0` on every step afterward, all rewards finite.

3. **One short trajectory** (`MPDIKTrajectoryEnv`, `trajectory_horizon=3`): reset + 10 steps,
   waypoint index advanced correctly, `is_initial_state` fired exactly once.

4. **PPO train, short budget**:
   ```
   python -m srpdik.cli.train_mpdik --dataset-root <root> --config configs/mpdik_ppo_paper.json \
       --output runs/mpdik/smoke/train --n-envs 2 --total-timesteps 128
   ```
   Result: `requested=128 actual=1024` (SB3 rounded up to one full rollout,
   `n_steps=512 * n_envs=2`; both values are logged, never hidden, per prompt section 10).
   Produced `runs/mpdik/smoke/train/models/final_model.zip` +
   `final_model.manifest.json`.

5. **Save/load checkpoint + resumability + inference**: loaded the manifest above with
   `MPDIKCheckpointManifest.load`, confirmed `assert_mpdik_resumable(...)` accepts it against its
   own dataset fingerprint/model checksum, loaded the SB3 model with `load_mpdik_ppo`, and ran
   `predict_action` on a zero observation -- produced a finite `(7,)` action.

6. **Point-IK evaluation, short**:
   ```
   python -m srpdik.cli.evaluate_mpdik --dataset-root <root> --split development \
       --mode mpdik_trained --model runs/mpdik/smoke/train/models/final_model.zip \
       --limit 2 --output runs/mpdik/smoke/eval_point_ik
   ```
   Produced `point_ik_results.csv` and `point_ik_summary.json`. All four evaluation modes
   (`pure_dls`, `ppo_only`, `mpdik_untrained`, `mpdik_trained`) were exercised at least once
   during development of this CLI, not only `mpdik_trained`.

7. **Trajectory evaluation, short**:
   ```
   python -m srpdik.cli.evaluate_mpdik_trajectory --dataset-root <root> --split development \
       --mode pure_dls --trial-limit 1 --output runs/mpdik/smoke/eval_trajectory
   ```
   Produced `trajectory_waypoint_results.csv` and `trajectory_summary.json`
   (`standard` waypoint success rate 0.5125, `strict` 0.5075, on one real trial/trajectory -- an
   observed result, not a claim about the full dataset; see §4 below).

## 4. Honest limitations of what was actually measured

- The smoke PPO run above trained for **1024 timesteps total**, not the official 600K budget.
  Its resulting policy is *not* a claim of a working trained MPDIK model -- it exists only to
  prove the training -> checkpoint -> evaluation pipeline is mechanically correct end to end
  (config hashing, manifest, resume guard, SB3 wiring, CLI wiring). A full 600K training run was
  **not** executed in this session (no GPU was requested/available in this sandbox, and 600K
  timesteps of MuJoCo+DLS-in-the-loop stepping is a multi-hour CPU job); `scripts/windows/02_train_mpdik_600k.bat`
  is provided to run it separately.
- Point-IK evaluation success rates observed with the smoke checkpoint were expectedly poor
  (near 0% at the paper's 0.1mm/0.001deg threshold, high timeout rate) because the policy is
  effectively untrained -- this is expected and is not evidence of a defect in the
  environment/reward/observation implementation, which is what the unit and smoke tests above
  verify independently of policy quality.
- No frozen-test evaluation was run or is possible: the `KR810_Dataset_v2_TrainEval` package
  contains no `frozen_test` split, and the split guard refuses that split unconditionally
  regardless.
- Evaluation was run against the `development` split only in this session (for speed); the CLIs
  support `--split validation --authorized-validation` and were exercised for split-guard
  *rejection* behavior in `tests/test_mpdik_point_ik_env.py`
  (`test_validation_split_requires_explicit_authorization`), but a full validation-split
  confirmation run of a trained model was not performed here (no fully-trained model exists yet
  to confirm).

## 5. Post-package verification (clean extraction, `dist/KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1.zip`)

Extracted the built ZIP into a scratch directory *outside* the working repo and re-ran everything
from there, using nothing from the original tree:

```
python verify_source_package.py
[PASS] manifest_checksums                       177 file(s) match SOURCE_PACKAGE_MANIFEST.json
[PASS] package_imports                          21 modules
[PASS] mpdik_configs_load_and_hash               hashes={'observation': 'ad9e2151', 'action': 'b9c0afb7', 'reward': 'd1e4ad44', 'environment': '24921201', 'ppo': '4d81b3a2'}
[PASS] locked_dls_regression_against_bundled_fixture   20 fixture case(s) re-solved and finite
[PASS] mpdik_action_mapping_matches_formula      action -1/0/+1 map to lower/mid/upper limits
[PASS] mpdik_reward_matches_paper_formula        incomplete TCR=-0.003, timeout total=-3.0
[PASS] mpdik_checkpoint_refuses_legacy_manifest  legacy 62-D checkpoint manifest correctly refused
[PASS] frozen_test_split_denied                  frozen_test correctly denied
[PASS] every_cli_help_runs                       5 CLI(s)
checks complete: 0 failure(s)
```

```
python -m pytest -q   (from the extraction root, SRPDIK_DATASET_ROOT pointed at the real dataset)
427 passed in 45.03s
```

427 = the same 478 as §1, minus the 51 tests in `tests/test_kaggle_pipeline.py`, which is
deliberately excluded from the package (it depends on `kaggle/create_kaggle_package.py`,
out-of-scope Kaggle-deployment tooling -- see `reports/PACKAGE_CONTENTS_MPDIK.md`). This was the
one and only file that needed excluding to make the extracted package's test suite fully
self-contained; every other test, including the entire new MPDIK suite and
`test_dls_regression.py`, ran unmodified from the extraction.

This confirms the shipped ZIP is not just a file collection but an actually-working, self-
contained copy of the project: same import graph, same config hashes, same DLS regression
fixture result, same action/reward formulas, same checkpoint-compatibility refusal, same
split-guard refusal, and the same pytest pass count (modulo the one deliberately-excluded file)
as the live working tree.
