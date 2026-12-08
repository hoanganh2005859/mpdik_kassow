# MPDIK V6 evaluation results

Method: **KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D** (every waypoint always runs a full DLS baseline
first; PPO is only ever consulted after that baseline fails, proposing an absolute joint seed for
one full-DLS rescue attempt at a time, up to 1000 attempts, stopping at the first success). Every
waypoint below was solved by the full method: the PPO checkpoint *and* the locked DLS solver, on
the Dataset V5 task set resolved from the dataset path.

This dataset (KR810_Frozen630_MPDIK_Dataset_v5.0.0) is a **fixed training and evaluation task
set** used for controlled DLS-vs-MPDIK comparison. It is not held-out, unseen, or a
generalization test.

## Run

| field | value |
| --- | --- |
| checkpoint | `final_model.zip` |
| checkpoint SHA-256 | `315a4a2069711af02b56acc70de1cf81495c19c0391564c5b215c5827a0d8ca7` |
| timestep | 401408 |
| deterministic policy | True |
| dataset | `D:\NCKH 7\train\kr810_mpdik_v6_train_eval\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0\frozen_trials_630.npz` |
| dataset SHA-256 | `341de5139620fa68532789e70a9fdbab125414311228742a43a32fafe0e4f10f` |
| trials evaluated | 1 |
| waypoints evaluated | 196 |
| generated (UTC) | 2026-08-05T17:20:39Z |

## Success standard

A waypoint succeeds if and only if **both** hold:

```
position_error_m      <= 0.0001   (0.1 mm)
orientation_error_deg <= 0.1
```

A trial counts as a complete trajectory run only at **200/200** successful waypoints.
A baseline-success waypoint is never called a "PPO success" -- PPO is not called for it at all.

## Results

| metric | value |
| --- | --- |
| complete trajectory runs | 1 |
| failed trajectory runs | 0 |
| trajectory completion % | 100.0 |
| successful waypoints | 196 |
| failed waypoints | 0 |
| waypoint success % | 100.0 |
| baseline-successful waypoints | 195 |
| waypoints exposed to PPO rescue | 1 |
| PPO-rescued waypoints | 1 |
| PPO-unresolved waypoints | 0 |
| rescue rate | 1.0 |
| mean attempts per failed waypoint | 1.0 |
| mean attempt-to-success | 1.0 |
| non-finite attempt count | 0 |
| position RMSE (mm), all waypoints | 0.07967115887801986 |
| orientation RMSE (deg), all waypoints | 0.002021615367635647 |
| mean baseline DLS iterations | 23.239795918367346 |
| evaluation runtime (s) | 1.463658094406128 |

## Files

| file | contents |
| --- | --- |
| `evaluation_summary.csv` | the metric block above, one row |
| `overall_summary.json` | the metric block above, machine-readable |
| `trial_rmse_630.csv` | one row per trial: RMSE, success counts, rescue usage |
| `trajectory_run_rmse_630.csv` | one row per trajectory run (== one row per trial in this dataset) |
| `unique_trajectory_rmse_210.csv` | one row per unique source trajectory (210), averaged over its 3 start variants |
| `successful_trajectory_runs.csv` | trial rows that completed 200/200 |
| `failed_trajectory_runs.csv` | trial rows that did not complete 200/200 |
| `waypoint_results_126000.csv` | one row per evaluated waypoint |
| `failure_reason_summary.csv` | unresolved waypoints grouped by the propagated DLS failure reason |
| `rescue_attempt_summary.csv` | rescued/unresolved waypoint counts by attempts-used bucket |
| `run_manifest.json` | checkpoint / dataset / config identity of this evaluation |
| `CHECKSUMS.sha256` | SHA-256 of every file in this directory |

**SMOKE RUN -- a subset of trials/waypoints. Not a research result.**
