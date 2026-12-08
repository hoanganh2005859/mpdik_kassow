# MPDIK V7 evaluation results

Method: **KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D** (version `7.0.0-mpdik-v7-reward-only-20d`, reward schema `kr810_mpdik_v7_bounded_normalized_reward_v1.0.0`) --
every waypoint always runs a full DLS baseline first; PPO is only ever consulted after that
baseline fails, proposing an absolute joint seed for one full-DLS rescue attempt at a time, up to
1000 attempts, stopping at the first success. Every waypoint below was solved by the full method:
the PPO checkpoint *and* the locked DLS solver, on the Dataset V5 task set resolved from the
dataset path.

This dataset (KR810_Frozen630_MPDIK_Dataset_v5.0.0) is a **fixed training and evaluation task
set** used for controlled DLS-vs-MPDIK comparison. It is not held-out, unseen, or a
generalization test.

## Run

| field | value |
| --- | --- |
| checkpoint | `final_model.zip` |
| checkpoint SHA-256 | `3cc9284a283b35dbdb20d554219043ece3af17a6c3e96f89824c14f7892df2e3` |
| timestep | 600064 |
| deterministic policy | True |
| dataset | `D:\NCKH 7\train\train_v7\kr810_mpdik_v7_train_eval\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0\frozen_trials_630.npz` |
| dataset SHA-256 | `341de5139620fa68532789e70a9fdbab125414311228742a43a32fafe0e4f10f` |
| trials evaluated | 1 |
| waypoints evaluated | 200 |
| generated (UTC) | 2026-08-06T16:10:04Z |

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
| complete trajectory runs | 0 |
| failed trajectory runs | 1 |
| trajectory completion % | 0.0 |
| successful waypoints | 169 |
| failed waypoints | 31 |
| waypoint success % | 84.5 |
| baseline-successful waypoints | 169 |
| waypoints exposed to PPO rescue | 31 |
| PPO-rescued waypoints | 0 |
| PPO-unresolved waypoints | 31 |
| rescue rate | 0.0 |
| mean attempts per failed waypoint | 100.0 |
| mean attempt-to-success | 0.0 |
| non-finite attempt count | 0 |
| position RMSE (mm), all waypoints | 0.6927059973964345 |
| orientation RMSE (deg), all waypoints | 0.021557778932251928 |
| mean baseline DLS iterations | 16.065 |
| evaluation runtime (s) | 46.22986030578613 |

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
