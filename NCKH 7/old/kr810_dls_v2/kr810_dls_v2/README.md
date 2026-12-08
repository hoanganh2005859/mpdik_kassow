# kr810_dls_v2

A tinygọn (lean) runtime package for running the locked pure-DLS (Damped Least Squares) inverse
kinematics solver of the Kassow KR810 robot against Dataset V5 (630 trials x 200 waypoints each).

This package contains **only**: the KR810 MuJoCo model, the locked DLS solver and its supporting
kinematics, the Dataset V5 loader, the sequential warm-start tracking evaluator, and CSV/JSON
reporting. It contains **no** PPO, no MPDIK residual-correction policy, no reinforcement learning,
and no training code.

## Success standard

There is exactly one success definition in this package, named `standard`
(`configs/standard.json`):

```
position_error_m        <= 0.0001   (0.1 mm)
orientation_error_deg   <= 0.1      (0.1 degree)
```

Both conditions must hold simultaneously. This threshold is used identically as the solver's own
stopping condition, `result.success`, waypoint success, and trajectory
(`complete_trajectory_success`) success -- there is no other active success tier, and no
command-line flag can override it.

## What changed vs. the V1 source package

The DLS math, the Jacobian, the pose-error formulas, the adaptive-damping schedule, joint-limit
handling, the stagnation rule, `max_iterations`, and every other resolved solver parameter are
byte-identical to the locked V1 pure-DLS candidate (`cand_D_pure_dls`). The **only** intentional
change is tightening the two success thresholds:

| parameter                          | V1      | V2 (this package) |
|-------------------------------------|---------|--------------------|
| `position_success_threshold_m`      | 0.001   | 0.0001             |
| `orientation_success_threshold_deg` | 1.0     | 0.1                |

See `MANIFEST.json` for the full provenance record and `configs/dls_locked.json` /
`configs/standard.json` for the enforced values.

## Installation

```
pip install -r requirements.txt
```

Only `numpy` and `mujoco` are required at runtime. No `torch`, `stable-baselines3`, `gymnasium`,
`pandas`, `matplotlib`, `pyarrow`, or `pytest`.

## Running the full 630-trial benchmark

```
python run_dls_630.py ^
  --dataset "D:\data\hoang_anh\mpdik_6\KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip" ^
  --output "D:\data\hoang_anh\mpdik_6\KR810_DLS_V2_RESULTS_0p1mm_0p1deg"
```

`--dataset` accepts the Dataset V5 zip, its extracted directory, or a direct path to
`frozen_trials_630.npz`. `run_dls_630.bat` wraps this command using paths relative to its own
location, independent of the caller's current working directory.

Optional flags: `--start-trial`, `--end-trial`, `--max-trials`, `--smoke`, `--overwrite`,
`--resume`. None of them can change the success threshold.

## Tracking protocol

For each trial `i`, the joint seed for waypoint 0 is `q_initial[i]`. After solving waypoint `k`
(whether or not it met the standard), its `q_solution` becomes the seed for waypoint `k+1`. No
waypoint is solved in isolation, no trial is stopped early on its first failed waypoint, and the
seed is never reset back to `q_initial` mid-trial.

## Output files

Running the full benchmark writes, to `--output`:

- `overall_summary.json` -- aggregate metrics over all 126,000 waypoints.
- `trial_rmse_630.csv` -- one row per trial (630 rows): success counts, position/orientation RMSE
  computed over all 200 waypoints (success and failure alike), iteration and timing stats.
- `waypoint_results_126000.csv` -- one row per waypoint (126,000 rows).
- `failure_reason_summary.csv` -- waypoint counts grouped by `failure_reason`.
- `run_manifest.json` -- run configuration, dataset source path, and the locked-config hash.
- `README_RESULTS.md`, `CHECKSUMS.sha256`.

## Package layout

```
kr810_dls_v2/
  assets/            KR810 MJCF model + meshes (byte-identical to V1)
  configs/           robot.json, dls_locked.json, standard.json
  srpdik/            locked DLS solver + kinematics (byte-identical to V1, except
                     configs/dls_locked.json's two success thresholds)
  kr810_dls/         Dataset V5 loader, evaluator, reporting (new in V2)
  run_dls_630.py     CLI entry point
  run_dls_630.bat    Windows launcher (cwd-independent)
```
