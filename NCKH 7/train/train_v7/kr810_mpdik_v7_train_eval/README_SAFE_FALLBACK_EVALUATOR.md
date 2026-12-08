# KR810-MPDIK-V7 Safe-Fallback Evaluator

## Files

- `kr810_mpdik/evaluate_safe_fallback.py`: evaluation module.
- `evaluate_mpdik_safe_fallback.py`: command-line launcher.

## Installation into the existing V7 project

From the root of `kr810_mpdik_v7_train_eval`:

1. Copy `evaluate_safe_fallback.py` to:

   `kr810_mpdik/evaluate_safe_fallback.py`

2. Copy `evaluate_mpdik_safe_fallback.py` to the project root, next to the original
   `evaluate_mpdik.py`.

Do not overwrite the original V7 evaluator. This keeps the original and safe-fallback results
separate.

## Changed evaluation policy

For each waypoint:

1. Run the locked full-DLS baseline.
2. Accept a baseline success immediately.
3. On baseline failure, retain its finite `q_solution` as a candidate.
4. Run deterministic PPO + full-DLS rescue, unchanged from V7, for at most 1000 attempts.
5. Accept the first successful rescue immediately.
6. If every rescue fails, rank finite candidates from:
   - failed DLS baseline;
   - best finite PPO-rescue failure;
   - `q_waypoint_start`.
7. Select the smallest lexicographic key:

   `(max(position_error_m/0.0001, orientation_error_deg/0.1),
     position_error_m/0.0001 + orientation_error_deg/0.1,
     tie_break_order)`

Tie order is baseline, then earlier PPO attempt, then `q_waypoint_start`.

## Smoke test for the problematic trajectory displayed as trial 109

The console display is one-based, so displayed trial 109 corresponds to dataset index 108.

```powershell
python evaluate_mpdik_safe_fallback.py `
  --checkpoint ".\evaluation_models\final_model.zip" `
  --dataset-path ".\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0" `
  --output ".\evaluation_results\safe_fallback_trial108_wp30_120" `
  --device cpu `
  --trials "108" `
  --waypoints "30-120" `
  --smoke `
  --waypoint-log failures
```

For a scientifically valid sequential trajectory test, run all 200 waypoints of trial 108:

```powershell
python evaluate_mpdik_safe_fallback.py `
  --checkpoint ".\evaluation_models\final_model.zip" `
  --dataset-path ".\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0" `
  --output ".\evaluation_results\safe_fallback_trial108_full200" `
  --device cpu `
  --trials "108" `
  --smoke `
  --waypoint-log failures
```

## Full 630-trial evaluation

```powershell
python evaluate_mpdik_safe_fallback.py `
  --checkpoint ".\evaluation_models\final_model.zip" `
  --dataset-path ".\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0" `
  --output ".\evaluation_results\final_model_full630_safe_fallback" `
  --device cpu `
  --waypoint-log failures
```

## Output

The output folder is created before the long evaluation starts. Standard V7 reports are written
at the end, plus:

- `safe_fallback_audit.csv`

The audit CSV records whether the fallback selected the baseline, PPO-rescue candidate, or
`q_waypoint_start`, together with all normalized candidate scores.

## Research label

This is not the original V7 transition policy. Report it separately as:

`KR810-MPDIK-V7-SAFE-FALLBACK`
