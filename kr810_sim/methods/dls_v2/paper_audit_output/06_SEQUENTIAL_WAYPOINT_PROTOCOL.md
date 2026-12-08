# 06 — Sequential Waypoint Tracking Protocol

## Pseudocode (Verbatim from Source)

```
# evaluator.py:81-172
#
# Input: trial_index, q_initial[trial_index] (shape: 7,), 
#         target_position[trial_index] (shape: 200, 3),
#         target_quaternion_wxyz[trial_index] (shape: 200, 4)
#
# Output: TrialResult with 200 WaypointRecord entries

q_seed ← q_initial[trial_index]               # evaluator.py:101
fatal ← None                                   # evaluator.py:103

for k in range(0, 200):                        # evaluator.py:105
    
    if fatal is not None:                      # evaluator.py:106
        record k as:                           # evaluator.py:107-124
            position_error_m = inf
            orientation_error_rad = inf
            orientation_error_deg = inf
            standard_success = False
            solver_success = False
            iterations = 0
            failure_reason = "unattempted_after_fatal"
            fatal = True
        continue
    
    # Convert quaternion to rotation matrix
    R_d = quaternion_wxyz_to_matrix(           # evaluator.py:127-129
              target_quaternion_wxyz[trial_index, k])   # wxyz input
    
    # Run full DLS solve
    result ← solve_dls_until_converged(        # evaluator.py:131-133
                model_context, 
                q_seed,                        # SEED = q_initial for k=0, prev solution for k>0
                target_position[trial_index, k],
                R_d,
                dls_config)
    
    # Verify consistency
    standard_success ← (result.position_error_m <= 0.0001   # evaluator.py:135-137
                        AND result.orientation_error_deg <= 0.1)
    assert result.success == standard_success               # evaluator.py:138-145
    
    is_finite ← all(isfinite(result.q_solution))           # evaluator.py:147
    
    record k as WaypointRecord                             # evaluator.py:148-163
    
    if not is_finite:                                      # evaluator.py:166-168
        fatal ← k
        continue
    
    q_seed ← result.q_solution                # evaluator.py:170
                                               # UNCONDITIONAL WARM-START
                                               # regardless of success/failure

return TrialResult(trial_index, waypoints, fatal_waypoint_index)  # evaluator.py:172
```

---

## Answers to 10 Specific Questions

1. **Waypoint 0 seed:**  
   `q_seed = q_initial[trial_index]`  
   **Evidence:** `evaluator.py:101`

2. **Waypoint k>0 seed:**  
   `q_seed = result.q_solution` from waypoint k−1, **unconditional** (success or failure).  
   **Evidence:** `evaluator.py:170`

3. **Max iterations per waypoint:**  
   **300** (read from `dls_config["max_iterations"]`, `solver.py:348`)  
   **Evidence:** `configs/dls_locked.json:28`

4. **On DLS success:** `q_solution` (converged joint config) propagated as seed.  
   **Evidence:** `evaluator.py:170` — no special-casing

5. **On DLS failure with finite result:** Same `q_solution` (last iterate before termination) propagated as seed. **No reset, no fallback to q_initial.**  
   **Evidence:** `evaluator.py:170` — applies regardless of `result.success`

6. **Backtracking:** **NONE.** No code for reverting to a previous waypoint's solution.

7. **Skipping failed waypoints:** **NO.** All 200 waypoints are processed in order; failure is recorded but trial continues.

8. **Trajectory continuation after failure:** **YES.** Ordinary failures (stagnation, max_iterations) do not stop the trial. Only fatal (non-finite q_solution) stops remaining waypoints.

9. **Reset mid-trial:** **NEVER.** `q_seed` is never reset to `q_initial` after waypoint 0.

10. **Reset between trials:** **YES.** Each `evaluate_trial()` call starts fresh with `q_seed = q_initial[trial_index]`.

---

## Verification of Target Statement

> "Waypoint zero starts from q_initial. Each subsequent waypoint uses the joint configuration returned by the preceding full DLS solve. If a solve reaches the iteration limit without satisfying the convergence thresholds but returns a finite joint configuration, that finite result is still propagated forward as the seed for the next waypoint. The evaluation proceeds in the prescribed waypoint order without backtracking."

**VERDICT: CORRECT.**

All four claims are verified:
1. ✅ wp0 seed = q_initial (`evaluator.py:101`)
2. ✅ wp k>0 seed = preceding solve's q_solution (`evaluator.py:170`)  
3. ✅ finite failure propagated (ordinary failures return finite q_solution = last iterate)
4. ✅ no backtracking, prescribed order

**One addition not stated above:** If `q_solution` is non-finite (a fatal case), the trial halts and remaining waypoints are recorded with inf errors — not propagated.

---

## Trial-to-Trial Independence

Each `evaluate_trial()` call (`run_dls_630.py:104-113`) passes:
- `dataset.q_initial[trial_index]` — trial-specific seed
- `dataset.target_position[trial_index]` — trial-specific targets
- `dataset.target_quaternion_wxyz[trial_index]` — trial-specific orientations

No state is carried between trials. The MuJoCo `data` object is freshly allocated per waypoint solve (`model_context.new_data()` inside `solve_dls_until_converged()`).

**Evidence:** `run_dls_630.py:104-113`, `solver.py:352`

---

## Complete Trajectory Success Definition

```python
# evaluator.py:68-71
def complete_trajectory_success(self):
    return (
        len(self.waypoints) == 200
        and all(w.standard_success for w in self.waypoints)
    )
```

**All 200 waypoints must individually meet the 0.1 mm / 0.1° standard.**  
No partial credit. No weighting of failures.

**Evidence:** `kr810_dls/evaluator.py:68-71`
