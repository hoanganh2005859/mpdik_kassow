# ALGORITHM_V6.md -- KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D

This is the full specification of the algorithm shipped in `kr810_mpdik_v6`. It restates and locks
down the required properties (source: `PROMPT_KR810_MPDIK_V6_20D.md`), each one traceable to
the code that implements it.

## Locked properties

- **DLS-first.** Every waypoint always runs one full DLS baseline solve first, seeded from
  `q_waypoint_start` (`srpdik/envs/mpdik_ppo_dls_env.py::_advance_within_trial`).
- **PPO rescue only after baseline failure.** A baseline success is appended as `q_selected`
  immediately; PPO is never invoked, no Gym transition is created, no PPO reward is computed, and
  no PPO timestep is consumed (`_record_baseline_success`, `_advance_within_trial`).
- **Discard failed baseline joint result.** `baseline.q_solution` and `baseline.q_best_iterate` are
  never read into `q_current`, never enter the candidate pool, and never propagate to the next
  waypoint (`_init_rescue`: `q_current = q_waypoint_start.copy()`, no baseline candidate is ever
  built).
- **Rescue starts from original waypoint q seed.** `_RescueState.q_waypoint_start` is captured
  once, before any attempt, and `q_current` is initialized from it, never from the baseline
  (`_init_rescue`).
- **20-D target-aware observation.** `normalized_current_q(7) + signed_position_error_world(3) +
  signed_orientation_error_world(3) + normalized_target_position(3) +
  canonical_target_quaternion(4) = 20` (`srpdik/features/mpdik_observation.py`).
- **No previous action in observation.** No `previous_ppo_action` field, under any name.
- **No attempt progress in observation.** No `attempt_progress` field, under any name.
- **1 PPO action : 1 full DLS solve.** `execute_rescue_attempt` maps exactly one action to one
  absolute joint seed and calls `solve_dls_until_converged` exactly once; `dls_single_update` is
  never called from the environment or the evaluator.
- **Maximum 1000 attempts.** `MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT = 1000`
  (`srpdik/mpdik_constants.py`); attempts run `1..1000`, there is no attempt 1001.
- **V3 / paper TCR+TPR reward.** `srpdik/policy/mpdik_reward.py` is the V3 formula, ported
  unchanged: `Reward = TCR + TPR`.
- **Best finite rescue final `q_solution` propagation.** The candidate pool
  (`srpdik/mpdik_candidate_ranking.py`) is built only from each finite rescue attempt's own final
  `result.q_solution` -- never `result.q_best_iterate`, never the baseline, never a non-finite
  result.
- **One selected 7-D solution per waypoint.** Exactly one `q_selected` is appended to `Q` per
  waypoint (`Q.append(q_selected)` in the pseudocode below; one dict per waypoint in
  `waypoint_records` / `resolve_waypoint`).
- **200 x 7 output.** `Q.shape == (200, 7)` for a full trial (verified by
  `tests/test_environment.py::test_full_trial_yields_200x7_with_sequential_seed_propagation_and_no_rollback`
  and preflight check 12).
- **No rollback.** `waypoint_index` only ever increases; a waypoint's `q_seed` for the next
  waypoint is always that waypoint's own `q_selected`, never an earlier waypoint's.

## Pseudocode (as implemented)

```text
q_seed = q_initial
Q = []

for k in 0 ... 199:
    q_waypoint_start = q_seed.copy()

    baseline = solve_dls_until_converged(q_waypoint_start, T[k], dls_locked.json)

    if baseline.success:
        q_selected = baseline.q_solution
        source = "baseline_success"
    else:
        # baseline.q_solution / q_best_iterate discarded outright -- never read again.
        q_current = q_waypoint_start.copy()
        MDE, MOE = 0.85, 2.0
        best_candidate = None
        rescued = False

        for attempt in 1 .. 1000:
            observation_20d = build_mpdik_observation(q_current, T[k])   # 20-D, no rescue context
            action = PPO(observation_20d)                                # [-1, 1]^7
            q_ppo_seed = absolute_action_mapping(action)                 # same V1-V5 affine map
            result = solve_dls_until_converged(q_ppo_seed, T[k], dls_locked.json)  # ONE full solve

            if action or result is non-finite:
                # q_current, MDE/MOE, candidate pool: all UNCHANGED.
                DE, OE, theta_deg = pose_errors_of(q_current, T[k])       # recomputed from q_current
                reward = compute_mpdik_reward(DE, OE, theta_deg, MDE, MOE,
                                               timed_out=(attempt == 1000))
                continue

            DE = result.position_error_m
            theta_deg = result.orientation_error_deg
            OE = 1 - cos(radians(theta_deg) / 2)
            done = (DE <= 0.0001 and theta_deg <= 0.1)

            reward = compute_mpdik_reward(DE, OE, theta_deg, MDE, MOE, timed_out=(attempt == 1000))
            MDE, MOE = min(MDE, DE), min(MOE, OE)          # updated AFTER reward, never before

            if done:
                q_selected = result.q_solution
                source = "ppo_rescue_success"
                rescued = True
                break

            q_current = result.q_solution                  # this attempt's OWN result
            candidate = build_rescue_candidate(result.q_solution, DE, theta_deg, attempt)
            if best_candidate is None or candidate_is_better(candidate, best_candidate):
                best_candidate = candidate

        if not rescued:
            if best_candidate is not None:
                q_selected = best_candidate.q
                source = "ppo_rescue_best_finite_failure"
            else:
                q_selected = q_waypoint_start
                source = "no_finite_rescue_keep_waypoint_start"

    Q.append(q_selected)
    q_seed = q_selected

assert Q.shape == (200, 7)
return Q
```

## Candidate ranking (V6 spec section 7)

```
normalized_position    = position_error_m / 0.0001
normalized_orientation = orientation_error_deg / 0.1
primary_score           = max(normalized_position, normalized_orientation)
secondary_score          = normalized_position + normalized_orientation
ranking key: (primary_score, secondary_score, attempt_index), smaller is better
```

No continuity penalty, joint-jump penalty, previous-action penalty, duplicate-action penalty,
attempt-progress penalty, or baseline score is ever added to this key
(`srpdik/mpdik_candidate_ranking.py`).

## Reward (V6 spec section 9) -- `srpdik/policy/mpdik_reward.py`

```
DE = Euclidean position error, meters
theta = SO(3) geodesic orientation error, radians
OE = 1 - cos(theta / 2)
AOE = 1 + OE
EF = DE * AOE + OE

DET = 0.0001; OET = 1 - cos(radians(0.1) / 2); ET = DET * (1 + OET) + OET

TCR = 3.0 + (ET - EF) * 1.0e6      if done
TCR = -0.003                       if not done

DPR = MDE_prev - DE   if DE < MDE_prev  else  0.25 * (MDE_prev - DE)
OPR = MOE_prev - OE   if OE < MOE_prev  else  0.25 * (MOE_prev - OE)
TPR = (DPR + 0.425 * OPR) / 10.0

reward = TCR + TPR
if attempt_index >= 1000 and not done: reward = -3.0   # exact timeout; never overrides a success
```

`MDE`/`MOE` reset to `0.85`/`2.0` at the start of each waypoint's rescue and are updated only
*after* TCR and TPR have both been computed for the current attempt (never before).

## Evaluation / training parity (V6 spec section 12)

`srpdik/envs/mpdik_ppo_dls_env.py::execute_rescue_attempt` and
`kr810_mpdik/evaluate.py::resolve_waypoint` both call the identical
`execute_rescue_attempt`/`build_rescue_candidate`/`candidate_is_better`/`compute_mpdik_reward`
functions -- there is no second reimplementation of the rescue-attempt mechanics for evaluation.

## Model ranking (V6 spec section 12) -- `kr810_mpdik/ranking.py`

1. maximize `complete_trajectory_runs`
2. maximize `successful_waypoints`
3. maximize `ppo_rescued_waypoints`
4. minimize `ppo_unresolved_waypoints`
5. minimize `mean_attempt_to_success`
6. minimize `overall_position_rmse_mm`
7. minimize `overall_orientation_rmse_deg`
8. minimize `evaluation_runtime_seconds`
9. minimize `timestep` (tie-break only)

Never training reward, episode reward, policy/value loss, entropy, "the last checkpoint", or seed.

## Per-trial / per-run outputs (V6 spec section 12)

Each evaluated trial stores, per waypoint: `q_solution (7,)`, `waypoint_success`,
`waypoint_source`, `attempts_used` (`ppo_attempts_used` in the record, `0` for a baseline
success). A full 630-trial evaluation can be exported as
`trajectory_joint_solutions_630x200x7.npz` holding `q_solution (630,200,7)`,
`waypoint_success (630,200)`, `waypoint_source (630,200)`, `attempts_used (630,200)`
(`kr810_mpdik/reporting.py::build_trajectory_solutions_npz`). `waypoint_results_126000.csv` stores
`q1..q7` as separate columns in addition to the joined `q_solution` string.
