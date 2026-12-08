# ALGORITHM_V7.md -- KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D

This is the full specification of the algorithm shipped in `kr810_mpdik_v7`. V7 is a **reward-only**
revision of `kr810_mpdik_v6`: every locked property below is byte/semantic-identical to V6's, except
the reward section, which is rewritten in full. See `REWARD_V7.md` for the rationale behind the
reward change and `MIGRATION_V6_TO_V7.md` for the exact file-by-file diff from V6.

## Locked properties (unchanged from V6)

- **DLS-first.** Every waypoint always runs one full DLS baseline solve first, seeded from
  `q_waypoint_start` (`srpdik/envs/mpdik_ppo_dls_env.py::_advance_within_trial`).
- **PPO rescue only after baseline failure.** A baseline success is appended as `q_selected`
  immediately; PPO is never invoked, no Gym transition is created, no PPO reward is computed, and
  no PPO timestep is consumed (`_record_baseline_success`, `_advance_within_trial`).
- **Discard failed baseline joint result.** `baseline.q_solution` and `baseline.q_best_iterate` are
  never read into `q_current`, never enter the candidate pool, and never propagate to the next
  waypoint (`_init_rescue`: `q_current = q_waypoint_start.copy()`, no baseline candidate is ever
  built). The baseline's own errors ARE read once, only to seed the V7 reward's TPR anchor -- see
  "Reward" below -- but its `q_solution` is still discarded outright.
- **Rescue starts from original waypoint q seed.** `_RescueState.q_waypoint_start` is captured
  once, before any attempt, and `q_current` is initialized from it, never from the baseline
  (`_init_rescue`).
- **20-D target-aware observation.** `normalized_current_q(7) + signed_position_error_world(3) +
  signed_orientation_error_world(3) + normalized_target_position(3) +
  canonical_target_quaternion(4) = 20` (`srpdik/features/mpdik_observation.py`). Byte/semantic-
  equivalent to V6; not touched by V7.
- **No previous action in observation.** No `previous_ppo_action` field, under any name.
- **No attempt progress in observation.** No `attempt_progress` field, under any name.
- **1 PPO action : 1 full DLS solve.** `execute_rescue_attempt` maps exactly one action to one
  absolute joint seed and calls `solve_dls_until_converged` exactly once; `dls_single_update` is
  never called from the environment or the evaluator.
- **Maximum 1000 attempts.** `MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT = 1000`
  (`srpdik/mpdik_constants.py`); attempts run `1..1000`, there is no attempt 1001.
- **Best finite rescue final `q_solution` propagation.** The candidate pool
  (`srpdik/mpdik_candidate_ranking.py`) is built only from each finite rescue attempt's own final
  `result.q_solution` -- never `result.q_best_iterate`, never the baseline, never a non-finite
  result. This module is byte-identical to V6's; the reward change never touches it.
- **One selected 7-D solution per waypoint.** Exactly one `q_selected` is appended to `Q` per
  waypoint (`Q.append(q_selected)` in the pseudocode below; one dict per waypoint in
  `waypoint_records` / `resolve_waypoint`).
- **200 x 7 output.** `Q.shape == (200, 7)` for a full trial (verified by
  `tests/test_algorithm_invariants_v7.py` and preflight check 15).
- **No rollback.** `waypoint_index` only ever increases; a waypoint's `q_seed` for the next
  waypoint is always that waypoint's own `q_selected`, never an earlier waypoint's.

## What changed from V6: the reward only

`srpdik/policy/mpdik_reward.py` is entirely rewritten. Nothing about *when* it runs changed (still
exactly once per PPO rescue attempt, after that attempt's own full DLS solve, never for a
baseline-success waypoint). See "Reward" below for the exact formula.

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
        # baseline.q_solution / q_best_iterate discarded outright -- never read again as a
        # candidate. Only its own DE/theta feed the V7 reward's best_ep/best_eo anchor below.
        q_current = q_waypoint_start.copy()

        ep_start, eo_start = normalized_errors(pose_errors_of(q_waypoint_start, T[k]))
        ep_baseline, eo_baseline = normalized_errors(baseline.position_error_m, baseline.orientation_error_deg)
        best_ep, best_eo = initial_best_errors(ep_start, eo_start, ep_baseline, eo_baseline)

        best_candidate = None
        rescued = False

        for attempt in 1 .. 1000:
            observation_20d = build_mpdik_observation(q_current, T[k])   # 20-D, no rescue context
            action = PPO(observation_20d)                                # [-1, 1]^7
            q_ppo_seed = absolute_action_mapping(action)                 # same V1-V6 affine map
            result = solve_dls_until_converged(q_ppo_seed, T[k], dls_locked.json)  # ONE full solve

            if action or result is non-finite:
                # q_current, best_ep/best_eo, candidate pool: all UNCHANGED.
                DE, theta_deg = pose_errors_of(q_current, T[k])          # recomputed from q_current
                q_eval = q_current
                reward = compute_mpdik_reward(DE, theta_deg, best_ep, best_eo, q_eval,
                                               q_waypoint_start, timed_out=(attempt == 1000))
                continue

            DE = result.position_error_m
            theta_deg = result.orientation_error_deg
            done = (DE <= 0.0001 and theta_deg <= 0.1)
            q_eval = result.q_solution

            reward = compute_mpdik_reward(DE, theta_deg, best_ep, best_eo, q_eval,
                                           q_waypoint_start, timed_out=(attempt == 1000))
            ep, eo = normalized_errors(DE, theta_deg)
            best_ep, best_eo = min(best_ep, ep), min(best_eo, eo)   # updated AFTER reward, never before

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

## Candidate ranking (V6/V7 spec section 7) -- unchanged from V6

```
normalized_position    = position_error_m / 0.0001
normalized_orientation = orientation_error_deg / 0.1
primary_score           = max(normalized_position, normalized_orientation)
secondary_score          = normalized_position + normalized_orientation
ranking key: (primary_score, secondary_score, attempt_index), smaller is better
```

No continuity penalty, joint-jump penalty, previous-action penalty, duplicate-action penalty,
attempt-progress penalty, or baseline score is ever added to this key
(`srpdik/mpdik_candidate_ranking.py`). This is the *candidate selection* key -- unrelated to (and
untouched by) the reward's own `r_continuity` term, which only shapes the PPO training signal.

## Reward (V7 spec section 4) -- `srpdik/policy/mpdik_reward.py`

```
ep = distance_error_m / 0.0001            # normalized position error
eo = orientation_error_deg / 0.1          # normalized orientation error
done = (ep <= 1 and eo <= 1)

# TPR anchor, seeded once per waypoint's rescue from the ACTUAL pre-rescue state:
ep_start, eo_start   = normalized errors of q_waypoint_start
ep_baseline, eo_baseline = normalized errors of the failed baseline's own q_solution
best_ep = min(ep_start, ep_baseline) if baseline result finite else ep_start
best_eo = min(eo_start, eo_baseline) if baseline result finite else eo_start

# Per attempt, after its own full DLS solve:
position_progress    = (best_ep - ep) / max(best_ep, 1.0)
orientation_progress = (best_eo - eo) / max(best_eo, 1.0)
shape(p) = clip(p, 0, 1)             if p >= 0
shape(p) = 0.25 * clip(p, -1, 0)     if p <  0
TPR_position    = 1.0 * shape(position_progress)      # in [-0.25, 1.0]
TPR_orientation = 1.0 * shape(orientation_progress)    # in [-0.25, 1.0]
TPR_normalized  = TPR_position + TPR_orientation       # in [-0.5, 2.0]

best_ep <- min(best_ep, ep); best_eo <- min(best_eo, eo)   # updated AFTER TPR, never before

E = max(ep, eo)
TCR_bounded = 5.0 + 2.0 * (1 - clip(E, 0, 1))    if done      # in [5.0, 7.0]
TCR_bounded = 0.0                                if not done

r_attempt = 0.0      if done
r_attempt = -0.003   if not done

joint_range = max(q_max - q_min, 1e-8)
normalized_joint_delta = (q_eval - q_waypoint_start) / joint_range
continuity_metric = clip(sqrt(mean(normalized_joint_delta ** 2)), 0, 1)
r_continuity = -0.2 * continuity_metric          # in [-0.2, 0]

total_reward = TCR_bounded + TPR_normalized + r_attempt + r_continuity
if attempt_index >= 1000 and not done: total_reward = -3.0   # exact timeout; never overrides success
```

`q_eval` is the rescue attempt's own final `result.q_solution` (or the unchanged `q_current` on a
non-finite attempt). RMSE is never read here. See `REWARD_V7.md` for the full rationale.

## Evaluation / training parity (V6/V7 spec section 12) -- unchanged from V6

`srpdik/envs/mpdik_ppo_dls_env.py::execute_rescue_attempt` and
`kr810_mpdik/evaluate.py::resolve_waypoint` both call the identical
`execute_rescue_attempt`/`build_rescue_candidate`/`candidate_is_better`/`compute_mpdik_reward`
functions -- there is no second reimplementation of the rescue-attempt mechanics for evaluation.
The reward value itself is never read by any metric or report; only DLS/candidate-ranking outcomes
(`q_solution`, success, attempts used) are.

## Model ranking (V6/V7 spec section 12) -- unchanged from V6 -- `kr810_mpdik/ranking.py`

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

## Per-trial / per-run outputs (V6/V7 spec section 12) -- unchanged from V6

Each evaluated trial stores, per waypoint: `q_solution (7,)`, `waypoint_success`,
`waypoint_source`, `attempts_used` (`ppo_attempts_used` in the record, `0` for a baseline
success). A full 630-trial evaluation can be exported as
`trajectory_joint_solutions_630x200x7.npz` holding `q_solution (630,200,7)`,
`waypoint_success (630,200)`, `waypoint_source (630,200)`, `attempts_used (630,200)`
(`kr810_mpdik/reporting.py::build_trajectory_solutions_npz`). `waypoint_results_126000.csv` stores
`q1..q7` as separate columns in addition to the joined `q_solution` string.

## Console logging (V7 spec section 9/10 -- new in V7, logging-only)

Training prints one compact line every time an env finishes a 200-waypoint trajectory
(`--trajectory-log-every`, default 1); evaluation prints one compact summary line per trial
(`--trajectory-log-every`) plus, depending on `--waypoint-log` (`none`/`failures`/`all`), a line
per unresolved or every waypoint. Neither ever prints per-PPO-attempt output, and neither changes
the scheduler, the rollout, or any metric -- see `kr810_mpdik/train.py::_TrainingLogCallback` and
`kr810_mpdik/evaluate.py::EvalProgressLogger`.
