# REWARD_V7.md -- the V7 bounded, normalized reward

V7 is a **reward-only** revision of `kr810_mpdik_v6`. Nothing about the dataset, the DLS solver,
the observation, the action, the PPO hyperparameters, the rescue pipeline, the candidate ranking,
or the failure-propagation policy changed. This document explains every design choice behind the
one thing that did change: `srpdik/policy/mpdik_reward.py`.

Formula recap (see `ALGORITHM_V7.md` for the fully-worked pseudocode):

```
total_reward = TCR_bounded + TPR_normalized + r_attempt + r_continuity
```

computed once per PPO rescue attempt, after that attempt's own full DLS solve -- never for a
baseline-success waypoint, and never anywhere else.

## Why V6's `MDE = 0.85 m` / `MOE = 2.0` were dropped

V6 reset the target-proximity anchor (`MDE`/`MOE`) to two fixed constants -- `0.85` meters and
`2.0` (a cosine-distance orientation unit) -- at the start of every rescue, regardless of how far
the waypoint's actual starting error was from those numbers. For a typical waypoint (baseline
error already well under a meter), the anchor was almost always far looser than the real starting
point, so most of the very first attempt's improvement was "free" credit against an artificially
bad reference, not signal about whether PPO actually helped. V7 replaces this with an anchor
computed from the **real** pre-rescue state: `min(error at q_waypoint_start, error of the failed
baseline)`. The reward's first data point is now the actual situation PPO was handed, not a
constant tuned once and forgotten.

## Why normalize by the completion thresholds

V6 mixed raw meters and raw degrees (via `EF = DE * (1+OE) + OE`) into one combined-error number
scaled by `1e6` at success. Position and orientation live on physically incomparable scales, so
combining raw units forces an implicit, unexamined trade-off between them. V7 instead normalizes
both errors by the same standard the DLS solver itself already uses to decide success --
`ep = distance_error_m / 0.0001`, `eo = orientation_error_deg / 0.1` -- so `ep == 1` and `eo == 1`
both mean literally "exactly at the completion threshold," on the same 1.0-anchored scale, before
any weighting is applied.

## Why position and orientation get equal weight

V6 weighted orientation's proximity term by `0.425` relative to position's `1.0` (`TPR = (DPR +
0.425 * OPR) / 10`), with no documented justification for that specific ratio, and no equivalent
weighting difference anywhere else in the task's own success definition (`0.1 mm` and `0.1 deg`
are simply the two halves of one `AND` condition). V7 sets `position_progress_weight =
orientation_progress_weight = 1.0`: since both errors are already normalized to the same
threshold-relative scale, an arbitrary secondary weight would just reintroduce the same
unexamined trade-off the normalization step removed.

## Why the success reward is bounded to `[5.0, 7.0]`

V6's success term, `3.0 + (ET - EF) * 1e6`, is unbounded in principle and in practice dominates
every other term in the return by many orders of magnitude the instant a solve is even slightly
more precise than the threshold. That makes the rest of the reward (progress shaping, attempt
cost, continuity) numerically irrelevant near success, and makes value-function targets swing
wildly between a `~-0.003` step and a `~1e5`-scale step. V7's `TCR_bounded = 5.0 + 2.0 * (1 -
clip(E, 0, 1))`, `E = max(ep, eo)`, is bounded: exactly at the threshold `TCR_bounded ~= 5.0`; as
the solution's error goes to zero, `TCR_bounded -> 7.0`. Success is always clearly the best
possible outcome (it dominates every non-success total_reward, since the other three terms are
individually bounded well below `5.0`), without ever swamping PPO's value estimates by six orders
of magnitude.

## Why `-0.003` is kept for every failed attempt

`-0.003` (now its own term, `r_attempt`, rather than folded into `TCR`) is a small, constant cost
per unresolved rescue attempt -- large enough to prefer fewer attempts at equal final precision,
small enough to never outweigh the progress or success signal. V7 keeps the exact V6 value on
purpose: this reward revision is meant to isolate the effect of the *shape* of the reward
(normalization, bounding, the continuity term), not to also retune the per-attempt cost at the
same time.

## Why there is no `r_late`

V6 never had a documented `r_late` term either, and V7 explicitly does not introduce one. A
late-success penalty would double up with `r_attempt` (which already charges every non-success
attempt) and would additionally bias the policy toward a *specific* attempt count rather than
toward reaching the threshold as reliably as possible. `use_late_penalty: false` in
`configs/mpdik_reward_v7.json` records this decision explicitly so a future edit cannot
reintroduce one silently.

## The role of `r_continuity`

Every rescue attempt runs one full DLS solve from a PPO-chosen seed to a final joint
configuration; that final configuration becomes `q_current` for the *next* rescue attempt's
observation (on a finite failure) or is discarded (on success/timeout). Nothing in V6 discouraged
a PPO seed that resolves to a wildly different joint configuration than where the waypoint started,
even when a nearby configuration would have solved just as well -- and the joint configuration a
waypoint's rescue *starts* from is exactly the configuration the *previous* waypoint's rescue
ended at, so a large unnecessary jump on one waypoint can make the next waypoint's baseline solve
harder for no benefit to precision. `r_continuity = -0.2 * continuity_metric`, where
`continuity_metric` is the RMS joint-range-normalized displacement from `q_waypoint_start` to the
attempt's own final `q_eval`, gives the policy a small, strictly bounded (`[-0.2, 0]`) preference
for the more conservative of two equally-precise solutions, without ever being able to outweigh
`r_attempt`'s cost of *not* solving the waypoint at all, let alone success.

## Why RMSE is never in the reward

Position/orientation RMSE (over a trajectory, a trial, or the whole 630-trial/126000-waypoint
dataset) is only meaningful as an *aggregate* computed after many waypoints are already resolved --
it cannot be computed from a single rescue attempt's own DE/theta, and using a running/partial
RMSE as a per-attempt reward would make the reward for the exact same attempt outcome depend on
every other waypoint evaluated so far in the same run, breaking the Markov property the rescue-
attempt MDP already relies on. `use_rmse_in_reward: false` in `configs/mpdik_reward_v7.json`
records this explicitly. RMSE remains exactly what it always was: an evaluation-only aggregate,
computed by `kr810_mpdik.reporting.build_overall_metrics`/`summarize_trials` over completed
waypoints, on the same trajectory/trial/dataset granularity as V6.

## When the reward is computed

Exactly once per PPO rescue attempt, **after** that attempt's own full DLS solve (`<= 300`
iterations) -- never immediately after PPO proposes an action, and never before the DLS solve has
produced a final `q_solution`/error pair. This is unchanged from V6 and is what makes `q_eval` (the
input to `r_continuity`) well-defined: it is always a DLS-solved configuration, never a raw PPO
seed.

## V7 is reward-only

Everything else -- the 20-D observation, the 7-D absolute-seed action, the DLS solver and its
adaptive damping/stagnation rules, the 300-iteration budget, the 0.1 mm / 0.1 deg completion
standard, the 1000-attempt rescue cap, the rescue candidate ranking, and the best-finite-failure
propagation policy -- is byte/semantic-identical to V6. This isolation is deliberate: if V7 trains
differently from V6, the only thing that could explain it is this reward.
