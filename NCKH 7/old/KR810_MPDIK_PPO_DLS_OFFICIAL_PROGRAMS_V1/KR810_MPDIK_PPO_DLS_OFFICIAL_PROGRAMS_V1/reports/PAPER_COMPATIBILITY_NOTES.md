# Paper Compatibility Notes (MPDIK-PPO-DLS)

Points where the Yu & Tan paper's description is not fully specified for a KR810/MuJoCo/
Dataset-v2 implementation, and the decision locked here per
`PROMPT_CHUYEN_SRPPO_SANG_MPDIK_PPO_DLS.md` section 0 ("Khi bài báo không mô tả đủ
rõ, thực hiện theo các quyết định khóa trong prompt này và ghi rõ trong
reports/PAPER_COMPATIBILITY_NOTES.md").

## 1. `Action` in the perception table is the *previous* action

The paper's perception table lists 7 joint angles, `Action`, distance error, orientation error,
and step. An observation is built *before* the current PPO decision exists, so `Action` cannot be
the action about to be taken -- it is necessarily the action used on the *previous* decision.
Implemented as `previous_action` at observation slice `7:14`
(`srpdik/features/mpdik_observation.py`), reset to `zeros(7)` at every true reset and at every new
target/waypoint.

## 2. The official action is absolute joint target, not a residual

The paper's pseudocode states `New joint angles = Action`. This project's earlier SR-PPO-DLS
method used a bounded *residual* seed correction on top of a base state; MPDIK deliberately
replaces that with the paper's literal reading: the action **is** the next joint configuration
(mapped from `[-1,1]` to the operational limits), not a delta on top of one. See
`srpdik/policy/mpdik_action.py`.

## 3. Target-proximity reward uses the *previous* minimum, then updates it

Section 7.3 of the design prompt is explicit that `TPR` must be computed from `MDE_prev`/
`MOE_prev` (the minima *before* this PPO-DLS cycle), and only after computing `DPR`/`OPR` does the
implementation update `MDE <- min(MDE_prev, DE)` / `MOE <- min(MOE_prev, OE)`. This ordering is an
implementation convention needed to avoid a reward that trivially collapses to zero once the
minimum has already been reached once (if the minimum were updated *before* scoring the reward,
`DPR`/`OPR` would be zero on every subsequent cycle at the same or worse error, even though the
paper's design intends a small negative reward for regression). Implemented in
`srpdik/policy/mpdik_reward.py::compute_mpdik_reward` (`target_proximity_reward` is called before
`update_minima`).

## 4. Orientation success uses geodesic angle; `OE` (cosine-distance) is for reward/observation

Two different orientation quantities are used for two different purposes, both derived from the
same `orientation_geodesic_angle(R_target, R_current)`:

- **Success/evaluation**: the raw geodesic angle `theta_deg = degrees(theta)`, compared against
  the paper's `0.001` degree threshold and the Dataset v2 tiers' degree thresholds.
- **Reward/observation input**: the cosine-distance `OE = 1 - cos(theta/2)`, which is bounded in
  `[0, 1]` and is what `EF`, `TCR`'s completion check components, and the 18-D observation's
  `normalized_orientation_error` field are built from.

The two are never conflated: `is_target_complete(DE, theta_deg)` (used for both the reward's
completion condition and Point-IK/PPO-only success in the evaluation CLIs) always takes the raw
degree value, never `OE`.

## 5. Activation function: `tanh`

The paper does not specify an MLP activation function. `tanh` is used (matching the legacy
SR-PPO-DLS project's own stable default, see `configs/mpdik_ppo_paper.json`), configurable via the
`policy.activation` field of the PPO config and validated against a small allowed set
(`tanh`/`relu`/`elu`/`gelu`) in `srpdik/mpdik_config.py`.

## 6. Step budget: 1000 by default, 2000 only as an explicit ablation

The paper mentions both 1000 and 2000 steps in different places (Algorithm 3 vs. an ablation
discussion). `max_mpdik_steps_per_target = 1000` is the shipped default
(`configs/mpdik_reward_paper.json`); a run wanting 2000 must pass its own reward config with that
value explicitly overridden -- 2000 is never silently substituted as the default.

## Other locked decisions carried over unchanged from the prompt (not paper ambiguities, but
worth stating explicitly)

- `incomplete_tcr` defaults to `-0.003`; `-0.0015` is accepted by the config loader only as a
  documented ablation value (`srpdik/mpdik_config.py::load_mpdik_reward_config` rejects any other
  value).
- The simultaneous success condition `DE <= DET and theta_deg <= 0.001deg` is never replaced by
  `EF <= ET` alone -- `is_target_complete` checks both raw quantities directly.
- Timeout forces `Reward = -3.0` regardless of the `TCR + TPR` value computed for that cycle, but
  never overrides a cycle that *also* completes the target on the same step (a target that
  succeeds exactly at the budget boundary is scored as a success, not a timeout).
- The recovery policy on trajectory-waypoint timeout/failure is
  `last_successful_then_trial_initial`: the next waypoint's base state is the last waypoint that
  completed in this episode, or (if none has yet) the trial's own true `q_initial` -- never a
  dataset `q_reference`, which this implementation never reads in the first place.
