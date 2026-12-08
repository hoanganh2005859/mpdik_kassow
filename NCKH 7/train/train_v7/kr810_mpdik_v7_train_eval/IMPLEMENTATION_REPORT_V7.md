# IMPLEMENTATION_REPORT_V7.md

Build report for `kr810_mpdik_v7_train_eval`, a reward-only revision of `kr810_mpdik_v6_train_eval`.

## Source

- Source V6 package used: `D:\data\hoang_anh\mpdik_6\kr810_mpdik_v6_train_eval` (directory form,
  priority 1 per the build instructions). Not modified.
- Output: `D:\data\hoang_anh\mpdik_6\kr810_mpdik_v7_train_eval`

## What changed

See `MIGRATION_V6_TO_V7.md` for the full, exhaustive file-by-file diff. In summary: the reward
module (`srpdik/policy/mpdik_reward.py`), its constants (`srpdik/mpdik_constants.py` reward
block), its config schema and loader (`configs/mpdik_reward_v7.json`,
`srpdik/mpdik_config.py::load_mpdik_reward_config`), the env's reward call sites
(`srpdik/envs/mpdik_ppo_dls_env.py`), the evaluator's parity call site
(`kr810_mpdik/evaluate.py::resolve_waypoint`), checkpoint identity/compatibility
(`kr810_mpdik/checkpoint.py`), and package identity strings throughout. New: console
trajectory-progress logging (train + evaluate), `scripts/preflight_v7.py`, `tests/`, and this
documentation set.

## What did not change

Dataset V5 (byte-identical, same SHA-256), the MuJoCo KR810 model, the DLS solver (adaptive
damping, stagnation, failure reasons, `max_iterations=300`), the 20-D observation, the 7-D
absolute-seed action, the PPO architecture and every hyperparameter, the deterministic
fixed-partition scheduler (`158/158/157/157`), the DLS-first/PPO-rescue-on-failure pipeline, the
1000-attempt cap, the rescue candidate ranking, and the best-finite-failure propagation policy. No
failure-propagation gate was added.

## Verification performed

1. **`python -m pytest -q`**: 56 tests, all passed (0 failed, 0 errors). Covers the 34 required
   invariants from spec section 13: observation/action/DLS/threshold unchanged; baseline-success
   produces no PPO reward; baseline-failure opens exactly one rescue; one PPO step is exactly one
   full DLS solve; the 1000-attempt cap; absence of `initial_mde=0.85`/`initial_moe=2.0`/
   `success_scale=1e6` at the constants-module level; equal position/orientation progress weight;
   TPR sign/damping/bounds; TCR bounds and boundary values; `r_attempt` values; continuity
   zero/monotonicity/bound; timeout/success-at-1000 interaction; non-finite-input handling;
   RMSE/late-penalty absence from the reward module; failure-propagation policy string and
   candidate-ranking formula unchanged; scheduler partition sizes; dataset SHA-256; the
   trajectory-log callback firing exactly once per completed trajectory; V7-vs-V6 checkpoint
   rejection.

2. **`python scripts/preflight_v7.py`**: 58 checks across 18 sections, all `PASS`. Notably section
   12/13 drove the real production rescue machinery (`execute_rescue_attempt` +
   `compute_mpdik_reward`) against a real Dataset V5 baseline-failure waypoint and printed the full
   V7 reward breakdown per attempt; section 17 drove a real `MPDIKTrajectoryEnv` through exactly
   1000 scripted rescue attempts twice (once ending in success, once in a `-3.0` timeout), and
   confirmed a 1001st `step()` call is refused; section 18 confirmed a hand-built V6-shaped
   checkpoint manifest is refused by `assert_mpdik_v7_compatible`.

3. **Smoke training** (`python train_mpdik.py --smoke --total-timesteps 4096`): completed cleanly.
   4096/4096 actual timesteps, 2 rollouts, 12 optimizer updates, **0 non-finite losses**, 78
   baseline-failed waypoints all rescued (`rescue_rate = 1.0`), 177 complete 200/200 trajectory
   runs recorded from baseline-only trials within the smoke budget, `reward_schema_version` in
   both the training summary and the checkpoint manifest correctly reads
   `kr810_mpdik_v7_bounded_normalized_reward_v1.0.0`. The trajectory-level console log fired once
   per completed trajectory (sample lines below).

4. **Smoke evaluation** (`python evaluate_mpdik.py --smoke --trials 0,1 --waypoints 0-19
   --waypoint-log all`): completed cleanly, 40/40 waypoints successful, 2/2 trials complete
   (200/200 not applicable at this waypoint-subset size; `waypoints_per_trial=20` for the smoke
   scope), `overall_position_rmse_mm`/`overall_orientation_rmse_deg` finite and small, every
   report file listed in `MANIFEST.json`'s required set written, `run_manifest.json` carries
   `reward_schema_version = kr810_mpdik_v7_bounded_normalized_reward_v1.0.0`. No NaN/Inf found in
   any CSV/JSON output.

## Known limitations / not run in this build

- **No full 400000-timestep / 401408-actual-timestep training run** was performed (out of scope
  for this build task; the smoke run demonstrates the pipeline is mechanically correct end to end).
  A real V6-vs-V7 comparison requires running both to completion under identical
  `total_timesteps`.
- **No real trained-V6-checkpoint rejection test** was run against an actual V6 `.zip` model file
  (none was found already trained to completion under this session); the rejection path is instead
  verified against hand-built V6-shaped manifests in `tests/test_checkpoint_compat_v7.py` and
  `scripts/preflight_v7.py` section 18, which exercise the identical `assert_mpdik_v7_compatible`
  code path a real V6 checkpoint would hit.
- The smoke evaluation subset (2 trials x 20 waypoints) happened to resolve every waypoint via the
  DLS baseline alone, so it did not exercise a PPO rescue attempt during evaluation specifically
  (rescue-attempt mechanics were instead verified via preflight and pytest, which do exercise real
  rescue attempts including non-finite-handling and the 1000-attempt boundary).
