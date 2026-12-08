# MPDIK-PPO-DLS for KR810

Multistep PPO-DLS Inverse Kinematics (MPDIK), following Yu & Tan, implemented on top of the same
locked pure-DLS KR810 solver the legacy SR-PPO-DLS method uses. This is a **numerical IK /
trajectory-tracking simulation study**, not a real-robot or real-time claim.

## What changed vs. the legacy SR-PPO-DLS method

| | Legacy SR-PPO-DLS (`srpdik.envs.srppo_dls_env`, still present, **legacy, not default**) | MPDIK-PPO-DLS (`srpdik.envs.mpdik_ppo_dls_env`, **default**) |
|---|---|---|
| One `env.step()` = | 1 PPO residual → safety filter → **1 full DLS solve to convergence** → 1 waypoint | 1 PPO absolute action → **1 DLS single-step (or none)** → 1 PPO-DLS cycle on the current target |
| Action | Bounded residual seed correction (`beta_init`/`beta_track`, per-joint cap, safety accept/fallback) | Absolute joint target: `q = q_min + (a+1)/2*(q_max-q_min)`, clipped to operational limits |
| Observation | 62-D (joint state, pose error, joint margins, sigma_min, condition number, DLS probe, motion history, target tangents, progress, `is_trial_start`) | **18-D**: 7 joint angles + 7 previous action + distance error + orientation error + target-step + `is_initial_state` |
| Reward | Paired SR-PPO reward vs. a pure-DLS baseline (rescue/degradation/action/margin/sigma/smoothness terms) | Paper reward `Reward = TCR + TPR` only (task-completion + target-proximity), no paired baseline in the loss |
| Repeated DLS iterations | Solver iterates internally, invisible to the policy | The policy sees and acts between every DLS update (paper's PPO↔DLS interleaving) |

Both methods share the same foundation and never redefine it: the compiled KR810 MuJoCo model,
forward kinematics/Jacobian/pose-error math, adaptive damping, operational joint limits,
`dls_single_update` (one DLS step) and `solve_dls_until_converged` (full solve, evaluation/
baseline only), success tiers, the dataset split guard, and deterministic seeding.

## Observation (18-D, locked order)

| Slice | Dim | Field |
|---|---:|---|
| `0:7` | 7 | `normalized_joint_angles` = `2*(q-q_min)/(q_max-q_min)-1` |
| `7:14` | 7 | `previous_action` (zeros at a true reset) |
| `14:15` | 1 | `normalized_distance_error` = `DE / 0.85` |
| `15:16` | 1 | `normalized_orientation_error` = `OE / 2.0` |
| `16:17` | 1 | `normalized_target_step` = `min(step / max_step, 1)` |
| `17:18` | 1 | `is_initial_state`: `1.0` only at the first policy decision after a true trial/task reset, `0.0` everywhere else (including every later MPDIK cycle, later waypoints, and the first step of a tracking window that starts mid-trajectory) |

No target position/quaternion, Jacobian, sigma_min, joint-limit margins, DLS probe, or
q-reference ever enters this schema. See `configs/mpdik_observation_18d.json` and
`srpdik/features/mpdik_observation.py`.

## Action (7-D, absolute)

`a ∈ [-1,1]^7 → q_ppo_j = q_min_j + (a_j+1)/2*(q_max_j-q_min_j)`, then clipped to operational
limits. No residual mapping, no `beta`, no per-joint cap, no safety accept/fallback in this path.
NaN/Inf actions are rejected and the step is truncated (never silently substituted). See
`configs/mpdik_action_absolute.json` and `srpdik/policy/mpdik_action.py`.

## One PPO-DLS cycle, in order (`srpdik/envs/mpdik_ppo_dls_env.py::run_mpdik_cycle`)

1. Map the PPO action to an absolute joint target and move the robot there.
2. Score `DE`/`OE`/`theta` at that PPO-only state.
3. If not already at the target, run **exactly one** `dls_single_update` (never a full solve).
4. Move the robot to the DLS result (or stay if DLS was skipped/failed).
5. Score final `DE`/`OE`/`theta` and compute `Reward = TCR + TPR` for the whole cycle.
6. Update `previous_action`, the `MDE`/`MOE` minima, and the target-step counter.
7. If the target is complete, end the Point-IK episode or advance to the next waypoint; otherwise
   the next PPO step continues from the current state (or the target times out at 1000 cycles).

## Reward (`srpdik/policy/mpdik_reward.py`)

```
EF = DE*(1+OE) + OE            AOE = 1 + OE
ET = DET*(1+OET) + OET         DET = 0.0001 m, OET = 1 - cos(radians(0.001)/2)
success  <=>  DE <= DET  and  theta_deg <= 0.001

TCR = 3 + (ET - EF) * 1e6   if success
    = -0.003                otherwise (paper default; -0.0015 is a documented ablation only)

DPR = 0.25*(MDE_prev-DE) if MDE_prev < DE, else MDE_prev-DE, else 0   (OPR analogous on OE)
TPR = (DPR + 0.425*OPR) / 10
Reward = TCR + TPR             (timeout at 1000 cycles/target overrides to Reward = -3.0)
```

## Point-IK and trajectory tracking

- **Point-IK (`MPDIKPointIKEnv`, primary training mode)**: one target per episode, from
  `tier1_point_ik/{split}.npz` (`q_initial`, `target_position`, `target_quaternion_wxyz`, public
  difficulty metadata only -- never a q-target reference).
- **Trajectory tracking (`MPDIKTrajectoryEnv`)**: 400 waypoints/trajectory, each processed as a
  multi-cycle MPDIK target. On success the warm-start `q_current` carries into the next waypoint;
  on timeout the recovery policy `last_successful_then_trial_initial` chooses the next base state
  (never a dataset reference). `is_initial_state` is `0` for every waypoint after the first, and
  for every step of a window that starts mid-trajectory.

## Train / evaluate / package

```bat
scripts\windows\01_preflight_mpdik.bat [DATASET_ROOT]
scripts\windows\02_train_mpdik_600k.bat [DATASET_ROOT] [SEED]
scripts\windows\03_evaluate_point_ik_validation.bat MODEL_ZIP [DATASET_ROOT]
scripts\windows\04_evaluate_trajectory_validation.bat MODEL_ZIP [DATASET_ROOT]
scripts\windows\05_export_official_package.bat
```

or directly:

```bash
python -m srpdik.cli.train_mpdik --dataset-root <DATASET_ROOT> --config configs/mpdik_train_600k.json --output runs/mpdik/train_600k --seed 11
python -m srpdik.cli.evaluate_mpdik --dataset-root <DATASET_ROOT> --split validation --authorized-validation --mode mpdik_trained --model runs/mpdik/train_600k/models/final_model.zip --output runs/mpdik/eval_point_ik
python -m srpdik.cli.evaluate_mpdik_trajectory --dataset-root <DATASET_ROOT> --split validation --authorized-validation --mode mpdik_trained --model runs/mpdik/train_600k/models/final_model.zip --output runs/mpdik/eval_trajectory
```

Evaluation modes (never mixed in one run): `pure_dls`, `ppo_only`, `mpdik_untrained`,
`mpdik_trained`. `frozen_test` is always refused; `validation` requires
`--authorized-validation` and is never used for further tuning after that.

## Limits

Numerical IK / trajectory-tracking simulation only, on the compiled KR810 MuJoCo model -- no
real-robot or real-time claim. The paper's reported 98.37% success is **not** assumed to transfer
to KR810; only measured results are reported (see `reports/TEST_RESULTS_MPDIK.md`). See
`reports/PAPER_COMPATIBILITY_NOTES.md` for every point the paper under-specifies and the decision
taken here.
