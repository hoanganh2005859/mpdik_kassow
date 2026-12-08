# SR-PPO-DLS — Kassow KR810

Safe Residual PPO-guided Damped Least Squares for 7-DOF numerical inverse kinematics.

A shared PPO policy proposes a **bounded residual seed correction**; a safety filter accepts it
or falls back; the **locked pure-DLS solver** then performs the full IK solve. PPO never replaces
DLS and never runs between the solver's internal iterations. One environment step is exactly:

```
1 PPO action  →  1 safety decision  →  1 full locked DLS solve  →  1 waypoint
```

- **Robot:** Kassow KR810, 7 DOF
- **Data:** Dataset v2.0.0 — 210 trajectories × 400 waypoints, 3 trial difficulties
- **Baseline:** locked pure DLS (`cand_D_pure_dls`), warm-start and cold-start
- **Scope:** kinematics only — no dynamics, torque, actuators or collision

Design authority: `SRPPO_DLS_KR810_COMPLETE_DESIGN_UPDATED_2026-07-29.pdf`.

## Status

Phase `core_algorithm` is complete: kinematics + locked DLS port, Dataset v2 loader, 62-D
observation, 7-D residual action, safety filter, paired reward, baseline cache and the Gymnasium
environment.

Phase `ppo_training_and_smoke` is complete: the PPO actor-critic, observation normalization, the
development-only episode sampler, the 1/8/32/128/400 curriculum, checkpoint/resume, the training
CLI and the artifact logs are implemented, and a smoke run executed the whole pipeline end to end.

Phase `exploration_calibration_and_dev_evaluation`: a controlled `log_std_init` sweep cut
training-time safety fallback from 70.3% to 21.9% and action saturation from 32.7% to 0.0%
(session-2 smoke defaults), a paired development evaluator compares pure DLS against
zero-action/deterministic/stochastic SR-PPO-DLS on identical tasks, and a real medium curriculum
run (`h1 -> h8 -> h32`, 2560 timesteps) used the calibrated exploration scale. See
`docs/EXPLORATION_CALIBRATION_REPORT.md`, `docs/PAIRED_DEV_EVALUATION_REPORT.md` and
`docs/MEDIUM_TRAINING_REPORT.md`.

Phase `kaggle_pipeline_prepared` is complete: a full Kaggle multi-seed training pipeline
(dependency install, `/kaggle/input` discovery, preflight, dry-run, multi-seed 1/8/32/128/400
curriculum training, cross-session resume, paired development evaluation, export) is built and
tested. **No full-scale (h32/h128/h400) training has been run anywhere yet, and nothing here is
tuned.** See `docs/PHASE_STATUS.json`, `docs/KAGGLE_PIPELINE_REPORT.md`,
`kaggle/README_KAGGLE.md` and `docs/SESSION4A_HANDOFF.md`.

## Quick start

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
# PPO training additionally needs torch + stable-baselines3 (CPU wheels are enough):
.venv/Scripts/python.exe -m pip install -e ".[training]"

.venv/Scripts/python.exe -m srpdik.cli.preflight --dataset-root <DATASET_ROOT>        # 15 checks
.venv/Scripts/python.exe -m srpdik.cli.train_preflight --dataset-root <DATASET_ROOT>  # 25 checks
.venv/Scripts/python.exe -m pytest -q
```

Smoke training — real environment, real solver, real PPO updates, just small:

```bash
.venv/Scripts/python.exe -m srpdik.cli.train \
    --config configs/ppo_smoke.json \
    --dataset-root <DATASET_ROOT> \
    --output results/smoke --seed 42
```

The dataset root is always explicit — no path is hard-coded anywhere. Pass `--discover` to let
`srpdik.data.discovery` find a validated public release among the project's sibling directories;
it rejects any root that exposes protected joint references.

## Guarantees

| Property | Where it is enforced |
| --- | --- |
| Numerically identical to the reference DLS | `tests/test_dls_regression.py` (20 recorded cases, `1e-9`) |
| No runtime dependency on `mpdik_kassow` | `tests/test_independence.py`, preflight check |
| `a == 0` reproduces pure warm-start DLS exactly | `srpdik/policy/action_projection.py`, `tests/test_action_and_safety.py` |
| `frozen_test` never opened; training reads only `development` | `srpdik/data/split_guard.py`, `srpdik/training/sampler.py`, `srpdik/cli/train.py` |
| No protected `q_reference` reaches an observation or a seed | `srpdik/data/dataset_v2.py` (fatal on sight) |
| Rewards are finite, never silently zeroed | `srpdik/policy/reward.py` raises `RewardError` |
| Evaluation never fits normalization statistics | `srpdik/training/normalization.py::frozen`, `tests/test_normalization.py` |
| A resume proves it is continuing the same run | `srpdik/training/checkpoint.py::assert_resumable` |
| Curriculum stages advance on stage-local timesteps only | `srpdik/training/curriculum.py`, `tests/test_curriculum.py` |
| One shared policy — no dual/recurrent/multi-agent variant | `srpdik/training/config.py` (rejected at load) |

## Kaggle training pipeline

Full-scale multi-seed curriculum training runs on Kaggle, not locally. See
`kaggle/README_KAGGLE.md` for the upload/attach/run/resume walkthrough,
`docs/KAGGLE_PIPELINE_REPORT.md` for the design, and `docs/KAGGLE_DRY_RUN_REPORT.md` for the
local proof-of-pipeline evidence. Local dry-run only:

```bash
.venv/Scripts/python.exe -m srpdik.cli.train_multiseed \
    --config configs/ppo_kaggle_locked.json \
    --curriculum configs/kaggle_curriculum.json \
    --dataset-root <DATASET_ROOT> \
    --output-root results/kaggle_dry_run \
    --seeds 11 --max-stage 1 --budget-scale 0.01
```

## Documentation

- `docs/HANDOFF.md` — how to run it, what is locked, the decisions and their reasons
- `docs/IMPLEMENTATION_LOG.md` — what was ported, what was created, verification results
- `docs/PHASE_STATUS.json` — machine-readable phase state, test counts, acceptance gate
- `docs/SMOKE_TRAINING_REPORT.md` — the smoke run: command, config, timings, metrics, limits
- `docs/KAGGLE_PIPELINE_REPORT.md` — the Kaggle pipeline's design, bugs found and fixed, tests
- `docs/KAGGLE_DRY_RUN_REPORT.md` — measured local dry-run evidence
- `docs/KAGGLE_UPLOAD_GUIDE.md` / `docs/KAGGLE_RESUME_GUIDE.md` — step-by-step Kaggle usage
- `docs/SESSION4A_HANDOFF.md` — Session 4A summary and next steps
