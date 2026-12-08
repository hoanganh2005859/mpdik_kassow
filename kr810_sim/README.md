# kr810_sim — KR810 DLS vs MPDIK replay & comparison simulator

One folder holding everything the simulator needs. Every source file was extracted read-only
from `D:\1.data\nckh\NCKH 7.rar` and verified against its own `CHECKSUMS.sha256`. The only
generated results are the DLS run in `results/dls_v2/`, produced here in Phase 2.

Plan: [`docs/PROMPT_V2_DRAFT.md`](docs/PROMPT_V2_DRAFT.md). **Phases 1 and 2 are done** (below).

```
.venv\Scripts\python.exe -m simulation.app        # the app, at http://localhost:8080
.venv\Scripts\python.exe tools\verify_sources.py  # re-check the whole tree + the DLS run
```

The venv was created with `--system-site-packages`, so it reuses the machine's mujoco 3.10 /
numpy / scipy and adds only viser 1.1.1 and its dependencies.

## Phase 1 — the scene and the replay

- **Scene**: the real KR810 from `robot/kr810.xml`, 8 mesh geoms + 2 cylinders, posed by
  `mj_forward` only. `mj_step` is never called. It stands on a mounting table whose top face is
  the robot base plane (z = 0) over a floor at z = -0.90 m — 0.35 m below the lowest target point
  in the whole benchmark (z = -0.547 m), so no path is ever cut off by it. The table top is kept
  to 0.50 x 0.40 m because 14 % of the target waypoints dip below the base, the nearest passing
  0.149 m from the z axis; floor, table and world axes each have a switch under **Scene**.
- **Two robots, one run**. Both methods replay the same trajectory run at the same time, on two
  stations 2.6 m apart in y (the target envelope reaches 1.004 m from a base axis, so 1.30 m
  each way keeps the two clouds 0.6 m clear of each other). Each station is a parent frame with
  the robot, its target and FK-reconstructed paths and its own copy of the overview underneath,
  so viser applies the offset and the recorded joints and targets are used exactly as recorded.
  Each is labelled in the scene and its FK path is coloured per method — DLS red, MPDIK blue.
- **Three tabs, nothing else**. **Replay** carries exactly two controls — `family` and
  `result index`, the list of that family's recorded results labelled by its `trial_index`
  — plus one verdict per method, the playback bar, and one four-line per-waypoint readout per
  method. There is no method picker: both are always on screen. **Compare** holds only the two
  methods side by side. **Scene** holds the target-path and environment switches and the two
  runs' identity.
- **Wording**: the benchmark holds 210 **base trajectories**, each started from 3 initial states,
  giving 630 **trajectory runs** of 200 waypoints. The app never calls those 630 distinct paths.
- **Compare** is four framed tables, every figure read from the two runs' own output: the whole
  dataset with the MPDIK-vs-DLS delta; the trajectory run selected in **Replay**, which follows
  that dropdown; failing waypoints per family, counting the two runs' per-waypoint verdicts
  against each other (only DLS fails / only MPDIK fails / both fail); and every trajectory run
  that loses a waypoint under either method — all 137 of the 630, in run index order, with each
  run's DLS / MPDIK / both-fail counts and a total row. The 493 runs both methods complete
  200/200 are left out. The paper's Table 4 is checked by `tools/verify_sources.py`, not here.
- **Benchmark overview** (Scene tab): all 210 distinct target paths drawn at once, one batched
  line set per family and per station, each family toggleable, with its paper Table 1 counts in
  the label. Off by default, because two copies of it bury the robots.
- **Single-run replay**: pick a family, pick a result. Play / Pause / Restart, timeline 0-199,
  speed 0.5x / 1x / 2x. Each robot moves strictly on its own method's recorded `q[k]`; one
  timeline drives both, so the two are always at the same waypoint.
- **Per-waypoint readout**, all from the recorded evaluation output: position error (mm),
  orientation error (deg), pass/fail against 0.1 mm & 0.1 deg, waypoint verdict, and how the
  method solved it - for MPDIK the source (`baseline_success`, `ppo_rescue_success`,
  `baseline_finite_fallback`, ...) with the PPO attempt count, for DLS the convergence outcome
  (`dls_converged`, `stagnation`, `max_iterations`) with the iteration count. The two counts are
  not comparable and are never given the same label.
- **Missing data is shown, never faked**: a method without results reports "Evaluation
  unavailable" everywhere; a waypoint without a valid recorded `q` holds the last valid pose and
  says so.

## Phase 2 — the DLS baseline evaluation

`results/dls_v2/` was empty: the paper reports DLS numbers but the original run directory is
lost. It has now been reproduced with the locked solver, and it lands on the paper exactly.

| paper Table 4, DLS column | reproduced here |
|---|---|
| 122 909 successful waypoints (97.5 %) | **122 909** (97.547 %) |
| 493 complete trajectories (78.3 %) | **493** (78.254 %) |
| 28.26 mm overall position RMSE | **28.2574 mm** |
| 5.22° overall orientation RMSE | **5.21635°** |

630 trials × 200 waypoints, 0 non-finite results, 555 s runtime, config hash `41757cb5…`.
Failure breakdown from the run's own output: 122 909 converged, 2 166 stagnation,
925 max-iterations.

To get a replayable run the output writer needed the joint solutions it was discarding. That was
done on a **copy** — `methods/dls_v2_replay/`, two files changed out of 65, with the solver,
kinematics, configs and model byte-identical to the untouched original. See
[`methods/REPLAY_PATCH.md`](methods/REPLAY_PATCH.md).

```
cd methods\dls_v2_replay
..\..\.venv\Scripts\python.exe run_dls_630.py ^
    --dataset ..\..\benchmark\frozen_trials_630.npz ^
    --output  ..\..\results\dls_v2
```

**Replay correctness.** Feeding the recorded joint vectors through this app's forward kinematics
reproduces each run's own recorded `position_error_mm`:

- DLS: max deviation **0.0 mm** over all 126 000 waypoints (exact).
- MPDIK: max deviation **3.7e-9 mm** over 10 trials (0, 270, 629 and 7 random).

That pins down the joint order, the qpos addresses, `ee_site` and the model as exactly what each
evaluator used.

## Layout

```
kr810_sim/
├─ robot/                  the MuJoCo KR810 model — kr810.xml + meshes/a810/*.stl
├─ benchmark/              the 630-trial benchmark (Dataset V5) — INPUT, read-only
│    frozen_trials_630.npz     trial_index(630) q_initial(630,7)
│                              target_position(630,200,3) target_quaternion_wxyz(630,200,4)
│    MANIFEST.json, README.md, CHECKSUMS.sha256, audit/source_mapping.csv
├─ results/
│   ├─ mpdik_v7/           MPDIK V7 official evaluation output — read-only, 136 MB
│   │    trajectory_joint_solutions_630x200x7.npz   q_solution(630,200,7) + waypoint_success,
│   │                                               waypoint_source, attempts_used (630,200)
│   │    waypoint_results_126000.csv (81 MB, 33 columns), trial_rmse_630.csv,
│   │    unique_trajectory_rmse_210.csv, overall_summary.json, run_manifest.json,
│   │    safe_fallback_audit.csv, failure/rescue summaries, CHECKSUMS.sha256
│   └─ dls_v2/             the DLS baseline run reproduced in Phase 2 — 42 MB
│        trajectory_joint_solutions_630x200x7.npz   trial_index(630) q_solution(630,200,7)
│                                                   waypoint_success, q_finite (630,200)
│        waypoint_results_126000.csv (36 MB, 20 columns incl. q1..q7), trial_rmse_630.csv,
│        overall_summary.json, run_manifest.json, failure_reason_summary.csv, CHECKSUMS.sha256
├─ methods/
│   ├─ mpdik_v7/           the full MPDIK V7 package: srpdik/, kr810_mpdik/, configs/,
│   │                      evaluation_models/final_model.zip, ALGORITHM_V7.md,
│   │                      OBSERVATION_20D.md, IMPLEMENTATION_REPORT_V7.md, MANIFEST.json
│   ├─ dls_v2/             the pure-DLS package as extracted — READ-ONLY, never modified
│   ├─ dls_v2_replay/      the copy that produced results/dls_v2 (2 files differ)
│   └─ REPLAY_PATCH.md     exactly what those two changes are, and what they cannot affect
├─ simulation/             the app
│    app.py, config.py, scene/, index/, replay/
├─ cache/                  derived NPZ caches, safe to delete
├─ tools/
│   └─ verify_sources.py   read-only integrity + consistency + Table 4 acceptance check
└─ docs/
    └─ PROMPT_V2_DRAFT.md  the plan (copy; the authoritative one lives in
                           ../mpdik_kassow/docs/simulation/)
```

`robot/` and `benchmark/` are the single canonical copies: they were moved out of
`methods/mpdik_v7/{assets,data_trajectory}/`, so that package's `CHECKSUMS.sha256` lists 13
relocated entries. `tools/verify_sources.py` re-verifies them at their new paths — all 13 match.

## What is verified

`tools/verify_sources.py` reports **0 failures and 0 known gaps**:

- Checksums: `benchmark` 4/4, `results/mpdik_v7` 12/12, `results/dls_v2` 7/7,
  `methods/dls_v2` 42/42, `methods/mpdik_v7` 84/84 + 13 relocated.
- One robot model everywhere: `robot/kr810.xml`, `methods/dls_v2/assets/kr810.xml` and
  `../mpdik_kassow/assets/kr810.xml` are the same file (`b396372…`).
- Model: 7 joints named `joint_1..joint_7` in order, `nq = nv = 7`, **`nu = 0`** (no actuators —
  forward kinematics only), site `ee_site` present. Solver limits in
  `methods/mpdik_v7/configs/robot.json` match the paper's Table 2 to 4e-10 rad (`kr810.xml`
  itself stores 6 decimals, 4.7e-6 rad coarser — informational only).
- Benchmark: 630 trials = 210 base trajectories × 3 initial configurations, exactly 200 waypoints
  each, all finite, quaternions unit-norm to 2.2e-16, `trial_index` 0..629 in order, wxyz.
- MPDIK run is the paper's run: `official_result: true`, `evaluation_scope: full_dataset`,
  `dataset_npz_sha256` equals the benchmark file's own hash, and its metrics are exactly the
  paper's Table 4 MPDIK column — 125,274 successful waypoints, 579 complete trajectories,
  2.0148 mm, 0.32681°.
- DLS run reproduces the paper's Table 4 DLS column (see the table above), and
  `methods/dls_v2` is still byte-identical to what was extracted.
- Paper Table 1 composition reproduced from the result files: circle 72, figure8 72, helix 72,
  line 72, free_form 72, challenge 270 — 630 trials over 210 base trajectories.
- DLS locked parameters match the paper's equations (8)–(10): λmin 1e-4, λmax 0.2, τ 0.03,
  W = diag(1,1,1,0.2,0.2,0.2), step clip 0.1 rad, 300 iterations, thresholds 1e-4 m / 0.1°,
  null-space gain 0.

## Rules for this folder

- `benchmark/`, `results/mpdik_v7/`, `methods/mpdik_v7/` and `methods/dls_v2/` are **read-only
  inputs**. Never rewrite, reformat or regenerate them.
- Any change to the DLS package happens on `methods/dls_v2_replay/`, and must leave the paper's
  Table 4 reproducible.
- Never write back into `NCKH 7.rar`, and never delete it.
- The app never recomputes IK during playback: load recorded `q[k]`, `mj_forward`, draw.
