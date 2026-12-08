# KR810 `kr810_dls_v2` — Read-Only Evidence Audit for Introduction / Method A / Method B

Audit date: 2026-08-04. All statements below are traced to a file path and line range (or a JSON
key) inside the audited root. No source, config, or dataset file was modified. No file was
created other than this report.

---

## 1. Executive summary

`kr810_dls_v2` is a **runtime-only** package (v2.0.0) that runs a locked, pure Damped-Least-Squares
(DLS) inverse-kinematics solver for a 7-DOF Kassow KR810 arm against **Dataset V5**
(`KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip`, 630 trials × 200 waypoints). It contains **no**
PPO/MPDIK/RL code (removed per `MANIFEST.json:37-51`). The DLS math is claimed to be
byte-identical to a V1 "locked" candidate `cand_D_pure_dls`; the only intentional change from V1
is tightening the two success thresholds from 0.001 m/1.0° to 0.0001 m/0.1° (`MANIFEST.json:57-64`,
`README.md:26-39`).

**Critical limitation of this audit:** the Dataset V5 zip/directory/`.npz` referenced everywhere
(`MANIFEST.json:35`, `README.md:53-59`) is **not present anywhere in the accessible filesystem**
(searched `D:\data\hoang_anh\mpdik_6`, all of `D:\`; not found — see §3 and §19). Every dataset
figure in this report (630 trials, 200 waypoints/trial, array shapes/dtypes) is therefore
**Category 2/3 evidence**: derived from the loader's own validation code
(`kr810_dls/dataset_v5_loader.py`) and from `MANIFEST.json`/`README.md`, not from directly reading
the data. No trajectory, trial, or waypoint array was inspected. This must be stated explicitly
in any paper text and is flagged throughout as "NOT VERIFIED AGAINST DATA."

Everything under `srpdik/kinematics/`, `srpdik/dls/`, `kr810_dls/`, `configs/`, `assets/kr810.xml`
was read in full and, where safe (pure Python + MuJoCo, no data required), executed at runtime to
confirm the code actually does what its docstrings claim (§4, §19).

---

## 2. Audited source root

`d:\NCKH 7\kr810_dls_v2\kr810_dls_v2` (53 files, not a git repository). No ZIP was present at this
path — the audited root is already an extracted, flat package. A separate, unrelated sibling
directory `d:\NCKH 7\KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1` (the "V1 source package" referenced
by `MANIFEST.json:93-95`) exists but was **out of scope** and not read, per the task's instruction
to audit `kr810_dls_v2` only.

---

## 3. Repository and dataset inventory

```
kr810_dls_v2/
  CHECKSUMS.sha256
  MANIFEST.json
  README.md
  requirements.txt
  run_dls_630.py            <- CLI entry point
  run_dls_630.bat
  assets/
    kr810.xml               <- MJCF, model="kr2_robot_a810"
    meshes/a810/*.stl
  configs/
    dls_locked.json          <- locked solver parameters
    robot.json                <- joint/limit/site config
    standard.json              <- the one success threshold
  kr810_dls/                    <- NEW in V2 (dataset/eval/report)
    __init__.py
    dataset_v5_loader.py
    evaluator.py
    reporting.py
  srpdik/                          <- ported from V1, kinematics + DLS solver only
    __init__.py, constants.py, exceptions.py, paths.py
    dls/{__init__.py, locked_config.py, solver.py, standard_success.py}
    kinematics/{__init__.py, adaptive_damping.py, forward_kinematics.py, jacobian.py,
                joint_limit_utils.py, model_loader.py, pose_error.py, quaternion_utils.py,
                rotation_utils.py, singularity_metrics.py}
    utils/{__init__.py, checksum.py, json_io.py}
```

**Dataset V5 itself: NOT FOUND in the workspace.** `MANIFEST.json:35` records its build-time
absolute path as `D:\data\hoang_anh\mpdik_6\KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip` with SHA-256
`82fdc1fad00062e144e99e0d84d7dc359ad5763ef90a146dc080c6e7b7ed0c3d` (`MANIFEST.json:36`). That path
does not exist on this machine; `find /d -iname "*Frozen630*"` returned nothing. Tasks 2 and parts
of Task 8/11 that require reading actual trajectory/trial/waypoint arrays **cannot be completed**
from data; only the loader's declared/validated contract can be reported (§5).

No pytest suite is bundled (`tests/` excluded per `MANIFEST.json:47`), so "tests that verify the
solver or kinematic model" could not be located inside this package; DH-vs-MuJoCo cross-checks are
likewise **NOT FOUND** in this root (no DH table exists anywhere in `kr810_dls_v2`; FK is taken
directly from the compiled MuJoCo model, never from a DH parameterization — confirmed by reading
every kinematics file, §6).

---

## 4. Entry point and call chain

**Entry point:** `run_dls_630.py` (CLI: `python run_dls_630.py --dataset ... --output ...`),
confirmed as the only executable script in the package and the one named in `README.md:50-56`.

```
run_dls_630.py:77 main()
  → run_dls_630.py:85  load_locked_dls_config()          [srpdik/dls/locked_config.py:194-201]
        → load_dls_lock()                                 [locked_config.py:126-191]
              → verify_standard_config()                   [locked_config.py:88-123, reads configs/standard.json]
              → cross-checks configs/dls_locked.json vs configs/standard.json thresholds
  → run_dls_630.py:87  load_model_context()                [srpdik/kinematics/model_loader.py:96-171]
        → mujoco.MjModel.from_xml_path(assets/kr810.xml)   [model_loader.py:125]
        → cross-validates against configs/robot.json (nq, nv, joint_order, end_effector_site)
  → run_dls_630.py:88  load_dataset_v5(args.dataset)        [kr810_dls/dataset_v5_loader.py:93-142]
  → run_dls_630.py:104 for trial_index in range(start, end):
        evaluate_trial(...)                                 [kr810_dls/evaluator.py:81-172]
          → for k in range(200):                             [evaluator.py:105]
                quaternion_wxyz_to_matrix(target_quaternion_wxyz[k])  [quaternion_utils.py:36-46]
                solve_dls_until_converged(...)                 [srpdik/dls/solver.py:295-456]
                    → forward_kinematics(...)                  [forward_kinematics.py:27-53]
                    → geometric_jacobian_world(...)             [jacobian.py:23-51]
                    → full_pose_error(...)                       [pose_error.py:50-59]
                    → minimum_singular_value(...)                [singularity_metrics.py:23-25]
                    → compute_adaptive_damping(...)               [adaptive_damping.py:19-41]
                    → np.linalg.solve(A, b)                        [solver.py:215]
                    → clip_to_operational_limits(...)               [joint_limit_utils.py:51-54]
                → standard_success_from_errors(...)              [srpdik/dls/standard_success.py:26-38]
                → q_seed = result.q_solution  (warm start into waypoint k+1) [evaluator.py:170]
  → run_dls_630.py:133 write_reports(...)                     [kr810_dls/reporting.py:213-263]
        → trial_row(...), overall_summary(...), failure_reason_summary(...) [reporting.py:95-188]
        → writes trial_rmse_630.csv, waypoint_results_126000.csv,
          failure_reason_summary.csv, overall_summary.json, run_manifest.json,
          README_RESULTS.md, CHECKSUMS.sha256
```

There is exactly one config path in this call chain: `configs/dls_locked.json` +
`configs/standard.json`, loaded unconditionally by `load_locked_dls_config()`
(`run_dls_630.py:85`) with **no CLI flag** to select a different candidate or threshold
(`run_dls_630.py:33-74` — the `argparse` parser has no `--tier`/`--threshold`/`--config` option,
confirmed by reading the full argument list). `configs/robot.json` is the only robot config read
(`model_loader.py:112`).

---

## 5. Dataset audit

### 5.1 What the loader declares and enforces (Category 1: verifiable from code, not data)

`kr810_dls/dataset_v5_loader.py:26-37`:

| Constant | Value | Source |
|---|---|---|
| `NUM_TRIALS` | 630 | `dataset_v5_loader.py:26` |
| `WAYPOINTS_PER_TRIAL` | 200 | `dataset_v5_loader.py:27` |
| `NUM_JOINTS` | 7 | `dataset_v5_loader.py:28` |
| npz filename | `frozen_trials_630.npz` | `dataset_v5_loader.py:29` |

Required arrays and their **enforced** shape/dtype (`dataset_v5_loader.py:32-37`, checked at
`:104-113`):

| Array | Shape | Dtype |
|---|---|---|
| `trial_index` | (630,) | int32 |
| `q_initial` | (630, 7) | float64 |
| `target_position` | (630, 200, 3) | float64 |
| `target_quaternion_wxyz` | (630, 200, 4) | float64 |

Additional invariants enforced (raise `DatasetError` otherwise, never auto-repaired):
- Every required array must be all-finite (`:118-120`).
- `trial_index == np.arange(630, dtype=int32)` exactly — trials are sequential 0..629, no gaps,
  no reordering permitted (`:122-123`).
- `target_quaternion_wxyz` row norms within `1e-8` of unit norm (`:125-131`).

There is **no `target_rotation`/Euler field** and no separate "reference joint solution" array in
`_REQUIRED_ARRAYS`; the loader's contract has exactly four arrays. **No field resembling a ground-
truth/reference joint solution is loaded or consumed anywhere in `kr810_dls/` or `run_dls_630.py`**
— confirmed by reading every line of `dataset_v5_loader.py`, `evaluator.py`, and `run_dls_630.py`.
So DLS never seeds from, and never scores against, a reference IK solution — only from
`q_initial` (waypoint 0 of each trial) and its own previous solution thereafter (§10).

Loader accepts three input forms for `--dataset`: the release zip, an already-extracted directory,
or a direct path to `frozen_trials_630.npz` (`dataset_v5_loader.py:1-14, 72-90`).

### 5.2 What could NOT be verified (Category 3 — no data access)

- Actual trajectory/trial content, geometry classes/families, waypoint ordering rule, and
  numeric ranges: **NOT FOUND** (dataset absent from filesystem, §3).
- Whether trajectories or trials were filtered/skipped before evaluation: `run_dls_630.py` applies
  only `--start-trial`/`--end-trial`/`--max-trials`/`--smoke` slicing over the full, unfiltered
  630-trial array (`run_dls_630.py:90-100`) — there is no dataset-side filtering logic anywhere in
  this package. This is Category 1 (confirmed from code) for "no filtering by this package," but
  Category 3 for "was the dataset itself pre-filtered before being packaged" (unknown, upstream of
  this audited root).
- Train/dev/validation/frozen-test split structure: **NOT FOUND** in `kr810_dls_v2`. The words
  "development", "validation", "frozen_test" appear only in `srpdik/constants.py:29-32`
  (`SPLIT_DEVELOPMENT`, `SPLIT_VALIDATION`, `SPLIT_FROZEN_TEST`), a module whose own docstring says
  it "implements no solver/env/training behavior itself" (`constants.py:1-6`) and which is **never
  imported** by `run_dls_630.py`, `kr810_dls/dataset_v5_loader.py`, `kr810_dls/evaluator.py`, or
  `kr810_dls/reporting.py` (confirmed by reading all four files' import blocks in full — none
  imports `srpdik.constants`). `constants.py` is leftover V1 scaffolding for the excluded PPO/MPDIK
  system and is **not part of the DLS-V2 call chain**. Dataset V5, as consumed by this package, has
  no split concept at all — it is a single flat 630-trial array (`dataset_v5_loader.py:32-37`).
- Data leakage between splits: not applicable / not checkable — no splits exist in the artifact
  this package reads (see above).

### 5.3 Requested summary table

| Split | Unique trajectories | Trials | Starts/trajectory | Waypoints/trajectory | Total target waypoints | Role |
|---|---|---|---|---|---|---|
| (none — Dataset V5 is unsplit) | NOT FOUND (data absent) | 630 (`dataset_v5_loader.py:26`, `MANIFEST.json:87`) | 1 (`q_initial` shape is `(630,7)` — one seed per trial, not per trajectory; `dataset_v5_loader.py:34`) | 200 (`dataset_v5_loader.py:27`, `MANIFEST.json:128`) | 126,000 = 630 × 200 (`MANIFEST.json:103`, `reporting.py` docstring `:1-6` and `README.md:76`) | Single DLS baseline benchmark (`README.md:3-9`) |

Whether the 630 "trials" correspond to 630 distinct trajectories, or fewer trajectories replayed
with multiple start configurations, is **NOT FOUND** in `kr810_dls_v2` — the loader's schema has no
`trajectory_id` field distinct from `trial_index` (only `trial_index`, `q_initial`,
`target_position`, `target_quaternion_wxyz` are loaded; `dataset_v5_loader.py:32-37`). Any claim
that there are "210 trajectories" or "3 start variants" is **not supported by this package's
loader contract** (see §11 contradiction table).

### 5.4 Numeric contradiction check (Task 2 required checks)

- **200 vs 400 waypoints:** the loader hard-codes and validates 200
  (`dataset_v5_loader.py:27,35-36`; `evaluator.py:21`; `reporting.py:18`; `README.md:6,68`;
  `MANIFEST.json:128`). 400 appears **only** in `srpdik/constants.py:36`
  (`WAYPOINTS_PER_TRAJECTORY = 400`), a module not imported by the V2 call chain (§5.2) and
  explicitly a "Dataset v2.0.0" constant (`constants.py:35`), i.e. a **different, older dataset**
  than Dataset V5. **CONTRADICTION, resolved: 200 is what the entry point actually uses.**
- **210 trajectories:** appears only in `srpdik/constants.py:37` (`TRAJECTORIES_TOTAL = 210`),
  same unused/legacy module. Not used by, and not consistent with, the 630-trial Dataset V5 loader.
- **210 vs 630 trials:** the entry point and loader use 630 exclusively.
- **Easy/Medium/Hard split:** `TRIAL_DIFFICULTIES = ("easy", "medium", "hard")` exists only in
  `constants.py:38`, unused by the V2 call chain; Dataset V5's loaded schema has no difficulty
  field at all.
- **Dataset naming:** the package is versioned `dataset_v5_loader.py` / "Dataset V5" /
  `KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip` throughout `kr810_dls/`, `MANIFEST.json`, `README.md`.
  `constants.py`'s `DATASET_VERSION = "2.0.0"` (line 35) refers to an unrelated, unused, older
  dataset generation and must not be cited as the dataset this package benchmarks.
- **Manifests:** only one manifest is read by any loader in this package: `MANIFEST.json` at the
  package root (build provenance only, not consulted at runtime by `run_dls_630.py`). The dataset
  itself is expected to contain `frozen_trials_630.npz` directly; no separate dataset-side manifest
  file is referenced anywhere in `kr810_dls/dataset_v5_loader.py`.

---

## 6. KR810 kinematic model

Confirmed by reading `assets/kr810.xml` in full (56 lines) and by a runtime `mujoco.MjModel.from_xml_path` load (§19):

- **DOF / joints:** 7 revolute (hinge) joints, `joint_1`...`joint_7`, one per body along a single
  open kinematic chain (`assets/kr810.xml:19,23,28,32,37,41,45`). No prismatic joints. Runtime
  check: `model.nq == model.nv == 7`, `model.nu == 0` (§19).
- **Joint vector order:** `q = [joint_1, ..., joint_7]`, exactly `configs/robot.json:5-6`
  (`joint_names`/`joint_order`), enforced identically by `model_loader.py:120` and cross-checked
  against the compiled model at load time (`model_loader.py:127-135`).
- **MuJoCo model name:** `kr2_robot_a810` (`assets/kr810.xml:1`, `<mujoco model="kr2_robot_a810">`).
  This is the compiled model's internal name; it is **not** referenced by that string anywhere in
  Python code (the file is always loaded by path, `assets/kr810.xml`, never by model name).
- **File actually loaded:** `assets/kr810.xml` via `default_model_path()` = `PROJECT_ROOT/assets/kr810.xml`
  (`srpdik/paths.py:46-48`), used as the default in `load_model_context()`
  (`model_loader.py:96,110`), which is what `run_dls_630.py:87` calls with no override.
- **End-effector site:** `ee_site`, a zero-offset site (`pos="0 0 0" quat="1 0 0 0"`) on body
  `end_effector` (`assets/kr810.xml:47`, body at `:43`). Confirmed at runtime: `ee_site_id = 0`
  (§19). `configs/robot.json:12` (`end_effector_site`) and `configs/dls_locked.json:12`
  (`"end_effector_site": "ee_site"`) agree.
- **Tool/TCP offset:** none. The site pose is read straight from `data.site_xpos`/`data.site_xmat`
  after `mujoco.mj_forward` with **no added transform**
  (`forward_kinematics.py:1-6,43-51`, docstring: "never with an added TCP offset").
- **Base/world frame:** the kinematic chain is rooted directly in `<worldbody>` with no offset
  transform before `link1` other than `pos="0 0 0.035"` (`assets/kr810.xml:17`); FK/Jacobian are
  computed in this MuJoCo world frame (`pose_error.py:4-10`: "world/space frame",
  `configs/dls_locked.json:15`: `"jacobian_frame": "world (space frame)"`).
- **Units:** joint angles in radians (`compiler angle="radian"`, `assets/kr810.xml:2`;
  `configs/robot.json:10`); Cartesian position in meters (`configs/robot.json:9`); orientation is
  reported in degrees at the solver/evaluation boundary only (`configs/robot.json:11`;
  `solver.py:358,418`: `np.degrees(...)`) while the internal SO(3)-log error vector used inside the
  solver stays in radians (`configs/dls_locked.json:13`).
- **Actuator dynamics / torque control / collisions:** **not used**. `assets/kr810.xml` has no
  `<actuator>` block (confirmed by `grep` over the full file and by runtime `model.nu == 0`, §19).
  The solver writes `qpos` directly (`model_loader.py:66-70`, `set_qpos`) and calls only
  `mujoco.mj_forward` for kinematics (`model_loader.py:72-74`); no `mj_step`/integration, no
  actuator/torque path, is present anywhere in `srpdik/`. No `<contact>`/`<exclude>` elements exist
  in the MJCF and no collision-checking code exists in `srpdik/dls/solver.py`.
- **FK source:** directly from the compiled MuJoCo model's forward kinematics
  (`data.site_xpos`/`data.site_xmat`), **not** from a Denavit–Hartenberg parameterization
  (`forward_kinematics.py:1-6`). No DH table file exists anywhere in `kr810_dls_v2`
  (confirmed by search of the whole tree for "DH"/"denavit" — no matches). Any DH-based
  description of KR810 FK is **not supported by this codebase** and must not be attributed to it.
- **Jacobian:** `geometric_jacobian_world()` calls `mujoco.mj_jacSite` on `ee_site`, producing
  `jacp` (3×nv, linear) and `jacr` (3×nv, angular) stacked and restricted to the 7 resolved DOF
  addresses of `joint_1..joint_7` (`jacobian.py:23-51`). Shape confirmed at runtime: `(6, 7)`
  (§19), world frame, row order `[v_x, v_y, v_z, ω_x, ω_y, ω_z]` (linear stacked above angular,
  `jacobian.py:44`: `np.vstack([jacp[:, dof_idx], jacr[:, dof_idx]])`).

### 6.1 Joint limits ("operational limits")

Source: `configs/robot.json:16-33`, loaded and shape-checked by `model_loader.py:143-154`, matched
at runtime (§19).

| Joint | Lower limit (rad) | Upper limit (rad) | Source |
|---|---|---|---|
| joint_1 | −6.283185307 | 6.283185307 | `configs/robot.json:17,26` |
| joint_2 | −1.221730476 | 3.141592654 | `configs/robot.json:18,27` |
| joint_3 | −6.283185307 | 6.283185307 | `configs/robot.json:19,28` |
| joint_4 | −1.221730476 | 3.141592654 | `configs/robot.json:20,29` |
| joint_5 | −6.283185307 | 6.283185307 | `configs/robot.json:21,30` |
| joint_6 | −6.283185307 | 6.283185307 | `configs/robot.json:22,31` |
| joint_7 | −6.283185307 | 6.283185307 | `configs/robot.json:23,32` |

These match the `range="..."` attributes on the corresponding `<joint>` elements in
`assets/kr810.xml:19,23,28,32,37,41,45` exactly (joint_1/3/5/6/7: ±2π ≈ ±6.28319 rad; joint_2/4:
−1.22173 to 3.14159 rad), and `joint_limit_utils.py:1-11` explicitly documents that for
joint_1/3/5/6/7 this ±2π range is a "continuous-joint convention, not a verified mechanical hard
stop" — i.e., these are **operational/solver limits, not confirmed physical hard-stop specs.**

### 6.2 Verified paragraph for Method A (facts only, no claims beyond what's shown above)

> The KR810 is modeled as a 7-revolute-joint open kinematic chain in MuJoCo (model
> `kr2_robot_a810`, `assets/kr810.xml`), with joint vector `q = [q_1,...,q_7] ∈ R^7` ordered
> `joint_1` through `joint_7`. Forward kinematics and the geometric Jacobian are read directly
> from the compiled MuJoCo model at the `ee_site` frame (a zero-offset site on the terminal
> `end_effector` body) via `mj_forward` and `mj_jacSite`, respectively — no Denavit–Hartenberg
> parameterization, tool-center-point offset, or actuator/torque dynamics is used in the
> evaluation path. The Jacobian is world-frame and has shape 6×7, with the linear block stacked
> above the angular block. Each joint's operational range is drawn from `configs/robot.json` and
> cross-validated against the compiled model at load time; for joints 1, 3, 5, 6, and 7 this range
> is a ±2π solver convention rather than a manufacturer hard-stop specification, so it should be
> described as an operational/simulation limit, not a physical joint limit, unless independently
> corroborated.

---

## 7. Pose-error definitions

### A. Position error

`srpdik/kinematics/pose_error.py:22-28` (`position_error_vector`):

$$e_p = p_{target} - p_{current} \in \mathbb{R}^3 \text{ (meters, world frame)}$$

Sign convention confirmed by code: `return target_position - current_position` — **target minus
current**, not the reverse. The scalar reported as "position error" is its Euclidean norm
(`pose_error.py:31-33`, `position_error_norm`): $\lVert e_p \rVert_2$.

### B. Orientation error used inside the DLS solver

`srpdik/kinematics/pose_error.py:36-42` (`orientation_error_vector_world`):

$$e_o = \operatorname{Log}\!\left(R_{target}\, R_{current}^{\mathsf T}\right)^{\vee} \in \mathbb{R}^3 \text{ (radians, world frame)}$$

- Matrix product order confirmed by code: `so3_log(R_target @ R_current.T)` — **`R_target @
  R_current.T`**, not the reverse and not a body-frame `R_current.T @ R_target` form.
  `pose_error.py:6-10` explicitly warns these two are numerically different (though equal in norm)
  and must not be interchanged with the world-frame Jacobian.
- Method: SO(3) logarithm map via Rodrigues-type closed form, **not** raw axis-angle extraction
  from a quaternion difference (`rotation_utils.py:97-128`, `so3_log`).
- Frame: **world/space frame** — matches the world-frame Jacobian (`configs/dls_locked.json:13-15`).
- Near-0 / near-π handling: yes. Near θ≈0 (`< 1e-8` rad), uses the first-order antisymmetric-part
  approximation `vee((R-R.T)/2)` (`rotation_utils.py:111-112`). Near θ≈π (`> π − 1e-6` rad), uses
  symmetric-part axis extraction with a sign-disambiguation loop, avoiding division by `sin(θ)≈0`
  (`rotation_utils.py:114-126`).
- The `arccos` argument (`(trace(R)−1)/2`) is clipped to `[-1, 1]` before `arccos`
  (`rotation_utils.py:108`), guarding against floating-point drift.
- Units: **radians** internally (`e_o`, `orientation_error_rad` in `solver.py:101,125`); converted
  to **degrees** only for the reported/threshold-compared scalar
  (`solver.py:358`: `np.degrees(orient_err_rad)`).
- Weighting: yes — `position_weight` (1.0) and `orientation_weight` (0.2) are applied as a
  diagonal weight matrix inside the DLS normal equations (§8), and separately to the
  stagnation-history scalar via `weighted_pose_error()` (`pose_error.py:62-72`, called at
  `solver.py:362,420`). There is no "characteristic length" scaling of orientation into
  position-equivalent units — weighting is a plain scalar multiplier per 3-block, not a
  length-based non-dimensionalization.

### C. Orientation error used for reporting / success

Confirmed identical formula and quantity as the DLS-internal one. `solver.py:122-126`
(`_pose_error_components`) computes `e = full_pose_error(...)` (same function as inside the
iteration loop) and takes `orientation_error_rad = ||e[3:]||`, i.e. the **norm of the same SO(3)
log-map vector**, not a separately-computed geodesic angle via `arccos((trace(Rd^T Ra)-1)/2)`.
Note that for a rotation vector `θ·axis` (unit axis), `||Log(R)|| == θ` exactly (the log-map norm
*is* the geodesic angle by construction of `so3_log`), so numerically the two formulations coincide
here, but the code path used for reporting is the log-map norm, not a direct `arccos` computation.
(A separate `arccos`-based geodesic-angle function, `rotation_geodesic_angle`, exists in
`rotation_utils.py:131-139` and is exposed as `orientation_geodesic_angle` in `pose_error.py:45-47`,
but it is **not called** by `solver.py` or `evaluator.py` — confirmed by grep; it is unused dead
code from the solver's/evaluator's perspective, retained for the quaternion-angle utility path.)
Its `arccos` argument is clipped to `[-1, 1]` (`rotation_utils.py:138`), consistent with §B.
Final reported/thresholded unit: **degrees** (`solver.py:358,418`; `evaluator.py` records
`orientation_error_deg`; `standard_success.py:26-38` compares in degrees).

### Formula/source summary table

| Quantity | Formula | Source | Shape | Frame | Unit | Role |
|---|---|---|---|---|---|---|
| Position error vector | $e_p = p_{tgt}-p_{cur}$ | `pose_error.py:22-28` | (3,) | world | m | solver input, reporting |
| Position error scalar | $\lVert e_p\rVert_2$ | `pose_error.py:31-33`, `solver.py:124` | scalar | — | m | success test, RMSE |
| Orientation error vector | $\operatorname{Log}(R_{tgt}R_{cur}^T)^\vee$ | `pose_error.py:36-42` | (3,) | world | rad | solver input |
| Orientation error scalar | $\lVert e_o\rVert_2$ | `solver.py:125,358` | scalar | — | rad→deg | success test, RMSE |
| Full pose error | $[e_p;\,e_o]$ | `pose_error.py:50-59` | (6,) | world | mixed | DLS RHS ($J^Te$) |
| Weighted pose error | $\operatorname{diag}(w_p,w_p,w_p,w_o,w_o,w_o)\cdot e$ | `pose_error.py:62-72` | (6,) | world | mixed | stagnation-history norm |

---

## 8. DLS mathematical formulation (`srpdik/dls/solver.py`)

### 8.1 What the code actually solves

`dls_single_update()` (`solver.py:129-292`) forms, per iteration:

$$W = \operatorname{diag}(w_p, w_p, w_p, w_o, w_o, w_o), \quad w_p = \texttt{position\_weight}=1.0,\; w_o = \texttt{orientation\_weight}=0.2$$

$$A = J^{\mathsf T} W J + \lambda^2 I_7 \qquad b = J^{\mathsf T} W e \qquad \Delta q = A^{-1} b$$

(`solver.py:209-215`), solved via `np.linalg.solve(A, b)` — **never** `np.linalg.inv`, matching the
module docstring (`solver.py:1-17`). This is the **normal-equations (left/"$J^TJ$-style") form**
$\Delta q=(J^TWJ+\lambda^2I)^{-1}J^TWe$, i.e. a *weighted* variant of
$\Delta q = (J^TJ+\lambda^2I)^{-1}J^Te$ — **not** the transpose/right form
$\Delta q = J^T(JJ^T+\lambda^2I)^{-1}e$. Weight $W$ is applied to **both** $J$ and $e$ (via
$J^TWJ$ and $J^TWe$), not to the error alone.

- $J$: 6×7 world-frame geometric Jacobian (§6).
- $e$: 6-vector `full_pose_error` (§7), target − current position stacked with world-frame SO(3)
  log orientation error.
- $\lambda$ (damping): scalar, from adaptive damping (§9), applied as $\lambda^2 I_7$ (isotropic —
  same damping on every joint, not per-joint).
- No Cholesky, SVD-based pseudoinverse, or explicit fallback solver is used for the main step;
  `np.linalg.LinAlgError` on `np.linalg.solve` is caught and mapped to failure reason
  `linear_solve_failure` (`solver.py:214-230`), returning the previous `q` unchanged.

### 8.2 Null-space / secondary objective

A joint-centering null-space term $\Delta q \mathrel{+}= g\,(I-J^+J)\,z$ exists in the code
(`solver.py:232-238`, `J_pinv = np.linalg.pinv(J)`), but is **only applied when
`config["joint_limit_avoidance"]` is true and `null_space_gain != 0`**. Under the locked V2
config, `joint_limit_avoidance = false` and `null_space_gain = 0.0`
(`configs/dls_locked.json:24,30`; confirmed at runtime, §19) — so **for every result reported by
this package, the null-space term is inactive**; only the pure weighted-DLS term is used, matching
the solver docstring's claim ("only the exact weighted DLS term is used", `solver.py:9-11`).

### 8.3 Step scaling and clipping

- `step_scale = 1.0` multiplies `delta_q` (`solver.py:240-241`; locked value confirmed §19 —
  effectively a no-op at this value).
- **Elementwise** joint-step clipping: `delta_q = np.clip(delta_q, -max_joint_step, max_joint_step)`
  with `max_joint_step_rad = 0.1` (`solver.py:243-245`; `configs/dls_locked.json:29`). This is a
  per-component clip, not a norm clip; **no norm-based clipping of `delta_q` exists** in this code.
- Joint-limit handling: `clip_to_operational_limits = true` (`configs/dls_locked.json:22`). The
  candidate `q + delta_q` is checked for a limit violation **after** the step; if it violates
  limits and clipping is *disabled*, the step is rejected outright (failure reason
  `joint_limit_failure`, `q_next` = previous `q`, `solver.py:265-278`). If clipping is *enabled*
  (the locked case), the candidate is clipped elementwise into `[lower, upper]`
  (`joint_limit_utils.py:51-54`) and accepted (`solver.py:280-291`) — i.e., **clip only after a
  violation is detected post-step, never implicitly, and never clip prophylactically before
  stepping** (matches `configs/dls_locked.json:17` verbatim).

### 8.4 Adaptive damping (Task 7 — full detail)

`srpdik/kinematics/adaptive_damping.py:19-41`, `compute_adaptive_damping(sigma_min, threshold,
lambda_min, lambda_max)`:

$$
\lambda(\sigma_{\min}) =
\begin{cases}
\lambda_{\min}, & \sigma_{\min} \ge \tau \\[4pt]
\lambda_{\max} - (\lambda_{\max}-\lambda_{\min})\left(\dfrac{\sigma_{\min}}{\tau}\right)^{2}, & \sigma_{\min} < \tau
\end{cases}
$$

with locked values (`configs/dls_locked.json:16,27,28,35`, cross-checked at runtime §19):

| Parameter | Value | Source |
|---|---|---|
| `singularity_sigma_threshold` ($\tau$) | 0.03 | `configs/dls_locked.json:35` |
| `lambda_min` | 0.0001 | `configs/dls_locked.json:27` |
| `lambda_max` | 0.2 | `configs/dls_locked.json:26` |
| `lambda_default` | 0.01 (used only if `damping_mode != "adaptive"`; never reached — `damping_mode="adaptive"` is locked) | `configs/dls_locked.json:23,25` |

Result is clamped into $[\lambda_{\min},\lambda_{\max}]$ (`adaptive_damping.py:41`). At
$\sigma_{\min}=\tau$ both branches agree (continuity, `adaptive_damping.py:8`). As
$\sigma_{\min}\to0$, $\lambda\to\lambda_{\max}$; the schedule is monotonically non-increasing in
$\sigma_{\min}$ (`adaptive_damping.py:9-11`). $\sigma_{\min}$ itself is the smallest singular value
of $J$ from a full SVD (`singularity_metrics.py:13-25`, `np.linalg.svd(J, compute_uv=False)[-1]`).

### 8.5 Convergence, stagnation, and NaN/Inf handling

- **Per-iteration success check** (`solver.py:366,425`): `pos_err <= position_threshold_m AND
  orient_err_deg <= orientation_threshold_deg` — both conditions required (matches
  `configs/standard.json:9`, `require_both: true`). Checked **before** the first update too
  (`solver.py:366-384`): if the initial `q_init` already meets the standard, `success=True,
  iterations=0` is returned with `q_solution` unchanged, no update performed.
- **Max iterations:** `max_iterations = 300` (`configs/dls_locked.json:28`, matches
  `run_dls_630.py` via `load_locked_dls_config()`; used as the `for iteration in range(1,
  max_iterations+1)` loop bound, `solver.py:348,394`). Reaching the loop bound without success or
  another failure sets `failure_reason = max_iterations` (`solver.py:436-438`, Python `for...else`).
- **Stagnation window / rule:** module-level locked constants `_STAGNATION_WINDOW = 5`,
  `_STAGNATION_MIN_RELATIVE_IMPROVEMENT = 1e-3` (`solver.py:43-44`), matching
  `configs/dls_locked.json:19-20`. After each accepted step, the combined weighted-error norm
  history is compared 5 steps back:
  $$\text{improvement} = \text{history}[-6] - \text{history}[-1]$$
  and if $\text{improvement} < 10^{-3}\cdot\max(\text{history}[-6],10^{-9})$, the run stops with
  `failure_reason = stagnation` (`solver.py:429-435`). This is a **relative-improvement**
  stagnation test, not an absolute-error-magnitude test.
- **NaN/Inf handling:** guarded at three points — (1) non-finite Jacobian →
  `non_finite_jacobian` (`solver.py:152-168`); (2) non-finite FK position/rotation before the
  update → `non_finite_input` (`solver.py:170-188`); (3) non-finite `q_candidate` after the step →
  `non_finite_input` again (`solver.py:249-263`). In every case `q_next` is the **input `q`
  unchanged**, never a fabricated/zeroed value.
- **Invalid target handling:** `solve_dls_until_converged` validates `target_position.shape==(3,)`,
  finiteness, `target_rotation.shape==(3,3)`, finiteness, and `validate_rotation_matrix(...)`
  (orthogonality + det≈1) **before** any iteration; on failure returns immediately with
  `failure_reason = invalid_target`, `iterations=0`, infinite errors (`solver.py:319-346`).
- **Failure reasons (the complete, locked set):** `non_finite_jacobian`, `non_finite_input`,
  `linear_solve_failure`, `joint_limit_failure`, `stagnation`, `max_iterations`, `invalid_target`
  (`solver.py:47-68`, `DLSFailureReason.ALL`). `stagnation`, `max_iterations`, and
  `joint_limit_failure` are explicitly documented as "ordinary" outcomes, not fatal numerical
  errors (`solver.py:70-72`, `ORDINARY` set).
- **Returned solution on failure:** the **last `q` reached before the failing step**, i.e. a
  partial/last-successful-iterate solution — never a rollback to `q_init` and never a fabricated
  value (`solver.py:441-456`: `q_solution=q.copy()` where `q` was last updated at `solver.py:408`
  only on a *successful* (non-failing) step).
- **Random restart / multi-start:** none. `solve_dls_until_converged` is a single deterministic
  run from one `q_init`; no random seed, restart loop, or multi-start logic exists anywhere in
  `srpdik/dls/solver.py`.
- **Warm start (within a solve call):** not applicable at this level — a single call is always
  cold-started from its given `q_init`; warm-starting **across waypoints** is implemented one layer
  up, in `evaluator.py` (§10).

### 8.6 Operational sequence and pseudocode

```
Input:  target pose (p_d, R_d), seed q_0, locked config Θ
Output: DLSResult(q_solution, success, iterations, position_error_m,
                   orientation_error_rad/deg, failure_reason, ...)

validate target (shape, finiteness, R_d ∈ SO(3));  if invalid → return failure_reason="invalid_target"
q ← q_0
(p_c, R_c) ← FK(q)
e ← [p_d - p_c ; Log(R_d R_c^T)^vee]
history ← [ || W^(1/2) e || ]
if ||p_d-p_c|| ≤ τ_pos AND deg(||Log(R_d R_c^T)^vee||) ≤ τ_ori:
    return success=True, iterations=0, q_solution=q_0            # pre-check, no update performed

for it in 1..max_iterations (=300):
    J ← geometric_jacobian_world(q)                                # (6,7), mj_jacSite
    if J non-finite → failure="non_finite_jacobian"; break
    (p_c, R_c) ← FK(q); if non-finite → failure="non_finite_input"; break
    e ← [p_d-p_c ; Log(R_d R_c^T)^vee]
    σ_min ← min singular value of J
    λ ← adaptive_damping(σ_min, τ=0.03, λ_min=1e-4, λ_max=0.2)
    W ← diag(1.0,1.0,1.0, 0.2,0.2,0.2)
    Δq ← solve( J^T W J + λ² I,  J^T W e )                         # np.linalg.solve
    if joint_limit_avoidance (locked: False): Δq += gain·(I-J⁺J)·z  # inactive under this config
    Δq ← Δq · step_scale (=1.0)
    Δq ← clip(Δq, -0.1, 0.1)                                        # elementwise, rad
    q_cand ← q + Δq
    if q_cand non-finite → failure="non_finite_input"; break
    if q_cand violates operational limits AND ¬clip_to_operational_limits → failure="joint_limit_failure"; break
    q ← clip_to_operational_limits(q_cand) if clip_to_operational_limits (locked: True) else q_cand
    (p_c, R_c) ← FK(q)
    e ← [p_d-p_c ; Log(R_d R_c^T)^vee]
    history.append(|| W^(1/2) e ||)
    if ||p_d-p_c|| ≤ τ_pos(=1e-4 m) AND deg(||e_o||) ≤ τ_ori(=0.1°):
        success=True; break
    if len(history) > 5 and history[-6]-history[-1] < 1e-3·max(history[-6], 1e-9):
        failure="stagnation"; break
else:
    failure="max_iterations"   # loop exhausted without break

return DLSResult(q_solution=q, success, iterations, position_error_m=||p_d-p_c||,
                  orientation_error_rad=||e_o||, orientation_error_deg=deg(||e_o||),
                  failure_reason=None if success else failure, ...)
```
(Every line traces to `srpdik/dls/solver.py:129-456`; τ_pos/τ_ori/λ_min/λ_max/τ values are the
locked constants verified in §19.)

---

## 9. Adaptive damping implementation

See §8.4 — this is the complete formula, thresholds, and code path; no additional branches exist
beyond the two-case piecewise function in `adaptive_damping.py:19-41`.

---

## 10. Sequential trajectory protocol (`kr810_dls/evaluator.py`)

`evaluate_trial()` (`evaluator.py:81-172`):

1. **Waypoint 0 seed:** `q_seed = q_initial[trial]` (`evaluator.py:101`), i.e. the trial's own
   `q_initial` array entry from Dataset V5 — not a policy output, not a reference solution.
2. **Waypoint k>0 seed:** the **previous waypoint's returned `q_solution`**, unconditionally —
   `q_seed = result.q_solution` (`evaluator.py:170`), executed after **every** non-fatal waypoint
   regardless of whether that waypoint's `standard_success` was true or false. This is a **pure
   warm-start** policy; there is no separate cold-start branch and no reset to `q_initial`
   mid-trial (matches `README.md:65-70` and the evaluator's own docstring, `evaluator.py:1-8`).
3. **On waypoint success or ordinary failure** (`stagnation`/`max_iterations`/`joint_limit_failure`,
   i.e. a finite `q_solution`): the waypoint is recorded and its `q_solution` becomes the next
   seed — success and ordinary failure are treated identically for seeding purposes (§10, point 2).
   There is **no separate "recovery" seed logic, no priority order among recovery states, and no
   fallback to `q_initial`** — the only seed rule is "always use the immediately preceding
   waypoint's `q_solution`".
4. **On a fatal waypoint** (non-finite `q_solution` — the solver's own invariants make this
   theoretically unreachable, but it is handled defensively, `evaluator.py:95-99`): that waypoint
   and **every remaining waypoint in the trial** are recorded with `position_error_m=inf`,
   `orientation_error_rad=inf`, `standard_success=False`,
   `failure_reason="unattempted_after_fatal"`, `fatal=True`, and **no further solves are attempted**
   for the rest of that trial (`evaluator.py:105-124,166-168`). This is the only condition under
   which a trial's waypoint loop stops early; an ordinary (non-fatal) solver failure does **not**
   stop the trial.
5. **Trial-to-trial:** each `evaluate_trial()` call is independent — `run_dls_630.py:104-113`
   calls it fresh per `trial_index` with that trial's own `q_initial`; there is no state carried
   between trials.
6. **Waypoints per trial:** 200, matching `WAYPOINTS_PER_TRIAL = 200` in both `evaluator.py:21` and
   `reporting.py:18` (not 400 — see §5.4 contradiction resolution).
7. **Joint continuity / `||q_k - q_{k-1}||` limiting:** no such check or metric exists anywhere in
   `evaluator.py`. The only per-step joint magnitude limit is the *intra-solve* elementwise
   `max_joint_step_rad=0.1` clip inside each DLS iteration (§8.3); there is no explicit constraint
   or metric on the joint displacement **between consecutive waypoints' final solutions**.
8. **Trajectory completion metric:** `complete_trajectory_success` (`evaluator.py:68-71`) is
   `len(waypoints) == 200 AND all(w.standard_success for w in waypoints)` — **all 200 waypoints of
   the trial must individually meet the standard**; there is no partial-credit trajectory-success
   definition in this package.
9. **RMSE population:** `trial_row()` computes `position_rmse_mm_all_200` /
   `orientation_rmse_deg_all_200` via `_rms()` over **every one of the 200 waypoints' errors,
   success and failure alike** (`reporting.py:98-99,110-111`, confirmed by the reporting module's
   own docstring, `reporting.py:1-7`: "computed directly from the per-waypoint errors"). A fatal
   waypoint's `inf` error is not specially excluded from this list by `trial_row()` — if a fatal
   waypoint occurs, `_rms()` would include `inf`/produce a non-finite RMSE for that trial (no
   special-casing found in `reporting.py`); this is a **plausible-but-unverified edge case** since
   no run output exists in this workspace to confirm empirically (§3 — no data to run against).
10. **Failed-waypoint error storage:** `position_error_m`, `orientation_error_rad/deg` from the
    solver's own final (possibly non-converged) pose error are stored as ordinary finite numbers
    for non-fatal failures (the solver always returns a finite last-iterate error unless the
    failure is itself `non_finite_*`); only the fatal/unattempted-after-fatal case stores `inf`.

### Pseudocode for pure-DLS trajectory evaluation

```
Input: trial_index, q_initial[trial] (7,), target_position[trial] (200,3),
       target_quaternion_wxyz[trial] (200,4), locked config Θ
Output: TrialResult(waypoints: 200 WaypointRecords, fatal_waypoint_index)

q_seed ← q_initial[trial]
fatal ← None
for k in 0..199:
    if fatal is not None:
        record k as {inf, inf, standard_success=False, failure_reason="unattempted_after_fatal", fatal=True}
        continue
    R_d,k ← quaternion_wxyz_to_matrix(target_quaternion_wxyz[trial,k])   # wxyz input
    result ← solve_dls_until_converged(q_seed, target_position[trial,k], R_d,k, Θ)  # §8.6
    standard_success ← standard_success_from_errors(result.position_error_m, result.orientation_error_deg)
    assert result.success == standard_success                            # DLSConsistencyError otherwise
    record k as {result.position_error_m, result.orientation_error_rad/deg, standard_success,
                 result.iterations, result.solve_time_ms, result.sigma_min, result.damping,
                 result.failure_reason, fatal=not is_finite(result.q_solution)}
    if not is_finite(result.q_solution):
        fatal ← k
        continue
    q_seed ← result.q_solution              # warm start into waypoint k+1, unconditional
return TrialResult(trial_index, waypoints, fatal)
```
(`kr810_dls/evaluator.py:81-172`.)

---

## 11. Evaluation metrics (`kr810_dls/reporting.py`)

| Metric | Formula | Source |
|---|---|---|
| Evaluated waypoint count | `len(all_waypoints)` over evaluated trials | `reporting.py:140` |
| Successful waypoint count | `sum(w.standard_success)` | `reporting.py:142` |
| Waypoint success rate | `successful/evaluated × 100` | `reporting.py:165-167` |
| Mean successful waypoints/trial | `mean([t.successful_waypoints for t in trials])` | `reporting.py:146,173` |
| Complete trajectory runs | `sum(t.complete_trajectory_success)` | `reporting.py:144` |
| Trajectory completion rate | `complete_trajectory_runs/evaluated_trials × 100` | `reporting.py:168-171` |
| Position RMSE (per trial) | $\sqrt{\text{mean}(e_{p,mm}^2)}$ over that trial's 200 waypoints | `reporting.py:63-67,98,110` |
| Position RMSE (overall) | $\sqrt{\text{mean}(e_{p,mm}^2)}$ over **all** 126,000 waypoints at once | `reporting.py:148,174` |
| Orientation RMSE | same `_rms()`, degrees | `reporting.py:99,111,149,175` |
| Mean DLS iterations | `mean([w.iterations])`, per trial and via `total_iterations` overall | `reporting.py:100,118-119,176` |
| Solve time | `w.solve_time_ms` from `time.perf_counter()` delta in `solver.py:312,440` | `reporting.py:101,121-122` |
| Failure categories | grouped count by `failure_reason` string | `reporting.py:182-188` |

**Explicit RMSE formulation confirmed:** `_rms(values) = sqrt(mean(v² for v in values))`
(`reporting.py:63-67`) where each `v` is already the **scalar Euclidean-norm error for that
waypoint** (position: mm-converted norm; orientation: degree-converted norm) — **not** an
axis-wise (XYZ-separated) RMSE later combined by another formula. The module docstring explicitly
states overall RMSE is computed over every waypoint at once, "never as the arithmetic mean of 630
per-trial RMSE values" (`reporting.py:5-6`) — i.e., `overall_position_rmse_mm_all_126000` ≠
`mean(trial.position_rmse_mm_all_200 for trial in trials)` in general (RMS of RMS ≠ mean of RMS),
and the code computes the former, flat over all waypoints (`reporting.py:148,174`).

**No p95/median statistics exist anywhere in `reporting.py`** — `overall_summary()`'s fields are
exactly those listed in `overall_summary()` (`reporting.py:157-179`); there is no percentile
computation in this package. Any p95/median claim is **NOT FOUND**.

No previously-generated run output (CSV/JSON) exists in this workspace to cross-check
raw-vs-aggregate consistency empirically (§3) — this remains **unverified against an actual run**,
though the aggregation code itself was read in full and is internally consistent by inspection.

---

## 12. Threshold reconciliation

| Purpose | Position threshold | Orientation threshold | Unit | Source |
|---|---|---|---|---|
| DLS internal convergence / stopping condition | 0.0001 m | 0.1° | m / deg | `solver.py:349-350`, reads `cfg["position_success_threshold_m"]`/`cfg["orientation_success_threshold_deg"]` = `configs/dls_locked.json:33,31` |
| Standard reporting success threshold ("the" success standard) | 0.0001 m (0.1 mm) | 0.1° | m / deg | `configs/standard.json:4-6`; `srpdik/dls/standard_success.py:22-23` |
| Strict reporting threshold | **does not exist as a distinct tier** — same 0.1 mm/0.1° value; the V1 "strict" tier module (`success_tiers.py`) is explicitly excluded (`MANIFEST.json:44`) | — | — | `README.md:11-24`: "There is exactly one success definition in this package" |
| MPDIK waypoint-completion threshold | out of scope — MPDIK is entirely excluded from this package (`MANIFEST.json:38-46`) | — | — | N/A |
| RMSE / successful-sample filtering threshold | RMSE is computed over **all** waypoints regardless of success (§11); no separate filtering threshold exists for RMSE inclusion | — | — | `reporting.py:1-7` |
| Singularity threshold (not a pose threshold) | N/A | N/A | $\sigma_{\min}$ in Jacobian singular-value units | `configs/dls_locked.json:35`, `singularity_sigma_threshold = 0.03` |

**Value-by-value check against the candidate list in the task:**

- 0.003 m / 2 deg — **NOT FOUND** anywhere in `kr810_dls_v2`.
- 0.001 m / 1 deg — **NOT FOUND** in this package's active config; this is the documented **V1**
  threshold before tightening (`README.md:33-36`, `MANIFEST.json:57-58`), no longer active.
- 0.0001 m / 0.5 deg — **NOT FOUND** (partial match only: position matches, orientation does not).
- 0.1 mm / 0.5 deg — **NOT FOUND** (orientation does not match).
- 0.1 mm / 0.001 deg — **NOT FOUND**.
- **Actual locked value used by the entry point: 0.0001 m (0.1 mm) / 0.1 deg**, confirmed in three
  independent places that are cross-checked against each other at import/load time
  (`configs/dls_locked.json:31,33`; `configs/standard.json:4,6`; `srpdik/dls/locked_config.py:169-189`
  cross-check logic) and confirmed at runtime (§19: `resolved_parameters` dict printed with these
  exact values).

---

## 13. Failure and recovery behavior

Covered fully in §8.5 (solver-level) and §10 (trial-level). Summary:

- Solver-level failure reasons (7, exhaustive): `non_finite_jacobian`, `non_finite_input`,
  `linear_solve_failure`, `joint_limit_failure`, `stagnation`, `max_iterations`, `invalid_target`
  (`solver.py:50-56`).
- Evaluator-level additional reasons: `unattempted_after_fatal` (waypoints skipped after a fatal,
  non-finite result), and `non_finite_q_solution` recorded on the fatal waypoint itself
  (`evaluator.py:120,161`).
- Recovery priority: **exactly one rule** — always warm-start from the immediately preceding
  waypoint's `q_solution`, whatever it is (success or ordinary failure); no priority list, no
  "prefer last successful state" logic, because ordinary failures still return a usable finite
  `q_solution` that becomes the seed (§10).
- A trial only halts early on a **fatal** (non-finite) result, which the code itself calls
  effectively unreachable under the pinned solver's invariants but handles defensively
  (`evaluator.py:96-99`).

---

## 14. Evidence table for Introduction

| Proposed statement | Evidence | Source | Safe to claim? |
|---|---|---|---|
| KR810 is a 7-DOF robot solving a 6D pose (position + orientation) task | 7 hinge joints; DLS solves for a 6-vector pose error (3 position + 3 orientation) | `assets/kr810.xml:19-45`; `pose_error.py:50-59` | Yes |
| The problem has kinematic redundancy (7 DOF > 6 task dims) | 7 joint DOF vs. 6-dim task-space error is a direct dimension count from the code | `configs/robot.json:14-15`; `pose_error.py:56-59` | Yes, as a dimension-count fact. Do not additionally assert "infinite solution families exist for this dataset's targets" — not verified against actual reachable-target data (§3). |
| Multiple IK solutions can exist for a given pose (redundancy consequence) | Standard consequence of DOF>task-dim; the null-space projector code (`I−J⁺J`) exists but is inactive under the locked config (§8.2) | `solver.py:232-238`; `configs/dls_locked.json:24,30` | Yes, as a generic kinematic fact; do **not** claim this package's solver actively exploits/selects among redundant solutions — it doesn't (null-space term is off). |
| Sequential trajectory tracking requires continuity between waypoints | Warm-start seeding is implemented exactly this way (§10) | `evaluator.py:101,170` | Yes, as a description of what the evaluator does. Do not claim an explicit continuity **constraint** (e.g. bounded `‖q_k−q_{k-1}‖`) — none exists (§10, point 7). |
| DLS stabilizes the Jacobian-based IK update near ill-conditioned/singular configurations | Adaptive damping increases $\lambda$ as $\sigma_{\min}\to0$ (§8.4, §9), a textbook DLS singularity-robustness mechanism | `adaptive_damping.py:19-41` | Yes, as a description of the mechanism's intent/design. Do not claim it "eliminates" or "solves" singularities — no proof of that exists in this codebase, and `condition_number` can still return `inf` (`singularity_metrics.py:42-53`). |
| DLS still depends on the seed / converges to a local solution branch | The solver is a local, seed-dependent Newton-type iteration with no restart/multi-start (§8.5) | `solver.py:295-456` (single deterministic run from `q_init`) | Yes |
| The dataset evaluates ordered Cartesian trajectories, not independent random targets | Waypoints within a trial are solved **in index order**, k=0..199, each seeded from the previous | `evaluator.py:105,170` | Yes, for **how this package consumes the data** (sequential, order-dependent). Do NOT claim the underlying Dataset V5 targets were themselves *generated* as smooth/continuous trajectories — that generation process is outside this audited root and unverified (§3). |
| Baseline DLS results are used to characterize where MPDIK should improve | This package explicitly frames itself as "no PPO, no MPDIK" and is a standalone benchmark artifact | `README.md:7-9`; `MANIFEST.json:37-46` (MPDIK explicitly excluded) | Only as framing/motivation — this package cannot itself demonstrate an MPDIK comparison; it produces only DLS-baseline numbers. |
| Scope is numerical IK / kinematic simulation (MuJoCo), not physical hardware | No actuator dynamics, no torque control, direct `qpos` writes + `mj_forward` only (§6) | `model_loader.py:66-74`; no `<actuator>` in `assets/kr810.xml` | Yes |
| Content requiring outside citation, not supported by this source tree | Siciliano/Buss & Kim DLS theory references, general redundancy/singularity theorems, the MPDIK method itself, PPO | N/A — none of these appear as implementations or citations anywhere in `kr810_dls_v2` | Must be cited externally; this audit provides no textual support for those citations |

---

## 15. Proposed Method A outline and draft

### A. KR810 Kinematic Model and Trajectory Dataset

**A.1 Dataset and Task Definition**
- Objective: state that Dataset V5 (`KR810_Frozen630_MPDIK_Dataset_v5.0.0`) supplies 630 trials ×
  200 target waypoints = 126,000 pose targets, each target given as a Cartesian position (m) and a
  scalar-first (wxyz) unit quaternion; each trial additionally supplies one 7-DOF joint seed
  `q_initial`.
- Required facts: exact array shapes/dtypes and count (§5.1); the explicit statement that
  trajectory-level structure (families, number of unique trajectories, generation rule) is **not
  verifiable from this audited root** and must be sourced from the dataset's own release
  documentation, not from `kr810_dls_v2`.
- Formulas: none needed here (this subsection is descriptive/data-definitional).
- Tables to keep: the four-array schema table (§5.1); drop any "split" table (no splits exist in
  this artifact, §5.2).
- Content to remove: any 210-trajectory / 400-waypoint / Easy-Medium-Hard claim — contradicted by
  the loader actually used (§5.4).
- Source: `kr810_dls/dataset_v5_loader.py:1-142`.
- Draft (verified facts only, 120 words):
  > This work evaluates the locked KR810 pure-DLS baseline against Dataset V5
  > (`KR810_Frozen630_MPDIK_Dataset_v5.0.0`), a fixed benchmark of 630 trials, each consisting of a
  > single 7-DOF initial joint configuration and an ordered sequence of 200 target end-effector
  > poses, for a total of 126,000 evaluated pose targets. Each target pose is specified as a
  > 3-vector Cartesian position (meters) and a scalar-first (w, x, y, z) unit quaternion. The
  > dataset loader enforces exact array shapes and dtypes, finite-valued entries, strictly
  > sequential trial indexing, and unit-norm quaternions (tolerance 1e-8) before any trial is
  > evaluated, so no malformed or incomplete trial can silently enter the benchmark.

**A.2 KR810 Forward and Differential Kinematics**
- Facts: 7-revolute-joint chain, MuJoCo model, `ee_site`, world-frame FK/Jacobian, 6×7 Jacobian,
  no DH table, no TCP offset, no actuator dynamics (§6).
- Formulas: none beyond stating $J\in\mathbb{R}^{6\times7}$ maps $\dot q$ to $[v;\omega]$ at
  `ee_site` via `mj_jacSite`.
- Tables to keep: joint-limit table (§6.1).
- Content to remove: any DH-based derivation (unsupported, §6); any claim of a validated
  manufacturer hard-stop spec for joints 1/3/5/6/7 (documented as an operational convention only).
- Source: `assets/kr810.xml`, `srpdik/kinematics/{forward_kinematics,jacobian,model_loader}.py`.
- Draft: see §6.2 (already verified-facts-only, reusable verbatim).

**A.3 Joint Limits and Simulation Conventions**
- Facts: units (rad/m/deg-for-reporting), operational limits table, MuJoCo compiler settings,
  absence of actuator/collision handling in the evaluation path.
- Source: `configs/robot.json`, `assets/kr810.xml:2`.
- Draft (100 words):
  > All joint angles are expressed in radians and Cartesian quantities in meters, matching the
  > MuJoCo model's native units (`compiler angle="radian"`). Orientation error is converted to
  > degrees only at the point of comparison against the success threshold. Each joint's
  > operational range is declared in the robot configuration and cross-validated against the
  > compiled MuJoCo model at load time; joints 1, 3, 5, 6, and 7 use a full ±2π range as a
  > continuous-joint solver convention rather than a confirmed mechanical hard stop, while joints 2
  > and 4 use an asymmetric range of approximately −70° to +180°. The evaluation path issues no
  > actuator commands and performs no contact/collision handling — only kinematic forward and
  > differential computations are exercised.

---

## 16. Proposed Method B outline and draft

### B. Adaptive DLS Solver and Evaluation Protocol

**B.1 Pose-Error Formulation** — use §7's formulas verbatim (position error, world-frame SO(3) log
orientation error, matrix order `R_target @ R_current.T`). Draft (110 words):
> At each iterate $q$, the end-effector pose error is a 6-vector composed of a Euclidean position
> error $e_p = p_{target}-p_{current}\in\mathbb{R}^3$ (meters) and a world-frame orientation error
> $e_o=\operatorname{Log}(R_{target}R_{current}^{\mathsf T})^{\vee}\in\mathbb{R}^3$ (radians),
> obtained via the SO(3) logarithm map with dedicated numerically stable branches near zero
> rotation and near a π rotation. Both the solver's internal convergence test and its externally
> reported metric use the same error computation: the reported orientation error is the Euclidean
> norm of $e_o$, converted to degrees only for threshold comparison and reporting; the reported
> position error is $\lVert e_p\rVert_2$ in meters.

**B.2 Adaptive Damping and Joint Update** — use §8.1–§8.4 formulas verbatim. Draft: reuse the
formula blocks in §8.1/§8.4 directly; state the exact locked constants (τ=0.03, λ_min=1e-4,
λ_max=0.2, orientation_weight=0.2, position_weight=1.0, max_joint_step=0.1 rad) with citation to
`configs/dls_locked.json`.

**B.3 Iterative DLS Solution Procedure** — use the pseudocode in §8.6 verbatim (or a LaTeX
algorithm-environment transcription of it); state stopping conditions (both-thresholds success,
300-iteration cap, 5-step relative-improvement stagnation rule) with the exact constants.

**B.4 Sequential Waypoint Tracking** — use §10's five points and the pseudocode in §10 verbatim;
state explicitly that seeding is unconditional warm-start (success or ordinary failure alike), that
a trial only halts early on the (defensively-handled, practically unreachable) non-finite case, and
that there is no explicit inter-waypoint continuity constraint, only intra-solve step clipping.

**B.5 Evaluation Criteria** — use §11's metric table and RMSE formula verbatim; state the single
0.1 mm / 0.1° "standard" threshold (§12) and that it is simultaneously the solver's own
convergence test, the per-waypoint success label, and the trajectory-completion criterion — there
is no separate coarse/standard/strict tiering in this package.

Tables/figures to keep across B: the DLS pseudocode (§8.6), the adaptive-damping piecewise formula
(§8.4), the threshold-reconciliation table (§12). Content to remove: any mention of MPDIK
correction, PPO, or a residual policy inside this Method section — none of that exists in
`kr810_dls_v2`; those belong in a separate Results/MPDIK-comparison section outside this audit's
scope.

---

## 17. Verification of previous claims

| Claim | Verdict | Evidence / source |
|---|---|---|
| Dataset has 210 trajectories | **INCORRECT** for the artifact this package loads | `dataset_v5_loader.py:26` defines 630 trials; `constants.py:37` has an unused, unrelated `TRAJECTORIES_TOTAL=210` for a different, unimported module |
| Each trajectory has 400 waypoints | **INCORRECT** for the artifact this package loads | `dataset_v5_loader.py:27` = 200; `constants.py:36` has an unused `WAYPOINTS_PER_TRAJECTORY=400` for a different, unimported module |
| Each trajectory has 200 waypoints | **CONFIRMED** | `dataset_v5_loader.py:27`, `evaluator.py:21`, `reporting.py:18`, `MANIFEST.json:128` all agree |
| 120 core + 90 random-challenge trajectories | **NOT FOUND** | No such split or count appears anywhere in `kr810_dls_v2` |
| Three initial-condition trials Easy/Medium/Hard | **NOT FOUND** for the active loader | Exists only as unused `constants.py:38` `TRIAL_DIFFICULTIES`, never imported by the V2 call chain; Dataset V5's loaded schema has no difficulty field |
| 630 trials | **CONFIRMED** | `dataset_v5_loader.py:26`, `MANIFEST.json:87`, `README.md` title, `run_dls_630.py` filenames |
| Quaternion is scalar-first (wxyz) | **CONFIRMED** | `configs/robot.json:8`; `MANIFEST.json:90`; `dataset_v5_loader.py:36` array name `target_quaternion_wxyz`; `quaternion_utils.py:1-5` |
| "Protected reference joints" not used as seed | **CONFIRMED** (no such field exists to be used) | Loader schema (`dataset_v5_loader.py:32-37`) has no reference-joint array at all; only `q_initial` (waypoint 0) and prior solutions are ever used as seeds (§10) |
| MuJoCo model name is `kr2_robot_a810` | **CONFIRMED** | `assets/kr810.xml:1` |
| End-effector site is `ee_site` | **CONFIRMED** | `assets/kr810.xml:47`; `configs/robot.json:12`; `configs/dls_locked.json:12`; runtime `ee_site_id=0` (§19) |
| Jacobian is 6×7, world frame | **CONFIRMED** | `jacobian.py:23-51` (shape asserted, runtime-confirmed §19); `configs/dls_locked.json:15` |
| Orientation weight is 0.2 | **CONFIRMED** | `configs/dls_locked.json:32`; runtime §19 |
| Damping range is 0.0001 to 0.2 | **CONFIRMED** | `configs/dls_locked.json:27,26` (`lambda_min`/`lambda_max`); runtime §19 |
| Singularity threshold is 0.03 | **CONFIRMED** | `configs/dls_locked.json:35`; runtime §19 |
| Maximum joint step is 0.10 rad | **CONFIRMED** | `configs/dls_locked.json:29`; runtime §19 |
| Maximum iterations is 300 | **CONFIRMED** | `configs/dls_locked.json:28`; runtime §19 |
| Joint-limit null-space gain equals 0 | **CONFIRMED** | `configs/dls_locked.json:30`; runtime §19 (and `joint_limit_avoidance=false`, so the term is inactive regardless, §8.2) |
| Stagnation window is 5 | **CONFIRMED** | `configs/dls_locked.json:19`; `solver.py:43` |
| Minimum relative improvement is 0.001 | **CONFIRMED** | `configs/dls_locked.json:20`; `solver.py:44` |
| Internal convergence tolerance is 0.001 m and 1 degree | **OUTDATED** — that was the V1 value; V2's locked internal tolerance is 0.0001 m / 0.1° | `README.md:26-39`; `MANIFEST.json:33,35,57-58`; `configs/dls_locked.json:31,33` (current) |
| Standard reporting threshold is 0.003 m and 2 degrees | **INCORRECT** — not found anywhere in this package | `configs/standard.json:4-6` = 0.0001 m / 0.1° |
| Strict reporting threshold is 0.1 mm and 0.5 degrees | **INCORRECT** (orientation value wrong; also no separate "strict" tier exists) | `configs/standard.json:6` = 0.1°, and only one tier exists (§12) |
| Pure DLS uses warm-start between waypoints | **CONFIRMED** | `evaluator.py:101,170` (§10) |
| Failed waypoint does not stop the whole trajectory | **CONFIRMED** (for ordinary failures) | `evaluator.py:166-172` — only a fatal/non-finite result halts remaining waypoints |
| Recovery prioritizes a finite partial result | **AMBIGUOUS** — there is no "priority" logic at all; the *only* rule is unconditional warm-start from whatever `q_solution` the previous waypoint returned (which is always finite unless fatal) | `evaluator.py:170` (§10, §13) |
| DLS update uses adaptive damping | **CONFIRMED** | `solver.py:197-206`; `configs/dls_locked.json:23` (`damping_mode: "adaptive"`); runtime §19 |

---

## 18. Contradictions and unresolved questions

1. **`srpdik/constants.py` describes an entirely different, unused dataset** (`DATASET_VERSION =
   "2.0.0"`, `WAYPOINTS_PER_TRAJECTORY = 400`, `TRAJECTORIES_TOTAL = 210`,
   `TRIAL_DIFFICULTIES = (easy, medium, hard)`, `SPLIT_DEVELOPMENT/VALIDATION/FROZEN_TEST`
   constants) that is **never imported** by the actual V2 DLS-benchmark call chain
   (`constants.py:29-38`). This module is legacy scaffolding for the excluded PPO/MPDIK system and
   must not be cited as describing Dataset V5 or this package's evaluation protocol. **Resolved**
   in favor of the values actually used by `run_dls_630.py`/`kr810_dls/*` (630 trials × 200
   waypoints, no splits, no difficulty tiers) — see §5.4, §17.
2. **Dataset V5 itself is absent from the audited workspace** (§3). All Task-2-style
   trajectory/trial/waypoint content questions (geometry families, ordering rule beyond
   "sequential index," actual position/quaternion ranges, whether 630 trials map 1:1 to 630
   distinct trajectories or reuse a smaller trajectory set with multiple starts) are **unresolved**
   and must be answered from the dataset's own release documentation or by re-running this audit
   once the `.zip`/`.npz` is available.
3. **RMSE behavior when a trial contains a fatal (`inf`-error) waypoint** is not empirically
   verified — no sample run output exists in this workspace, and the code path
   (`reporting.py:63-67,98-99`) does not visibly special-case `inf` values before computing `_rms`
   over a trial's 200 waypoints (§10, point 9). Whether this ever occurs in practice on Dataset V5
   is unknown without running the benchmark.
4. **No automated test suite is present** in `kr810_dls_v2` to independently confirm the solver's
   claimed byte-identical parity with the V1 `cand_D_pure_dls` candidate; `MANIFEST.json:47` states
   equivalent checks live in an external `kr810_dls_v2_build_tools/` not included in this audited
   root, so that parity claim is **Category 2 (documented, not independently re-derived here)**.
5. **DH-table / analytic-vs-MuJoCo FK cross-validation**: no DH table and no such test exist in
   this root; any paper text implying a DH-based derivation of KR810 kinematics is **not supported**
   by this codebase (§6, §3).

---

## 19. Source index with paths and line ranges (key files)

| File | Relevant lines | Role |
|---|---|---|
| `run_dls_630.py` | 1-148 (whole file) | Entry point / CLI / call-chain driver |
| `kr810_dls/dataset_v5_loader.py` | 1-142 (whole file) | Dataset V5 schema + validation |
| `kr810_dls/evaluator.py` | 1-172 (whole file) | Sequential warm-start trial evaluation |
| `kr810_dls/reporting.py` | 1-263 (whole file) | CSV/JSON aggregation |
| `srpdik/dls/solver.py` | 1-457 (whole file) | DLS math, iteration loop, failure reasons |
| `srpdik/dls/locked_config.py` | 1-211 (whole file) | Config load + fail-closed verification |
| `srpdik/dls/standard_success.py` | 1-39 (whole file) | Single success predicate |
| `srpdik/kinematics/forward_kinematics.py` | 1-63 (whole file) | FK from MuJoCo `ee_site` |
| `srpdik/kinematics/jacobian.py` | 1-116 (whole file) | Analytic + finite-difference Jacobian |
| `srpdik/kinematics/pose_error.py` | 1-73 (whole file) | Position/orientation error definitions |
| `srpdik/kinematics/rotation_utils.py` | 1-140 (whole file) | SO(3) log/exp, geodesic angle |
| `srpdik/kinematics/quaternion_utils.py` | 1-97 (whole file) | wxyz quaternion conversions |
| `srpdik/kinematics/adaptive_damping.py` | 1-42 (whole file) | Adaptive damping formula |
| `srpdik/kinematics/singularity_metrics.py` | 1-61 (whole file) | SVD-based $\sigma_{\min}$, condition number |
| `srpdik/kinematics/joint_limit_utils.py` | 1-137 (whole file) | Joint-limit clipping/margins |
| `srpdik/kinematics/model_loader.py` | 1-171 (whole file) | MuJoCo model load + cross-validation |
| `assets/kr810.xml` | 1-56 (whole file) | MJCF: joints, site, limits, no actuators |
| `configs/robot.json` | 1-45 (whole file) | Joint order, limits, units, site name |
| `configs/dls_locked.json` | 1-39 (whole file) | Locked resolved solver parameters |
| `configs/standard.json` | 1-11 (whole file) | Single success threshold |
| `MANIFEST.json` | 1-129 (whole file) | Build provenance, V1→V2 diff, dataset path/hash |
| `README.md` | 1-96 (whole file) | Package description, CLI usage, output files |
| `srpdik/constants.py` | 1-59 (whole file) | Legacy/unused constants — NOT part of V2 call chain |
| `srpdik/exceptions.py` | 1-78 (whole file) | Exception taxonomy (fail-closed design) |

---

## 20. Commands run during this audit

```
find . -maxdepth 3 -not -path '*/.git*'                         # tree listing
find . -not -path '*/.git*' -not -path '*/meshes/*'              # full flat listing
find /d -iname "*Frozen630*"                                     # searched for dataset; NOT FOUND
find /d -maxdepth 2 -iname "*mpdik*"                              # searched for dataset dir; NOT FOUND
grep -n "joint|site|body|<mujoco" assets/kr810.xml                # MJCF structure
grep -n "actuator|contact|exclude|geom|mesh" assets/kr810.xml     # confirmed no actuators/contacts
pip install --quiet mujoco numpy                                 # runtime deps for verification
python -c "... load_locked_dls_config(), load_model_context(),
           geometric_jacobian_world(), forward_kinematics() ..."  # runtime verification, §19 output below
```

Runtime verification output (captured 2026-08-04):
```
resolved_parameters: {'clip_to_operational_limits': True, 'damping_mode': 'adaptive',
  'joint_limit_avoidance': False, 'lambda_default': 0.01, 'lambda_max': 0.2, 'lambda_min': 0.0001,
  'max_iterations': 300, 'max_joint_step_rad': 0.1, 'null_space_gain': 0.0,
  'orientation_success_threshold_deg': 0.1, 'orientation_weight': 0.2,
  'position_success_threshold_m': 0.0001, 'position_weight': 1.0,
  'singularity_sigma_threshold': 0.03, 'step_scale': 1.0}
standard thresholds: 0.0001 0.1
nq 7  nv 7
joint_names ('joint_1', ..., 'joint_7')
ee_site_name ee_site  ee_site_id 0
operational_lower_rad [-6.283 -1.222 -6.283 -1.222 -6.283 -6.283 -6.283]
operational_upper_rad [ 6.283  3.142  6.283  3.142  6.283  6.283  6.283]
model.nq 7  model.nv 7  model.nu (actuators) 0
Jacobian shape (6, 7)
ee position at q=0: [0.0, 0.10935, 1.2081]
```
This independently confirms, without trusting any docstring or README text, that the locked
config, joint layout, site resolution, actuator absence, and Jacobian shape are exactly as
documented in the source files above.

**Files not read:** the `.stl` mesh binaries under `assets/meshes/a810/` (not relevant to
kinematics/solver correctness; geometry is visual-only and not consulted by FK/Jacobian, which use
`site_xpos`/`site_xmat`/`mj_jacSite`, never mesh geometry — confirmed by `forward_kinematics.py:1-6`).
`CHECKSUMS.sha256` was not needed for any claim in this report (no file content depended on it).

---

## Terminal summary (per task's final-print requirement)

1. **Report path:** `d:\NCKH 7\kr810_dls_v2\kr810_dls_v2\KR810_DLS_V2_EVIDENCE_FOR_INTRO_METHOD_AB.md`
2. **Source root audited:** `d:\NCKH 7\kr810_dls_v2\kr810_dls_v2`
3. **Files read:** 24 source/config/doc files read in full (all `.py` under `srpdik/` and
   `kr810_dls/`, `run_dls_630.py`, `assets/kr810.xml`, all 3 files under `configs/`, `MANIFEST.json`,
   `README.md`) + directory listings; **dataset files: 0 read (not present on filesystem)**.
4. **Trajectories/trials/waypoints verified:** 0 directly from data (dataset absent); the
   **loader's declared/enforced contract** is 630 trials × 200 waypoints = 126,000 target
   waypoints, 1 `q_initial` seed per trial, confirmed from code, not data.
5. **Actual DLS formula:** $\Delta q = (J^{\mathsf T}WJ+\lambda^2I_7)^{-1}J^{\mathsf T}We$, solved
   via `np.linalg.solve`, $W=\mathrm{diag}(1,1,1,0.2,0.2,0.2)$, $\lambda$ from the adaptive-damping
   piecewise rule (§8.4), null-space term present in code but inactive under the locked config.
6. **Internal vs. reporting thresholds:** identical — 0.0001 m (0.1 mm) position AND 0.1°
   orientation, both required; this is simultaneously the solver's own stopping rule and the
   reported "standard" success/trajectory-completion criterion (no separate coarse/strict tier
   exists in this package).
7. **Top contradictions (max 10):**
   1. `srpdik/constants.py` claims 400 waypoints/trajectory and 210 trajectories — unused legacy
      module, contradicted by the actual 200-waypoint/630-trial loader that the entry point uses.
   2. `constants.py` claims Easy/Medium/Hard difficulty splits — no such field exists in the
      Dataset V5 schema this package loads.
   3. `constants.py` claims development/validation/frozen_test splits — Dataset V5, as consumed
      here, is a single flat, unsplit 630-trial array.
   4. The "0.003 m / 2 deg" and "0.1 mm / 0.001 deg" candidate thresholds from the task brief do
      not appear anywhere in this codebase.
   5. The "strict" and "standard" reporting tiers described in some prior claims collapse to a
      **single** tier in this package (0.1 mm / 0.1°) — the V1 multi-tier classifier is explicitly
      excluded.
   6. Dataset V5's actual content (trajectory families, generation rule, whether 630 trials =
      630 distinct trajectories) is unverifiable — the dataset file is not present in this
      workspace.
   7. Whether RMSE is affected by `inf`-valued fatal waypoints is unresolved without a real run.
   8. No test suite exists in this root to independently confirm "byte-identical to V1" solver
      parity claims (that verification lives outside the audited root, per `MANIFEST.json`).
   9. No DH table exists in this codebase; FK is MuJoCo-native only — any DH-based Method-A text
      from earlier drafts is unsupported here.
   10. `rotation_geodesic_angle`/`orientation_geodesic_angle` (arccos-based) exists in the code but
       is dead code from the solver/evaluator's perspective — not to be described as "the" reported
       orientation-error computation path (that path is the SO(3)-log-norm, §7.C).
