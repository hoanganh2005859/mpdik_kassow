# `methods/dls_v2_replay` — what was changed, and what was not

`methods/dls_v2/` is the package as it was extracted from `NCKH 7.rar`. It is **read-only** and
its own `CHECKSUMS.sha256` still verifies 42/42.

`methods/dls_v2_replay/` is a byte-for-byte copy of it with **two files changed out of 65**, so
that a DLS run can be replayed in 3D. Everything the result depends on is untouched:

| untouched | why it matters |
|---|---|
| `srpdik/dls/solver.py` | the DLS iteration itself |
| `srpdik/kinematics/*` | Jacobian, pose error, damping, limits |
| `srpdik/dls/standard_success.py` | the 0.1 mm / 0.1° success test |
| `configs/dls_locked.json`, `configs/standard.json`, `configs/robot.json` | every locked parameter and threshold |
| `assets/kr810.xml` + meshes | the robot model |
| `kr810_dls/dataset_v5_loader.py` | how the 630 trials are read |

`paper_audit_output/` was left out of the copy; it is an earlier analysis, not an input.

## The three points that changed

**1. `kr810_dls/evaluator.py` — keep the joint solution.**
`WaypointRecord` gained `q_solution: Optional[np.ndarray]`, filled from `result.q_solution` when
the solve is finite and left `None` otherwise. The solver already produced this value and used it
as the warm-start seed for the next waypoint; the upstream package simply discarded it afterwards.
No solve, no error metric and no success flag is computed differently.

**2. `kr810_dls/reporting.py` — write it to the waypoint CSV.**
`WAYPOINT_CSV_FIELDS` gained `q1..q7`, emitted with `repr(float(...))` so the values round-trip
exactly. A waypoint with no finite solution writes **empty** fields, never a fabricated zero.

**3. `kr810_dls/reporting.py` — write it as an array too.**
`write_joint_solutions_npz()` emits `trajectory_joint_solutions_<N>x200x7.npz` with
`trial_index` (N,), `q_solution` (N, 200, 7), `waypoint_success` (N, 200) and `q_finite`
(N, 200). `q_solution` is `NaN` wherever no finite solution exists, so a missing frame stays
visibly missing instead of silently becoming the home pose. `trial_index` records which trials
the run actually covered, so a partial run can never be read as a full one.

## Why this is safe to trust

The joint vectors are not a second opinion about the trajectory — they are the configurations the
solver itself returned. Feeding them back through this app's forward kinematics reproduces the
recorded `position_error_mm` of the same run exactly (max difference **0.0 mm** over the first
600 waypoints checked, and see `tools/verify_sources.py` for the full-run check).
