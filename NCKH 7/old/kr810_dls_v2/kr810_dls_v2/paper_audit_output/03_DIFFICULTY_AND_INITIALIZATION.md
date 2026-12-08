# 03 — Difficulty Tiers and Initial Configuration

## Difficulty Subgroups in Dataset V5

### What the Data Actually Shows

Dataset V5 uses the naming convention `<shape>_<anchor>_<difficulty>_NNN` where difficulty ∈ {`regular`, `near_limit`, `near_singular`}.

**The terms "easy", "medium", "hard" do NOT appear in Dataset V5.**

- `srpdik/constants.py:38` has `TRIAL_DIFFICULTIES = ("easy", "medium", "hard")` — this is **legacy PPO code** never imported by `run_dls_630.py`.

### Subgroup Counts (from source_mapping.csv)

| Difficulty Subgroup | Count (trials) |
|---|---|
| `regular` | 216 |
| `near_limit` | 108 |
| `near_singular` | 108 |
| `challenge` | 210 (challenge trajectories, mixed) |
| **Total** | **630** |

**Evidence:** `audit/source_mapping.csv`, all 630 rows analyzed.

---

## Start Variants: start_a, start_b, start_c

### Structure

Each of the 210 base trajectories has **exactly 3 trials** with different initial joint configurations (`q_initial`):
- `start_a`: 210 trials
- `start_b`: 210 trials  
- `start_c`: 210 trials

**Critical finding:** Same trajectory ↔ Same `target_position` array.

Verification for trials 0, 1, 2 (all from `challenge_frozen_test_000`):
- `target_position[0] == target_position[1]`: **True** (max diff = 0.0)
- `target_position[0] == target_position[2]`: **True**
- `q_initial[0] != q_initial[1]`: **True** (they differ)

So **start variants = different q_initial, identical target trajectory**.

**Evidence:** Computed from `target_position` array, `source_mapping.csv`

---

## Initial Joint Configuration (q_initial)

### q_initial Range (radians)

| Joint | Min | Max | Mean |
|---|---|---|---|
| joint_1 | −6.273 | +6.276 | −1.013 |
| joint_2 | −1.207 | +3.141 | +1.043 |
| joint_3 | −6.263 | +6.247 | −0.929 |
| joint_4 | −1.198 | +3.115 | +1.227 |
| joint_5 | −6.277 | +6.281 | +0.920 |
| joint_6 | −6.258 | +6.267 | +1.097 |
| joint_7 | −6.235 | +6.268 | +0.176 |

The q_initial values span nearly the full operational range for all joints. No distribution type (uniform, Gaussian, etc.) can be verified from this repo alone.

---

## Initial TCP Offset to Waypoint 0

### Computation
$$d_{\text{initial},i} = \|p_{\text{FK}}(q_{\text{initial},i}) - p_{d,i,0}\|_2$$

Using `load_model_context()` + `forward_kinematics()` from MuJoCo — exact same FK as the DLS solver.

### Overall Statistics (630 trials)

| Statistic | Value (mm) |
|---|---|
| min | 100.12 |
| max | 149.72 |
| mean | 125.06 |
| median | 124.32 |
| std | 14.23 |
| p5 | 103.18 |
| p95 | 146.18 |
| p99 | 148.80 |

### By Start Variant

| Variant | Min (mm) | Mean (mm) | Max (mm) |
|---|---|---|---|
| start_a | 100.12 | 108.54 | 116.97 |
| start_b | 117.08 | 125.08 | 133.99 |
| start_c | 111.84 | 141.55 | 149.72 |

**Key finding:** The three start variants have systematically increasing initial TCP offset bands:
- start_a: ~100–117 mm from waypoint 0
- start_b: ~117–134 mm
- start_c: ~112–150 mm

This suggests the three start variants are designed with increasing initial distance from the trajectory start.

**Evidence:** Computed via MuJoCo FK (`srpdik/kinematics/forward_kinematics.py:27-53`) for all 630 q_initial values.

---

## Constraints NOT Found in This Repository

The following were NOT verifiable from the loader schema or code:

1. **"2 cm constraint"** — not found in any config or code
2. **"10–15 cm constraint"** — not stated explicitly; data shows 100–150 mm range
3. **Joint perturbation distribution** (Gaussian, uniform, etc.) — not in this repo
4. **Random seed** used for q_initial generation — not in this repo
5. **Singularity/reachability filter** during q_initial sampling — not verifiable here

---

## What "Difficulty" Actually Means in This Dataset

Based on source naming:

| Subgroup | Interpretation |
|---|---|
| `regular` | Standard trajectory configuration |
| `near_limit` | Trajectory positioned near joint limits |
| `near_singular` | Trajectory positioned near singular configurations |
| `challenge` | Free-form challenge trajectories (90 base trajs, 270 trials) |

These are **geometric placement difficulties** of the trajectory in workspace, not purely initial-configuration-based difficulties.

The start variants (a/b/c) add a **secondary difficulty axis** via increasing initial TCP offset.

**WARNING:** The exact generation protocol for `near_limit` / `near_singular` criteria is not available in this repository. Do not claim specific Jacobian condition numbers or joint margin thresholds without verifying the upstream generation script.
