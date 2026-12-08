# 07 — Claim Evidence Matrix

## Paper Claims vs. Verified Values

| Claim | Status | Exact Value | Evidence (file:lines) | Safe wording for paper |
|---|---|---|---|---|
| **630 trials** | ✅ VERIFIED | 630 | `dataset_v5_loader.py:26`, `MANIFEST.json:87`, `source_mapping.csv` (630 rows) | "630 trials" |
| **200 waypoints/trial** | ✅ VERIFIED | 200 | `dataset_v5_loader.py:27`, `evaluator.py:21`, `reporting.py:18`, data shape (630,200,3) | "200 waypoints per trial" |
| **126,000 targets** | ✅ VERIFIED | 126,000 = 630 × 200 | `MANIFEST.json:103`, `reporting.py:174` (`all_126000`), computed | "126,000 evaluated pose targets" |
| **Trajectory length ≈ 1.0 m** | ✅ VERIFIED FROM DATA | min=0.9999, max=1.0001, mean=1.0000, std≈0.000 | Computed polyline arc length on `target_position` (630,200,3) | "Each trajectory has a polyline arc length of 1.0 m" |
| **210 base trajectories × 3 start variants** | ✅ VERIFIED | 210 unique trajectories × 3 (start_a, start_b, start_c) = 630 | `source_mapping.csv`, `dataset_v5_MANIFEST.json:8` | "210 base trajectories each repeated with 3 different initial configurations" |
| **Position threshold 0.1 mm** | ✅ VERIFIED | 0.0001 m = 0.1 mm | `configs/standard.json:4-5`, `configs/dls_locked.json:33` | "position error ≤ 0.1 mm" |
| **Orientation threshold 0.1°** | ✅ VERIFIED | 0.1 degrees | `configs/standard.json:6`, `configs/dls_locked.json:31` | "orientation error ≤ 0.1°" |
| **DLS maximum 300 iterations** | ✅ VERIFIED | 300 | `configs/dls_locked.json:28`, `solver.py:394` `range(1, max_iterations+1)` | "up to 300 iterations per waypoint" |
| **Weight matrix W = diag(1,1,1,0.2,0.2,0.2)** | ✅ VERIFIED | position_weight=1.0, orientation_weight=0.2 → W = diag(1,1,1,0.2,0.2,0.2) | `configs/dls_locked.json:32,34`, `solver.py:207-209` | "$W = \mathrm{diag}(1,1,1,0.2,0.2,0.2)$" |
| **Quaternion scalar-first WXYZ** | ✅ VERIFIED | wxyz convention | `MANIFEST.json:90`, `robot.json:8`, `dataset_v5_MANIFEST.json:13`, `quaternion_utils.py:1-5`, `quaternion_wxyz_to_matrix:38` | "scalar-first (w, x, y, z) quaternion convention" |
| **No reference joint solution as IK seed** | ✅ VERIFIED | No q_reference field in dataset | `dataset_v5_loader.py:32-37` (no q_reference array), `evaluator.py:101` (only q_initial used as seed) | "No reference joint configuration is used; seeding is from q_initial (wp0) or the preceding solve's result" |
| **Forward-only sequential propagation** | ✅ VERIFIED | No backtracking code exists | `evaluator.py:105-172` — only forward iteration with warm-start | "Waypoints are solved in prescribed index order without backtracking" |
| **Finite failure propagated to next waypoint** | ✅ VERIFIED | Ordinary failures (stagnation, max_iterations) → finite q_solution → propagated | `evaluator.py:170` — unconditional `q_seed = result.q_solution`; `solver.py:441-454` returns last finite iterate | "A solver that fails to converge but returns a finite joint configuration still propagates that configuration as the seed for the next waypoint" |

---

## Additional Claims Checked

| Claim | Status | Note |
|---|---|---|
| "Easy/Medium/Hard difficulty levels" | ❌ NOT IN DATASET V5 | Only in `constants.py:38` (legacy PPO code). Actual subgroups: `regular`, `near_limit`, `near_singular` |
| "400 waypoints/trajectory" | ❌ CONTRADICTED | `constants.py:36` (legacy only). Actual: 200 |
| "120 core + 90 random trajectories" | ❌ NOT FOUND | No such split in Dataset V5. Actual: 5 shape families × 24 trajs + 90 challenge = 210 |
| "Dataset V2 numbers" | ❌ DO NOT USE | All V2 numbers in `constants.py` are legacy PPO scaffolding |
| "IK seed from protected reference joints" | ❌ CONTRADICTED | No q_reference field in Dataset V5 at all |
| "No DH table" | ✅ CONFIRMED | FK is MuJoCo-native only; no DH file exists in repo |
| "7-DOF redundant robot" | ✅ CONFIRMED | 7 joints, 6-dim task space → 1-dim null space |
| "Joint 1,3,5,6,7 range ±360°" | ✅ CONFIRMED as convention | Explicitly documented as operational convention, not hard stop |
| "Joint 2,4 range -70° to +180°" | ✅ CONFIRMED | −1.2217 to +3.1416 rad |

---

## Contradictions Between Sources

| Topic | Source 1 (USED) | Source 2 (NOT USED) | Resolution |
|---|---|---|---|
| Waypoints/trial | 200 (`dataset_v5_loader.py:27`) | 400 (`constants.py:36`) | **200** — used by entry point |
| Num trajectories | 210 (`source_mapping.csv`) | 210 (same!) | No contradiction |
| Difficulty names | `regular/near_limit/near_singular` (`source_mapping.csv`) | `easy/medium/hard` (`constants.py:38`) | **regular/near_limit/near_singular** |
| Dataset version | V5 (`dataset_v5_loader.py`) | V2 (`constants.py:35`) | **V5** |
| Splits | No splits in V5 loader | `SPLIT_DEVELOPMENT/VALIDATION/FROZEN_TEST` (`constants.py:29-32`) | **No splits** in evaluation pipeline |

---

## Numbers Safe to Use in Paper (All Verified Against Data)

```
630 trials × 200 waypoints = 126,000 total pose targets
210 unique base trajectories × 3 start variants = 630 trials
Arc length: 1.000 m (polyline, min=0.9999, max=1.0001, std≈0.000)
Step spacing: ~5.0 mm (200 waypoints, equal arc-length parametrization)
Initial TCP offset: 100–150 mm from waypoint 0 (mean ≈ 125 mm)
Position threshold: 0.1 mm (0.0001 m)
Orientation threshold: 0.1°
Max DLS iterations: 300
W = diag(1,1,1,0.2,0.2,0.2)
lambda_min = 0.0001, lambda_max = 0.2, sigma_threshold = 0.03
max_joint_step = 0.1 rad (elementwise Δq clip)
stagnation_window = 5, min_relative_improvement = 0.001
```

---

## Claims Requiring External Citation (Not Verifiable from This Repo)

1. Exact generation algorithm for each trajectory shape (parameterization, radius/frequency/pitch)
2. How `near_limit` and `near_singular` were defined and checked during generation
3. Distribution from which q_initial was sampled (uniform, Gaussian, etc.)
4. Whether reachability was verified before including targets
5. Random seeds for dataset generation
