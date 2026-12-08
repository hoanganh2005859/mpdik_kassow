# 02 — Trajectory Geometry and Arc Lengths

## Computation Method

Arc length per trial:
$$L_i = \sum_{k=0}^{198} \|p_{i,k+1} - p_{i,k}\|_2 \quad \text{(meters)}$$

All computations performed directly on `target_position` array (630, 200, 3), float64.

---

## Overall Arc Length Statistics (630 trials)

| Statistic | Value (m) |
|---|---|
| min | 0.9999 |
| max | 1.0001 |
| mean | 1.0000 |
| median | 1.0000 |
| std | ~0.0000 |
| p5 | 0.9999 |
| p95 | 1.0001 |

**VERDICT: YES, all trajectories have arc length ≈ 1.000 m.**  
This is computed from the actual polyline waypoints, NOT a straight-line distance.

---

## Waypoint Step Distance Statistics

| Statistic | Value (mm) |
|---|---|
| min | 1.056 |
| max | 5.050 |
| mean | 5.025 |
| median | 5.025 |
| std | 0.046 |

The near-uniform mean step distance of ~5 mm with 200 steps ≈ 1000 mm = 1.00 m confirms equal arc-length sampling.

---

## Trajectory Families

### Shape Taxonomy

Based on `source_mapping.csv` `source_trajectory_id` naming:

| Shape | Anchor Type | Difficulty | Base Trajs | Trials | Closed? | Orient Behavior |
|---|---|---|---|---|---|---|
| circle | fixed | regular | 6 | 18 | YES | Fixed (0° variation) |
| circle | fixed | near_limit | 3 | 9 | YES | Fixed |
| circle | fixed | near_singular | 3 | 9 | YES | Fixed |
| circle | variable | regular | 6 | 18 | YES | Variable |
| circle | variable | near_limit | 3 | 9 | YES | Variable |
| circle | variable | near_singular | 3 | 9 | YES | Variable |
| **circle TOTAL** | | | **24** | **72** | | |
| figure8 | fixed | regular | 6 | 18 | YES | Fixed |
| figure8 | fixed | near_limit | 3 | 9 | YES | Fixed |
| figure8 | fixed | near_singular | 3 | 9 | YES | Fixed |
| figure8 | variable | regular | 6 | 18 | YES | Variable |
| figure8 | variable | near_limit | 3 | 9 | YES | Variable |
| figure8 | variable | near_singular | 3 | 9 | YES | Variable |
| **figure8 TOTAL** | | | **24** | **72** | | |
| helix | fixed | regular | 6 | 18 | No | Fixed (0° variation) |
| helix | fixed | near_limit | 3 | 9 | No | Fixed |
| helix | fixed | near_singular | 3 | 9 | No | Fixed |
| helix | variable | regular | 6 | 18 | No | Variable |
| helix | variable | near_limit | 3 | 9 | No | Variable |
| helix | variable | near_singular | 3 | 9 | No | Variable |
| **helix TOTAL** | | | **24** | **72** | | |
| line | fixed | regular | 6 | 18 | No (end-to-start=1.0m) | Fixed |
| line | fixed | near_limit | 3 | 9 | No | Fixed |
| line | fixed | near_singular | 3 | 9 | No | Fixed |
| line | variable | regular | 6 | 18 | No | Variable |
| line | variable | near_limit | 3 | 9 | No | Variable |
| line | variable | near_singular | 3 | 9 | No | Variable |
| **line TOTAL** | | | **24** | **72** | | |
| free_form | fixed | regular | 6 | 18 | No | Fixed |
| free_form | fixed | near_limit | 3 | 9 | No | Fixed |
| free_form | fixed | near_singular | 3 | 9 | No | Fixed |
| free_form | variable | regular | 6 | 18 | No | Variable |
| free_form | variable | near_limit | 3 | 9 | No | Variable |
| free_form | variable | near_singular | 3 | 9 | No | Variable |
| **free_form TOTAL** | | | **24** | **72** | | |
| challenge | (mixed) | (mixed) | 90 | 270 | No | Variable |
| **GRAND TOTAL** | | | **210** | **630** | | |

**Evidence:** `audit/source_mapping.csv` (630 rows, all examined)

---

## Family Statistics Table

| Family | Base Trajs | Trials | Arc min (m) | Arc mean (m) | Arc max (m) | Step mean (mm) | Step max (mm) | Closed? | Orient |
|---|---|---|---|---|---|---|---|---|---|
| circle | 24 | 72 | 1.0000 | 1.0000 | 1.0000 | 5.03 | 5.05 | YES | Fixed or Variable |
| figure8 | 24 | 72 | 1.0000 | 1.0000 | 1.0000 | 5.03 | 5.05 | YES | Fixed or Variable |
| helix | 24 | 72 | 1.0000 | 1.0000 | 1.0000 | 5.03 | 5.05 | No | Fixed or Variable |
| line | 24 | 72 | 1.0000 | 1.0000 | 1.0000 | 5.03 | 5.05 | No | Fixed or Variable |
| free_form | 24 | 72 | 1.0000 | 1.0000 | 1.0000 | 5.03 | 5.05 | No | Fixed or Variable |
| challenge | 90 | 270 | 0.9999 | 1.0000 | 1.0001 | 5.02 | 5.05 | No | Variable |

**Evidence:** Computed directly from `target_position` array.

---

## Closed vs. Open Trajectories

| Shape | Closed (dist wp0→wp199 < 1 cm) | Open | Mean end-to-start (m) |
|---|---|---|---|
| circle | **72 / 72 (100%)** | 0 | 0.0000 |
| figure8 | **72 / 72 (100%)** | 0 | 0.0000 |
| helix | 0 / 72 | 72 | 0.3033 |
| line | 0 / 72 | 72 | **1.0000** (opposite ends) |
| free_form | 0 / 72 | 72 | 0.7619 |
| challenge | 0 / 270 | 270 | 0.2716 |

**Total:** 144 closed, 486 open.

---

## Orientation Behavior

| Anchor type | Trials | Total orient change | Note |
|---|---|---|---|
| `fixed_anchor` | 180 | **0.000°** | Constant orientation along trajectory |
| `variable_anchor` | 180 | 76–175° (mean 131°) | Orientation changes along trajectory |
| `challenge` | 270 | 55–936° (mean 213°) | Mixed, high variation |

The 180 `fixed_anchor` trials have **exactly 0° total orientation change** across 199 steps — confirmed by computing geodesic angle between consecutive quaternions.

---

## Waypoint Sampling Method

**Evidence from data:** The mean step distance ≈ 5.025 mm with std ≈ 0.046 mm (very uniform) across all 630 trials and 199 steps each. This is consistent with **equal arc-length parametrization** (each step covers ≈ equal distance along the curve).

The exact generation algorithm is **not in this repository** — it belongs to the upstream generation scripts referenced in `MANIFEST.json:4-6` (`source_dataset_name: KR810_Tier0_Tier4_Dataset_v4.0.0`).

---

## Workspace Coverage

All desired Cartesian positions (630 × 200 = 126,000 points):

| Axis | Min (m) | Max (m) |
|---|---|---|
| x | −0.8699 | +0.9384 |
| y | −0.9614 | +1.0039 |
| z | −0.5473 | +1.2224 |

Distance from world origin:
- min: 0.0317 m
- max: 1.2395 m
- mean: 0.7074 m

**WARNING:** This is the **sampled target region**, NOT a verified reachable workspace. The dataset generation reachability checks are outside this repository.
