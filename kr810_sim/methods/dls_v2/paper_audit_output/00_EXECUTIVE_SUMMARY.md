# KR810 DLS V2 — Paper Audit: Executive Summary

**Audit date:** 2026-08-07  
**Auditor:** Automated read-only scan + direct dataset computation  
**Audited root:** `d:\NCKH 7\old\kr810_dls_v2\kr810_dls_v2`

---

## Dataset Status

| Item | Status |
|---|---|
| Dataset V5 (`frozen_trials_630.npz`) | **FOUND** at `D:\NCKH 7\train\trained\kr810_mpdik_v6_train_eval\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0\frozen_trials_630.npz` |
| SHA-256 verified | ✅ `341de5139620fa68532789e70a9fdbab125414311228742a43a32fafe0e4f10f` (matches MANIFEST) |
| Source mapping CSV | ✅ Found at `audit/source_mapping.csv` (630 rows) |
| All arrays loaded & validated | ✅ |

---

## Key Numbers (All Verified Against Data)

| Parameter | Value | Source |
|---|---|---|
| Canonical dataset | `KR810_Frozen630_MPDIK_Dataset v5.0.0` | `MANIFEST.json:2-3` |
| Number of trials | **630** | dataset_v5_loader.py:26 + data |
| Waypoints per trial | **200** | dataset_v5_loader.py:27 + data |
| Total waypoints | **126,000** (= 630 × 200) | Computed from data |
| Number of unique source trajectories | **210** | source_mapping.csv (verified) |
| Start variants per trajectory | **3** (start_a, start_b, start_c) | source_mapping.csv |
| Arc length (all 630 trials) | **1.000 m** (min=0.9999, max=1.0001, std≈0) | **Computed from data** |
| Initial TCP offset to wp0 | 100–150 mm (mean=125 mm) | **Computed via MuJoCo FK** |
| Position threshold | **0.1 mm** (0.0001 m) | configs/standard.json:4 |
| Orientation threshold | **0.1°** | configs/standard.json:6 |
| Max iterations | **300** | configs/dls_locked.json:28 |
| Orientation weight | **0.2** | configs/dls_locked.json:32 |
| Quaternion convention | **wxyz (scalar-first)** | Verified from code + data |

---

## Shape Families (5 Core + 1 Challenge)

| Family | Base Trajs | Trials | Closed? | Fixed Orient? |
|---|---|---|---|---|
| circle | 24 | 72 | **YES** (dist=0.000m) | Fixed anchor: yes |
| figure8 | 24 | 72 | **YES** (dist=0.000m) | Fixed anchor: yes |
| helix | 24 | 72 | No | Fixed anchor: yes (0 deg variation) |
| line | 24 | 72 | No (end-start=1.0m) | Fixed anchor: yes |
| free_form | 24 | 72 | No | Variable anchor: varies |
| challenge | 90 | 270 | No | Variable orient |

---

## Trajectory Length: CONFIRMED ≈ 1 m

> **VERDICT:** YES. All 630 trials have polyline arc length in [0.9999, 1.0001] m.  
> Computation: L = Σ ||p_{k+1} - p_k||₂ for k=0..198  
> This is NOT the straight-line distance; it is the true polyline length.

---

## Critical Contradictions Found

1. `srpdik/constants.py:36-38` declares `WAYPOINTS_PER_TRAJECTORY=400`, `TRAJECTORIES_TOTAL=210`, `TRIAL_DIFFICULTIES=(easy,medium,hard)` — **these are legacy PPO constants, NOT used by run_dls_630.py**
2. The "easy/medium/hard" terms do NOT appear in Dataset V5 schema — the actual difficulty subgroups are `regular`, `near_limit`, `near_singular`
3. Dataset V5 is a flat frozen-test array with no dev/val/test splits at the loader level

---

## Files Generated

- `00_EXECUTIVE_SUMMARY.md` — this file
- `01_DATASET_IDENTITY.md` — dataset identity and array schema
- `02_TRAJECTORY_GEOMETRY.md` — geometry families and arc lengths
- `03_DIFFICULTY_AND_INITIALIZATION.md` — start variants and initial TCP offset
- `04_KR810_KINEMATIC_MODEL.md` — joint limits, FK, Jacobian
- `05_DLS_IMPLEMENTATION.md` — full DLS math
- `06_SEQUENTIAL_WAYPOINT_PROTOCOL.md` — evaluation protocol
- `07_CLAIM_EVIDENCE_MATRIX.md` — per-claim verification table
- `trajectory_statistics.csv` — 630 rows
- `family_statistics.csv` — 6 rows (one per shape family)
- `initial_offset_statistics.csv` — 630 rows
- `audit_values.json` — machine-readable audit data
- `analysis_script.py` — reproducible analysis script
- `SHA256SUMS.txt` — checksums of all output files
