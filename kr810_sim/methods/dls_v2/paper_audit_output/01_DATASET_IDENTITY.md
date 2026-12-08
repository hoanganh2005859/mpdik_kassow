# 01 — Dataset Identity

## Dataset V5: KR810_Frozen630_MPDIK_Dataset_v5.0.0

### Location Found

**Found at:** `D:\NCKH 7\train\trained\kr810_mpdik_v6_train_eval\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0\frozen_trials_630.npz`

**NOT at the MANIFEST-declared path** (`D:\data\hoang_anh\mpdik_6\KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip`)

### SHA-256 Verification

| Source | SHA-256 |
|---|---|
| Computed from file | `341de5139620fa68532789e70a9fdbab125414311228742a43a32fafe0e4f10f` |
| Dataset V5 MANIFEST.json:49 | `341de5139620fa68532789e70a9fdbab125414311228742a43a32fafe0e4f10f` |
| **Match** | ✅ YES |

Note: The package MANIFEST.json:36 lists a different SHA-256 (`82fdc1fad00062e144e99e0d84d7dc359ad5763ef90a146dc080c6e7b7ed0c3d`) — this is the SHA of the **ZIP** file, not the NPZ. The NPZ SHA matches the dataset's own MANIFEST.

### Array Schema (Enforced by loader, verified against data)

| Array | Shape | DType | Unit/Convention |
|---|---|---|---|
| `trial_index` | (630,) | int32 | Sequential 0–629 |
| `q_initial` | (630, 7) | float64 | radians |
| `target_position` | (630, 200, 3) | float64 | meters, world frame |
| `target_quaternion_wxyz` | (630, 200, 4) | float64 | scalar-first (w, x, y, z) |

**Evidence:** `kr810_dls/dataset_v5_loader.py:32-37` (schema definition), `dataset_v5_loader.py:104-113` (enforcement)

### Dataset V5 MANIFEST

From `audit/MANIFEST.json` (inside dataset directory):

```json
{
  "dataset_name": "KR810_Frozen630_MPDIK_Dataset",
  "dataset_version": "5.0.0",
  "number_of_trials": 630,
  "number_of_unique_source_trajectories": 210,
  "waypoints_per_trial": 200,
  "quaternion_convention": "wxyz",
  "position_unit": "m",
  "joint_unit": "rad",
  "frozen_trials_630_npz_sha256": "341de5...",
  "max_quaternion_norm_error": 2.220446049250313e-16
}
```

**Evidence:** `D:\NCKH 7\train\...\KR810_Frozen630_MPDIK_Dataset_v5.0.0\MANIFEST.json:2-53`

### Source Mapping (audit/source_mapping.csv)

Fields: `trial_index`, `source_trial_id`, `source_trajectory_id`

Pattern for `source_trial_id`: `<trajectory_id>__start_<a|b|c>`  
Pattern for `source_trajectory_id`: `<family>_<NNN>` (e.g., `core_circle_fixed_anchor_regular_00`)

**Verified:** 210 unique `source_trajectory_id` values, each appearing exactly 3 times → 630 total rows.

### Quaternion Convention Verification

The quaternion is `wxyz` (scalar-first), verified through four independent sources:

1. **MANIFEST.json:13** `"quaternion_convention": "wxyz"` 
2. **dataset_v5_loader.py:36** array named `target_quaternion_wxyz`
3. **quaternion_utils.py:1-5** docstring: "scalar-first ordering: q = [w, x, y, z]"
4. **quaternion_wxyz_to_matrix:38** `w, x, y, z = normalize_quaternion_wxyz(q)` — unpacks in wxyz order
5. **Computed norm check:** `max |norm(quat) - 1.0| = 2.22e-16` (machine epsilon → perfect unit norm)

### Splits

Dataset V5 is a **single flat frozen-test array** with no split concept in the loader.

The constants `SPLIT_DEVELOPMENT`, `SPLIT_VALIDATION`, `SPLIT_FROZEN_TEST` in `srpdik/constants.py:29-32` are legacy PPO scaffolding **never imported** by `run_dls_630.py` or `kr810_dls/*.py`.

### Reference Joint Solution

**No reference joint solution (`q_reference`) exists in Dataset V5.**

The loader's `_REQUIRED_ARRAYS` has only 4 entries (`trial_index`, `q_initial`, `target_position`, `target_quaternion_wxyz`). No `q_reference`, `q_target_reference`, or ground-truth IK field is loaded or used anywhere in the DLS evaluation pipeline.

**Evidence:** `dataset_v5_loader.py:32-37`, `evaluator.py` import block (no reference field accessed)

### Dataset Table

| Dataset | Path | Version | Unique Trajs | Trials | Wp/Trial | Used by pipeline? | Evidence |
|---|---|---|---|---|---|---|---|
| KR810_Frozen630_MPDIK_Dataset | `D:\NCKH 7\train\...\frozen_trials_630.npz` | 5.0.0 | 210 | 630 | 200 | **YES** (run_dls_630.py) | dataset_v5_loader.py:26-37 |
| KR810_Tier0_Tier4_Dataset_v3.0.0 | `D:\NCKH 7\old\kr810_v3\...` | 3.0.0 | unknown | unknown | unknown | **NO** (different package) | Found via filesystem search |
| Dataset v2.0.0 (PPO training) | Not found in repo | 2.0.0 | 210 | — | 400 | **NO** (excluded) | constants.py:35-37 (legacy) |
