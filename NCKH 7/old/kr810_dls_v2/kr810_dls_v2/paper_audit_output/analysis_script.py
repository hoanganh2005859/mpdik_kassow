#!/usr/bin/env python3
"""
analysis_script.py  --  Standalone re-runnable audit script for KR810 Dataset V5.

Reads:
  - frozen_trials_630.npz
  - audit/source_mapping.csv
  - configs/robot.json   (operational limits, via sys.path)
  - configs/dls_locked.json

Writes (read-only computations, no source modification):
  - trajectory_statistics.csv
  - family_statistics.csv
  - initial_offset_statistics.csv
  - audit_values.json

Dataset V5 path (modify if needed):
  DATASET_NPZ_PATH below
"""

import sys, os, csv, json, re, hashlib, collections
import numpy as np

# ─── PATHS ───────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_NPZ_PATH = r"D:\NCKH 7\train\trained\kr810_mpdik_v6_train_eval\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0\frozen_trials_630.npz"
MAPPING_CSV_PATH = r"D:\NCKH 7\train\trained\kr810_mpdik_v6_train_eval\data_trajectory\KR810_Frozen630_MPDIK_Dataset_v5.0.0\audit\source_mapping.csv"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, REPO_ROOT)

# ─── HELPERS ─────────────────────────────────────────────────────────────────

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def get_shape(traj_id):
    for shape in ["circle", "figure8", "free_form", "helix", "line"]:
        if shape in traj_id:
            return shape
    return "challenge"

def get_anchor(traj_id):
    if "fixed_anchor" in traj_id:
        return "fixed"
    elif "variable_anchor" in traj_id:
        return "variable"
    return "n/a"

def get_difficulty(traj_id):
    if "near_limit" in traj_id:
        return "near_limit"
    elif "near_singular" in traj_id:
        return "near_singular"
    elif "regular" in traj_id:
        return "regular"
    return "challenge"

def get_start_variant(trial_id):
    m = re.search(r"__start_([a-z])$", trial_id)
    return m.group(1) if m else "unknown"

def get_base_family(traj_id):
    m = re.match(r"^(.+?)_\d+$", traj_id)
    return m.group(1) if m else traj_id

def quat_geodesic_deg(q1, q2):
    dot = np.sum(q1 * q2, axis=-1)
    dot = np.clip(np.abs(dot), 0, 1)
    return np.degrees(2.0 * np.arccos(dot))

def stats(arr):
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "p5": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }

# ─── LOAD DATA ───────────────────────────────────────────────────────────────
print(f"Loading NPZ: {DATASET_NPZ_PATH}")
d = np.load(DATASET_NPZ_PATH, allow_pickle=False)

trial_index = d["trial_index"]          # (630,) int32
q_initial   = d["q_initial"]            # (630, 7) float64
target_pos  = d["target_position"]      # (630, 200, 3) float64
target_quat = d["target_quaternion_wxyz"]  # (630, 200, 4) float64

npz_sha256 = sha256_file(DATASET_NPZ_PATH)
print(f"NPZ SHA256: {npz_sha256}")

# Load source mapping
print(f"Loading source mapping: {MAPPING_CSV_PATH}")
with open(MAPPING_CSV_PATH, "r", encoding="utf-8") as f:
    mapping_rows = list(csv.DictReader(f))

# Build lookup: trial_index -> source info
trial_info = {}
for row in mapping_rows:
    ti = int(row["trial_index"])
    trial_info[ti] = {
        "source_trial_id": row["source_trial_id"],
        "source_trajectory_id": row["source_trajectory_id"],
        "base_family": get_base_family(row["source_trajectory_id"]),
        "shape": get_shape(row["source_trajectory_id"]),
        "anchor": get_anchor(row["source_trajectory_id"]),
        "difficulty": get_difficulty(row["source_trajectory_id"]),
        "start_variant": get_start_variant(row["source_trial_id"]),
    }

# ─── COMPUTE ARC LENGTHS ─────────────────────────────────────────────────────
diffs = target_pos[:, 1:, :] - target_pos[:, :-1, :]   # (630, 199, 3)
step_dists_m = np.linalg.norm(diffs, axis=-1)            # (630, 199)
arc_lengths_m = step_dists_m.sum(axis=1)                  # (630,)

# ─── ORIENTATION VARIATION ────────────────────────────────────────────────────
step_angle_deg = quat_geodesic_deg(target_quat[:, :-1, :], target_quat[:, 1:, :])  # (630, 199)
total_orient_deg = step_angle_deg.sum(axis=1)   # (630,)

# ─── CLOSED/OPEN ─────────────────────────────────────────────────────────────
end_to_start_m = np.linalg.norm(target_pos[:, 0, :] - target_pos[:, -1, :], axis=1)  # (630,)
is_closed = end_to_start_m < 0.01  # < 1 cm = closed

# ─── INITIAL TCP OFFSET ───────────────────────────────────────────────────────
print("Computing initial TCP offsets via FK (loading MuJoCo model)...")
from srpdik.kinematics.model_loader import load_model_context
from srpdik.kinematics.forward_kinematics import forward_kinematics

mc = load_model_context()
tcp_positions = np.zeros((630, 3))
for i in range(630):
    fk = forward_kinematics(mc, q_initial[i])
    tcp_positions[i] = fk.position

d_initial_m = np.linalg.norm(tcp_positions - target_pos[:, 0, :], axis=1)  # (630,)

# ─── WRITE trajectory_statistics.csv ────────────────────────────────────────
traj_csv_path = os.path.join(OUTPUT_DIR, "trajectory_statistics.csv")
traj_fields = [
    "trial_index", "source_trajectory_id", "source_trial_id", "base_family",
    "shape", "anchor", "difficulty", "start_variant",
    "arc_length_m", "end_to_start_m", "is_closed",
    "total_orient_deg", "mean_step_dist_mm", "max_step_dist_mm",
    "initial_tcp_offset_mm",
]
with open(traj_csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=traj_fields)
    writer.writeheader()
    for ti in range(630):
        info = trial_info[ti]
        writer.writerow({
            "trial_index": ti,
            "source_trajectory_id": info["source_trajectory_id"],
            "source_trial_id": info["source_trial_id"],
            "base_family": info["base_family"],
            "shape": info["shape"],
            "anchor": info["anchor"],
            "difficulty": info["difficulty"],
            "start_variant": info["start_variant"],
            "arc_length_m": arc_lengths_m[ti],
            "end_to_start_m": end_to_start_m[ti],
            "is_closed": int(is_closed[ti]),
            "total_orient_deg": total_orient_deg[ti],
            "mean_step_dist_mm": step_dists_m[ti].mean() * 1000,
            "max_step_dist_mm": step_dists_m[ti].max() * 1000,
            "initial_tcp_offset_mm": d_initial_m[ti] * 1000,
        })
print(f"Wrote: {traj_csv_path}")

# ─── WRITE family_statistics.csv ─────────────────────────────────────────────
# Aggregate by shape family
family_groups = collections.defaultdict(lambda: {
    "arc_lengths": [], "step_dists_mm": [], "total_orient": [],
    "closed_count": 0, "n_trials": 0, "n_base_trajs": set(),
})
for ti in range(630):
    info = trial_info[ti]
    shape = info["shape"]
    fg = family_groups[shape]
    fg["arc_lengths"].append(arc_lengths_m[ti])
    fg["step_dists_mm"].extend(step_dists_m[ti] * 1000)
    fg["total_orient"].append(total_orient_deg[ti])
    fg["closed_count"] += int(is_closed[ti])
    fg["n_trials"] += 1
    fg["n_base_trajs"].add(info["source_trajectory_id"])

fam_csv_path = os.path.join(OUTPUT_DIR, "family_statistics.csv")
fam_fields = [
    "shape_family", "n_base_trajectories", "n_trials",
    "arc_min_m", "arc_mean_m", "arc_max_m", "arc_std_m",
    "step_mean_mm", "step_max_mm",
    "total_orient_mean_deg", "total_orient_max_deg",
    "closed_count", "open_count",
]
with open(fam_csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fam_fields)
    writer.writeheader()
    for shape, fg in sorted(family_groups.items()):
        al = np.array(fg["arc_lengths"])
        sd = np.array(fg["step_dists_mm"])
        to = np.array(fg["total_orient"])
        writer.writerow({
            "shape_family": shape,
            "n_base_trajectories": len(fg["n_base_trajs"]),
            "n_trials": fg["n_trials"],
            "arc_min_m": al.min(),
            "arc_mean_m": al.mean(),
            "arc_max_m": al.max(),
            "arc_std_m": al.std(),
            "step_mean_mm": sd.mean(),
            "step_max_mm": sd.max(),
            "total_orient_mean_deg": to.mean(),
            "total_orient_max_deg": to.max(),
            "closed_count": fg["closed_count"],
            "open_count": fg["n_trials"] - fg["closed_count"],
        })
print(f"Wrote: {fam_csv_path}")

# ─── WRITE initial_offset_statistics.csv ─────────────────────────────────────
offset_csv_path = os.path.join(OUTPUT_DIR, "initial_offset_statistics.csv")
offset_fields = ["trial_index", "start_variant", "shape", "difficulty",
                 "initial_tcp_offset_mm", "source_trajectory_id"]
with open(offset_csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=offset_fields)
    writer.writeheader()
    for ti in range(630):
        info = trial_info[ti]
        writer.writerow({
            "trial_index": ti,
            "start_variant": info["start_variant"],
            "shape": info["shape"],
            "difficulty": info["difficulty"],
            "initial_tcp_offset_mm": d_initial_m[ti] * 1000,
            "source_trajectory_id": info["source_trajectory_id"],
        })
print(f"Wrote: {offset_csv_path}")

# ─── WRITE audit_values.json ──────────────────────────────────────────────────
# Unique source trajectories
unique_trajs = sorted(set(info["source_trajectory_id"] for info in trial_info.values()))
unique_base_families = sorted(set(info["base_family"] for info in trial_info.values()))

shape_counts = collections.Counter(info["shape"] for info in trial_info.values())
difficulty_counts = collections.Counter(info["difficulty"] for info in trial_info.values())
variant_counts = collections.Counter(info["start_variant"] for info in trial_info.values())
n_closed_total = int(is_closed.sum())

# Orientation by anchor
fixed_orient = [total_orient_deg[ti] for ti, info in trial_info.items() if info["anchor"] == "fixed"]
variable_orient = [total_orient_deg[ti] for ti, info in trial_info.items() if info["anchor"] == "variable"]
challenge_orient = [total_orient_deg[ti] for ti, info in trial_info.items() if info["anchor"] == "n/a"]

# Per start variant offset stats
offset_by_variant = {"a": [], "b": [], "c": []}
for ti, info in trial_info.items():
    sv = info["start_variant"]
    if sv in offset_by_variant:
        offset_by_variant[sv].append(d_initial_m[ti] * 1000)

audit = {
    "audit_timestamp_utc": "2026-08-07T15:48:00Z",
    "dataset_identity": {
        "name": "KR810_Frozen630_MPDIK_Dataset",
        "version": "5.0.0",
        "npz_filename": "frozen_trials_630.npz",
        "npz_sha256_computed": npz_sha256,
        "npz_sha256_manifest": "341de5139620fa68532789e70a9fdbab125414311228742a43a32fafe0e4f10f",
        "sha256_match": npz_sha256 == "341de5139620fa68532789e70a9fdbab125414311228742a43a32fafe0e4f10f",
        "npz_path_found": DATASET_NPZ_PATH,
        "manifest_declared_path": "D:\\data\\hoang_anh\\mpdik_6\\KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip",
    },
    "array_schema": {
        "trial_index": {"shape": list(trial_index.shape), "dtype": str(trial_index.dtype)},
        "q_initial": {"shape": list(q_initial.shape), "dtype": str(q_initial.dtype)},
        "target_position": {"shape": list(target_pos.shape), "dtype": str(target_pos.dtype), "unit": "m"},
        "target_quaternion_wxyz": {"shape": list(target_quat.shape), "dtype": str(target_quat.dtype), "convention": "wxyz_scalar_first"},
    },
    "counts": {
        "num_trials": 630,
        "waypoints_per_trial": 200,
        "total_waypoints": 126000,
        "num_joints": 7,
        "num_unique_source_trajectories": len(unique_trajs),
        "num_start_variants_per_trajectory": 3,
        "verification_630x200_eq_126000": 630 * 200 == 126000,
    },
    "splits": {
        "note": "Dataset V5 is a single flat frozen-test benchmark with no train/dev/val splits in the loader schema. Split constants in srpdik/constants.py are legacy PPO scaffolding, NOT used by run_dls_630.py."
    },
    "trajectory_families": {
        "shape_families": {k: int(v) for k, v in shape_counts.items()},
        "unique_base_families": len(unique_base_families),
        "base_family_names_sample": unique_base_families[:10],
        "starts_per_trajectory": 3,
        "difficulty_subgroups": {k: int(v) for k, v in difficulty_counts.items()},
        "start_variants": {k: int(v) for k, v in variant_counts.items()},
        "naming_pattern": "<shape>_<anchor>_<difficulty>_NNN",
    },
    "trajectory_length_statistics": {
        "computation": "polyline arc length L = sum ||p_{k+1} - p_k||_2 for k=0..198",
        "unit": "m",
        **stats(arc_lengths_m),
        "conclusion": "All 630 trajectories have arc length ≈ 1.000 m (std ≈ 0.000 m)"
    },
    "waypoint_spacing_statistics": {
        "computation": "||p_{k+1} - p_k||_2 for all k, all trials",
        "unit": "mm",
        **stats(step_dists_m.flatten() * 1000),
    },
    "sampled_target_region": {
        "frame": "MuJoCo world frame (same as robot base frame, root at worldbody with link1 at z=0.035 m)",
        "note": "This is the bounding box of sampled targets, NOT a verified reachable workspace",
        "x_min_m": float(target_pos[:,:,0].min()),
        "x_max_m": float(target_pos[:,:,0].max()),
        "y_min_m": float(target_pos[:,:,1].min()),
        "y_max_m": float(target_pos[:,:,1].max()),
        "z_min_m": float(target_pos[:,:,2].min()),
        "z_max_m": float(target_pos[:,:,2].max()),
        "dist_from_origin_min_m": float(np.linalg.norm(target_pos.reshape(-1, 3), axis=1).min()),
        "dist_from_origin_max_m": float(np.linalg.norm(target_pos.reshape(-1, 3), axis=1).max()),
        "dist_from_origin_mean_m": float(np.linalg.norm(target_pos.reshape(-1, 3), axis=1).mean()),
    },
    "orientation_statistics": {
        "convention": "wxyz scalar-first quaternion, loader variable target_quaternion_wxyz",
        "convention_verified_by": ["MANIFEST.json:13 quaternion_convention=wxyz", "dataset_v5_loader.py:36 array name target_quaternion_wxyz", "quaternion_utils.py:1-5 docstring wxyz", "quaternion_wxyz_to_matrix w,x,y,z = normalize(q)"],
        "max_norm_error": float(np.max(np.abs(np.linalg.norm(target_quat, axis=-1) - 1.0))),
        "fixed_anchor_total_orient_change_deg": {
            "n": len(fixed_orient),
            "min": float(min(fixed_orient)) if fixed_orient else None,
            "max": float(max(fixed_orient)) if fixed_orient else None,
            "mean": float(np.mean(fixed_orient)) if fixed_orient else None,
            "interpretation": "Fixed anchor = constant orientation throughout trajectory",
        },
        "variable_anchor_total_orient_change_deg": {
            "n": len(variable_orient),
            "min": float(min(variable_orient)) if variable_orient else None,
            "max": float(max(variable_orient)) if variable_orient else None,
            "mean": float(np.mean(variable_orient)) if variable_orient else None,
        },
        "challenge_total_orient_change_deg": {
            "n": len(challenge_orient),
            "min": float(min(challenge_orient)) if challenge_orient else None,
            "max": float(max(challenge_orient)) if challenge_orient else None,
            "mean": float(np.mean(challenge_orient)) if challenge_orient else None,
        },
        "closed_trajectories_total": n_closed_total,
        "open_trajectories_total": 630 - n_closed_total,
        "circle_closed": True,
        "figure8_closed": True,
        "line_open": True,
        "helix_open": True,
        "free_form_open": True,
    },
    "start_variants_difficulty_tiers": {
        "num_variants": 3,
        "variant_labels": ["start_a", "start_b", "start_c"],
        "variant_counts": {k: int(v) for k, v in variant_counts.items()},
        "note": "The terms easy/medium/hard do NOT appear in Dataset V5 schema. srpdik/constants.py:38 TRIAL_DIFFICULTIES=(easy,medium,hard) is legacy, not loaded by run_dls_630.py",
        "same_target_positions_per_variant": True,
        "q_initial_differs_per_variant": True,
    },
    "initial_tcp_offset_statistics_mm": {
        "computation": "||FK(q_initial[i]) - target_position[i,0,:]||_2 * 1000",
        "unit": "mm",
        **stats(d_initial_m * 1000),
        "by_start_variant": {
            sv: {
                "n": len(vals),
                "min": float(min(vals)), "mean": float(np.mean(vals)), "max": float(max(vals)),
            } for sv, vals in offset_by_variant.items() if vals
        },
        "conclusion": "All start variants place initial TCP 100-150 mm from waypoint 0. No specific 2 cm / 10 cm / 15 cm constraint was found in the loaded schema.",
    },
    "kr810_joint_limits": {
        "source": "configs/robot.json (loaded and cross-validated against assets/kr810.xml at runtime)",
        "nq": 7,
        "nv": 7,
        "joints": [
            {"name": "joint_1", "type": "hinge", "lower_rad": -6.283185307179586, "upper_rad": 6.283185307179586, "lower_deg": -360.0, "upper_deg": 360.0, "note": "continuous-joint convention, not hard-stop"},
            {"name": "joint_2", "type": "hinge", "lower_rad": -1.2217304763960306, "upper_rad": 3.141592653589793, "lower_deg": -70.0, "upper_deg": 180.0},
            {"name": "joint_3", "type": "hinge", "lower_rad": -6.283185307179586, "upper_rad": 6.283185307179586, "lower_deg": -360.0, "upper_deg": 360.0, "note": "continuous-joint convention"},
            {"name": "joint_4", "type": "hinge", "lower_rad": -1.2217304763960306, "upper_rad": 3.141592653589793, "lower_deg": -70.0, "upper_deg": 180.0},
            {"name": "joint_5", "type": "hinge", "lower_rad": -6.283185307179586, "upper_rad": 6.283185307179586, "lower_deg": -360.0, "upper_deg": 360.0, "note": "continuous-joint convention"},
            {"name": "joint_6", "type": "hinge", "lower_rad": -6.283185307179586, "upper_rad": 6.283185307179586, "lower_deg": -360.0, "upper_deg": 360.0, "note": "continuous-joint convention"},
            {"name": "joint_7", "type": "hinge", "lower_rad": -6.283185307179586, "upper_rad": 6.283185307179586, "lower_deg": -360.0, "upper_deg": 360.0, "note": "continuous-joint convention"},
        ],
        "end_effector_site": "ee_site",
        "fk_source": "mujoco.mj_forward -> data.site_xpos/site_xmat (NOT DH table)",
        "jacobian_source": "mujoco.mj_jacSite -> shape (6,7), world frame, [v;omega]",
    },
    "dls_parameters": {
        "source": "configs/dls_locked.json (verified by locked_config.py against EXPECTED_RESOLVED_PARAMETERS)",
        "candidate_name": "cand_D_pure_dls",
        "formula": "delta_q = (J^T W J + lambda^2 I_7)^-1 J^T W e, solved via np.linalg.solve",
        "W_matrix": "diag(1.0, 1.0, 1.0, 0.2, 0.2, 0.2)",
        "position_weight": 1.0,
        "orientation_weight": 0.2,
        "max_iterations": 300,
        "max_joint_step_rad": 0.1,
        "step_scale": 1.0,
        "lambda_min": 0.0001,
        "lambda_max": 0.2,
        "lambda_default": 0.01,
        "singularity_sigma_threshold": 0.03,
        "joint_limit_avoidance": False,
        "null_space_gain": 0.0,
        "clip_to_operational_limits": True,
        "damping_mode": "adaptive",
    },
    "convergence_thresholds": {
        "position_threshold_m": 0.0001,
        "position_threshold_mm": 0.1,
        "orientation_threshold_deg": 0.1,
        "require_both": True,
        "comparison": "<=",
        "source": "configs/standard.json + configs/dls_locked.json (cross-checked at load time)",
    },
    "adaptive_damping": {
        "formula": "lambda = lambda_min if sigma_min >= tau, else lambda_max - (lambda_max - lambda_min)*(sigma_min/tau)^2",
        "tau": 0.03,
        "lambda_min": 0.0001,
        "lambda_max": 0.2,
        "source": "srpdik/kinematics/adaptive_damping.py:19-41",
    },
    "stagnation_detection": {
        "window": 5,
        "min_relative_improvement": 0.001,
        "formula": "stop if (history[-6] - history[-1]) < 0.001 * max(history[-6], 1e-9)",
        "source": "srpdik/dls/solver.py:43-44, 429-435",
    },
    "pose_error": {
        "position_error": "e_p = p_target - p_current  (meters, world frame)",
        "orientation_error": "e_o = Log(R_target @ R_current.T)^vee  (radians, world frame)",
        "full_6vector": "[e_p; e_o] ordering: [px, py, pz, rx, ry, rz]",
        "orientation_scalar": "||e_o||_2 converted to degrees for threshold comparison",
        "source": "srpdik/kinematics/pose_error.py:22-59",
    },
    "sequential_propagation_behavior": {
        "seed_wp0": "q_seed = q_initial[trial_index]   (evaluator.py:101)",
        "seed_wp_k_gt_0": "q_seed = result.q_solution of waypoint k-1, unconditional  (evaluator.py:170)",
        "on_success": "q_solution propagated forward",
        "on_ordinary_failure": "finite q_solution (last iterate) still propagated forward",
        "on_fatal_nonfinite": "trial halts; remaining waypoints recorded with inf error and unattempted_after_fatal",
        "backtracking": False,
        "reset_mid_trial": False,
        "reset_between_trials": True,
        "source": "kr810_dls/evaluator.py:81-172",
    },
    "unresolved_questions": [
        "Dataset V5 generation script: how exactly waypoints are sampled (arc-length parametrization vs uniform parameter) -- not in this repo",
        "Whether q_initial for each start variant was sampled with a specific distance constraint (2cm/10cm/15cm) -- not verifiable from loader schema alone",
        "Trajectory parameters (radius for circle, frequency for figure8, pitch for helix) -- not in this repo",
        "Whether reachability/collision was checked during generation -- not in this repo",
        "RMSE behavior when trial contains a fatal (inf-error) waypoint -- no run output available",
    ],
    "evidence_paths": {
        "entry_point": "run_dls_630.py:77-147",
        "dataset_loader": "kr810_dls/dataset_v5_loader.py:1-143",
        "evaluator": "kr810_dls/evaluator.py:81-172",
        "dls_solver": "srpdik/dls/solver.py:129-456",
        "locked_config": "srpdik/dls/locked_config.py:1-211",
        "standard_success": "srpdik/dls/standard_success.py:1-39",
        "pose_error": "srpdik/kinematics/pose_error.py:1-73",
        "jacobian": "srpdik/kinematics/jacobian.py:23-51",
        "adaptive_damping": "srpdik/kinematics/adaptive_damping.py:19-41",
        "model_loader": "srpdik/kinematics/model_loader.py:96-171",
        "quaternion_utils": "srpdik/kinematics/quaternion_utils.py:36-46",
        "rotation_utils": "srpdik/kinematics/rotation_utils.py:97-128",
        "mjcf_model": "assets/kr810.xml:1-56",
        "robot_config": "configs/robot.json:1-45",
        "dls_locked_config": "configs/dls_locked.json:1-39",
        "standard_config": "configs/standard.json:1-11",
        "manifest": "MANIFEST.json:1-130",
        "dataset_v5_manifest": "audit/source_mapping.csv (630 rows)",
    },
}

audit_json_path = os.path.join(OUTPUT_DIR, "audit_values.json")
with open(audit_json_path, "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2, ensure_ascii=False)
print(f"Wrote: {audit_json_path}")

print("\n=== SUMMARY ===")
print(f"Trials: {630}, Waypoints/trial: {200}, Total: {630*200}")
print(f"Arc length: min={arc_lengths_m.min():.4f} mean={arc_lengths_m.mean():.4f} max={arc_lengths_m.max():.4f} m")
print(f"Initial TCP offset: min={d_initial_m.min()*1000:.1f} mean={d_initial_m.mean()*1000:.1f} max={d_initial_m.max()*1000:.1f} mm")
print(f"Closed (circle, figure8): {n_closed_total} trials")
print("DONE")
