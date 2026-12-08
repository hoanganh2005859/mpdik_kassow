"""Paths and shared constants. Every path is resolved relative to the kr810_sim root."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- sources (read-only) ---------------------------------------------------
ROBOT_XML = ROOT / "robot" / "kr810.xml"
ROBOT_CONFIG = ROOT / "methods" / "mpdik_v7" / "configs" / "robot.json"
STANDARD_CONFIG = ROOT / "methods" / "mpdik_v7" / "configs" / "standard.json"

BENCHMARK_NPZ = ROOT / "benchmark" / "frozen_trials_630.npz"
BENCHMARK_MANIFEST = ROOT / "benchmark" / "MANIFEST.json"

MPDIK_RESULTS = ROOT / "results" / "mpdik_v7"
MPDIK_JOINTS_NPZ = MPDIK_RESULTS / "trajectory_joint_solutions_630x200x7.npz"
MPDIK_WAYPOINT_CSV = MPDIK_RESULTS / "waypoint_results_126000.csv"
MPDIK_TRIAL_CSV = MPDIK_RESULTS / "trial_rmse_630.csv"
MPDIK_RUN_MANIFEST = MPDIK_RESULTS / "run_manifest.json"
MPDIK_OVERALL_SUMMARY = MPDIK_RESULTS / "overall_summary.json"

DLS_RESULTS = ROOT / "results" / "dls_v2"
DLS_JOINTS_NPZ = DLS_RESULTS / "trajectory_joint_solutions_630x200x7.npz"
DLS_WAYPOINT_CSV = DLS_RESULTS / "waypoint_results_126000.csv"
DLS_TRIAL_CSV = DLS_RESULTS / "trial_rmse_630.csv"
DLS_RUN_MANIFEST = DLS_RESULTS / "run_manifest.json"
DLS_OVERALL_SUMMARY = DLS_RESULTS / "overall_summary.json"

# The DLS package this app runs lives in methods/dls_v2_replay: a copy of the untouched
# methods/dls_v2 with the joint solutions kept in the output (see methods/REPLAY_PATCH.md).
DLS_PACKAGE = ROOT / "methods" / "dls_v2_replay"

# --- derived caches (written by this app, safe to delete) ------------------
CACHE_DIR = ROOT / "cache"
MPDIK_ERROR_CACHE = CACHE_DIR / "mpdik_v7_waypoint_errors.npz"
DLS_ERROR_CACHE = CACHE_DIR / "dls_v2_waypoint_errors.npz"

# --- benchmark constants (verified, see tools/verify_sources.py) -----------
N_TRIALS = 630
N_BASE_TRAJECTORIES = 210
WAYPOINTS_PER_TRIAL = 200
N_JOINTS = 7
VARIANTS_PER_TRAJECTORY = 3

# Success standard from configs/standard.json — both conditions required.
POSITION_THRESHOLD_MM = 0.1
ORIENTATION_THRESHOLD_DEG = 0.1

# Paper Table 4, both methods — the acceptance test for a reproduced run, never a value the
# app displays in place of a measured one.
PAPER_TABLE4 = {
    "dls": {
        "successful_waypoints": 122_909,
        "complete_trajectory_runs": 493,
        "overall_position_rmse_mm": 28.26,
        "overall_orientation_rmse_deg": 5.22,
    },
    "mpdik": {
        "successful_waypoints": 125_274,
        "complete_trajectory_runs": 579,
        "overall_position_rmse_mm": 2.01,
        "overall_orientation_rmse_deg": 0.33,
    },
}

# --- paper Table 1 ---------------------------------------------------------
FAMILIES = ("circle", "figure8", "helix", "line", "free_form", "challenge")

FAMILY_TOPOLOGY = {
    "circle": "closed",
    "figure8": "closed",
    "helix": "open",
    "line": "open",
    "free_form": "open",
    "challenge": "open",
}

FAMILY_BASE_TRAJECTORIES = {
    "circle": 24, "figure8": 24, "helix": 24, "line": 24, "free_form": 24, "challenge": 90,
}

FAMILY_TRIALS = {
    "circle": 72, "figure8": 72, "helix": 72, "line": 72, "free_form": 72, "challenge": 270,
}

FAMILY_COLOR = {
    "circle": (0.13, 0.45, 0.85),
    "figure8": (0.92, 0.50, 0.08),
    "helix": (0.13, 0.62, 0.32),
    "line": (0.80, 0.18, 0.28),
    "free_form": (0.52, 0.30, 0.82),
    "challenge": (0.33, 0.36, 0.45),
}

# The single-trial overlay follows the reference render: the commanded path is green, and the
# path the method actually reached is crimson so any deviation stands out against it.
TARGET_PATH_COLOR = (0.18, 0.69, 0.28)
ACTUAL_PATH_COLOR = (0.88, 0.16, 0.30)

# Both methods replay side by side, so each gets its own colour for the FK-reconstructed path.
# These are the colours the Compare tables use for the two methods.
METHOD_PATH_COLOR = {
    "dls": (0.88, 0.16, 0.30),
    "mpdik": (0.12, 0.47, 0.82),
}
# Half the distance between the two stations, in metres. The target envelope reaches 1.004 m from
# the base axis, so 1.30 m keeps the two clouds 0.6 m apart instead of overlapping.
STATION_OFFSET_Y = 1.30
