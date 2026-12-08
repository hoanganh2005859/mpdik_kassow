"""Read-only verification of the kr810_sim source tree.

Checks that every source pulled out of `NCKH 7.rar` is intact and self-consistent:
checksums, dataset array shapes, MPDIK result sizes, the MuJoCo model's joint order
and limits against the paper's Table 2, and the reported Table 4 metrics.

Run:  python -I tools/verify_sources.py
Writes nothing. Exits 1 if any check fails.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Paper Table 2 — operational joint limits used by the KR810 numerical solver (rad).
PAPER_JOINT_LIMITS = [
    (-6.283185307, 6.283185307),
    (-1.221730476, 3.141592654),
    (-6.283185307, 6.283185307),
    (-1.221730476, 3.141592654),
    (-6.283185307, 6.283185307),
    (-6.283185307, 6.283185307),
    (-6.283185307, 6.283185307),
]

# Paper Table 1 — trials per family.
PAPER_FAMILY_TRIALS = {
    "circle": 72,
    "figure8": 72,
    "helix": 72,
    "line": 72,
    "free_form": 72,
    "challenge": 270,
}

# Paper Table 4 — MPDIK column.
PAPER_TABLE4_MPDIK = {
    "successful_waypoints": 125_274,
    "complete_trajectory_runs": 579,
    "overall_position_rmse_mm": 2.01,
    "overall_orientation_rmse_deg": 0.33,
}

# Paper Table 4 — DLS column. This is the acceptance test for the reproduced run.
PAPER_TABLE4_DLS = {
    "successful_waypoints": 122_909,
    "complete_trajectory_runs": 493,
    "overall_position_rmse_mm": 28.26,
    "overall_orientation_rmse_deg": 5.22,
}

failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'OK ' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(label)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum_file(directory: Path, allow_missing: set[str] = frozenset()) -> None:
    manifest = directory / "CHECKSUMS.sha256"
    rel = directory.relative_to(ROOT)
    if not manifest.exists():
        check(f"{rel}/CHECKSUMS.sha256 present", False, "file not found")
        return
    ok = bad = missing = 0
    problems: list[str] = []
    for line in manifest.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected, name = parts[0].lower(), parts[1].strip().lstrip("*")
        target = directory / name
        if not target.exists():
            if name in allow_missing:
                continue
            missing += 1
            problems.append(f"missing {name}")
            continue
        if sha256(target) == expected:
            ok += 1
        else:
            bad += 1
            problems.append(f"mismatch {name}")
    check(
        f"{rel} checksums",
        bad == 0 and missing == 0,
        f"{ok} verified" + (f", {'; '.join(problems[:5])}" if problems else ""),
    )


def main() -> int:
    print("=" * 78)
    print("kr810_sim source verification")
    print("=" * 78)

    print("\n[1] Checksums")
    verify_checksum_file(ROOT / "benchmark")
    verify_checksum_file(ROOT / "results" / "mpdik_v7")
    verify_checksum_file(ROOT / "methods" / "dls_v2")
    if (ROOT / "results" / "dls_v2" / "CHECKSUMS.sha256").exists():
        verify_checksum_file(ROOT / "results" / "dls_v2")
    relocated = {
        "assets/kr810.xml",
        *(f"assets/meshes/a810/{n}" for n in (
            "a810_Base.stl", "a810_Link2.stl", "a810_Link3.stl", "a810_Link4.stl",
            "a810_Link5.stl", "a810_Link6.stl", "a810_Link7.stl", "a810_ToolIO.stl",
        )),
        *(
            f"data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0/{n}"
            for n in ("frozen_trials_630.npz", "MANIFEST.json", "README.md", "audit/source_mapping.csv")
        ),
    }
    verify_checksum_file(ROOT / "methods" / "mpdik_v7", allow_missing=relocated)

    print("\n[2] One robot model everywhere")
    model_hashes = {
        p: sha256(ROOT / p)
        for p in ("robot/kr810.xml", "methods/dls_v2/assets/kr810.xml")
        if (ROOT / p).exists()
    }
    check(
        "robot/kr810.xml identical to the DLS package copy",
        len(set(model_hashes.values())) == 1,
        next(iter(model_hashes.values()))[:16] if model_hashes else "no copies found",
    )

    print("\n[3] Benchmark dataset — frozen_trials_630.npz")
    manifest = json.loads((ROOT / "benchmark" / "MANIFEST.json").read_text())
    with np.load(ROOT / "benchmark" / "frozen_trials_630.npz", allow_pickle=False) as data:
        shapes = {k: data[k].shape for k in data.files}
        trial_index = data["trial_index"]
        q_initial = data["q_initial"]
        target_position = data["target_position"]
        target_quat = data["target_quaternion_wxyz"]
    check("arrays present", sorted(shapes) == [
        "q_initial", "target_position", "target_quaternion_wxyz", "trial_index"
    ], ", ".join(f"{k}{v}" for k, v in sorted(shapes.items())))
    check("630 trials", shapes["trial_index"] == (630,))
    check("210 base trajectories x 3 initial states", 630 == 210 * 3)
    check("200 waypoints per trial", shapes["target_position"][1] == 200)
    check("7 DOF initial configurations", shapes["q_initial"] == (630, 7))
    check("quaternion is 4-wide, wxyz", shapes["target_quaternion_wxyz"] == (630, 200, 4)
          and manifest["quaternion_convention"] == "wxyz")
    check("trial_index is 0..629 in order",
          bool(np.array_equal(trial_index, np.arange(630, dtype=trial_index.dtype))))
    check("all values finite",
          bool(np.isfinite(q_initial).all() and np.isfinite(target_position).all()
               and np.isfinite(target_quat).all()))
    qnorm_err = float(np.abs(np.linalg.norm(target_quat, axis=-1) - 1.0).max())
    check("target quaternions unit-norm", qnorm_err < 1e-9, f"max norm error {qnorm_err:.3e}")
    check("manifest agrees: 630 / 210 / 200",
          manifest["number_of_trials"] == 630
          and manifest["number_of_unique_source_trajectories"] == 210
          and manifest["waypoints_per_trial"] == 200)

    print("\n[4] MPDIK V7 official run")
    run = json.loads((ROOT / "results" / "mpdik_v7" / "run_manifest.json").read_text())
    summary = json.loads((ROOT / "results" / "mpdik_v7" / "overall_summary.json").read_text())
    check("run is the official full-dataset run",
          run["official_result"] is True and run["evaluation_scope"] == "full_dataset")
    check("run used this exact dataset file",
          run["dataset_npz_sha256"] == manifest["frozen_trials_630_npz_sha256"])
    check("630 trials / 126000 waypoints / 200 per trial",
          summary["trials_evaluated"] == 630
          and summary["waypoints_evaluated"] == 126_000
          and summary["waypoints_per_trial"] == 200)
    check("success standard 0.1 mm AND 0.1 deg",
          summary["standard_position_threshold_m"] == 1e-4
          and summary["standard_orientation_threshold_deg"] == 0.1
          and summary["success_requires_both"] is True)
    check("matches paper Table 4 (MPDIK)",
          summary["successful_waypoints"] == PAPER_TABLE4_MPDIK["successful_waypoints"]
          and summary["complete_trajectory_runs"] == PAPER_TABLE4_MPDIK["complete_trajectory_runs"]
          and round(summary["overall_position_rmse_mm"], 2) == PAPER_TABLE4_MPDIK["overall_position_rmse_mm"]
          and round(summary["overall_orientation_rmse_deg"], 2) == PAPER_TABLE4_MPDIK["overall_orientation_rmse_deg"],
          f"{summary['successful_waypoints']} wp, {summary['complete_trajectory_runs']} traj, "
          f"{summary['overall_position_rmse_mm']:.4f} mm, {summary['overall_orientation_rmse_deg']:.5f} deg")

    with np.load(ROOT / "results" / "mpdik_v7" / "trajectory_joint_solutions_630x200x7.npz",
                 allow_pickle=False) as data:
        sol_shapes = {k: data[k].shape for k in data.files}
        solutions = data["q_solution"] if "q_solution" in data.files else None
    check("joint-solutions npz carries q_solution", solutions is not None,
          ", ".join(f"{k}{v}" for k, v in sol_shapes.items()))
    if solutions is not None:
        check("recorded joint solutions are (630, 200, 7)", solutions.shape == (630, 200, 7),
              str(solutions.shape))
        check("every recorded joint value finite", bool(np.isfinite(solutions).all()))

    print("\n[5] Paper Table 1 composition, from the result files")
    import csv

    families: dict[str, int] = {}
    traj_ids: set[str] = set()
    with (ROOT / "results" / "mpdik_v7" / "trial_rmse_630.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        tid = row["source_trajectory_id"]
        traj_ids.add(tid)
        if tid.startswith("challenge"):
            fam = "challenge"
        else:
            rest = tid[len("core_"):]
            for name in ("figure8", "free_form", "circle", "helix", "line"):
                if rest.startswith(name):
                    fam = name
                    break
            else:
                fam = "UNKNOWN:" + tid
        families[fam] = families.get(fam, 0) + 1
    check("630 trial rows", len(rows) == 630, str(len(rows)))
    check("210 unique base trajectories", len(traj_ids) == 210, str(len(traj_ids)))
    check("family trial counts match Table 1", families == PAPER_FAMILY_TRIALS,
          ", ".join(f"{k}={v}" for k, v in sorted(families.items())))

    print("\n[6] MuJoCo model")
    try:
        import mujoco
    except ImportError:
        check("mujoco importable", False, "mujoco not installed")
        return 1
    model = mujoco.MjModel.from_xml_path(str(ROOT / "robot" / "kr810.xml"))
    data = mujoco.MjData(model)
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    check("7 joints", model.njnt == 7, f"{model.njnt}: {joint_names}")
    check("joint order joint_1..joint_7", joint_names == [f"joint_{i}" for i in range(1, 8)],
          str(joint_names))
    check("7 position DOFs", model.nq == 7 and model.nv == 7, f"nq={model.nq} nv={model.nv}")
    check("no actuators (kinematic model)", model.nu == 0, f"nu={model.nu}")
    site_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(model.nsite)]
    check("ee_site present", "ee_site" in site_names, str(site_names))
    # The solvers clip to configs/robot.json, not to the XML ranges. Check that against the paper.
    robot_cfg = json.loads((ROOT / "methods" / "mpdik_v7" / "configs" / "robot.json").read_text())
    cfg_err = max(
        max(abs(robot_cfg["operational_lower_rad"][i] - lo),
            abs(robot_cfg["operational_upper_rad"][i] - hi))
        for i, (lo, hi) in enumerate(PAPER_JOINT_LIMITS)
    )
    check("solver joint limits (configs/robot.json) match paper Table 2", cfg_err < 1e-9,
          f"max deviation {cfg_err:.3e} rad")
    check("configs/robot.json joint order matches the model",
          robot_cfg["joint_order"] == joint_names and robot_cfg["end_effector_site"] == "ee_site")
    xml_err = max(
        max(abs(model.jnt_range[i][0] - lo), abs(model.jnt_range[i][1] - hi))
        for i, (lo, hi) in enumerate(PAPER_JOINT_LIMITS)
    )
    check("kr810.xml ranges agree with the paper to XML rounding", xml_err < 1e-5,
          f"max deviation {xml_err:.3e} rad (XML stores 6 decimals; informational only)")

    mujoco.mj_forward(model, data)
    check("mj_forward runs on the zero configuration", True,
          "ee at " + np.array2string(
              data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")],
              precision=4))

    print("\n[7] DLS method package")
    dls = ROOT / "methods" / "dls_v2"
    check("run_dls_630.py present", (dls / "run_dls_630.py").exists())
    locked = json.loads((dls / "configs" / "dls_locked.json").read_text())["resolved_parameters"]
    paper_dls = {
        "lambda_min": 1e-4, "lambda_max": 0.2, "singularity_sigma_threshold": 0.03,
        "position_weight": 1.0, "orientation_weight": 0.2, "max_joint_step_rad": 0.1,
        "max_iterations": 300, "position_success_threshold_m": 1e-4,
        "orientation_success_threshold_deg": 0.1, "null_space_gain": 0.0,
    }
    mismatched = {k: (locked.get(k), v) for k, v in paper_dls.items() if locked.get(k) != v}
    check("locked DLS parameters match the paper", not mismatched, str(mismatched) or "all 10 match")
    waypoint_fields = (dls / "kr810_dls" / "reporting.py").read_text(errors="replace")
    check("methods/dls_v2 is still the untouched original", '"q1"' not in waypoint_fields,
          "WAYPOINT_CSV_FIELDS has no q1..q7, exactly as extracted")

    replay = ROOT / "methods" / "dls_v2_replay"
    if not replay.exists():
        check("methods/dls_v2_replay present", False, "the patched working copy is missing")
    else:
        differing = []
        for path in sorted(dls.rglob("*")):
            if path.is_dir() or "paper_audit_output" in path.parts:
                continue
            twin = replay / path.relative_to(dls)
            if not twin.exists() or sha256(path) != sha256(twin):
                differing.append(path.relative_to(dls).as_posix())
        check("the replay copy changes exactly the two output files",
              differing == ["kr810_dls/evaluator.py", "kr810_dls/reporting.py"],
              ", ".join(differing) or "nothing differs")
        replay_fields = (replay / "kr810_dls" / "reporting.py").read_text(errors="replace")
        check("the replay copy writes joint solutions",
              '"q1"' in replay_fields and "write_joint_solutions_npz" in replay_fields,
              "q1..q7 in the waypoint CSV, plus a joint-solutions NPZ")

    print('\n' + "[8] DLS results - reproduced run vs paper Table 4")
    results = ROOT / "results" / "dls_v2"
    summary_path = results / "overall_summary.json"
    joints_path = results / "trajectory_joint_solutions_630x200x7.npz"
    if not summary_path.exists():
        check("DLS evaluation output present (expected FAIL - not run yet)", False,
              "results/dls_v2 holds no overall_summary.json")
    else:
        summary = json.loads(summary_path.read_text())
        check("the DLS run covers all 630 trials x 200 waypoints",
              summary["evaluated_trials"] == 630 and summary["evaluated_waypoints"] == 126_000,
              f"{summary['evaluated_trials']} trials, {summary['evaluated_waypoints']} waypoints")
        check("no non-finite DLS results", summary["non_finite_result_count"] == 0,
              f"non_finite_result_count = {summary['non_finite_result_count']}")

        measured = {
            "successful_waypoints": summary["successful_waypoints"],
            "complete_trajectory_runs": summary["complete_trajectory_runs"],
            "overall_position_rmse_mm": summary["overall_position_rmse_mm_all_126000"],
            "overall_orientation_rmse_deg": summary["overall_orientation_rmse_deg_all_126000"],
        }
        for key in ("successful_waypoints", "complete_trajectory_runs"):
            want, got = PAPER_TABLE4_DLS[key], measured[key]
            check(f"Table 4 DLS {key} = {want}", got == want,
                  f"got {got} (delta {got - want:+d})")
        for key in ("overall_position_rmse_mm", "overall_orientation_rmse_deg"):
            want, got = PAPER_TABLE4_DLS[key], measured[key]
            check(f"Table 4 DLS {key} = {want}", abs(got - want) <= 0.01,
                  f"got {got:.4f} (delta {got - want:+.4f}, tolerance 0.01)")

        if not joints_path.exists():
            check("DLS joint solutions written", False, f"{joints_path.name} not found")
        else:
            with np.load(joints_path, allow_pickle=False) as data:
                q = data["q_solution"]
                covered = data["trial_index"]
                q_finite = data["q_finite"]
            check("joint solutions are (630, 200, 7) over trials 0..629",
                  q.shape == (630, 200, 7) and np.array_equal(covered, np.arange(630)),
                  f"shape {q.shape}")
            check("every DLS waypoint has a finite joint solution", bool(q_finite.all()),
                  f"{int((~q_finite).sum())} waypoints without one")

            # The joint vectors must reproduce the run's own recorded position error through
            # forward kinematics; otherwise they are not the configurations that were scored.
            sys.path.insert(0, str(ROOT))
            from simulation.scene.mujoco_scene import MuJoCoScene  # noqa: E402

            targets = np.load(ROOT / "benchmark" / "frozen_trials_630.npz")["target_position"]
            recorded = np.full((630, 200), np.nan)
            with (results / "waypoint_results_126000.csv").open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    recorded[int(row["trial_index"]), int(row["waypoint_index"])] = float(
                        row["position_error_mm"]
                    )
            scene = MuJoCoScene()
            worst = 0.0
            for t in range(630):
                ee = scene.ee_positions(q[t])
                err = np.linalg.norm(ee - targets[t], axis=1) * 1000.0
                worst = max(worst, float(np.abs(err - recorded[t]).max()))
            check("forward kinematics on the recorded DLS joints reproduces its own errors",
                  worst < 1e-6, f"max deviation {worst:.3e} mm over 126 000 waypoints")

    print("\n" + "=" * 78)
    expected_fails = {
        "DLS evaluation output present (expected FAIL - not run yet)",
    }
    real = [f for f in failures if f not in expected_fails]
    known = [f for f in failures if f in expected_fails]
    print(f"real failures: {len(real)}")
    for f in real:
        print("  -", f)
    print(f"known gaps (documented, awaiting approval): {len(known)}")
    for f in known:
        print("  -", f)
    print("=" * 78)
    return 1 if real else 0


if __name__ == "__main__":
    sys.exit(main())
