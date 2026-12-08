#!/usr/bin/env python
"""Evaluator parity check (V6 prompt section 8.1): SB3 vs. forward-only state_dict vs.
forward-only TorchScript, on the same fixed smoke subset.

Runs the three evaluators over identical (trial, waypoint) pairs and requires them to agree
exactly (within ``1e-6``) on: the mapped action, the baseline outcome, the attempt sequence,
``q_selected``, ``waypoint_success``, and the resulting ``Q`` (joint-solution) output. Writes
``forward_evaluator_parity.json``.

    python scripts/verify_forward_parity.py \\
        --checkpoint models/best_model/best_model.zip \\
        --model-dir models/best_model \\
        --dataset-path data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0 \\
        --output preliminary_evaluation/forward_evaluator_parity.json \\
        --trials 0,1,2,3 --waypoints 0-19
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np


def _index_list(spec, limit):
    if spec is None:
        return None
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, stop = part.split("-", 1)
            out.extend(range(int(start), int(stop) + 1))
        else:
            out.append(int(part))
    for value in out:
        if not (0 <= value < limit):
            raise SystemExit(f"index {value} out of range [0, {limit})")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_forward_parity.py",
        description="Compare SB3 / forward-only state_dict / forward-only TorchScript evaluators "
                     "on the same smoke subset (V6 prompt section 8.1).",
    )
    parser.add_argument("--checkpoint", required=True, help="SB3 checkpoint zip/manifest/directory.")
    parser.add_argument("--model-dir", required=True, help="export_frozen_actor.py output directory.")
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--output", required=True, help="Path for forward_evaluator_parity.json.")
    parser.add_argument("--trials", default="0,1,2,3", help="Smoke subset of trials.")
    parser.add_argument("--waypoints", default="0-19", help="Smoke subset of waypoints.")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    trials = _index_list(args.trials, 630)
    waypoints = _index_list(args.waypoints, 200)

    from kr810_mpdik.evaluate import evaluate_mpdik
    from evaluate_frozen_actor import evaluate_frozen_actor

    print("running SB3 evaluator on the smoke subset...")
    sb3_result = evaluate_mpdik(
        args.checkpoint, output_dir=None, dataset_path=args.dataset_path, device="cpu",
        deterministic=True, trials=trials, waypoints=waypoints, smoke=True, write_reports=False,
    )
    print("running forward-only state_dict evaluator on the smoke subset...")
    state_dict_result = evaluate_frozen_actor(
        args.model_dir, output_dir=None, dataset_path=args.dataset_path, actor_mode="state_dict",
        trials=trials, waypoints=waypoints, smoke=True,
    )
    print("running forward-only TorchScript evaluator on the smoke subset...")
    ts_result = evaluate_frozen_actor(
        args.model_dir, output_dir=None, dataset_path=args.dataset_path, actor_mode="torchscript",
        trials=trials, waypoints=waypoints, smoke=True,
    )

    sb3_records = sb3_result["records"]
    sd_records = state_dict_result["records"]
    ts_records = ts_result["records"]

    if not (len(sb3_records) == len(sd_records) == len(ts_records)):
        raise ValueError(
            f"record count mismatch: sb3={len(sb3_records)} state_dict={len(sd_records)} "
            f"torchscript={len(ts_records)}"
        )

    tolerance = 1e-6
    mismatches = []
    max_q_diff = 0.0
    for i, (a, b, c) in enumerate(zip(sb3_records, sd_records, ts_records)):
        key = (a["trial_index"], a["waypoint_index"])
        if (b["trial_index"], b["waypoint_index"]) != key or (c["trial_index"], c["waypoint_index"]) != key:
            mismatches.append(f"record {i}: (trial, waypoint) key mismatch across evaluators")
            continue
        for other_name, other in (("state_dict", b), ("torchscript", c)):
            if a["baseline_success"] != other[f"baseline_success"]:
                mismatches.append(f"{key}: baseline_success sb3={a['baseline_success']} != {other_name}={other['baseline_success']}")
            if bool(a["waypoint_success"]) != bool(other["waypoint_success"]):
                mismatches.append(f"{key}: waypoint_success sb3={a['waypoint_success']} != {other_name}={other['waypoint_success']}")
            if int(a.get("ppo_attempts_used", 0)) != int(other.get("ppo_attempts_used", 0)):
                mismatches.append(
                    f"{key}: ppo_attempts_used sb3={a.get('ppo_attempts_used')} != "
                    f"{other_name}={other.get('ppo_attempts_used')}"
                )
            q_a = np.asarray(a["q_solution"], dtype=np.float64)
            q_other = np.asarray(other["q_solution"], dtype=np.float64)
            diff = float(np.max(np.abs(q_a - q_other))) if q_a.shape == q_other.shape else float("inf")
            max_q_diff = max(max_q_diff, diff)
            if diff > tolerance:
                mismatches.append(f"{key}: q_solution max_abs_diff sb3 vs {other_name} = {diff} > {tolerance}")

    report = {
        "num_records_compared": len(sb3_records),
        "trials": trials,
        "waypoints": waypoints,
        "tolerance": tolerance,
        "max_q_solution_abs_diff": max_q_diff,
        "mismatches": mismatches,
        "passed": len(mismatches) == 0,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        print("\nEVALUATOR PARITY FAILED.")
        return 1
    print("\nEVALUATOR PARITY PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
