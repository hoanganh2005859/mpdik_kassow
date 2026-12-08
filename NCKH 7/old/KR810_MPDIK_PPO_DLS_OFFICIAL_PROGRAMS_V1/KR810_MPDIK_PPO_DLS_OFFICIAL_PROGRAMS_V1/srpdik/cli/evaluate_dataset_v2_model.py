"""Evaluate a trained SR-PPO-DLS artifact against pure warm-start DLS on Dataset v2.

Usage::

    python -m srpdik.cli.evaluate_dataset_v2_model \\
        --artifact <zip_or_directory> \\
        --dataset-root <dataset_root> \\
        --split dev \\
        --protocol both \\
        --checkpoint auto \\
        --seed auto \\
        --device auto \\
        --dls-workers auto \\
        --policy-batch-size auto \\
        --deterministic \\
        --output-root <output_root>

Artifact-agnostic: the same invocation evaluates an h1, h8, h32, h128 or h400 artifact, and
single- or multi-seed artifacts. Nothing about the command assumes the policy improves on DLS --
``PIPELINE_VALID_NO_GAIN`` and ``REGRESSION`` are ordinary, reportable outcomes.

Locked by default: only the ``development`` split runs. ``validation`` additionally requires
``--split validation --authorize-validation``, and ``frozen_test`` has no code path here at all --
it is refused by name before any path is built.

A full 210-trial ``full400`` sweep is long, so a bare local invocation is capped by
``configs/evaluation/kaggle_runtime.json`` and refuses to start without
``--allow-long-evaluation``. The Kaggle notebook always passes it.

Exit codes: ``0`` the run completed and every gate passed; ``2`` the run completed but the verdict
is not ``TARGET_GAIN_REACHED`` (including a valid no-gain or a regression -- the data is still
written); ``3`` refused before running; ``4`` a fatal error.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from srpdik.evaluation.config import (
    KNOWN_PROTOCOLS,
    PROTOCOL_BOTH,
    load_evaluation_config,
    load_kaggle_runtime,
)
from srpdik.evaluation.gates import VERDICT_TARGET_GAIN_REACHED
from srpdik.evaluation.runner import (
    EvaluationRefused,
    EvaluationRequest,
    run_evaluation,
)
from srpdik.exceptions import SRPDIKError

EXIT_OK = 0
EXIT_NOT_TARGET = 2
EXIT_REFUSED = 3
EXIT_ERROR = 4


def build_parser() -> argparse.ArgumentParser:
    """The CLI surface. Kept in one function so ``--help`` is testable without side effects."""
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.evaluate_dataset_v2_model",
        description=(
            "Evaluate a trained SR-PPO-DLS artifact against pure warm-start DLS on the Dataset v2 "
            "development split, on identical paired samples."
        ),
        epilog=(
            "Methods run: pure_dls (its own independent warm-start chain), "
            "zero_action_srppo_dls (must be bit-identical to pure_dls), and "
            "trained_srppo_dls_deterministic. Each keeps its own state; the trained chain is never "
            "seeded from a pure-DLS solution. Success is recomputed at 6 mm / 10 deg."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    required = parser.add_argument_group("inputs")
    required.add_argument(
        "--artifact",
        type=Path,
        required=True,
        help="Trained artifact: a Kaggle export ZIP or an already-unpacked directory.",
    )
    required.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Dataset v2 release root (the directory containing DATASET_MANIFEST.json).",
    )
    required.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory to create the run output folder under.",
    )

    protocol = parser.add_argument_group("protocol")
    protocol.add_argument(
        "--split",
        default="dev",
        help="Dataset split. Only 'dev'/'development' runs by default.",
    )
    protocol.add_argument(
        "--protocol",
        default=PROTOCOL_BOTH,
        choices=sorted(KNOWN_PROTOCOLS),
        help="h8_window (8-waypoint windows), full400 (whole trajectory), or both.",
    )
    protocol.add_argument(
        "--checkpoint",
        default="auto",
        help=(
            "'auto' for the documented priority order (stage-final checkpoint, then final_model, "
            "then best_model only if its normalizer matches), or an explicit archive name/path."
        ),
    )
    protocol.add_argument(
        "--seed",
        default="auto",
        help="'auto'/'all' for every seed in the artifact, or a comma-separated list.",
    )
    protocol.add_argument(
        "--trial-limit",
        type=int,
        default=None,
        help="Evaluate only the first N trials (sorted by trial id). For smoke runs.",
    )
    protocol.add_argument(
        "--trajectory-limit",
        type=int,
        default=None,
        help="Keep only the first N trajectories, with all their trials.",
    )
    protocol.add_argument(
        "--trial-id",
        action="append",
        dest="trial_ids",
        default=None,
        help="Evaluate exactly this trial id. Repeatable.",
    )

    execution = parser.add_argument_group("execution")
    execution.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cpu' or 'cuda'. A GPU is used only for the batched actor forward pass.",
    )
    execution.add_argument(
        "--dls-workers",
        default="auto",
        help="CPU worker threads for the DLS/FK/Jacobian path. 'auto' resolves from the CPU count.",
    )
    execution.add_argument(
        "--policy-batch-size",
        default="auto",
        help=(
            "Independent trials evaluated in lock-step so their actor forwards batch together. "
            "Waypoints within a trajectory are never batched."
        ),
    )
    deterministic = execution.add_mutually_exclusive_group()
    deterministic.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        default=True,
        help="Take the policy distribution mean (the official evaluation mode).",
    )
    deterministic.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="Sample actions instead. Diagnostic only; not a scoreable official run.",
    )
    execution.add_argument(
        "--include-stochastic-diagnostic",
        action="store_true",
        help="Additionally run the sampled-action arm as a diagnostic (never gated on).",
    )
    execution.add_argument(
        "--benchmark",
        dest="run_benchmark",
        action="store_true",
        help="Sweep device/batch/worker candidates first and adopt the fastest deterministic one.",
    )

    policy_group = parser.add_argument_group("safety and lockout")
    policy_group.add_argument(
        "--allow-long-evaluation",
        action="store_true",
        help=(
            "Permit a run larger than the local caps in configs/evaluation/kaggle_runtime.json. "
            "Required for a full 210-trial sweep."
        ),
    )
    policy_group.add_argument(
        "--authorize-validation",
        dest="validation_authorized",
        action="store_true",
        help=(
            "Explicitly authorize reading the validation split for a single confirmation run of an "
            "already-locked config. frozen_test is refused regardless."
        ),
    )

    output = parser.add_argument_group("output")
    output.add_argument("--run-id", default=None, help="Override the generated run id.")
    output.add_argument(
        "--export-zip",
        type=Path,
        default=None,
        help="Also bundle the run directory into this ZIP.",
    )
    output.add_argument(
        "--env-config",
        dest="env_config_name",
        default="base.json",
        help="Environment config under configs/ that defines the locked DLS/action/safety stack.",
    )
    output.add_argument(
        "--protocol-config",
        type=Path,
        default=None,
        help="Override configs/evaluation/dataset_v2_dev_locked.json.",
    )
    output.add_argument(
        "--runtime-config",
        type=Path,
        default=None,
        help="Override configs/evaluation/kaggle_runtime.json.",
    )
    output.add_argument("--verbose", action="store_true", help="Print progress as the run proceeds.")
    output.add_argument(
        "--print-config",
        action="store_true",
        help="Print the resolved locked protocol and exit without evaluating anything.",
    )

    return parser


def _print_config() -> int:
    config = load_evaluation_config()
    runtime = load_kaggle_runtime()
    print(f"protocol config : {config.source_path}")
    print(f"  hash          : {config.config_hash}")
    print(f"  split         : {config.split} (allowed: {list(config.allowed_splits)})")
    print(
        f"  success tier  : position <= {config.position_tolerance_m * 1000:.1f} mm AND "
        f"orientation <= {config.orientation_tolerance_deg:.1f} deg (recomputed)"
    )
    print(
        f"  partitions    : initialization={list(config.initialization_waypoints)}, "
        f"warm_start={list(config.warm_start_waypoints)}, "
        f"headline={config.headline_partition}"
    )
    print(f"  waypoint bins : {[bucket.as_dict() for bucket in config.waypoint_bins]}")
    print(f"  protocols     : {sorted(config.protocols)}")
    print(f"  candidate     : {config.candidate_method}")
    print(f"  reference     : {config.reference_method}")
    print(
        f"  bootstrap     : unit={config.bootstrap_resample_unit}, "
        f"resamples={config.bootstrap_num_resamples}, seed={config.bootstrap_seed}, "
        f"level={config.bootstrap_confidence_level}"
    )
    print(f"runtime config  : {runtime.source_path}")
    print(f"  hash          : {runtime.config_hash}")
    print(f"  local caps    : trials<={runtime.max_local_trials}, "
          f"waypoints<={runtime.max_local_waypoints_total}, "
          f"protocols<={runtime.max_local_protocols}")
    print(f"  benchmark grid: devices={list(runtime.benchmark_devices)}, "
          f"batches={list(runtime.benchmark_policy_batch_sizes)}, "
          f"workers={list(runtime.benchmark_dls_worker_counts)}")
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.print_config:
        return _print_config()

    request = EvaluationRequest(
        artifact=args.artifact,
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        split=args.split,
        protocol=args.protocol,
        checkpoint=args.checkpoint,
        seed=args.seed,
        device=args.device,
        dls_workers=args.dls_workers,
        policy_batch_size=args.policy_batch_size,
        deterministic=bool(args.deterministic),
        include_stochastic_diagnostic=bool(args.include_stochastic_diagnostic),
        trial_limit=args.trial_limit,
        trajectory_limit=args.trajectory_limit,
        trial_ids=args.trial_ids,
        run_benchmark=bool(args.run_benchmark),
        allow_long_evaluation=bool(args.allow_long_evaluation),
        validation_authorized=bool(args.validation_authorized),
        run_id=args.run_id,
        env_config_name=args.env_config_name,
        protocol_config_path=args.protocol_config,
        runtime_config_path=args.runtime_config,
        export_zip=args.export_zip,
        verbose=bool(args.verbose),
    )

    try:
        summary = run_evaluation(request)
    except EvaluationRefused as exc:
        print(f"[REFUSED] {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except SRPDIKError as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR

    print()
    print(f"run id         : {summary['run_id']}")
    print(f"run dir        : {summary['run_dir']}")
    print(f"seeds          : {summary['seeds']}")
    print(f"protocols      : {summary['protocols']}")
    print(f"checkpoints    : {summary['checkpoints']}")
    print(f"waypoint rows  : {summary['waypoint_rows']}")
    identity = summary["zero_action_identity"]
    print(
        f"zero-action    : identical={identity['identical']} "
        f"mismatches={identity['num_mismatches']}/{identity['num_compared_waypoints']}"
    )
    print(f"paired samples : ok={summary['paired_sample_identity']['ok']}")
    print(f"VERDICT        : {summary['status']}")
    for entry in summary["gate_results"].get("per_unit", []):
        print(
            f"  {entry['protocol']} seed {entry['seed']}: {entry['verdict']} -- "
            f"{entry['rationale']}"
        )
    print(f"outputs        : complete={summary['outputs']['complete']}")
    if summary["outputs"]["missing_required"]:
        print(f"  MISSING      : {summary['outputs']['missing_required']}", file=sys.stderr)
    for name, note in sorted(summary["outputs"]["skipped"].items()):
        print(f"  skipped {name}: {note}")
    if summary.get("export"):
        print(f"export         : {summary['export']['zip_path']}")
    for warning in summary.get("artifact_warnings", []):
        print(f"[artifact] {warning}")

    if not summary["schema_verification"]["ok"]:
        print(
            f"[ERROR] output schema verification failed: "
            f"{summary['schema_verification']['problems']}",
            file=sys.stderr,
        )
        return EXIT_ERROR
    return EXIT_OK if summary["status"] == VERDICT_TARGET_GAIN_REACHED else EXIT_NOT_TARGET


if __name__ == "__main__":
    raise SystemExit(main())
