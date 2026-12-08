"""End-to-end orchestration for one evaluation run.

Sequence: load artifact -> select checkpoint (refusing a normalizer mismatch) -> load policy +
normalizer together -> plan samples -> run every method as its own pass -> verify the validity
invariants -> aggregate metrics -> bootstrap -> gates -> write every output file -> render the
report.

The validity invariants are checked **before** anything is scored. If the zero-action identity
fails, the run still writes its output files (they are the evidence) but the verdict is
``MODEL_INVALID`` / status ``MODEL_OR_EVALUATOR_INVALID`` and no gain or regression is claimed.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

from srpdik.config import EnvConfig, load_env_config
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.evaluation.artifact import (
    ArtifactError,
    CheckpointSelection,
    TrainedArtifact,
    describe_policy_parameters,
    load_policy_and_normalizer,
    load_trained_artifact,
)
from srpdik.evaluation.benchmark import (
    resolve_batch_size,
    resolve_device,
    resolve_workers,
    run_benchmark,
)
from srpdik.evaluation.config import (
    METHOD_PURE_DLS,
    METHOD_TRAINED_DETERMINISTIC,
    METHOD_TRAINED_STOCHASTIC,
    METHOD_ZERO_ACTION,
    EvaluationProtocolConfig,
    KaggleEvaluationRuntime,
    assert_evaluation_split_allowed,
    load_evaluation_config,
    load_kaggle_runtime,
)
from srpdik.evaluation.engine import (
    PairedEvaluator,
    PolicyRunner,
    plan_samples,
    verify_paired_sample_identity,
    verify_zero_action_identity,
)
from srpdik.evaluation.engine import WAYPOINT_COLUMNS
from srpdik.evaluation.gates import (
    STATUS_MODEL_OR_EVALUATOR_INVALID,
    aggregate_verdict,
    evaluate_gates,
    gate_results_payload,
)
from srpdik.evaluation.metrics import (
    continuity_metrics,
    convergence_reason_counts,
    failure_streaks,
    grouped_summary,
    method_summary,
    paired_comparison,
    rescue_degradation,
    safety_summary,
    trajectory_results,
    waypoint_depth_summary,
)
from srpdik.evaluation.outputs import (
    WrittenOutputs,
    environment_manifest,
    export_artifacts_zip,
    verify_output_schema,
    write_csv,
    write_json,
    write_parquet,
)
from srpdik.evaluation.report import build_report, write_report
from srpdik.evaluation.statistics import bootstrap_confidence_intervals
from srpdik.evaluation.success import PARTITION_WARM_START
from srpdik.exceptions import SRPDIKError
from srpdik.kinematics.model_loader import load_model_context
from srpdik.utils.json_io import load_json


class EvaluationRefused(SRPDIKError):
    """Raised when a requested evaluation exceeds the local safety caps or violates the lockout."""


@dataclass
class EvaluationRequest:
    """Everything one run needs. Mirrors the CLI surface one-for-one."""

    artifact: Union[str, Path]
    dataset_root: Union[str, Path]
    output_root: Union[str, Path]
    split: str = "dev"
    protocol: str = "both"
    checkpoint: str = "auto"
    seed: Union[str, int, None] = "auto"
    device: str = "auto"
    dls_workers: Union[str, int] = "auto"
    policy_batch_size: Union[str, int] = "auto"
    deterministic: bool = True
    include_stochastic_diagnostic: bool = False
    trial_limit: Optional[int] = None
    trajectory_limit: Optional[int] = None
    trial_ids: Optional[Sequence[str]] = None
    run_benchmark: bool = False
    allow_long_evaluation: bool = False
    validation_authorized: bool = False
    run_id: Optional[str] = None
    env_config_name: str = "base.json"
    protocol_config_path: Optional[Union[str, Path]] = None
    runtime_config_path: Optional[Union[str, Path]] = None
    export_zip: Optional[Union[str, Path]] = None
    verbose: bool = False

    def as_dict(self) -> dict:
        return {
            "artifact": str(self.artifact),
            "dataset_root": str(self.dataset_root),
            "output_root": str(self.output_root),
            "split": self.split,
            "protocol": self.protocol,
            "checkpoint": self.checkpoint,
            "seed": self.seed,
            "device": self.device,
            "dls_workers": self.dls_workers,
            "policy_batch_size": self.policy_batch_size,
            "deterministic": self.deterministic,
            "include_stochastic_diagnostic": self.include_stochastic_diagnostic,
            "trial_limit": self.trial_limit,
            "trajectory_limit": self.trajectory_limit,
            "trial_ids": list(self.trial_ids) if self.trial_ids else None,
            "run_benchmark": self.run_benchmark,
            "allow_long_evaluation": self.allow_long_evaluation,
            "validation_authorized": self.validation_authorized,
            "run_id": self.run_id,
            "env_config_name": self.env_config_name,
        }


def make_run_id(artifact: Union[str, Path], protocol: str, seeds: Sequence[int]) -> str:
    """A readable, sortable, collision-resistant run id."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = Path(str(artifact)).stem[:48].replace(" ", "_")
    seed_text = "-".join(str(seed) for seed in seeds) if seeds else "noseed"
    return f"{stamp}_{stem}_{protocol}_seed{seed_text}"


def _assert_within_caps(
    *,
    runtime: KaggleEvaluationRuntime,
    num_protocols: int,
    num_trials: int,
    total_waypoints: int,
    allow_long: bool,
) -> None:
    if allow_long:
        return
    problems: List[str] = []
    if num_trials > runtime.max_local_trials:
        problems.append(
            f"{num_trials} trials exceeds the local cap of {runtime.max_local_trials}"
        )
    if total_waypoints > runtime.max_local_waypoints_total:
        problems.append(
            f"{total_waypoints} total waypoints exceeds the local cap of "
            f"{runtime.max_local_waypoints_total}"
        )
    if num_protocols > runtime.max_local_protocols:
        problems.append(
            f"{num_protocols} protocols exceeds the local cap of {runtime.max_local_protocols}"
        )
    if problems:
        raise EvaluationRefused(
            "refusing to start a long evaluation without --allow-long-evaluation: "
            + "; ".join(problems)
            + f". Caps are declared in {runtime.source_path}."
        )


def run_evaluation(
    request: EvaluationRequest,
    *,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Execute one full evaluation run and write every output file. Returns a summary dict."""
    started_wall = time.perf_counter()

    def say(message: str) -> None:
        if progress is not None:
            progress(message)
        elif request.verbose:
            print(message, flush=True)

    protocol_config = load_evaluation_config(request.protocol_config_path)
    runtime = load_kaggle_runtime(request.runtime_config_path)

    split = assert_evaluation_split_allowed(
        request.split, protocol_config, validation_authorized=request.validation_authorized
    )
    say(f"split resolved to {split!r}")

    protocols = protocol_config.executable_protocols(request.protocol)
    say(f"protocols: {[spec.name for spec in protocols]}")

    env_config: EnvConfig = load_env_config(request.env_config_name)
    model_context = load_model_context()
    dataset = DatasetV2(
        Path(request.dataset_root),
        split=split,
        training_mode=(split == protocol_config.split),
        validation_authorized=request.validation_authorized,
    )
    say(f"dataset: {dataset.summary()['num_trials']} trials, split {dataset.split!r}")

    artifact = load_trained_artifact(request.artifact)
    try:
        seeds = artifact.resolve_seeds(request.seed)
        if not seeds:
            raise ArtifactError("artifact contains no seeds to evaluate")
        say(f"artifact seeds: {seeds}")

        # ---- plan -------------------------------------------------------------------
        planned: Dict[str, List] = {}
        for spec in protocols:
            planned[spec.name] = plan_samples(
                dataset,
                spec,
                trial_limit=request.trial_limit,
                trajectory_limit=request.trajectory_limit,
                trial_ids=request.trial_ids,
            )
        num_trials = max((len(items) for items in planned.values()), default=0)
        total_waypoints = sum(
            sum(sample.horizon for sample in items) for items in planned.values()
        ) * len(seeds)
        _assert_within_caps(
            runtime=runtime,
            num_protocols=len(protocols),
            num_trials=num_trials,
            total_waypoints=total_waypoints,
            allow_long=request.allow_long_evaluation,
        )
        say(
            f"planned {num_trials} trial(s) per protocol, "
            f"{total_waypoints} candidate-arm waypoints per method"
        )

        run_id = request.run_id or make_run_id(request.artifact, request.protocol, seeds)
        run_dir = Path(request.output_root) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        device, device_note = resolve_device(request.device, runtime)
        workers, workers_note = resolve_workers(request.dls_workers, runtime)
        batch_size, batch_note = resolve_batch_size(
            request.policy_batch_size, runtime, num_trials
        )
        say(f"device: {device} ({device_note})")
        say(f"dls workers: {workers} ({workers_note})")
        say(f"policy batch size: {batch_size} ({batch_note})")

        try:
            import torch

            torch.set_num_threads(int(protocol_config.torch_num_threads))
        except ImportError:
            pass

        # ---- per-seed execution ------------------------------------------------------
        all_rows: List[dict] = []
        checkpoint_manifests: List[dict] = []
        normalization_manifests: Dict[str, dict] = {}
        policy_descriptions: Dict[str, dict] = {}
        engine_profiles: List[dict] = []
        policy_profiles: List[dict] = []
        benchmark_payload: Optional[dict] = None

        for seed in seeds:
            entry = artifact.seed(seed)
            selection: CheckpointSelection = artifact.select_checkpoint(
                seed=seed, requested=request.checkpoint
            )
            checkpoint_manifests.append(selection.as_dict())
            say(
                f"seed {seed}: checkpoint {selection.archive.name!r} "
                f"({selection.reason}), normalizer identity "
                f"{selection.normalizer_identity_ok}"
            )

            model, normalizer = load_policy_and_normalizer(
                selection,
                device=device,
                expected_dataset_fingerprint=None,
            )
            policy_descriptions[str(seed)] = describe_policy_parameters(model)
            normalization_manifests[str(seed)] = load_json(
                selection.normalization_dir / "normalization_manifest.json"
            )

            methods = [METHOD_PURE_DLS, METHOD_ZERO_ACTION, METHOD_TRAINED_DETERMINISTIC]
            if request.include_stochastic_diagnostic:
                methods.append(METHOD_TRAINED_STOCHASTIC)

            for spec in protocols:
                samples = planned[spec.name]
                if not samples:
                    continue
                if request.run_benchmark and benchmark_payload is None:
                    say("running benchmark probe")
                    benchmark_payload = run_benchmark(
                        dataset=dataset,
                        env_config=env_config,
                        protocol_config=protocol_config,
                        runtime=runtime,
                        samples=samples,
                        model=model,
                        normalizer=normalizer,
                        model_context=model_context,
                    )
                    chosen = benchmark_payload.get("chosen")
                    if chosen:
                        batch_size = int(chosen["policy_batch_size"])
                        workers = int(chosen["dls_workers"])
                        say(
                            f"benchmark chose device={chosen['device']} batch={batch_size} "
                            f"workers={workers}"
                        )

                evaluator = PairedEvaluator(
                    dataset,
                    env_config,
                    protocol_config,
                    model_context=model_context,
                    policy_batch_size=batch_size,
                    dls_workers=workers,
                )
                for method in methods:
                    runner = None
                    if method in (METHOD_TRAINED_DETERMINISTIC, METHOD_TRAINED_STOCHASTIC):
                        runner = PolicyRunner(
                            model,
                            normalizer,
                            deterministic=(method == METHOD_TRAINED_DETERMINISTIC)
                            and bool(request.deterministic),
                        )
                    say(f"seed {seed} / {spec.name}: running {method}")
                    rows = evaluator.run_method(
                        method,
                        samples,
                        seed=seed,
                        checkpoint=selection.archive.name,
                        policy=runner,
                    )
                    all_rows.extend(rows)
                    if runner is not None:
                        policy_profiles.append({"seed": seed, "method": method, **runner.profile()})
                engine_profiles.append({"seed": seed, "protocol": spec.name, **evaluator.profile()})

        if not all_rows:
            raise EvaluationRefused(
                "the evaluation produced no rows; check the trial/trajectory limits and the "
                "protocol definitions"
            )
        say(f"collected {len(all_rows)} waypoint rows")

        # ---- validity ---------------------------------------------------------------
        identity_report = verify_zero_action_identity(all_rows, protocol_config)
        paired_identity = verify_paired_sample_identity(all_rows)
        say(
            f"zero-action identity: {identity_report['identical']} "
            f"({identity_report['num_mismatches']} mismatches over "
            f"{identity_report['num_compared_waypoints']} waypoints)"
        )

        # ---- metrics ----------------------------------------------------------------
        summaries = method_summary(all_rows, protocol_config)
        comparisons = paired_comparison(all_rows, protocol_config)
        grouped = grouped_summary(all_rows, protocol_config)
        depth = waypoint_depth_summary(all_rows, protocol_config)
        trajectories = trajectory_results(all_rows, protocol_config)
        rescues = rescue_degradation(all_rows, protocol_config)
        streaks = failure_streaks(all_rows, protocol_config)
        continuity = continuity_metrics(all_rows, protocol_config)
        safety = safety_summary(all_rows, protocol_config)
        convergence = convergence_reason_counts(all_rows)
        bootstrap = bootstrap_confidence_intervals(all_rows, protocol_config)

        gate_entries = []
        for spec in protocols:
            for seed in seeds:
                if not any(
                    row["protocol"] == spec.name and int(row["seed"]) == seed for row in all_rows
                ):
                    continue
                gate_entries.append(
                    evaluate_gates(
                        config=protocol_config,
                        protocol=spec.name,
                        seed=seed,
                        method_summaries=summaries,
                        comparisons=comparisons,
                        bootstrap=bootstrap,
                        identity_report=identity_report,
                        partition=PARTITION_WARM_START,
                    )
                )
        status = (
            STATUS_MODEL_OR_EVALUATOR_INVALID
            if not identity_report.get("identical")
            else aggregate_verdict(gate_entries)
        )
        gate_payload = gate_results_payload(
            gate_entries,
            config=protocol_config,
            identity_report=identity_report,
            status=status,
        )
        say(f"verdict: {status}")

        # ---- outputs -----------------------------------------------------------------
        wall_clock = time.perf_counter() - started_wall
        performance = {
            "schema_version": "evaluation-performance-v1.0.0",
            "run_id": run_id,
            "wall_clock_s": wall_clock,
            "waypoint_rows": len(all_rows),
            "engine": engine_profiles[-1] if engine_profiles else {},
            "engine_per_pass": engine_profiles,
            "policy": policy_profiles[-1] if policy_profiles else {},
            "policy_per_pass": policy_profiles,
            "policy_descriptions": policy_descriptions,
            "paired_sample_identity": paired_identity,
            "resolution": {
                "device": device,
                "device_note": device_note,
                "dls_workers": workers,
                "dls_workers_note": workers_note,
                "policy_batch_size": batch_size,
                "policy_batch_size_note": batch_note,
            },
            "benchmark": benchmark_payload,
            "subset_note": (
                f"This run evaluated {num_trials} trial(s) per protocol"
                + (
                    f" (trial_limit={request.trial_limit}, "
                    f"trajectory_limit={request.trajectory_limit})"
                    if request.trial_limit or request.trajectory_limit
                    else ""
                )
                + ". A full development sweep is 210 trials."
            ),
        }

        environment = environment_manifest(
            device=device,
            dls_workers=workers,
            policy_batch_size=batch_size,
        )
        evaluation_config_payload = {
            "schema_version": "evaluation-run-config-v1.0.0",
            "run_id": run_id,
            "request": request.as_dict(),
            "resolved_split": split,
            "protocols": [spec.as_dict() for spec in protocols],
            "methods": [
                METHOD_PURE_DLS,
                METHOD_ZERO_ACTION,
                METHOD_TRAINED_DETERMINISTIC,
            ]
            + ([METHOD_TRAINED_STOCHASTIC] if request.include_stochastic_diagnostic else []),
            "protocol_config_hash": protocol_config.config_hash,
            "protocol_config_source": protocol_config.source_path,
            "protocol_config": protocol_config.as_dict(),
            "runtime_config_hash": runtime.config_hash,
            "runtime_config_source": runtime.source_path,
            "env_config": {
                "source_name": env_config.source_name,
                "component_hashes": dict(env_config.component_hashes),
                "success_tiers": env_config.success_tiers,
            },
            "dataset": dataset.summary(),
            "planned_samples": {
                name: [sample.as_dict() for sample in items] for name, items in planned.items()
            },
        }

        written: Dict[str, Path] = {}
        skipped: Dict[str, str] = {}

        written["artifact_manifest.json"] = write_json(
            run_dir / "artifact_manifest.json", artifact.manifest()
        )
        written["checkpoint_manifest.json"] = write_json(
            run_dir / "checkpoint_manifest.json",
            {
                "schema_version": "evaluation-checkpoint-manifest-v1.0.0",
                "selections": checkpoint_manifests,
                "policy_descriptions": policy_descriptions,
            },
        )
        written["normalization_manifest.json"] = write_json(
            run_dir / "normalization_manifest.json",
            {
                "schema_version": "evaluation-normalization-manifest-v1.0.0",
                "per_seed": normalization_manifests,
            },
        )
        written["evaluation_config.json"] = write_json(
            run_dir / "evaluation_config.json", evaluation_config_payload
        )
        written["environment_manifest.json"] = write_json(
            run_dir / "environment_manifest.json", environment
        )
        written["performance_profile.json"] = write_json(
            run_dir / "performance_profile.json", performance
        )
        written["waypoint_results.csv"] = write_csv(
            run_dir / "waypoint_results.csv", all_rows, WAYPOINT_COLUMNS
        )
        parquet_path, parquet_note = write_parquet(
            run_dir / "waypoint_results.parquet", all_rows, WAYPOINT_COLUMNS
        )
        if parquet_path is not None:
            written["waypoint_results.parquet"] = parquet_path
        else:
            skipped["waypoint_results.parquet"] = parquet_note

        for name, rows in (
            ("trajectory_results.csv", trajectories),
            ("method_summary.csv", summaries),
            ("grouped_summary.csv", grouped),
            ("waypoint_depth_summary.csv", depth),
            ("paired_comparison.csv", comparisons),
            ("rescue_degradation.csv", rescues),
            ("failure_streaks.csv", streaks),
            ("continuity_metrics.csv", continuity),
            ("safety_metrics.csv", safety),
            ("convergence_reason_counts.csv", convergence),
        ):
            written[name] = write_csv(run_dir / name, rows)

        written["bootstrap_confidence_intervals.json"] = write_json(
            run_dir / "bootstrap_confidence_intervals.json", bootstrap
        )
        written["gate_results.json"] = write_json(run_dir / "gate_results.json", gate_payload)

        output_summary = WrittenOutputs(run_dir=run_dir, written=written, skipped=skipped)
        report_text = build_report(
            run_id=run_id,
            config=protocol_config,
            artifact_manifest=artifact.manifest(),
            checkpoint_manifests=checkpoint_manifests,
            evaluation_config=evaluation_config_payload,
            environment=environment,
            performance=performance,
            method_summaries=summaries,
            comparisons=comparisons,
            depth_summaries=depth,
            grouped_summaries=grouped,
            bootstrap=bootstrap,
            gate_payload=gate_payload,
            identity_report=identity_report,
            output_summary=output_summary.as_dict(),
        )
        written["EVALUATION_REPORT.md"] = write_report(
            run_dir / "EVALUATION_REPORT.md", report_text
        )
        output_summary = WrittenOutputs(run_dir=run_dir, written=written, skipped=skipped)

        schema = verify_output_schema(run_dir)
        say(f"output schema ok: {schema['ok']}")

        export: Optional[dict] = None
        if request.export_zip:
            export = export_artifacts_zip([run_dir], request.export_zip)
            say(f"exported {export['zip_path']} ({export['member_count']} members)")

        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "status": status,
            "overall_verdict": gate_payload.get("overall_verdict"),
            "zero_action_identity": identity_report,
            "paired_sample_identity": paired_identity,
            "waypoint_rows": len(all_rows),
            "seeds": seeds,
            "protocols": [spec.name for spec in protocols],
            "checkpoints": [
                {"seed": item["seed"], "name": item["selected"]["name"], "reason": item["reason"]}
                for item in checkpoint_manifests
            ],
            "method_summary": summaries,
            "paired_comparison": comparisons,
            "gate_results": gate_payload,
            "outputs": output_summary.as_dict(),
            "schema_verification": schema,
            "performance": performance,
            "export": export,
            "artifact_warnings": artifact.warnings(),
            "wall_clock_s": wall_clock,
        }
    finally:
        artifact.close()
