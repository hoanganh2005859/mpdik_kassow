"""Pick the best checkpoint and publish it as ``models/best_model.zip``.

The procedure, in order:

1. evaluate every periodic checkpoint and ``final_model.zip`` with the full MPDIK method on the
   resolved Dataset V5 (``kr810_mpdik.checkpoint_evaluator``, ``deterministic=True``);
2. rank them under the locked policy -- most trials completed 200/200 first
   (``kr810_mpdik.ranking``);
3. copy the winning checkpoint **byte for byte** to ``models/best_model.zip`` and verify that
   ``SHA-256(best_model.zip) == SHA-256(winning checkpoint)``;
4. write ``models/best_model.manifest.json``: the winner's own checkpoint manifest, re-pointed
   at the copy, plus a ``selection`` block recording the evidence and the ranking policy.

The copy is ``shutil.copyfile`` of the original artifact -- the model is never re-saved,
re-serialized or re-trained on the way to ``best_model.zip``, so the published model is bit-wise
the model that was evaluated.
"""

import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from srpdik.exceptions import CheckpointError
from srpdik.mpdik_config import MPDIKFullConfig, load_mpdik_full_config
from srpdik.utils.checksum import sha256_file

from kr810_mpdik.checkpoint import MPDIKCheckpointManifest, manifest_path_for
from kr810_mpdik.checkpoint_evaluator import evaluate_all_checkpoints
from kr810_mpdik.ranking import (
    RANKING_POLICY_VERSION,
    decisive_criterion,
    rank_checkpoints,
    ranking_policy,
)
from kr810_mpdik.reporting import (
    utc_now,
    write_checkpoint_ranking_reports,
    write_json,
)
from kr810_mpdik.smoke_guard import (
    assert_subset_requires_smoke,
    evaluation_scope_fields,
    is_official_scope,
)

SELECTION_METRIC_KEYS = (
    "complete_trajectory_runs",
    "failed_trajectory_runs",
    "trajectory_completion_percentage",
    "successful_waypoints",
    "failed_waypoints",
    "waypoint_success_percentage",
    "baseline_successful_waypoints",
    "failed_waypoints_exposed_to_ppo",
    "ppo_rescued_waypoints",
    "ppo_unresolved_waypoints",
    "rescue_rate",
    "mean_attempts_per_failed_waypoint",
    "median_attempts_per_failed_waypoint",
    "p95_attempts_per_failed_waypoint",
    "mean_attempt_to_success",
    "median_attempt_to_success",
    "p95_attempt_to_success",
    "non_finite_attempt_count",
    "non_finite_result_count",
    "overall_position_rmse_mm",
    "overall_orientation_rmse_deg",
    "mean_dls_iterations",
    "median_dls_iterations",
    "p95_dls_iterations",
    "maximum_dls_iterations",
    "mean_dls_solve_time_ms",
    "p95_dls_solve_time_ms",
    "trials_evaluated",
    "waypoints_evaluated",
    "evaluation_runtime_seconds",
)


def copy_best_model_byte_identical(source_zip: Union[str, Path], target_zip: Union[str, Path]) -> Dict[str, Any]:
    """Copy the winning checkpoint verbatim and prove the copy is byte-identical."""
    source = Path(source_zip)
    target = Path(target_zip)
    if not source.is_file():
        raise CheckpointError(f"winning checkpoint not found: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)

    source_sha = sha256_file(source)
    target_sha = sha256_file(target)
    source_size = source.stat().st_size
    target_size = target.stat().st_size
    if source_sha != target_sha or source_size != target_size:
        raise CheckpointError(
            "best_model.zip is not byte-identical to the winning checkpoint:\n"
            f"  source        : {source}\n"
            f"  source sha256 : {source_sha}\n"
            f"  source bytes  : {source_size}\n"
            f"  target        : {target}\n"
            f"  target sha256 : {target_sha}\n"
            f"  target bytes  : {target_size}"
        )
    return {
        "source_checkpoint_path": str(source),
        "source_checkpoint_sha256": source_sha,
        "best_model_path": str(target),
        "best_model_sha256": target_sha,
        "bytes": int(target_size),
        "byte_identical": True,
    }


def select_best_mpdik(
    training_output: Union[str, Path],
    *,
    dataset_path: Optional[Union[str, Path]] = None,
    config: Optional[MPDIKFullConfig] = None,
    device: str = "cpu",
    trials: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[int]] = None,
    smoke: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate all checkpoints, rank them, and publish the winner.

    Only a full-dataset, non-smoke run (``smoke=False`` and no ``trials``/``waypoints`` subset) is
    "official": only that run is published to ``models/best_model.zip`` /
    ``models/best_model.manifest.json`` / ``official_best_model.json``, and only that run is
    eligible for best-model selection (V6 prompt sections 4.3, 9.1, 9.3). Any smoke or subset run
    is published to ``models/smoke_model/`` instead -- it never creates or overwrites the official
    files, however good its ranking looks on the subset.
    """
    assert_subset_requires_smoke(trials, waypoints, smoke=smoke)
    official = is_official_scope(trials, waypoints, smoke=smoke)
    scope_fields = evaluation_scope_fields(trials, waypoints, smoke=smoke)

    config = config if config is not None else load_mpdik_full_config()
    root = Path(training_output)
    models_dir = root / "models"

    payload = evaluate_all_checkpoints(
        root,
        dataset_path=dataset_path,
        config=config,
        device=device,
        trials=trials,
        waypoints=waypoints,
        smoke=smoke,
        verbose=verbose,
    )
    evaluations = payload["evaluations"]
    if not evaluations:
        raise CheckpointError(f"no checkpoint produced an evaluation under {root}")

    ranked = rank_checkpoints(evaluations)
    winner = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None

    if official:
        published_name = "best_model"
        published_dir = models_dir
        selection_dir = root / "model_selection"
    else:
        published_name = "smoke_model"
        published_dir = models_dir / "smoke_model"
        selection_dir = root / "smoke_model_selection"

    published_zip_path = published_dir / f"{published_name}.zip"
    copy_record = copy_best_model_byte_identical(winner["checkpoint_path"], published_zip_path)

    source_manifest_path = manifest_path_for(Path(winner["checkpoint_path"]))
    source_manifest = MPDIKCheckpointManifest.load(source_manifest_path)

    selection = {
        "selected_utc": utc_now(),
        "ranking_policy_version": RANKING_POLICY_VERSION,
        "ranking_policy": ranking_policy(),
        "source_checkpoint_name": winner["checkpoint_name"],
        "source_checkpoint_path": winner["checkpoint_path"],
        "source_checkpoint_manifest_path": str(source_manifest_path),
        "source_checkpoint_sha256": copy_record["source_checkpoint_sha256"],
        "published_model_path": copy_record["best_model_path"],
        "published_model_sha256": copy_record["best_model_sha256"],
        "byte_identical_to_source_checkpoint": True,
        "timestep": int(winner.get("timestep", 0)),
        "candidates_evaluated": len(evaluations),
        "candidate_ranking": [
            {
                "rank": position,
                "checkpoint_name": candidate.get("checkpoint_name", ""),
                "checkpoint_sha256": candidate.get("checkpoint_sha256", ""),
                "timestep": candidate.get("timestep", 0),
                **{key: candidate.get(key) for key in SELECTION_METRIC_KEYS},
            }
            for position, candidate in enumerate(ranked, start=1)
        ],
        "decisive_criterion": (
            decisive_criterion(winner, runner_up) if runner_up is not None else "only_candidate"
        ),
        "winning_metrics": {key: winner.get(key) for key in SELECTION_METRIC_KEYS},
        "dataset_npz_path": payload.get("dataset_npz_path", ""),
        "dataset_npz_sha256": payload.get("dataset_npz_sha256", ""),
        "evaluation_deterministic": True,
        "evaluation_trials": payload.get("trials_evaluated_per_checkpoint"),
        "evaluation_waypoints_per_trial": payload.get("waypoints_evaluated_per_trial"),
        "smoke": bool(smoke),
        **scope_fields,
    }
    if official:
        # Back-compat aliases: callers written against the pre-guard API (best_model_path /
        # best_model_sha256 always present) keep working for an official selection.
        selection["best_model_path"] = copy_record["best_model_path"]
        selection["best_model_sha256"] = copy_record["best_model_sha256"]

    published_manifest = MPDIKCheckpointManifest.from_dict(source_manifest.as_dict())
    published_manifest.kind = published_name
    published_manifest.checkpoint_path = copy_record["best_model_path"]
    published_manifest.model_filename = f"{published_name}.zip"
    published_manifest.model_sha256 = copy_record["best_model_sha256"]
    published_manifest.selection = selection
    published_manifest.notes = list(source_manifest.notes) + [
        f"selected from {winner['checkpoint_name']} by the V5 ranking policy "
        f"({RANKING_POLICY_VERSION}); the file is a byte-identical copy of that checkpoint",
        "smoke selection -- not a research result, not eligible for best-model selection"
        if not official
        else "full model selection -- official result",
    ]
    published_manifest_path = published_dir / f"{published_name}.manifest.json"
    published_manifest.save(published_manifest_path)

    ranking_payload = {
        **{k: v for k, v in payload.items() if k != "evaluations"},
        "ranking_policy": ranking_policy(),
        **scope_fields,
        "ranked_checkpoints": [
            {k: v for k, v in candidate.items() if k != "reports"} for candidate in ranked
        ],
        "winner": {
            "checkpoint_name": winner["checkpoint_name"],
            "checkpoint_path": winner["checkpoint_path"],
            "checkpoint_sha256": copy_record["source_checkpoint_sha256"],
            "published_model_path": copy_record["best_model_path"],
            "published_model_sha256": copy_record["best_model_sha256"],
            "timestep": winner.get("timestep", 0),
            **{key: winner.get(key) for key in SELECTION_METRIC_KEYS},
        },
    }
    report_paths = write_checkpoint_ranking_reports(
        selection_dir, [dict(c) for c in ranked], payload=ranking_payload
    )
    report_paths["selection_summary.json"] = str(
        write_json(selection_dir / "selection_summary.json", selection)
    )

    if official:
        official_marker_path = root / "official_best_model.json"
        write_json(
            official_marker_path,
            {
                "package": "kr810_mpdik_v6",
                "official_result": True,
                "eligible_for_best_model_selection": True,
                "evaluation_scope": "full_dataset",
                "best_model_path": copy_record["best_model_path"],
                "best_model_sha256": copy_record["best_model_sha256"],
                "best_model_manifest_path": str(published_manifest_path),
                "source_checkpoint_path": winner["checkpoint_path"],
                "source_checkpoint_sha256": copy_record["source_checkpoint_sha256"],
                "selected_utc": selection["selected_utc"],
                "ranking_policy_version": RANKING_POLICY_VERSION,
                "candidates_evaluated": len(evaluations),
                "decisive_criterion": selection["decisive_criterion"],
            },
        )
        report_paths["official_best_model.json"] = str(official_marker_path)

    result = {
        "scope": "official" if official else "smoke",
        "official_result": bool(official),
        "eligible_for_best_model_selection": bool(official),
        "published_model_path": copy_record["best_model_path"],
        "published_model_sha256": copy_record["best_model_sha256"],
        "published_model_manifest_path": str(published_manifest_path),
        "source_checkpoint_path": winner["checkpoint_path"],
        "source_checkpoint_sha256": copy_record["source_checkpoint_sha256"],
        "byte_identical": True,
        "selection": selection,
        "ranked": [{k: v for k, v in c.items() if k != "reports"} for c in ranked],
        "reports": report_paths,
        "winning_metrics": {key: winner.get(key) for key in SELECTION_METRIC_KEYS},
    }
    if official:
        result["best_model_path"] = copy_record["best_model_path"]
        result["best_model_sha256"] = copy_record["best_model_sha256"]
        result["best_model_manifest_path"] = str(published_manifest_path)
    else:
        result["smoke_model_path"] = copy_record["best_model_path"]
        result["smoke_model_sha256"] = copy_record["best_model_sha256"]
        result["smoke_model_manifest_path"] = str(published_manifest_path)
    return result
