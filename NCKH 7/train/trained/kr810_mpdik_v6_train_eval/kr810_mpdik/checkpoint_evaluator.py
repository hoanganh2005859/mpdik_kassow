"""Evaluate every checkpoint of a training run with the full MPDIK-V6 method.

"Every checkpoint" means all periodic ``checkpoints/checkpoint_*_steps.zip`` plus
``models/final_model.zip``. Each one is run through the same pipeline the final evaluation uses:

    DLS baseline (always)  +  PPO rescue (only on baseline failure)  +  the resolved Dataset V5

with ``deterministic=True``. Nothing here ranks by training reward, and nothing here evaluates a
subset when it is selecting the best model -- the default is the whole 630 x 200 task set.

The dataset, the MuJoCo model context and the DLS config are loaded once and shared across all
checkpoints, so the comparison is guaranteed to be run against identical inputs.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from srpdik.dls.locked_config import load_locked_dls_config
from srpdik.exceptions import CheckpointError
from srpdik.kinematics.model_loader import load_model_context
from srpdik.mpdik_config import MPDIKFullConfig, load_mpdik_full_config

from kr810_mpdik.checkpoint import list_checkpoints
from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
from kr810_mpdik.dataset_v5_loader import load_dataset_v5
from kr810_mpdik.evaluate import evaluate_mpdik
from kr810_mpdik.reporting import utc_now
from kr810_mpdik.smoke_guard import assert_subset_requires_smoke, evaluation_scope_fields


def discover_checkpoints(training_output: Union[str, Path]) -> List[Path]:
    """Every evaluable model of a training run, oldest first, ``final_model.zip`` last."""
    root = Path(training_output)
    found = list_checkpoints(root / "models", root / "checkpoints")
    if not found:
        raise CheckpointError(
            "no checkpoints found to evaluate.\n"
            f"  training output : {root}\n"
            f"  looked in       : {root / 'checkpoints'} (checkpoint_*_steps.zip)\n"
            f"                    {root / 'models'} (final_model.zip)\n"
            "  cause           : the training run wrote no checkpoint and no final model."
        )
    return found


def evaluate_all_checkpoints(
    training_output: Union[str, Path],
    *,
    dataset_path: Optional[Union[str, Path]] = None,
    config: Optional[MPDIKFullConfig] = None,
    device: str = "cpu",
    trials: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[int]] = None,
    reports_dir: Optional[Union[str, Path]] = None,
    write_per_checkpoint_reports: bool = True,
    smoke: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate every checkpoint of ``training_output``. Returns metrics for each."""
    assert_subset_requires_smoke(trials, waypoints, smoke=smoke)
    scope_fields = evaluation_scope_fields(trials, waypoints, smoke=smoke)

    config = config if config is not None else load_mpdik_full_config()
    config.assert_standard_consistency()

    dataset = load_dataset_v5(resolve_dataset_path(dataset_path))
    model_context = load_model_context()
    load_locked_dls_config()  # fail closed before any evaluation starts

    root = Path(training_output)
    checkpoints = discover_checkpoints(root)
    reports_root = Path(reports_dir) if reports_dir is not None else root / "checkpoint_evaluations"

    evaluations: List[Dict[str, Any]] = []
    for index, checkpoint in enumerate(checkpoints, start=1):
        if verbose:
            print(f"[evaluate {index}/{len(checkpoints)}] {checkpoint.name}", flush=True)
        output_dir = reports_root / checkpoint.stem if write_per_checkpoint_reports else None
        result = evaluate_mpdik(
            checkpoint,
            output_dir=output_dir,
            dataset=dataset,
            config=config,
            device=device,
            deterministic=True,
            trials=trials,
            waypoints=waypoints,
            smoke=smoke,
            write_reports=write_per_checkpoint_reports,
            model_context=model_context,
        )
        metrics = dict(result["metrics"])
        metrics["reports"] = dict(result["reports"])
        evaluations.append(metrics)
        if verbose:
            print(
                f"    complete trajectories {metrics['complete_trajectory_runs']}"
                f"/{metrics['trials_evaluated']}"
                f"  successful waypoints {metrics['successful_waypoints']}"
                f"/{metrics['waypoints_evaluated']}",
                flush=True,
            )

    return {
        "package": "kr810_mpdik_v6",
        "package_version": "6.0.0",
        "training_output": str(root),
        "checkpoints_evaluated": len(evaluations),
        "checkpoint_paths": [str(p) for p in checkpoints],
        "deterministic": True,
        "evaluation_runs_full_mpdik": True,
        "smoke": bool(smoke),
        **scope_fields,
        "trials_evaluated_per_checkpoint": (
            len(list(trials)) if trials is not None else int(config.environment.num_trials)
        ),
        "waypoints_evaluated_per_trial": (
            len(list(waypoints)) if waypoints is not None else int(
                config.environment.waypoints_per_trial
            )
        ),
        **dataset.as_dict(),
        "evaluations": evaluations,
        "generated_utc": utc_now(),
    }
