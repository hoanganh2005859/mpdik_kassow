"""Multi-seed curriculum training orchestration -- Session 4A, built for Kaggle.

The curriculum mechanism itself (stage-local budgets, gates, checkpoint/resume,
``restore_best_checkpoint`` rollback) already lives in :class:`srpdik.training.trainer.Trainer`
and :class:`srpdik.training.curriculum.Curriculum` -- nothing about running a full 1/8/32/128/400
ladder needed to be reinvented here. What this module adds is the *multi-seed* layer on top:

- one independent output directory per seed (own model, own optimizer state, own normalization,
  own curriculum state, own RNG stream -- nothing shared);
- truncating the locked ``kaggle_curriculum.json`` ladder to ``--max-stage`` before a run is
  assembled, which is what makes "h400 only after h128 passes" true by construction: h400 is
  simply not a stage in the curriculum unless the caller raises ``max_stage`` to 400, and even
  then a failed h128 gate means the curriculum never reaches it (``Curriculum`` never advances
  past a failed stage);
- a uniform ``budget_scale`` multiplier over every stage's timestep/interval numbers, so the same
  locked config can run a 1%-scale local dry-run and a 100%-scale Kaggle run without hand-editing
  budgets in two places;
- ``run_state.json`` / ``resume_manifest.json`` / ``latest_checkpoint.json`` per seed, so a
  Kaggle session that gets killed mid-run leaves behind exactly what the next session needs to
  resume without guessing;
- a local-compute safety gate (:func:`assert_local_training_budget_safe`) that refuses to run
  anything beyond dry-run scale unless the caller passes ``allow_long_training=True`` -- the
  Kaggle runner script passes it explicitly; a bare local invocation does not.

Every PPO action here is still exactly the one-action-per-waypoint contract: one residual
proposal, one safety decision, one full locked DLS solve, nothing mocked and nothing skipped.
"""

import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from srpdik.constants import OBSERVATION_DIM, OBSERVATION_SCHEMA_VERSION
from srpdik.exceptions import SRPDIKError, TrainingConfigError
from srpdik.paths import config_path
from srpdik.training.checkpoint import normalization_manifest_hash
from srpdik.training.config import CURRICULUM_HORIZONS, load_training_config
from srpdik.utils.json_io import dump_json, load_json

RUN_STATE_SCHEMA_VERSION = "run-state-v1.0.0"

#: Same three numbers as configs/kaggle_runtime.json -> local_safety_caps, read from there so the
#: notebook control panel and this module can never silently drift apart.
_DEFAULT_RUNTIME_CONFIG = "kaggle_runtime.json"


def _local_safety_caps() -> Dict[str, int]:
    raw = load_json(config_path(_DEFAULT_RUNTIME_CONFIG))
    caps = raw["local_safety_caps"]
    return {
        "max_local_timesteps": int(caps["max_local_timesteps"]),
        "max_local_seeds": int(caps["max_local_seeds"]),
        "max_local_horizon": int(caps["max_local_horizon"]),
    }


def assert_local_training_budget_safe(
    *,
    total_timesteps: int,
    num_seeds: int,
    max_horizon: int,
    allow_long_training: bool,
) -> None:
    """Refuse an accidental long/local training invocation.

    ``allow_long_training=True`` is the explicit, deliberate opt-in a Kaggle runner passes; a bare
    local command does not, so it is capped at :func:`_local_safety_caps` (128 timesteps, 1 seed,
    horizon 8 by default) -- exactly the dry-run envelope this project's local environment may
    run. Raises :class:`SRPDIKError` fail-closed; never silently downgrades the request.
    """
    if allow_long_training:
        return
    caps = _local_safety_caps()
    problems: List[str] = []
    if total_timesteps > caps["max_local_timesteps"]:
        problems.append(
            f"total_timesteps {total_timesteps} > local cap {caps['max_local_timesteps']}"
        )
    if num_seeds > caps["max_local_seeds"]:
        problems.append(f"num_seeds {num_seeds} > local cap {caps['max_local_seeds']}")
    if max_horizon > caps["max_local_horizon"]:
        problems.append(f"max_horizon {max_horizon} > local cap {caps['max_local_horizon']}")
    if problems:
        raise SRPDIKError(
            "refusing a local long-training invocation (pass allow_long_training=True on Kaggle "
            "or another environment meant for full-scale training):\n  - " + "\n  - ".join(problems)
        )


def seed_output_dir(output_root: Union[str, Path], seed: int) -> Path:
    return Path(output_root) / f"seed_{int(seed)}"


def truncate_and_scale_curriculum(
    curriculum_raw: dict, *, max_stage: int, budget_scale: float
) -> List[dict]:
    """Filter ``kaggle_curriculum.json``'s stages to ``horizon <= max_stage`` and scale budgets.

    This is the entire mechanism behind "h400 only runs when the caller raises MAX_STAGE": at
    ``max_stage=128`` (the default) h400 is simply absent from the resulting curriculum, so
    ``Curriculum.finished`` becomes true after h128 regardless of whether it passed.
    """
    if max_stage not in CURRICULUM_HORIZONS:
        raise TrainingConfigError(
            f"max_stage must be one of {list(CURRICULUM_HORIZONS)}, got {max_stage}"
        )
    if not (budget_scale > 0):
        raise TrainingConfigError(f"budget_scale must be > 0, got {budget_scale}")

    stages = curriculum_raw.get("stages")
    if not isinstance(stages, list) or not stages:
        raise TrainingConfigError("curriculum has no 'stages' list to truncate")

    filtered = [dict(stage) for stage in stages if int(stage["horizon"]) <= int(max_stage)]
    if not filtered:
        raise TrainingConfigError(
            f"no curriculum stage has horizon <= {max_stage} (available: "
            f"{[s['horizon'] for s in stages]})"
        )

    scaled: List[dict] = []
    for stage in filtered:
        stage = dict(stage)
        stage["timestep_budget"] = max(
            1, int(round(int(stage["timestep_budget"]) * budget_scale))
        )
        stage["evaluation_interval_steps"] = max(
            1, int(round(int(stage["evaluation_interval_steps"]) * budget_scale))
        )
        stage["checkpoint_interval_steps"] = max(
            1, int(round(int(stage["checkpoint_interval_steps"]) * budget_scale))
        )
        scaled.append(stage)
    return scaled


def build_seed_run_config_payload(
    locked_config_path: Union[str, Path],
    curriculum_path: Union[str, Path],
    *,
    seed: int,
    max_stage: int,
    budget_scale: float,
) -> dict:
    """The locked config with an inline, truncated, budget-scaled curriculum and this seed.

    ``curriculum_config`` (a file reference) is replaced by an inline ``curriculum`` block so that
    the resolved payload is fully self-contained -- exactly the same "resolved config is the
    authoritative record" principle ``Trainer._write_static_artifacts`` already applies.
    """
    payload = copy.deepcopy(load_json(locked_config_path))
    curriculum_raw = copy.deepcopy(load_json(curriculum_path))
    scaled_stages = truncate_and_scale_curriculum(
        curriculum_raw, max_stage=max_stage, budget_scale=budget_scale
    )

    payload.pop("curriculum_config", None)
    payload["curriculum"] = {"stages": scaled_stages}
    payload["run"] = dict(payload["run"])
    payload["run"]["seed"] = int(seed)
    payload["run"]["total_timesteps"] = sum(s["timestep_budget"] for s in scaled_stages)
    payload["_note"] = (
        f"{payload.get('_note', '')} "
        f"[srpdik.training.multiseed: seed={seed}, max_stage={max_stage}, "
        f"budget_scale={budget_scale}, resolved_from={Path(locked_config_path).name}+"
        f"{Path(curriculum_path).name}]"
    ).strip()
    return payload


def resolved_budget_summary(
    curriculum_path: Union[str, Path], *, max_stage: int, budget_scale: float
) -> Dict[str, object]:
    """What a run will actually spend -- printed before any training starts (section 24)."""
    curriculum_raw = load_json(curriculum_path)
    scaled_stages = truncate_and_scale_curriculum(
        curriculum_raw, max_stage=max_stage, budget_scale=budget_scale
    )
    return {
        "max_stage": int(max_stage),
        "budget_scale": float(budget_scale),
        "stage_ids": [s["stage_id"] for s in scaled_stages],
        "stage_budgets": {s["stage_id"]: s["timestep_budget"] for s in scaled_stages},
        "total_timesteps": sum(s["timestep_budget"] for s in scaled_stages),
    }


def write_run_state(
    output_dir: Union[str, Path],
    *,
    trainer,
    config,
    seed: int,
    max_stage: int,
    budget_scale: float,
    result,
) -> Path:
    """``run_state.json`` + ``resume_manifest.json`` + ``latest_checkpoint.json`` for one seed."""
    output_dir = Path(output_dir)
    directories = trainer.directories
    latest = directories.latest_checkpoint()
    if latest is None and directories.final_model_path.is_file():
        latest = directories.final_model_path
    latest_manifest = None
    if latest is not None:
        candidate = Path(latest).with_suffix("").with_suffix(".manifest.json")
        if candidate.is_file():
            latest_manifest = candidate

    norm_hash = (
        normalization_manifest_hash(directories.normalization)
        if trainer.normalizer is not None
        else ""
    )

    run_state = {
        "schema_version": RUN_STATE_SCHEMA_VERSION,
        "seed": int(seed),
        "max_stage": int(max_stage),
        "budget_scale": float(budget_scale),
        "config_hash": config.config_hash,
        "curriculum_hash": config.curriculum.config_hash,
        "dataset_fingerprint": getattr(trainer, "_dataset_fingerprint", ""),
        "dataset_version": getattr(trainer, "_dataset_version", ""),
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "observation_dim": OBSERVATION_DIM,
        "normalization_manifest_hash": norm_hash,
        "curriculum_summary": result.curriculum_summary,
        "ok": bool(result.ok),
        "violations": list(result.violations),
        "total_timesteps_this_invocation": int(result.total_timesteps),
        "final_model_path": str(result.final_model_path) if result.final_model_path else None,
        "latest_checkpoint": str(latest) if latest else None,
        "latest_checkpoint_manifest": str(latest_manifest) if latest_manifest else None,
    }
    dump_json(output_dir / "run_state.json", run_state)

    resume_manifest = {
        "schema_version": RUN_STATE_SCHEMA_VERSION,
        "seed": int(seed),
        "output_dir": str(output_dir),
        "resume_command": (
            "python -m srpdik.cli.train_multiseed "
            "--config configs/ppo_kaggle_locked.json "
            "--curriculum configs/kaggle_curriculum.json "
            "--dataset-root <DATASET_ROOT> --output-root <OUTPUT_ROOT> "
            f"--seeds {seed} --max-stage {max_stage} --budget-scale {budget_scale} "
            "--resume --allow-long-training"
        ),
        "requires": {
            "config_hash": config.config_hash,
            "curriculum_hash": config.curriculum.config_hash,
            "dataset_fingerprint": getattr(trainer, "_dataset_fingerprint", ""),
            "dataset_version": getattr(trainer, "_dataset_version", ""),
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "observation_dim": OBSERVATION_DIM,
            "normalization_manifest_hash": norm_hash,
            "seed": int(seed),
        },
    }
    dump_json(output_dir / "resume_manifest.json", resume_manifest)

    if latest is not None:
        dump_json(
            output_dir / "latest_checkpoint.json",
            {
                "path": str(latest),
                "manifest_path": str(latest_manifest) if latest_manifest else None,
                "global_timestep": result.curriculum_summary.get("global_timestep"),
                "stage_id": result.curriculum_summary.get("stage_id"),
                "status": result.curriculum_summary.get("status"),
            },
        )
    return output_dir / "run_state.json"


def run_single_seed(
    *,
    dataset_root: Union[str, Path],
    locked_config_path: Union[str, Path],
    curriculum_path: Union[str, Path],
    output_root: Union[str, Path],
    seed: int,
    max_stage: int,
    budget_scale: float,
    resume: bool,
    device: Optional[str] = None,
    n_envs: Optional[int] = None,
    verbose: int = 0,
) -> Dict[str, object]:
    """Train (or resume) one seed's independent curriculum run. Returns a summary dict."""
    from srpdik.training.trainer import Trainer

    output_dir = seed_output_dir(output_root, seed)
    payload = build_seed_run_config_payload(
        locked_config_path,
        curriculum_path,
        seed=seed,
        max_stage=max_stage,
        budget_scale=budget_scale,
    )
    configs_dir = output_dir / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    seed_config_path = configs_dir / "seed_config.json"
    dump_json(seed_config_path, payload)

    config = load_training_config(
        seed_config_path,
        overrides={"seed": seed, "device": device, "n_envs": n_envs},
    )

    command = [
        "python", "-m", "srpdik.cli.train_multiseed",
        "--seed-single", str(seed),
        "--max-stage", str(max_stage),
        "--budget-scale", str(budget_scale),
    ]
    trainer = Trainer(
        dataset_root,
        config,
        output_dir,
        command=command,
        resume=resume,
        overwrite=False,
        verbose=verbose,
    )
    started = time.perf_counter()
    try:
        trainer.prepare()
        result = trainer.run()
    finally:
        pass
    elapsed = time.perf_counter() - started

    write_run_state(
        output_dir,
        trainer=trainer,
        config=config,
        seed=seed,
        max_stage=max_stage,
        budget_scale=budget_scale,
        result=result,
    )
    trainer.close()

    return {
        "seed": int(seed),
        "output_dir": str(output_dir),
        "ok": bool(result.ok),
        "elapsed_s": elapsed,
        "total_timesteps": int(result.total_timesteps),
        "curriculum_summary": result.curriculum_summary,
        "final_model_path": str(result.final_model_path) if result.final_model_path else None,
        "best_model_path": str(result.best_model_path) if result.best_model_path else None,
        "violations": list(result.violations),
    }


def run_multiseed(
    *,
    dataset_root: Union[str, Path],
    locked_config_path: Union[str, Path],
    curriculum_path: Union[str, Path],
    output_root: Union[str, Path],
    seeds: Sequence[int],
    max_stage: int,
    budget_scale: float,
    resume: bool,
    device: Optional[str] = None,
    n_envs: Optional[int] = None,
    verbose: int = 0,
) -> Dict[str, object]:
    """Train (or resume) every seed, each into its own output directory. Nothing is shared.

    Seeds run sequentially and independently: seed 22 does not start until seed 11's process is
    fully closed, and no model, optimizer, normalizer, curriculum state or RNG stream from one
    seed is visible to the next.
    """
    if not seeds:
        raise TrainingConfigError("--seeds must list at least one seed")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, object]] = []
    for seed in seeds:
        result = run_single_seed(
            dataset_root=dataset_root,
            locked_config_path=locked_config_path,
            curriculum_path=curriculum_path,
            output_root=output_root,
            seed=seed,
            max_stage=max_stage,
            budget_scale=budget_scale,
            resume=resume,
            device=device,
            n_envs=n_envs,
            verbose=verbose,
        )
        results.append(result)

    summary = {
        "schema_version": RUN_STATE_SCHEMA_VERSION,
        "seeds": [int(s) for s in seeds],
        "max_stage": int(max_stage),
        "budget_scale": float(budget_scale),
        "results": results,
        "all_ok": all(bool(r["ok"]) for r in results),
    }
    dump_json(output_root / "multiseed_summary.json", summary)
    return summary
