"""Package the winning checkpoint into one portable, tinned-down artifact ZIP (V6 spec section 12).

After model selection publishes ``models/best_model.zip``, the full training output directory
still holds every periodic checkpoint, every checkpoint's evaluation report, and the final model
-- useful while debugging, wasteful to ship. This module builds exactly one artifact archive::

    KR810_MPDIK_V6_BEST_MODEL_ARTIFACT.zip
        best_model.zip                       byte-identical copy of the winning checkpoint
        best_model.manifest.json
        training_summary.json
        selection_summary.json
        final_evaluation_summary.json
        configs/mpdik_training_v6.json
        configs/mpdik_ppo_v6.json
        configs/mpdik_reward_v6.json
        SHA256SUMS.txt

and, by default, deletes the periodic checkpoints, the per-checkpoint evaluation reports, and the
intermediate ``final_model.zip`` once the artifact has been built and verified -- pass
``keep_intermediates=True`` to skip that cleanup for debugging.
"""

import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Union

from srpdik.exceptions import CheckpointError
from srpdik.mpdik_config import MPDIKFullConfig, load_mpdik_full_config
from srpdik.paths import config_path
from srpdik.utils.checksum import sha256_file

from kr810_mpdik.evaluate import evaluate_mpdik
from kr810_mpdik.reporting import OVERALL_SUMMARY_FILENAME
from kr810_mpdik.smoke_guard import assert_subset_requires_smoke

ARTIFACT_FILENAME = "KR810_MPDIK_V6_BEST_MODEL_ARTIFACT.zip"

#: Config files copied into the artifact verbatim (V6 spec section 12).
_ARTIFACT_CONFIG_FILES = (
    "mpdik_training_v6.json",
    "mpdik_ppo_v6.json",
    "mpdik_reward_v6.json",
)


def _require_file(path: Path, what: str) -> Path:
    if not path.is_file():
        raise CheckpointError(f"cannot package the best-model artifact: {what} not found at {path}")
    return path


def package_best_model_artifact(
    training_output: Union[str, Path],
    *,
    dataset_path: Optional[Union[str, Path]] = None,
    config: Optional[MPDIKFullConfig] = None,
    device: str = "cpu",
    output_zip: Optional[Union[str, Path]] = None,
    keep_intermediates: bool = False,
    smoke: bool = False,
    trials=None,
    waypoints=None,
    reuse_existing_final_evaluation: bool = True,
) -> Dict[str, Any]:
    """Build ``KR810_MPDIK_V6_BEST_MODEL_ARTIFACT.zip`` from an already-selected best model.

    Requires ``select_best_mpdik`` to have already run *officially* (``models/best_model.zip`` and
    ``model_selection/selection_summary.json`` must exist -- an official selection is the only
    kind that ever writes those paths). If ``models/best_model_evaluation/overall_summary.json``
    does not already exist (or ``reuse_existing_final_evaluation`` is False), this function runs
    the final deterministic evaluation of the winner itself, always over the full 630 x 200 task
    set: ``smoke`` must be ``False`` (the artifact this function builds is always the official
    best-model release) and ``trials``/``waypoints`` must both stay at their ``None`` default --
    passing a subset without ``smoke=True`` raises, and ``smoke=True`` itself is refused outright.
    """
    assert_subset_requires_smoke(trials, waypoints, smoke=smoke)
    if smoke:
        raise CheckpointError(
            "package_best_model_artifact refuses smoke=True: "
            f"{ARTIFACT_FILENAME} is always the official best-model release and must never be "
            "built from a smoke run (V6 prompt section 4.3/9.3). models/best_model.zip only ever "
            "exists from an official (non-smoke, full-dataset) selection, so this artifact is "
            "packaged from that official selection without setting smoke here."
        )

    root = Path(training_output)
    models_dir = root / "models"
    best_model_path = _require_file(models_dir / "best_model.zip", "models/best_model.zip")
    best_manifest_path = _require_file(
        models_dir / "best_model.manifest.json", "models/best_model.manifest.json"
    )
    training_summary_path = _require_file(root / "training_summary.json", "training_summary.json")
    selection_summary_path = _require_file(
        root / "model_selection" / "selection_summary.json", "model_selection/selection_summary.json"
    )

    config = config if config is not None else load_mpdik_full_config()

    final_eval_dir = root / "best_model_evaluation"
    final_eval_summary_path = final_eval_dir / OVERALL_SUMMARY_FILENAME
    if not (reuse_existing_final_evaluation and final_eval_summary_path.is_file()):
        evaluate_mpdik(
            best_model_path,
            output_dir=final_eval_dir,
            trials=trials,
            waypoints=waypoints,
            dataset_path=dataset_path,
            config=config,
            device=device,
            deterministic=True,
            smoke=smoke,
            write_reports=True,
        )
    _require_file(final_eval_summary_path, "best_model_evaluation/overall_summary.json")

    artifact_zip_path = Path(output_zip) if output_zip is not None else root / ARTIFACT_FILENAME

    staging = root / "_artifact_staging_tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        shutil.copyfile(best_model_path, staging / "best_model.zip")
        shutil.copyfile(best_manifest_path, staging / "best_model.manifest.json")
        shutil.copyfile(training_summary_path, staging / "training_summary.json")
        shutil.copyfile(selection_summary_path, staging / "selection_summary.json")
        shutil.copyfile(final_eval_summary_path, staging / "final_evaluation_summary.json")

        configs_dir = staging / "configs"
        configs_dir.mkdir()
        for name in _ARTIFACT_CONFIG_FILES:
            shutil.copyfile(config_path(name), configs_dir / name)

        checksum_lines = []
        for path in sorted(p for p in staging.rglob("*") if p.is_file()):
            checksum_lines.append(f"{sha256_file(path)}  {path.relative_to(staging).as_posix()}")
        (staging / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

        artifact_zip_path.parent.mkdir(parents=True, exist_ok=True)
        if artifact_zip_path.is_file():
            artifact_zip_path.unlink()
        with zipfile.ZipFile(artifact_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(staging.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(staging).as_posix())
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # Verify: the best_model.zip stored inside the artifact is byte-identical to the winning
    # checkpoint copy, by SHA-256.
    expected_sha256 = sha256_file(best_model_path)
    with zipfile.ZipFile(artifact_zip_path) as zf:
        names = set(zf.namelist())
        packaged_bytes = zf.read("best_model.zip")
    actual_sha256 = hashlib.sha256(packaged_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise CheckpointError(
            "artifact packaging failed integrity verification:\n"
            f"  best_model.zip inside artifact sha256 = {actual_sha256}\n"
            f"  models/best_model.zip sha256           = {expected_sha256}"
        )

    expected_names = {
        "best_model.zip",
        "best_model.manifest.json",
        "training_summary.json",
        "selection_summary.json",
        "final_evaluation_summary.json",
        "SHA256SUMS.txt",
        *(f"configs/{name}" for name in _ARTIFACT_CONFIG_FILES),
    }
    if names != expected_names:
        raise CheckpointError(
            f"artifact ZIP contents {sorted(names)} != expected {sorted(expected_names)}"
        )

    removed = []
    if not keep_intermediates:
        checkpoints_dir = root / "checkpoints"
        if checkpoints_dir.is_dir():
            shutil.rmtree(checkpoints_dir)
            removed.append(str(checkpoints_dir))
        checkpoint_evaluations_dir = root / "checkpoint_evaluations"
        if checkpoint_evaluations_dir.is_dir():
            shutil.rmtree(checkpoint_evaluations_dir)
            removed.append(str(checkpoint_evaluations_dir))
        final_model_path = models_dir / "final_model.zip"
        final_model_manifest = models_dir / "final_model.manifest.json"
        for path in (final_model_path, final_model_manifest):
            if path.is_file():
                path.unlink()
                removed.append(str(path))

    return {
        "artifact_zip_path": str(artifact_zip_path),
        "artifact_sha256": sha256_file(artifact_zip_path),
        "artifact_bytes": artifact_zip_path.stat().st_size,
        "best_model_sha256_in_artifact": actual_sha256,
        "byte_identical_to_best_model": True,
        "artifact_contents": sorted(names),
        "kept_intermediates": bool(keep_intermediates),
        "removed_intermediates": removed,
        "final_evaluation_summary_path": str(final_eval_summary_path),
    }
