"""Checkpoint manifests and the resume preconditions.

A checkpoint that loads cleanly but was fitted under a different observation layout, dataset or
curriculum is worse than one that fails loudly, so every mismatch here must raise. There is no
"close enough" path and no flag that skips the schema, dataset or normalization checks.
"""

import json

import numpy as np
import pytest

from srpdik.constants import OBSERVATION_DIM
from srpdik.exceptions import CheckpointError
from srpdik.training.checkpoint import (
    CHECKPOINT_MANIFEST_VERSION,
    CheckpointManifest,
    assert_resumable,
    normalization_manifest_hash,
    prune_checkpoints,
)
from srpdik.training.config import load_training_config
from srpdik.training.curriculum import Curriculum
from srpdik.training.normalization import ObservationNormalizer

DATASET_FINGERPRINT = "fingerprint-abc"
DATASET_VERSION = "2.0.0"


@pytest.fixture
def training_config():
    return load_training_config("ppo_smoke.json")


@pytest.fixture
def normalization_dir(tmp_path):
    directory = tmp_path / "normalization"
    normalizer = ObservationNormalizer(
        dataset_fingerprint=DATASET_FINGERPRINT, dataset_version=DATASET_VERSION
    )
    rng = np.random.default_rng(0)
    normalizer.normalize(rng.normal(size=(64, OBSERVATION_DIM)), update=True)
    normalizer.save(directory)
    return directory


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "model.zip"
    path.write_bytes(b"not a real model, but a real file with a real checksum")
    return path


@pytest.fixture
def manifest(tmp_path, training_config, normalization_dir, model_file):
    from srpdik.utils.checksum import sha256_file

    curriculum = Curriculum(training_config.curriculum)
    curriculum.record_steps(300)

    record = CheckpointManifest(
        model_filename=model_file.name,
        model_sha256=sha256_file(model_file),
        training_config_hash=training_config.config_hash,
        ppo_config_hash=training_config.ppo.config_hash,
        curriculum_hash=training_config.curriculum.config_hash,
        dataset_fingerprint=DATASET_FINGERPRINT,
        dataset_version=DATASET_VERSION,
        split=training_config.split,
        normalization_manifest_hash=normalization_manifest_hash(normalization_dir),
        curriculum_stage_id=curriculum.state.stage_id,
        curriculum_stage_index=curriculum.state.stage_index,
        stage_local_timestep=curriculum.state.stage_local_timestep,
        global_timestep=curriculum.state.global_timestep,
        seed=training_config.seed,
    )
    record.save(tmp_path / "model.manifest.json")
    return record


def _assert(manifest, training_config, normalization_dir, model_file, **overrides):
    kwargs = dict(
        training_config=training_config,
        dataset_fingerprint=DATASET_FINGERPRINT,
        dataset_version=DATASET_VERSION,
        normalization_dir=normalization_dir,
        model_path=model_file,
    )
    kwargs.update(overrides)
    assert_resumable(manifest, **kwargs)


# ---------------------------------------------------------------------------------------
# manifest contents
# ---------------------------------------------------------------------------------------


def test_manifest_binds_every_required_artifact(manifest):
    payload = manifest.as_dict()
    for key in (
        "model_filename",
        "model_sha256",
        "observation_schema_version",
        "observation_dim",
        "training_config_hash",
        "ppo_config_hash",
        "curriculum_hash",
        "dataset_fingerprint",
        "dataset_version",
        "normalization_manifest_hash",
        "curriculum_stage_id",
        "curriculum_stage_index",
        "stage_local_timestep",
        "global_timestep",
        "seed",
    ):
        assert key in payload, key
    assert payload["observation_dim"] == OBSERVATION_DIM
    assert payload["stage_local_timestep"] == 300


def test_manifest_round_trips_through_disk(tmp_path, manifest):
    path = manifest.save(tmp_path / "round_trip.json")
    assert CheckpointManifest.load(path).as_dict() == manifest.as_dict()


def test_manifest_rejects_a_wrong_version(tmp_path, manifest):
    path = tmp_path / "bad.json"
    payload = manifest.as_dict()
    payload["manifest_version"] = "checkpoint-v0.0.1"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointError, match="manifest version"):
        CheckpointManifest.load(path)


def test_manifest_rejects_unknown_fields(tmp_path, manifest):
    path = tmp_path / "bad.json"
    payload = manifest.as_dict()
    payload["surprise"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointError, match="unknown field"):
        CheckpointManifest.load(path)


def test_corrupt_manifest_is_detected(tmp_path):
    path = tmp_path / "corrupt.json"
    path.write_text("{ this is not json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="corrupt"):
        CheckpointManifest.load(path)


def test_missing_manifest_is_detected(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        CheckpointManifest.load(tmp_path / "absent.json")


# ---------------------------------------------------------------------------------------
# resume preconditions
# ---------------------------------------------------------------------------------------


def test_matching_checkpoint_is_resumable(manifest, training_config, normalization_dir, model_file):
    _assert(manifest, training_config, normalization_dir, model_file)


def test_observation_schema_mismatch_is_refused(
    manifest, training_config, normalization_dir, model_file
):
    manifest.observation_schema_version = "61d-v0.9.0"
    with pytest.raises(CheckpointError, match="observation schema"):
        _assert(manifest, training_config, normalization_dir, model_file)


def test_observation_dim_mismatch_is_refused(
    manifest, training_config, normalization_dir, model_file
):
    manifest.observation_dim = 61
    with pytest.raises(CheckpointError, match="observation_dim"):
        _assert(manifest, training_config, normalization_dir, model_file)


def test_dataset_fingerprint_mismatch_is_refused(
    manifest, training_config, normalization_dir, model_file
):
    with pytest.raises(CheckpointError, match="dataset fingerprint"):
        _assert(
            manifest,
            training_config,
            normalization_dir,
            model_file,
            dataset_fingerprint="a-different-dataset",
        )


def test_dataset_version_mismatch_is_refused(
    manifest, training_config, normalization_dir, model_file
):
    with pytest.raises(CheckpointError, match="dataset version"):
        _assert(
            manifest, training_config, normalization_dir, model_file, dataset_version="1.0.0"
        )


def test_curriculum_mismatch_is_refused(manifest, training_config, normalization_dir, model_file):
    manifest.curriculum_hash = "0" * 64
    with pytest.raises(CheckpointError, match="curriculum hash"):
        _assert(manifest, training_config, normalization_dir, model_file)


def test_ppo_config_mismatch_is_refused(manifest, training_config, normalization_dir, model_file):
    manifest.ppo_config_hash = "0" * 64
    with pytest.raises(CheckpointError, match="ppo config hash"):
        _assert(manifest, training_config, normalization_dir, model_file)


def test_ppo_config_mismatch_can_be_waived_but_schema_cannot(
    manifest, training_config, normalization_dir, model_file
):
    manifest.ppo_config_hash = "0" * 64
    _assert(
        manifest, training_config, normalization_dir, model_file, require_config_match=False
    )
    manifest.observation_dim = 61
    with pytest.raises(CheckpointError, match="observation_dim"):
        _assert(
            manifest, training_config, normalization_dir, model_file, require_config_match=False
        )


def test_tampered_model_file_is_refused(manifest, training_config, normalization_dir, model_file):
    model_file.write_bytes(b"different bytes entirely")
    with pytest.raises(CheckpointError, match="checksum mismatch"):
        _assert(manifest, training_config, normalization_dir, model_file)


def test_missing_model_file_is_refused(
    manifest, training_config, normalization_dir, model_file, tmp_path
):
    with pytest.raises(CheckpointError, match="model file not found"):
        _assert(
            manifest, training_config, normalization_dir, model_file, model_path=tmp_path / "gone.zip"
        )


def test_missing_normalization_is_refused(
    manifest, training_config, normalization_dir, model_file, tmp_path
):
    empty = tmp_path / "empty_normalization"
    empty.mkdir()
    with pytest.raises(CheckpointError, match="normalization statistics missing"):
        _assert(manifest, training_config, empty, model_file)


def test_altered_normalization_statistics_are_refused(
    manifest, training_config, normalization_dir, model_file
):
    from srpdik.training.normalization import MANIFEST_FILENAME

    path = normalization_dir / MANIFEST_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["count"] = payload["count"] + 1.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointError, match="normalization statistics do not match"):
        _assert(manifest, training_config, normalization_dir, model_file)


def test_split_mismatch_is_refused(manifest, training_config, normalization_dir, model_file):
    manifest.split = "validation"
    with pytest.raises(CheckpointError, match="split"):
        _assert(manifest, training_config, normalization_dir, model_file)


def test_every_problem_is_reported_not_just_the_first(
    manifest, training_config, normalization_dir, model_file
):
    manifest.observation_dim = 61
    manifest.curriculum_hash = "0" * 64
    with pytest.raises(CheckpointError) as excinfo:
        _assert(manifest, training_config, normalization_dir, model_file)
    message = str(excinfo.value)
    assert "observation_dim" in message and "curriculum hash" in message


# ---------------------------------------------------------------------------------------
# pruning
# ---------------------------------------------------------------------------------------


def test_prune_keeps_the_newest_checkpoints(tmp_path):
    paths = []
    for step in (100, 200, 300, 400):
        path = tmp_path / f"checkpoint_{step}.zip"
        path.write_bytes(b"x")
        (tmp_path / f"checkpoint_{step}.manifest.json").write_text("{}", encoding="utf-8")
        paths.append(path)

    removed = prune_checkpoints(paths, keep_last=2)
    assert [p.name for p in removed] == ["checkpoint_100.zip", "checkpoint_200.zip"]
    assert not (tmp_path / "checkpoint_100.manifest.json").exists()
    assert (tmp_path / "checkpoint_400.zip").exists()


def test_prune_is_a_no_op_when_under_the_limit(tmp_path):
    path = tmp_path / "checkpoint_100.zip"
    path.write_bytes(b"x")
    assert prune_checkpoints([path], keep_last=5) == []
    assert path.exists()
