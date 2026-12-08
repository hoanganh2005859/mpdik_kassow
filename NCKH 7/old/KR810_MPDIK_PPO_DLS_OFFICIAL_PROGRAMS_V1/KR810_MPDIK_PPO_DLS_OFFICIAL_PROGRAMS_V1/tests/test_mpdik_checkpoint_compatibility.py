"""MPDIK checkpoints refuse a legacy SR-PPO-DLS (62-D/residual) checkpoint, and vice versa."""

from pathlib import Path

import pytest

from srpdik.exceptions import CheckpointError
from srpdik.training.checkpoint import CheckpointManifest
from srpdik.training.mpdik_checkpoint import (
    ACTION_SEMANTICS,
    MPDIKCheckpointManifest,
    assert_mpdik_resumable,
)


def test_mpdik_manifest_declares_absolute_semantics_and_18d():
    manifest = MPDIKCheckpointManifest()
    assert manifest.method == "MPDIK-PPO-DLS"
    assert manifest.observation_dim == 18
    assert manifest.observation_schema_version == "mpdik-18d-v1.0.0"
    assert manifest.action_semantics == ACTION_SEMANTICS == "absolute_joint_target"


def test_legacy_srppo_manifest_fields_are_rejected_by_from_dict():
    """A legacy SR-PPO CheckpointManifest carries fields (curriculum_hash, normalization_*,
    training_config_hash, ...) the MPDIK manifest schema does not recognize -- it must be
    refused outright, not partially accepted."""
    legacy = CheckpointManifest(
        model_filename="model.zip",
        model_sha256="a" * 64,
        training_config_hash="b" * 64,
        curriculum_hash="c" * 64,
    )
    with pytest.raises(CheckpointError):
        MPDIKCheckpointManifest.from_dict(legacy.as_dict())


def test_manifest_with_legacy_dimensions_is_refused_on_resume(tmp_path: Path):
    """Even a manifest that *does* parse (hand-crafted) but declares 62-D/legacy schema must be
    refused by assert_mpdik_resumable."""
    fake_model = tmp_path / "model.zip"
    fake_model.write_bytes(b"not a real sb3 zip, only used for its checksum")

    from srpdik.utils.checksum import sha256_file

    legacy_like = MPDIKCheckpointManifest(
        method="srpdik",  # not "MPDIK-PPO-DLS"
        observation_schema_version="62d-v1.0.0",
        observation_dim=62,
        action_semantics="residual_seed_correction",
        model_filename=fake_model.name,
        model_sha256=sha256_file(fake_model),
        split="development",
    )
    with pytest.raises(CheckpointError):
        assert_mpdik_resumable(
            legacy_like,
            ppo_config_hash="x",
            dataset_fingerprint="y",
            dataset_version="2.0.0",
            split="development",
            model_path=fake_model,
        )


def test_matching_mpdik_manifest_resumes_cleanly(tmp_path: Path):
    fake_model = tmp_path / "model.zip"
    fake_model.write_bytes(b"placeholder sb3 model bytes")
    from srpdik.utils.checksum import sha256_file

    manifest = MPDIKCheckpointManifest(
        model_filename=fake_model.name,
        model_sha256=sha256_file(fake_model),
        ppo_config_hash="hash123",
        dataset_fingerprint="fp123",
        dataset_version="2.0.0",
        split="development",
    )
    assert_mpdik_resumable(
        manifest,
        ppo_config_hash="hash123",
        dataset_fingerprint="fp123",
        dataset_version="2.0.0",
        split="development",
        model_path=fake_model,
    )


def test_mismatched_ppo_hash_is_refused(tmp_path: Path):
    fake_model = tmp_path / "model.zip"
    fake_model.write_bytes(b"placeholder")
    from srpdik.utils.checksum import sha256_file

    manifest = MPDIKCheckpointManifest(
        model_filename=fake_model.name, model_sha256=sha256_file(fake_model),
        ppo_config_hash="hash_A", split="development",
    )
    with pytest.raises(CheckpointError):
        assert_mpdik_resumable(
            manifest, ppo_config_hash="hash_B", dataset_fingerprint="", dataset_version="",
            split="development", model_path=fake_model,
        )


def test_model_checksum_mismatch_is_refused(tmp_path: Path):
    fake_model = tmp_path / "model.zip"
    fake_model.write_bytes(b"original bytes")
    from srpdik.utils.checksum import sha256_file

    manifest = MPDIKCheckpointManifest(
        model_filename=fake_model.name, model_sha256=sha256_file(fake_model), split="development",
    )
    fake_model.write_bytes(b"tampered bytes")  # model changed after the manifest was written
    with pytest.raises(CheckpointError):
        assert_mpdik_resumable(
            manifest, ppo_config_hash=manifest.ppo_config_hash, dataset_fingerprint="",
            dataset_version="", split="development", model_path=fake_model,
        )
