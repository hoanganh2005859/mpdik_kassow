"""Checkpoint compatibility tests (V7 spec section 13, Test 34 / section 3/8).

A V7 run must refuse to resume a V6 (or older) checkpoint by default, because the reward schema
differs -- V7 always trains from scratch unless the checkpoint is itself a V7 checkpoint.
"""

import pytest

from srpdik.exceptions import CheckpointError
from kr810_mpdik.checkpoint import (
    CHECKPOINT_MANIFEST_VERSION,
    PACKAGE_NAME,
    PACKAGE_VERSION,
    MPDIKCheckpointManifest,
    assert_mpdik_v7_compatible,
    build_manifest_fields,
)
from srpdik.mpdik_constants import METHOD_NAME, METHOD_VERSION, REWARD_SCHEMA_VERSION
from srpdik.utils.checksum import sha256_file


def _build_manifest(tmp_path, full_config, dataset, *, global_timestep=51200, overrides=None):
    model_path = tmp_path / "checkpoint_0051200_steps.zip"
    model_path.write_bytes(b"not-a-real-sb3-model-just-bytes-for-checksum")
    fields = build_manifest_fields(full_config, dataset=dataset)
    manifest = MPDIKCheckpointManifest(
        checkpoint_path=str(model_path),
        model_filename=model_path.name,
        model_sha256=sha256_file(model_path),
        global_timestep=global_timestep,
        scheduler_state={"cursors": [1, 1, 1, 1]},
        **fields,
    )
    if overrides:
        for key, value in overrides.items():
            setattr(manifest, key, value)
    manifest_path = tmp_path / "checkpoint_0051200_steps.manifest.json"
    manifest.save(manifest_path)
    return model_path, manifest_path


def test_package_identity_is_v7():
    assert PACKAGE_NAME == "kr810_mpdik_v7"
    assert PACKAGE_VERSION == "7.0.0"
    assert CHECKPOINT_MANIFEST_VERSION == "mpdik-checkpoint-v7.0.0"
    assert METHOD_NAME == "KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D"
    assert METHOD_VERSION == "7.0.0-mpdik-v7-reward-only-20d"
    assert REWARD_SCHEMA_VERSION == "kr810_mpdik_v7_bounded_normalized_reward_v1.0.0"


def test_v7_checkpoint_loads_and_passes_compatibility(tmp_path, full_config, dataset):
    model_path, manifest_path = _build_manifest(tmp_path, full_config, dataset)
    loaded = MPDIKCheckpointManifest.load(manifest_path)
    assert loaded.manifest_version == CHECKPOINT_MANIFEST_VERSION
    assert loaded.package_name == PACKAGE_NAME
    assert loaded.reward_schema_version == REWARD_SCHEMA_VERSION
    assert loaded.observation_dim == 20

    # Must not raise.
    assert_mpdik_v7_compatible(
        loaded, config=full_config, dataset_npz_sha256=dataset.npz_sha256, model_path=model_path
    )


def test_v6_checkpoint_is_rejected_with_explicit_reward_schema_mismatch(tmp_path, full_config, dataset):
    """Test 34: a V6 checkpoint -- byte-identical observation_dim=20, but a different reward
    schema and method_version -- must be refused, never silently resumed under V7 rules.
    """
    model_path, manifest_path = _build_manifest(
        tmp_path,
        full_config,
        dataset,
        overrides={
            "manifest_version": "mpdik-checkpoint-v6.0.0",
            "package_name": "kr810_mpdik_v6",
            "method": "KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D",
            "method_version": "6.0.0-mpdik-v6-dls-first-rescue-20d",
            "reward_schema_version": "kr810_mpdik_v6_paper_tcr_tpr_reward_v1.0.0",
        },
    )
    loaded = MPDIKCheckpointManifest.load(manifest_path)

    with pytest.raises(CheckpointError) as excinfo:
        assert_mpdik_v7_compatible(
            loaded, config=full_config, dataset_npz_sha256=dataset.npz_sha256, model_path=model_path
        )
    message = str(excinfo.value)
    assert "package_name" in message or "method_version" in message or "reward schema" in message


def test_v5_28d_checkpoint_is_still_rejected(tmp_path, full_config, dataset):
    model_path, manifest_path = _build_manifest(
        tmp_path,
        full_config,
        dataset,
        overrides={
            "manifest_version": "mpdik-checkpoint-v5.0.0",
            "package_name": "kr810_mpdik_v5",
            "observation_dim": 28,
            "observation_schema_version": "mpdik-v5-target-aware28d-v1.0.0",
        },
    )
    loaded = MPDIKCheckpointManifest.load(manifest_path)

    with pytest.raises(CheckpointError) as excinfo:
        assert_mpdik_v7_compatible(
            loaded, config=full_config, dataset_npz_sha256=dataset.npz_sha256, model_path=model_path
        )
    message = str(excinfo.value)
    assert "28" in message and "20" in message


def test_manifest_declares_v7_locked_fields(tmp_path, full_config, dataset):
    model_path, manifest_path = _build_manifest(tmp_path, full_config, dataset)
    loaded = MPDIKCheckpointManifest.load(manifest_path)
    assert loaded.package_name == "kr810_mpdik_v7"
    assert loaded.package_version == "7.0.0"
    assert loaded.method == "KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D"
    assert loaded.reward_schema_version == "kr810_mpdik_v7_bounded_normalized_reward_v1.0.0"
    assert loaded.observation_dim == 20
    assert loaded.action_dim == 7
    assert loaded.max_ppo_attempts_per_failed_waypoint == 1000
    assert loaded.total_timesteps_requested == 400000
    assert loaded.expected_actual_total_timesteps == 401408
