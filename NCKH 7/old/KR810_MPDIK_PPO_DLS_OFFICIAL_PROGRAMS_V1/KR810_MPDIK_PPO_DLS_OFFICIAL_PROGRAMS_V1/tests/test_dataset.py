"""Dataset v2 access: discovery, split guard, protected-field refusal and stable IDs.

These tests read at most a couple of trajectories -- never the whole dataset.
"""

import numpy as np
import pytest

from srpdik.constants import TRIAL_DIFFICULTIES, WAYPOINTS_PER_TRAJECTORY
from srpdik.data.dataset_v2 import DatasetV2, _assert_no_protected_fields
from srpdik.data.discovery import find_dataset_candidates, validate_dataset_root
from srpdik.data.split_guard import (
    assert_split_access_allowed,
    canonicalize_split,
    is_split_access_allowed,
)
from srpdik.exceptions import DatasetError, SplitAccessDenied


# ---- split guard (no dataset needed) ---------------------------------------------------


def test_frozen_test_is_always_denied():
    with pytest.raises(SplitAccessDenied, match="frozen_test"):
        assert_split_access_allowed("frozen_test", training_mode=False, validation_authorized=True)


def test_training_mode_allows_only_development():
    assert assert_split_access_allowed("development", training_mode=True) == "development"
    with pytest.raises(SplitAccessDenied, match="training mode"):
        assert_split_access_allowed("validation", training_mode=True, validation_authorized=True)


def test_validation_requires_explicit_authorization():
    with pytest.raises(SplitAccessDenied, match="authorization"):
        assert_split_access_allowed("validation", training_mode=False)
    assert (
        assert_split_access_allowed("validation", training_mode=False, validation_authorized=True)
        == "validation"
    )


@pytest.mark.parametrize("name", ["test", "frozen", "holdout", "", "  ", "dev_test", None])
def test_unknown_split_names_are_denied(name):
    with pytest.raises(SplitAccessDenied):
        canonicalize_split(name)


@pytest.mark.parametrize(
    "path",
    [
        "/data/KR810/frozen_test/x.npz",
        "C:/x/eval_frozen/y.npz",
        "some/frozen-test/z.npz",
    ],
)
def test_frozen_marked_paths_are_denied_regardless_of_declared_split(path):
    with pytest.raises(SplitAccessDenied, match="frozen marker"):
        assert_split_access_allowed("development", path=path, training_mode=True)


def test_is_split_access_allowed_does_not_raise():
    assert is_split_access_allowed("development") is True
    assert is_split_access_allowed("frozen_test") is False


# ---- protected field refusal (no dataset needed) ---------------------------------------


@pytest.mark.parametrize(
    "field_name",
    [
        "q_reference",
        "q_target_reference",
        "q_source_reference",
        "waypoint_reachable",
        "position_reconstruction_error_m",
    ],
)
def test_protected_fields_are_refused_not_dropped(field_name, tmp_path):
    with pytest.raises(DatasetError, match="protected field"):
        _assert_no_protected_fields(["target_position", field_name], tmp_path / "x.npz")


def test_clean_field_set_is_accepted(tmp_path):
    _assert_no_protected_fields(["waypoint_id", "target_position", "target_quaternion"], tmp_path)


# ---- discovery and loading (needs a dataset root) ---------------------------------------


def test_discovery_finds_a_valid_public_root(dataset_root):
    candidate = validate_dataset_root(dataset_root, strict=True)
    assert candidate.version == "2.0.0"
    assert candidate.protected_content_included is False


def test_discovery_rejects_a_root_exposing_protected_content(dataset_root):
    """Every candidate discovery returns must be a public export."""
    candidates = find_dataset_candidates([dataset_root.parent])
    assert candidates, "expected at least one valid candidate"
    for candidate in candidates:
        assert candidate.protected_content_included is not True
        assert not (candidate.root / "trials" / "protected").exists()


def test_discovery_rejects_a_non_dataset_directory(tmp_path):
    with pytest.raises(DatasetError, match="missing required entries"):
        validate_dataset_root(tmp_path, strict=True)


def test_development_split_loads_expected_counts(dataset_root):
    dataset = DatasetV2(dataset_root, split="development", training_mode=True)
    summary = dataset.summary()
    assert summary["split"] == "development"
    assert summary["num_trials"] == 210
    assert summary["num_trajectories"] == 70
    assert sorted(summary["difficulties"]) == sorted(TRIAL_DIFFICULTIES)
    assert len(summary["manifest_fingerprint"]) == 64


def test_dataset_construction_denies_frozen_and_validation_in_training(dataset_root):
    with pytest.raises(SplitAccessDenied):
        DatasetV2(dataset_root, split="frozen_test", training_mode=True)
    with pytest.raises(SplitAccessDenied):
        DatasetV2(dataset_root, split="validation", training_mode=True)


def test_trials_are_addressed_by_stable_id(dataset_root):
    dataset = DatasetV2(dataset_root)
    trial_ids = dataset.trial_ids()
    assert len(set(trial_ids)) == len(trial_ids)

    chosen = trial_ids[3]
    trial = dataset.trial(chosen)
    assert trial.trial_id == chosen
    assert trial.q_initial.shape == (7,)
    assert np.all(np.isfinite(trial.q_initial))
    assert trial.difficulty in TRIAL_DIFFICULTIES
    assert len(trial.content_hash) == 64

    with pytest.raises(DatasetError, match="unknown trial_id"):
        dataset.trial("not_a_trial")


def test_trajectory_targets_are_valid_and_indexed_by_waypoint(dataset_root):
    dataset = DatasetV2(dataset_root)
    trial = dataset.trials()[0]
    targets = dataset.targets_for_trial(trial.trial_id)

    assert targets.num_waypoints == WAYPOINTS_PER_TRAJECTORY
    assert targets.target_positions.shape == (WAYPOINTS_PER_TRAJECTORY, 3)
    assert targets.target_quaternions_wxyz.shape == (WAYPOINTS_PER_TRAJECTORY, 4)
    assert np.all(np.isfinite(targets.target_positions))

    position, rotation = targets.target(0)
    assert position.shape == (3,)
    assert rotation.shape == (3, 3)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)

    with pytest.raises(DatasetError, match="out of range"):
        targets.target(WAYPOINTS_PER_TRAJECTORY)


def test_loaded_arrays_carry_no_protected_reference(dataset_root):
    """The public export must expose targets only -- never a joint-space reference solution."""
    dataset = DatasetV2(dataset_root)
    trial = dataset.trials()[0]
    targets = dataset.targets_for_trial(trial.trial_id)
    exposed = set(vars(targets))
    assert not exposed & {"q_reference", "q_target_reference", "waypoint_reachable"}


def test_trajectory_lookup_is_cached_and_consistent(dataset_root):
    dataset = DatasetV2(dataset_root)
    trajectory_id = dataset.trajectory_ids()[0]
    first = dataset.trajectory(trajectory_id)
    second = dataset.trajectory(trajectory_id)
    assert first is second


def test_unknown_trajectory_is_rejected(dataset_root):
    dataset = DatasetV2(dataset_root)
    with pytest.raises(DatasetError, match="not listed"):
        dataset.trajectory("challenge_development_999")
