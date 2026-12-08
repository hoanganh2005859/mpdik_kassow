"""Observation normalization: fitting, freezing, exclusion and persistence.

The freeze policy is the part with teeth. Statistics may only be fitted on the development
training stream; an evaluation must leave them bit-identical. These tests assert that directly
rather than trusting a flag to have been set correctly at the call site.
"""

import json

import numpy as np
import pytest

from srpdik.constants import OBSERVATION_DIM, OBSERVATION_SCHEMA_VERSION
from srpdik.exceptions import NormalizationError
from srpdik.training.normalization import (
    DEFAULT_EXCLUDED_INDICES,
    MANIFEST_FILENAME,
    STATS_FILENAME,
    ObservationNormalizer,
    RunningStats,
)


@pytest.fixture
def observations():
    rng = np.random.default_rng(0)
    batch = rng.normal(loc=2.0, scale=3.0, size=(256, OBSERVATION_DIM))
    batch[:, 57] = rng.integers(0, 2, size=256)  # previous_standard_success
    batch[:, 61] = rng.integers(0, 2, size=256)  # is_trial_start
    return batch


def test_running_stats_match_numpy(observations):
    stats = RunningStats()
    for row in observations:
        stats.update(row)
    assert np.allclose(stats.mean, observations.mean(axis=0))
    assert np.allclose(stats.variance, observations.var(axis=0))


def test_batched_update_equals_incremental_update(observations):
    incremental = RunningStats()
    for row in observations:
        incremental.update(row)
    batched = RunningStats()
    batched.update(observations[:100])
    batched.update(observations[100:])
    assert np.allclose(incremental.mean, batched.mean)
    assert np.allclose(incremental.variance, batched.variance)


def test_statistics_update_while_training(observations):
    normalizer = ObservationNormalizer()
    assert normalizer.count == 0
    normalizer.normalize(observations[:64], update=True)
    assert normalizer.count == 64


def test_statistics_do_not_update_while_frozen(observations):
    normalizer = ObservationNormalizer()
    normalizer.normalize(observations[:64], update=True)
    before_count, before_mean = normalizer.count, normalizer.mean

    with normalizer.frozen():
        normalizer.normalize(observations[64:], update=True)

    assert normalizer.count == before_count
    assert np.array_equal(normalizer.mean, before_mean)


def test_frozen_restores_the_previous_mode_even_on_exception(observations):
    normalizer = ObservationNormalizer(training=True)
    with pytest.raises(RuntimeError):
        with normalizer.frozen():
            raise RuntimeError("evaluation blew up")
    assert normalizer.training is True


def test_set_training_false_blocks_updates(observations):
    normalizer = ObservationNormalizer(training=False)
    normalizer.normalize(observations, update=True)
    assert normalizer.count == 0


def test_excluded_binary_flags_pass_through_unwhitened(observations):
    normalizer = ObservationNormalizer(exclude_indices=DEFAULT_EXCLUDED_INDICES)
    normalizer.normalize(observations, update=True)
    normalized = normalizer.normalize(observations)
    for index in DEFAULT_EXCLUDED_INDICES:
        assert np.allclose(normalized[:, index], observations[:, index])


def test_non_excluded_dimensions_are_whitened(observations):
    normalizer = ObservationNormalizer()
    normalizer.normalize(observations, update=True)
    normalized = normalizer.normalize(observations)
    assert abs(float(np.mean(normalized[:, 0]))) < 1e-3
    assert abs(float(np.std(normalized[:, 0])) - 1.0) < 1e-2


def test_output_is_clipped_and_finite(observations):
    normalizer = ObservationNormalizer(clip_range=2.0)
    normalizer.normalize(observations, update=True)
    extreme = np.full((1, OBSERVATION_DIM), 1e6)
    normalized = normalizer.normalize(extreme)
    assert np.all(np.isfinite(normalized))
    assert float(np.max(np.abs(normalized[:, :57]))) <= 2.0


def test_rank_is_preserved(observations):
    normalizer = ObservationNormalizer()
    assert normalizer.normalize(observations[0]).shape == (OBSERVATION_DIM,)
    assert normalizer.normalize(observations[:4]).shape == (4, OBSERVATION_DIM)


def test_dimension_mismatch_is_rejected():
    normalizer = ObservationNormalizer()
    with pytest.raises(NormalizationError, match="dimensions"):
        normalizer.normalize(np.zeros((4, OBSERVATION_DIM - 1)))


def test_non_finite_observations_are_refused():
    normalizer = ObservationNormalizer()
    bad = np.zeros((1, OBSERVATION_DIM))
    bad[0, 3] = np.inf
    with pytest.raises(NormalizationError, match="non-finite"):
        normalizer.normalize(bad, update=True)


def test_only_development_may_fit_statistics():
    with pytest.raises(NormalizationError, match="development"):
        ObservationNormalizer(fit_split="validation")
    with pytest.raises(NormalizationError, match="development"):
        ObservationNormalizer(fit_split="frozen_test")


# ---------------------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------------------


def test_save_load_round_trip_is_equivalent(tmp_path, observations):
    normalizer = ObservationNormalizer(
        dataset_fingerprint="abc123", dataset_version="2.0.0"
    )
    normalizer.normalize(observations, update=True)
    normalizer.save(tmp_path)

    restored = ObservationNormalizer.load(tmp_path)
    assert restored.count == normalizer.count
    assert np.allclose(restored.mean, normalizer.mean)
    assert np.allclose(restored.variance, normalizer.variance)
    assert restored.exclude_indices == normalizer.exclude_indices
    assert np.allclose(
        restored.normalize(observations[:8]), normalizer.normalize(observations[:8])
    )


def test_loaded_normalizer_defaults_to_frozen(tmp_path, observations):
    normalizer = ObservationNormalizer()
    normalizer.normalize(observations, update=True)
    normalizer.save(tmp_path)
    restored = ObservationNormalizer.load(tmp_path)
    assert restored.training is False


def test_manifest_records_every_required_field(tmp_path, observations):
    normalizer = ObservationNormalizer(
        dataset_fingerprint="fingerprint", dataset_version="2.0.0"
    )
    normalizer.normalize(observations, update=True)
    normalizer.save(tmp_path)

    manifest = json.loads((tmp_path / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    for key in (
        "observation_schema_version",
        "observation_dim",
        "count",
        "mean",
        "variance",
        "clip_range",
        "epsilon",
        "fit_split",
        "dataset_fingerprint",
        "dataset_version",
    ):
        assert key in manifest, key
    assert manifest["observation_schema_version"] == OBSERVATION_SCHEMA_VERSION
    assert manifest["observation_dim"] == OBSERVATION_DIM
    assert manifest["fit_split"] == "development"
    assert len(manifest["mean"]) == OBSERVATION_DIM
    assert (tmp_path / STATS_FILENAME).is_file()


def test_load_rejects_a_schema_mismatch(tmp_path, observations):
    normalizer = ObservationNormalizer()
    normalizer.normalize(observations, update=True)
    normalizer.save(tmp_path)

    manifest_path = tmp_path / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["observation_schema_version"] = "61d-v0.9.0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(NormalizationError, match="observation schema"):
        ObservationNormalizer.load(tmp_path)


def test_load_rejects_a_dimension_mismatch(tmp_path, observations):
    normalizer = ObservationNormalizer()
    normalizer.normalize(observations, update=True)
    normalizer.save(tmp_path)

    manifest_path = tmp_path / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["observation_dim"] = 61
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(NormalizationError, match="observation_dim"):
        ObservationNormalizer.load(tmp_path)


def test_load_rejects_statistics_fitted_on_another_split(tmp_path, observations):
    normalizer = ObservationNormalizer()
    normalizer.normalize(observations, update=True)
    normalizer.save(tmp_path)

    manifest_path = tmp_path / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["fit_split"] = "frozen_test"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(NormalizationError, match="fit_split"):
        ObservationNormalizer.load(tmp_path)


def test_load_rejects_a_dataset_fingerprint_mismatch(tmp_path, observations):
    normalizer = ObservationNormalizer(dataset_fingerprint="aaaa")
    normalizer.normalize(observations, update=True)
    normalizer.save(tmp_path)

    with pytest.raises(NormalizationError, match="dataset"):
        ObservationNormalizer.load(tmp_path, expected_dataset_fingerprint="bbbb")


def test_load_reports_missing_artifacts(tmp_path):
    with pytest.raises(NormalizationError, match="not found"):
        ObservationNormalizer.load(tmp_path)
