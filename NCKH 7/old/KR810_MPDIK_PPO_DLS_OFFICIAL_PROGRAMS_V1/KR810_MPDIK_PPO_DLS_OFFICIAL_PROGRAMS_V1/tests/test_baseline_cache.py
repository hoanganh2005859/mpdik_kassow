"""Baseline cache: key integrity, determinism, and stale-cache refusal."""

import json

import numpy as np
import pytest

from srpdik.baseline.cache import (
    METRIC_IMPLEMENTATION_VERSION,
    BaselineCache,
    BaselineKey,
    seed_fingerprint,
)
from srpdik.config import load_env_config
from srpdik.exceptions import BaselineCacheError


@pytest.fixture(scope="module")
def env_config():
    return load_env_config("base.json")


@pytest.fixture
def cache(model_context, env_config, success_tiers):
    return BaselineCache(
        model_context=model_context,
        dls_config=env_config.dls,
        dls_config_hash=env_config.component_hashes["dls"],
        dataset_fingerprint="fingerprint_a",
        split="development",
        success_tiers=success_tiers,
    )


def test_key_covers_every_required_component(cache, q_base):
    key = cache.make_key("traj_1", "trial_1", 0, q_base)
    keys = set(key.as_dict())
    assert keys == {
        "dataset_fingerprint",
        "split",
        "trajectory_id",
        "trial_id",
        "waypoint_id",
        "seed_fingerprint",
        "dls_config_hash",
        "metric_version",
    }


def test_key_digest_changes_with_every_component(cache, q_base):
    base = cache.make_key("traj_1", "trial_1", 0, q_base)
    variations = [
        cache.make_key("traj_2", "trial_1", 0, q_base),
        cache.make_key("traj_1", "trial_2", 0, q_base),
        cache.make_key("traj_1", "trial_1", 1, q_base),
        cache.make_key("traj_1", "trial_1", 0, q_base + 0.01),
    ]
    digests = {base.digest()} | {variation.digest() for variation in variations}
    assert len(digests) == len(variations) + 1


def test_seed_fingerprint_is_stable_and_rejects_non_finite(q_base):
    assert seed_fingerprint(q_base) == seed_fingerprint(q_base.copy())
    assert seed_fingerprint(q_base) != seed_fingerprint(q_base + 1e-6)
    with pytest.raises(BaselineCacheError, match="non-finite"):
        seed_fingerprint(np.array([np.nan] * 7))


def test_lookup_rejects_a_key_from_a_different_dls_config(cache, q_base):
    foreign = BaselineKey(
        dataset_fingerprint="fingerprint_a",
        split="development",
        trajectory_id="traj_1",
        trial_id="trial_1",
        waypoint_id=0,
        seed_fingerprint=seed_fingerprint(q_base),
        dls_config_hash="a_different_solver_config",
    )
    with pytest.raises(BaselineCacheError, match="DLS config hash"):
        cache.get(foreign)


def test_lookup_rejects_a_key_from_a_different_dataset_or_split(cache, q_base):
    for field, value, message in [
        ("dataset_fingerprint", "fingerprint_b", "dataset fingerprint"),
        ("split", "validation", "split"),
        ("metric_version", "old-metrics", "metric version"),
    ]:
        payload = cache.make_key("traj_1", "trial_1", 0, q_base).as_dict()
        payload[field] = value
        with pytest.raises(BaselineCacheError, match=message):
            cache.get(BaselineKey(**payload))


def test_solve_refuses_a_seed_that_does_not_match_the_key(cache, q_base, sample_target):
    key = cache.make_key("traj_1", "trial_1", 0, q_base)
    target_position, target_rotation = sample_target
    with pytest.raises(BaselineCacheError, match="seed fingerprint"):
        cache.solve(key, q_base + 0.5, target_position, target_rotation)


def test_solve_is_deterministic_and_caches(cache, q_base, sample_target):
    key = cache.make_key("traj_1", "trial_1", 0, q_base)
    target_position, target_rotation = sample_target

    first = cache.solve(key, q_base, target_position, target_rotation)
    assert cache.misses == 1 and cache.hits == 0

    second = cache.solve(key, q_base, target_position, target_rotation)
    assert cache.hits == 1
    assert first is second
    assert first.iterations == second.iterations
    np.testing.assert_array_equal(first.q_solution, second.q_solution)


def test_strict_get_raises_on_a_miss(cache, q_base):
    key = cache.make_key("traj_1", "trial_1", 5, q_base)
    with pytest.raises(BaselineCacheError, match="no baseline row"):
        cache.get(key)


def test_record_round_trips_through_disk(cache, model_context, env_config, success_tiers,
                                         q_base, sample_target, tmp_path):
    key = cache.make_key("traj_1", "trial_1", 0, q_base)
    target_position, target_rotation = sample_target
    original = cache.solve(key, q_base, target_position, target_rotation)

    path = cache.save(tmp_path / "baseline.json")
    reloaded = BaselineCache(
        model_context=model_context,
        dls_config=env_config.dls,
        dls_config_hash=env_config.component_hashes["dls"],
        dataset_fingerprint="fingerprint_a",
        split="development",
        success_tiers=success_tiers,
    )
    assert reloaded.load(path) == 1

    restored = reloaded.get(key)
    assert restored.iterations == original.iterations
    assert restored.standard_success == original.standard_success
    np.testing.assert_allclose(restored.q_solution, original.q_solution, rtol=0, atol=0)


def test_stale_cache_is_rejected_on_load(cache, model_context, env_config, success_tiers,
                                         q_base, sample_target, tmp_path):
    key = cache.make_key("traj_1", "trial_1", 0, q_base)
    target_position, target_rotation = sample_target
    cache.solve(key, q_base, target_position, target_rotation)
    path = cache.save(tmp_path / "baseline.json")

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["header"]["dls_config_hash"] = "a_stale_solver_config"
    path.write_text(json.dumps(payload), encoding="utf-8")

    other = BaselineCache(
        model_context=model_context,
        dls_config=env_config.dls,
        dls_config_hash=env_config.component_hashes["dls"],
        dataset_fingerprint="fingerprint_a",
        split="development",
        success_tiers=success_tiers,
    )
    with pytest.raises(BaselineCacheError, match="stale baseline cache"):
        other.load(path)


def test_record_exposes_no_protected_reference(cache, q_base, sample_target):
    """``q_solution`` here is the solver's own output, never a dataset reference."""
    key = cache.make_key("traj_1", "trial_1", 0, q_base)
    target_position, target_rotation = sample_target
    record = cache.solve(key, q_base, target_position, target_rotation)
    row = record.as_row()
    assert not {"q_reference", "q_target_reference", "waypoint_reachable"} & set(row)
    assert record.key.metric_version == METRIC_IMPLEMENTATION_VERSION
