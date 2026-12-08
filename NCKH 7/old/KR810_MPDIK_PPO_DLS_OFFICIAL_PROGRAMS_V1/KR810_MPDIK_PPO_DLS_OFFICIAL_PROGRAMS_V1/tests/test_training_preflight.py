"""The training preflight, and the guarantee that it did not disturb the Phase-1 one.

The Phase-1 command is a published gate: 15 checks, exit 0. Adding the training layer as a
separate command rather than a flag is what keeps that true, and the first test here asserts it
directly instead of trusting that nothing was touched.
"""

import pytest

from srpdik.cli.preflight import run_preflight

pytest.importorskip("torch", reason="training preflight requires torch")
pytest.importorskip("stable_baselines3", reason="training preflight requires stable-baselines3")

from srpdik.cli.train_preflight import EXIT_OK, main, run_training_preflight  # noqa: E402

PHASE1_CHECKS = {
    "dependencies",
    "package_imports",
    "independence_from_reference_repo",
    "config_load_and_validate",
    "kr810_model_load",
    "forward_kinematics",
    "jacobian_6x7",
    "locked_dls_solve",
    "dataset_manifest",
    "dataset_development_files",
    "frozen_split_denied",
    "environment_reset",
    "environment_step",
    "zero_action_identity",
    "output_writable",
}

TRAINING_CHECKS = {
    "training_dependencies",
    "training_config_validate",
    "training_split_guard",
    "normalization_save_load",
    "training_environment_stack",
    "ppo_model_creation",
    "actor_inference",
    "checkpoint_save_load",
    "actor_driven_environment_step",
    "training_output_writable",
}


@pytest.fixture(scope="module")
def report(tmp_path_factory, dataset_root):
    return run_training_preflight(
        dataset_root, output_dir=tmp_path_factory.mktemp("train_preflight")
    )


def test_phase1_preflight_still_reports_exactly_its_own_checks(dataset_root, tmp_path):
    phase1 = run_preflight(dataset_root, config_name="smoke_env.json", output_dir=tmp_path)
    assert {check.name for check in phase1.checks} == PHASE1_CHECKS
    assert len(phase1.checks) == 15
    assert phase1.ok


def test_training_preflight_passes(report):
    failures = {check.name: check.error for check in report.failed}
    assert report.ok, f"training preflight failures: {failures}"


def test_training_preflight_covers_both_layers(report):
    names = {check.name for check in report.checks}
    assert PHASE1_CHECKS <= names
    assert TRAINING_CHECKS <= names


def test_training_preflight_cli_exits_zero(dataset_root, tmp_path):
    assert main(["--dataset-root", str(dataset_root), "--output-dir", str(tmp_path)]) == EXIT_OK


def test_actor_driven_step_reports_a_real_solve(report):
    check = next(c for c in report.checks if c.name == "actor_driven_environment_step")
    assert check.passed
    assert "dls_iterations=" in check.detail


# ---------------------------------------------------------------------------------------
# deterministic development evaluation
# ---------------------------------------------------------------------------------------


def test_development_evaluation_is_reproducible_and_leaves_statistics_frozen(
    dataset_root, tmp_path
):
    import numpy as np

    from srpdik.config import load_env_config
    from srpdik.training.config import load_training_config
    from srpdik.training.env_factory import build_dataset, build_vec_env
    from srpdik.training.evaluation import DevelopmentEvaluator
    from srpdik.training.normalization import ObservationNormalizer
    from srpdik.training.ppo_factory import create_ppo

    config = load_training_config("ppo_smoke.json", overrides={"trial_limit": 3})
    env_config = load_env_config(config.env_config_name)
    dataset = build_dataset(dataset_root, config.split)

    normalizer = ObservationNormalizer(
        dataset_fingerprint=dataset.manifest_fingerprint(), dataset_version=dataset.version
    )
    normalizer.normalize(
        np.random.default_rng(0).normal(size=(64, 62)), update=True
    )

    vec_env, _ = build_vec_env(
        dataset_root, env_config, config, dataset=dataset, normalizer=normalizer, n_envs=1,
        horizon=1,
    )
    model = create_ppo(vec_env, config.ppo, seed=0, device="cpu")

    evaluator = DevelopmentEvaluator(
        dataset_root, env_config, config, dataset, normalizer=normalizer
    )
    try:
        count_before = normalizer.count
        first = evaluator.run(model)
        assert normalizer.count == count_before, "evaluation fitted the normalizer"
        assert first["split"] == "development"
        assert first["all_metrics_finite"]
        assert first["num_steps"] > 0

        second = evaluator.run(model)
        assert first["mean_reward"] == pytest.approx(second["mean_reward"])
        assert first["standard_success_rate"] == pytest.approx(second["standard_success_rate"])
        assert normalizer.count == count_before
    finally:
        evaluator.close()
        vec_env.close()


def test_evaluation_set_is_fixed_across_runs(dataset_root):
    from srpdik.config import load_env_config
    from srpdik.training.config import load_training_config
    from srpdik.training.env_factory import build_dataset
    from srpdik.training.evaluation import DevelopmentEvaluator

    config = load_training_config("ppo_smoke.json")
    env_config = load_env_config(config.env_config_name)
    dataset = build_dataset(dataset_root, config.split)

    first = DevelopmentEvaluator(dataset_root, env_config, config, dataset)
    second = DevelopmentEvaluator(dataset_root, env_config, config, dataset)
    try:
        assert first.episode_summary()["trial_ids"] == second.episode_summary()["trial_ids"]
        assert first.num_episodes == config.evaluation.num_episodes
    finally:
        first.close()
        second.close()
