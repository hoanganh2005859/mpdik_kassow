"""End-to-end training CLI: a real (tiny) run, its artifacts, its refusals and its resume.

Nothing here is mocked. Every run in this file drives the full stack -- 62-D observation, actor,
residual mapping, safety filter, one complete locked DLS solve per step, PPO update, checkpoint,
reload, deterministic evaluation. The configs are small so the suite stays fast; they are not
fake, and a passing test here really does mean the pipeline executes.
"""

import json

import numpy as np
import pytest

from srpdik.constants import ACTION_DIM, OBSERVATION_DIM

pytest.importorskip("torch", reason="training CLI tests require torch")
pytest.importorskip("stable_baselines3", reason="training CLI tests require stable-baselines3")

from srpdik.cli.train import EXIT_REFUSED, main  # noqa: E402
from srpdik.paths import config_path  # noqa: E402


def _tiny_config(tmp_path, **overrides):
    """A complete, genuinely runnable training config sized for a test."""
    payload = json.loads(config_path("ppo_smoke.json").read_text(encoding="utf-8"))
    payload["ppo"].update({"n_steps": 32, "batch_size": 16, "n_epochs": 2})
    payload["run"].update({"total_timesteps": 64, "seed": 3})
    payload["sampler"].update(
        {"trajectory_limit": 1, "trial_limit": 3, "max_burn_in_waypoints": 1}
    )
    payload["evaluation"].update({"num_episodes": 2, "horizon": 1, "seed": 11})
    payload["checkpoint"]["interval_steps"] = 32
    payload["curriculum"]["stages"] = [
        {
            "stage_id": "h1",
            "horizon": 1,
            "timestep_budget": 64,
            "initialization_episode_fraction": 0.5,
            "evaluation_interval_steps": 32,
            "checkpoint_interval_steps": 32,
            "acceptance_gate": {
                "min_evaluations": 1,
                "max_degradation_rate": 1.0,
                "min_standard_success_rate": 0.0,
                "max_safety_fallback_rate": 1.0,
                "require_finite_metrics": True,
            },
            "rollback_policy": "restore_best_checkpoint",
            "max_retries": 1,
        }
    ]
    for key, value in overrides.items():
        payload[key] = value

    path = tmp_path / "tiny_train.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory, dataset_root):
    """One real training run, shared by the tests that inspect its artifacts."""
    tmp_path = tmp_path_factory.mktemp("smoke_run")
    config = _tiny_config(tmp_path)
    output = tmp_path / "run"
    exit_code = main(
        [
            "--config", str(config),
            "--dataset-root", str(dataset_root),
            "--output", str(output),
            "--seed", "3",
        ]
    )
    return exit_code, output, config


# ---------------------------------------------------------------------------------------
# the run itself
# ---------------------------------------------------------------------------------------


def test_smoke_training_exits_zero(smoke_run):
    exit_code, _, _ = smoke_run
    assert exit_code == 0


def test_every_required_artifact_is_written(smoke_run):
    _, output, _ = smoke_run
    for relative in (
        "configs/resolved_config.json",
        "metadata/run_manifest.json",
        "metadata/seed_manifest.json",
        "metadata/package_versions.txt",
        "metadata/source_state.json",
        "metadata/training_result.json",
        "curriculum/curriculum_state.json",
        "normalization/observation_stats.npz",
        "normalization/normalization_manifest.json",
        "models/final_model.zip",
        "logs/training_metrics.csv",
        "logs/evaluation_history.csv",
        "logs/episode_samples.csv",
        "logs/safety_metrics.csv",
        "logs/action_metrics.csv",
        "logs/step_metrics.csv",
    ):
        assert (output / relative).is_file(), relative


def test_resolved_config_records_the_cli_overrides(smoke_run):
    _, output, _ = smoke_run
    resolved = json.loads((output / "configs" / "resolved_config.json").read_text(encoding="utf-8"))
    assert resolved["seed"] == 3
    assert resolved["split"] == "development"
    assert resolved["total_timesteps"] == 64
    assert "--seed" in resolved["command"]
    assert resolved["dataset_root"]


def test_run_manifest_binds_dataset_and_schema(smoke_run):
    _, output, _ = smoke_run
    manifest = json.loads((output / "metadata" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["split"] == "development"
    assert manifest["dataset"]["fingerprint"]
    assert manifest["schema"]["observation_dim"] == OBSERVATION_DIM
    assert manifest["schema"]["action_dim"] == ACTION_DIM
    assert manifest["known_limitations"]


def test_a_full_dls_solve_ran_on_every_step(smoke_run):
    """The environment was real: every logged step carries a solver iteration count."""
    import csv

    _, output, _ = smoke_run
    with open(output / "logs" / "step_metrics.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 64
    assert all(int(row["hybrid_iterations"]) >= 1 for row in rows)
    assert all(int(row["baseline_iterations"]) >= 1 for row in rows)


def test_no_step_produced_a_non_finite_reward_or_action(smoke_run):
    import csv

    _, output, _ = smoke_run
    with open(output / "logs" / "step_metrics.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            assert np.isfinite(float(row["reward_total"]))
    with open(output / "logs" / "action_metrics.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            assert np.isfinite(float(row["action_norm"]))
            assert float(row["action_max_abs"]) <= 1.0 + 1e-6


def test_ppo_losses_are_finite(smoke_run):
    import csv

    _, output, _ = smoke_run
    with open(output / "logs" / "training_metrics.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, "no PPO update was logged"
    for row in rows:
        for column in ("policy_gradient_loss", "value_loss", "entropy_loss", "approx_kl"):
            if row[column]:
                assert np.isfinite(float(row[column])), column


def test_evaluation_history_is_deterministic_and_finite(smoke_run):
    import csv

    _, output, _ = smoke_run
    with open(output / "logs" / "evaluation_history.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, "no development evaluation was recorded"
    for row in rows:
        assert row["all_metrics_finite"] == "True"
        assert np.isfinite(float(row["mean_reward"]))
        assert 0.0 <= float(row["degradation_rate"]) <= 1.0
        assert 0.0 <= float(row["safety_fallback_rate"]) <= 1.0


def test_episode_samples_record_the_sampled_ids(smoke_run):
    import csv

    _, output, _ = smoke_run
    with open(output / "logs" / "episode_samples.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert all(row["trial_id"] for row in rows)
    assert {row["expected_mode"] for row in rows} <= {"initialization", "tracking"}


def test_safety_metrics_use_only_locked_reasons(smoke_run):
    import csv

    from srpdik.policy.safety_filter import SafetyReason

    _, output, _ = smoke_run
    with open(output / "logs" / "safety_metrics.csv", encoding="utf-8", newline="") as handle:
        reasons = {row["reason"] for row in csv.DictReader(handle)}
    assert reasons <= SafetyReason.ALL


def test_curriculum_state_is_persisted(smoke_run):
    _, output, _ = smoke_run
    state = json.loads((output / "curriculum" / "curriculum_state.json").read_text(encoding="utf-8"))
    assert state["global_timestep"] >= 64
    assert state["curriculum_hash"]


def test_normalization_manifest_is_fitted_on_development(smoke_run):
    _, output, _ = smoke_run
    manifest = json.loads(
        (output / "normalization" / "normalization_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["fit_split"] == "development"
    assert manifest["observation_dim"] == OBSERVATION_DIM
    assert manifest["count"] > 0


# ---------------------------------------------------------------------------------------
# the saved model is usable
# ---------------------------------------------------------------------------------------


def test_saved_model_and_normalization_reload_and_drive_an_environment_step(
    smoke_run, dataset_root
):
    """The whole point of a checkpoint: load it back and take a real step with it."""
    from srpdik.config import load_env_config
    from srpdik.training.config import load_training_config
    from srpdik.training.env_factory import build_dataset, build_sampler, build_single_env
    from srpdik.training.normalization import ObservationNormalizer
    from srpdik.training.ppo_factory import load_ppo, predict_action

    _, output, config_path_used = smoke_run
    config = load_training_config(config_path_used)

    normalizer = ObservationNormalizer.load(output / "normalization")
    assert normalizer.training is False

    dataset = build_dataset(dataset_root, config.split)
    sampler = build_sampler(dataset, config, stage_id="reload", horizon=1)
    env = build_single_env(
        dataset_root, load_env_config(config.env_config_name), sampler, normalizer=normalizer
    )

    model = load_ppo(output / "models" / "final_model.zip", device="cpu")

    observation, _ = env.reset()
    assert observation.shape == (OBSERVATION_DIM,)
    action = predict_action(model, observation, deterministic=True)
    assert action.shape == (ACTION_DIM,)

    count_before = normalizer.count
    _, reward, _, _, info = env.step(action)
    assert np.isfinite(reward)
    assert info["hybrid"]["iterations"] >= 1
    assert normalizer.count == count_before, "a frozen normalizer must not fit during inference"
    env.close()


def test_best_model_manifest_declares_its_selection_rule(smoke_run):
    _, output, _ = smoke_run
    best = output / "models" / "best_model.manifest.json"
    if not best.is_file():
        pytest.skip("no evaluation improved on the initial policy in this tiny run")
    manifest = json.loads(best.read_text(encoding="utf-8"))
    assert manifest["kind"] == "best"
    assert any("engineering" in note for note in manifest["notes"])


# ---------------------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------------------


def test_resume_continues_from_the_saved_timestep(tmp_path, dataset_root):
    config = _tiny_config(tmp_path)
    output = tmp_path / "resumable"

    assert main(
        ["--config", str(config), "--dataset-root", str(dataset_root),
         "--output", str(output), "--total-timesteps", "32"]
    ) == 0
    first = json.loads((output / "curriculum" / "curriculum_state.json").read_text(encoding="utf-8"))
    assert first["global_timestep"] >= 32

    assert main(
        ["--config", str(config), "--dataset-root", str(dataset_root),
         "--output", str(output), "--total-timesteps", "32", "--resume"]
    ) == 0
    second = json.loads((output / "curriculum" / "curriculum_state.json").read_text(encoding="utf-8"))
    assert second["global_timestep"] > first["global_timestep"]


def test_resume_refuses_a_missing_checkpoint(tmp_path, dataset_root):
    config = _tiny_config(tmp_path)
    exit_code = main(
        ["--config", str(config), "--dataset-root", str(dataset_root),
         "--output", str(tmp_path / "empty_run"), "--resume"]
    )
    assert exit_code == EXIT_REFUSED


# ---------------------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------------------


def test_frozen_test_dataset_path_is_refused(tmp_path, dataset_root):
    frozen = tmp_path / "KR810_frozen_test_export"
    frozen.mkdir()
    exit_code = main(
        ["--config", str(_tiny_config(tmp_path)), "--dataset-root", str(frozen),
         "--output", str(tmp_path / "out")]
    )
    assert exit_code == EXIT_REFUSED


def test_frozen_test_split_is_refused_in_the_config(tmp_path, dataset_root):
    config = _tiny_config(tmp_path)
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["run"]["split"] = "frozen_test"
    config.write_text(json.dumps(payload), encoding="utf-8")

    exit_code = main(
        ["--config", str(config), "--dataset-root", str(dataset_root),
         "--output", str(tmp_path / "out")]
    )
    assert exit_code == EXIT_REFUSED


def test_nonexistent_dataset_root_is_refused(tmp_path):
    exit_code = main(
        ["--config", str(_tiny_config(tmp_path)), "--dataset-root", str(tmp_path / "nope"),
         "--output", str(tmp_path / "out")]
    )
    assert exit_code == EXIT_REFUSED


def test_occupied_output_directory_is_refused_without_a_flag(tmp_path, dataset_root):
    config = _tiny_config(tmp_path)
    output = tmp_path / "occupied"
    assert main(
        ["--config", str(config), "--dataset-root", str(dataset_root),
         "--output", str(output), "--total-timesteps", "32"]
    ) == 0
    assert main(
        ["--config", str(config), "--dataset-root", str(dataset_root), "--output", str(output)]
    ) == EXIT_REFUSED


def test_resume_and_overwrite_are_mutually_exclusive(tmp_path, dataset_root):
    exit_code = main(
        ["--config", str(_tiny_config(tmp_path)), "--dataset-root", str(dataset_root),
         "--output", str(tmp_path / "out"), "--resume", "--overwrite"]
    )
    assert exit_code == EXIT_REFUSED


def test_invalid_rollout_shape_is_refused(tmp_path, dataset_root):
    config = _tiny_config(tmp_path)
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["ppo"]["n_steps"] = 30
    payload["ppo"]["batch_size"] = 16
    config.write_text(json.dumps(payload), encoding="utf-8")

    exit_code = main(
        ["--config", str(config), "--dataset-root", str(dataset_root),
         "--output", str(tmp_path / "out")]
    )
    assert exit_code == EXIT_REFUSED


def test_dry_run_validates_without_training(tmp_path, dataset_root):
    output = tmp_path / "dry"
    assert main(
        ["--config", str(_tiny_config(tmp_path)), "--dataset-root", str(dataset_root),
         "--output", str(output), "--dry-run"]
    ) == 0
    assert (output / "configs" / "resolved_config.json").is_file()
    assert not (output / "models" / "final_model.zip").exists()
