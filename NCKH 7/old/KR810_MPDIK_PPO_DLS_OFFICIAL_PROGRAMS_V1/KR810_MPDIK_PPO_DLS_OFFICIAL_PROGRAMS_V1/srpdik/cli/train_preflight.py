"""Training preflight: verify this installation can actually run a PPO training step.

    python -m srpdik.cli.train_preflight --dataset-root PATH

Runs the Phase-1 preflight **unchanged** and then appends the training-layer checks: torch and
Stable-Baselines3 present, a training config that validates, the wrapped environment stack, PPO
model creation, one actor inference on a real observation, a temporary checkpoint save/load, a
temporary normalization save/load, output writability and the development-only split.

It is a separate command rather than a flag on ``srpdik.cli.preflight`` on purpose: the Phase-1
command is a published gate whose 15 checks and their output are relied on, and extending it in
place would have quietly changed both. This one re-runs those 15 and reports the union, so a
failure in either layer is visible from a single command.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

from srpdik.cli.preflight import EXIT_FAILED, EXIT_OK, PreflightReport, _print_report, run_preflight
from srpdik.constants import ACTION_DIM, OBSERVATION_DIM, SPLIT_DEVELOPMENT


def run_training_preflight(
    dataset_root: Path,
    config_name: str = "ppo_smoke.json",
    env_config_name: str = "smoke_env.json",
    output_dir: Optional[Path] = None,
) -> PreflightReport:
    """Phase-1 preflight plus the training checks. Never raises; failures are recorded."""
    report = run_preflight(dataset_root, config_name=env_config_name, output_dir=output_dir)
    state: dict = {}

    def check_training_dependencies() -> str:
        import stable_baselines3
        import torch

        return (
            f"torch=={torch.__version__}, "
            f"stable_baselines3=={stable_baselines3.__version__}"
        )

    dependencies_ok = report.add("training_dependencies", check_training_dependencies)

    def check_training_config() -> str:
        from srpdik.training.config import load_training_config

        config = load_training_config(config_name)
        state["config"] = config
        config.ppo.validate_against_rollout(config.n_envs)
        return (
            f"{config_name}: {len(config.curriculum)} stage(s), "
            f"n_steps={config.ppo.n_steps} batch={config.ppo.batch_size} "
            f"hash={config.config_hash[:8]}"
        )

    config_ok = report.add("training_config_validate", check_training_config)

    def check_development_only() -> str:
        from srpdik.data.split_guard import is_split_access_allowed

        config = state["config"]
        if config.split != SPLIT_DEVELOPMENT:
            raise RuntimeError(f"training split is {config.split!r}, expected development")
        if is_split_access_allowed("frozen_test", training_mode=True):
            raise RuntimeError("frozen_test was NOT denied by the split guard")
        if is_split_access_allowed("validation", training_mode=True):
            raise RuntimeError("validation was NOT denied in training mode")
        return "development only; validation and frozen_test denied"

    if config_ok:
        report.add("training_split_guard", check_development_only)

    def check_normalization_round_trip() -> str:
        from srpdik.training.normalization import ObservationNormalizer

        config = state["config"]
        normalizer = ObservationNormalizer(
            clip_range=config.normalization.clip_range,
            epsilon=config.normalization.epsilon,
            exclude_indices=config.normalization.exclude_indices,
        )
        rng = np.random.default_rng(0)
        batch = rng.normal(size=(128, OBSERVATION_DIM))
        normalizer.normalize(batch, update=True)

        with tempfile.TemporaryDirectory(prefix="srpdik_norm_") as directory:
            normalizer.save(directory)
            restored = ObservationNormalizer.load(directory)
            if not np.allclose(restored.normalize(batch[:4]), normalizer.normalize(batch[:4])):
                raise RuntimeError("normalization round trip changed the transform")
            count = restored.count

        with normalizer.frozen():
            normalizer.normalize(batch, update=True)
        if normalizer.count != count:
            raise RuntimeError("statistics updated while frozen")
        return f"saved/loaded {int(count)} samples; frozen mode holds statistics"

    if config_ok:
        report.add("normalization_save_load", check_normalization_round_trip)

    def check_environment_stack() -> str:
        from srpdik.config import load_env_config
        from srpdik.training.env_factory import build_dataset, build_vec_env

        config = state["config"]
        dataset = build_dataset(dataset_root, config.split)
        env_config = load_env_config(config.env_config_name)
        stage = config.curriculum.stage(0)
        vec_env, samplers = build_vec_env(
            dataset_root,
            env_config,
            config,
            dataset=dataset,
            n_envs=1,
            stage_id=stage.stage_id,
            horizon=stage.horizon,
            initialization_episode_fraction=stage.initialization_episode_fraction,
        )
        observation = vec_env.reset()
        if observation.shape != (1, OBSERVATION_DIM):
            raise RuntimeError(f"vec observation shape {observation.shape} != (1, {OBSERVATION_DIM})")
        if not np.all(np.isfinite(observation)):
            raise RuntimeError("vec reset observation contains non-finite values")

        state["vec_env"] = vec_env
        state["env_config"] = env_config
        state["dataset"] = dataset
        return (
            f"stage={stage.stage_id} horizon={stage.horizon}, "
            f"pool={samplers[0].pool_summary()['num_trials']} trials"
        )

    env_ok = config_ok and dependencies_ok and report.add(
        "training_environment_stack", check_environment_stack
    )

    def check_model_creation() -> str:
        from srpdik.training.ppo_factory import create_ppo, describe_policy

        config = state["config"]
        model = create_ppo(
            state["vec_env"], config.ppo, seed=config.seed, device=config.device
        )
        state["model"] = model
        summary = describe_policy(model)
        if summary["observation_dim"] != OBSERVATION_DIM or summary["action_dim"] != ACTION_DIM:
            raise RuntimeError(f"policy dimensions are wrong: {summary}")
        return (
            f"{summary['policy_class']} {config.ppo.actor_hidden_layers}/"
            f"{config.ppo.critic_hidden_layers}, "
            f"{summary['trainable_parameters']} trainable parameters on {summary['device']}"
        )

    model_ok = env_ok and report.add("ppo_model_creation", check_model_creation)

    def check_actor_inference() -> str:
        from srpdik.training.ppo_factory import predict_action

        model = state["model"]
        observation = state["vec_env"].reset()[0]
        action = predict_action(model, observation, deterministic=True)
        if action.shape != (ACTION_DIM,):
            raise RuntimeError(f"action shape {action.shape} != ({ACTION_DIM},)")
        if not np.all(np.isfinite(action)):
            raise RuntimeError("actor produced a non-finite action")
        if not (np.all(action >= -1.0) and np.all(action <= 1.0)):
            raise RuntimeError(f"action outside [-1, 1]: {action}")
        repeated = predict_action(model, observation, deterministic=True)
        if not np.array_equal(action, repeated):
            raise RuntimeError("deterministic inference is not repeatable")
        return f"action={np.array2string(action, precision=4)} (deterministic, repeatable)"

    if model_ok:
        report.add("actor_inference", check_actor_inference)

        def check_checkpoint_round_trip() -> str:
            from srpdik.training.ppo_factory import load_ppo, predict_action

            model = state["model"]
            observation = state["vec_env"].reset()[0]
            before = predict_action(model, observation, deterministic=True)
            with tempfile.TemporaryDirectory(prefix="srpdik_ckpt_") as directory:
                path = Path(directory) / "preflight_model.zip"
                model.save(str(path))
                if not path.is_file():
                    raise RuntimeError(f"model save produced no file at {path}")
                size_kb = path.stat().st_size / 1024.0
                restored = load_ppo(path, state["vec_env"], device=state["config"].device)
                after = predict_action(restored, observation, deterministic=True)
            if not np.array_equal(before, after):
                raise RuntimeError("reloaded model changed its deterministic action")
            return f"saved and reloaded ({size_kb:.0f} KiB); deterministic action preserved"

        report.add("checkpoint_save_load", check_checkpoint_round_trip)

        def check_one_training_step() -> str:
            """One real environment transition driven by the actor: residual -> safety -> DLS."""
            from srpdik.training.ppo_factory import predict_action

            vec_env = state["vec_env"]
            observation = vec_env.reset()
            action = predict_action(state["model"], observation[0], deterministic=True)
            observations, rewards, dones, infos = vec_env.step(
                np.asarray([action], dtype=np.float32)
            )
            if not np.all(np.isfinite(observations)):
                raise RuntimeError("step observation contains non-finite values")
            if not np.all(np.isfinite(rewards)):
                raise RuntimeError("step reward is non-finite")
            info = infos[0]
            hybrid = info.get("hybrid", {})
            if not hybrid:
                raise RuntimeError("no locked DLS result in info: the solver did not run")
            return (
                f"reward={float(rewards[0]):.4f}, safety={info['safety']['reason']}, "
                f"dls_iterations={hybrid['iterations']}"
            )

        report.add("actor_driven_environment_step", check_one_training_step)

    def check_output_writable() -> str:
        target = (
            Path(output_dir)
            if output_dir
            else Path(tempfile.gettempdir()) / "srpdik_train_preflight"
        )
        for name in ("models", "normalization", "logs", "configs", "metadata", "curriculum"):
            (target / name).mkdir(parents=True, exist_ok=True)
        probe = target / "models" / ".srpdik_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return f"run layout writable under {target}"

    report.add("training_output_writable", check_output_writable)

    vec_env = state.get("vec_env")
    if vec_env is not None:
        try:
            vec_env.close()
        except Exception:  # noqa: BLE001 - closing must not turn a pass into a failure
            pass
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.train_preflight",
        description="Verify that this installation can run SR-PPO-DLS PPO training.",
    )
    parser.add_argument("--dataset-root", type=Path, default=None, help="Dataset v2 root.")
    parser.add_argument(
        "--discover", action="store_true", help="Auto-discover a Dataset v2 root."
    )
    parser.add_argument(
        "--config", default="ppo_smoke.json", help="Training config to validate."
    )
    parser.add_argument(
        "--env-config", default="smoke_env.json", help="Environment config for the Phase-1 checks."
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to test.")
    parser.add_argument("--json", type=Path, default=None, help="Also write the report as JSON.")
    args = parser.parse_args(argv)

    dataset_root = args.dataset_root
    if dataset_root is None:
        if not args.discover:
            parser.error("--dataset-root is required (or pass --discover)")
        from srpdik.data.discovery import discover_dataset_root

        try:
            dataset_root = discover_dataset_root()
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] dataset_discovery  {type(exc).__name__}: {exc}")
            return EXIT_FAILED
        print(f"discovered dataset root: {dataset_root}")

    print(f"dataset root:   {dataset_root}")
    print(f"train config:   {args.config}")
    print(f"env config:     {args.env_config}\n")

    report = run_training_preflight(
        Path(dataset_root),
        config_name=args.config,
        env_config_name=args.env_config,
        output_dir=args.output_dir,
    )
    _print_report(report)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"report written to {args.json}")

    return EXIT_OK if report.ok else EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
