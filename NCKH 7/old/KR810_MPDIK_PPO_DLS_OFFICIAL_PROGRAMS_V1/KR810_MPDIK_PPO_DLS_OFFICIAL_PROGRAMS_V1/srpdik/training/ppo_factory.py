"""The single seam between this project and Stable-Baselines3.

Every SB3 symbol the training stack uses is imported here. Callers pass a validated
:class:`~srpdik.training.config.PPOConfig` and get back a model; nothing outside this module
touches ``policy_kwargs``, ``net_arch``, activation classes or SB3's constructor signature. When
SB3 changes, this file is the only one that has to.

What the policy is, and is not:

- **One shared actor-critic** for both initialization and tracking. The mode is a feature of the
  observation (``is_trial_start``, index 61), not a separate network. Two policies, a recurrent
  policy, or a multi-agent decomposition are all out of scope for this method and are rejected at
  config-validation time.
- **The actor emits a ∈ [-1,1]^7**, a *residual seed correction*. It is not an IK solution. Its
  output is mapped by ``map_action_to_seed``, gated by the safety filter, and only then handed to
  the full locked DLS solve.
- Actions are sampled during training and taken deterministically (the distribution mean) during
  every evaluation, which is what makes an evaluation comparable across checkpoints.

SB3 imports are deferred into the functions so that importing ``srpdik.training`` -- and hence
running the Phase-1 test suite -- does not require torch to be installed.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from srpdik.constants import ACTION_DIM, OBSERVATION_DIM
from srpdik.exceptions import TrainingConfigError
from srpdik.training.config import PPOConfig


def _activation_class(name: str):
    import torch.nn as nn

    table = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "gelu": nn.GELU}
    if name not in table:
        raise TrainingConfigError(f"unsupported activation {name!r}; known: {sorted(table)}")
    return table[name]


def build_policy_kwargs(config: PPOConfig) -> Dict[str, Any]:
    """Translate the validated policy block into SB3 ``policy_kwargs``."""
    return {
        "net_arch": {
            "pi": list(config.actor_hidden_layers),
            "vf": list(config.critic_hidden_layers),
        },
        "activation_fn": _activation_class(config.activation),
        "ortho_init": bool(config.ortho_init),
        "log_std_init": float(config.log_std_init),
    }


def assert_spaces(env) -> None:
    """The env must present exactly the locked 62-D observation and 7-D bounded action."""
    observation_space = env.observation_space
    action_space = env.action_space

    if tuple(observation_space.shape) != (OBSERVATION_DIM,):
        raise TrainingConfigError(
            f"environment observation space {observation_space.shape} != ({OBSERVATION_DIM},)"
        )
    if tuple(action_space.shape) != (ACTION_DIM,):
        raise TrainingConfigError(
            f"environment action space {action_space.shape} != ({ACTION_DIM},)"
        )
    low = np.asarray(action_space.low, dtype=np.float64)
    high = np.asarray(action_space.high, dtype=np.float64)
    if not (np.allclose(low, -1.0) and np.allclose(high, 1.0)):
        raise TrainingConfigError(
            f"action space must be [-1, 1]^{ACTION_DIM}; got low={low}, high={high}"
        )


def create_ppo(
    env,
    config: PPOConfig,
    *,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    verbose: int = 0,
    tensorboard_log: Optional[str] = None,
):
    """Construct an SB3 ``PPO`` from the validated config, bound to ``env``."""
    from stable_baselines3 import PPO

    assert_spaces(env)
    n_envs = getattr(env, "num_envs", 1)
    config.validate_against_rollout(n_envs)

    return PPO(
        policy=config.policy_class,
        env=env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        clip_range_vf=config.clip_range_vf,
        normalize_advantage=config.normalize_advantage,
        ent_coef=config.ent_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        target_kl=config.target_kl,
        use_sde=False,
        policy_kwargs=build_policy_kwargs(config),
        seed=int(config.seed if seed is None else seed),
        device=str(device or config.device),
        verbose=int(verbose),
        tensorboard_log=tensorboard_log,
    )


def load_ppo(path: Union[str, Path], env=None, *, device: str = "cpu", **kwargs):
    """Load a saved PPO model, optionally rebinding it to ``env``."""
    from stable_baselines3 import PPO

    if env is not None:
        assert_spaces(env)
    return PPO.load(str(path), env=env, device=device, **kwargs)


def predict_action(model, observation, *, deterministic: bool = True) -> np.ndarray:
    """One forward pass. ``deterministic=True`` returns the distribution mean, not a sample."""
    action, _ = model.predict(np.asarray(observation), deterministic=bool(deterministic))
    return np.asarray(action)


def instrument_policy_inference(model, clock) -> None:
    """Time the actor's forward pass and publish it on the run clock.

    The wrapper builds a step's log row immediately after ``env.step``, which happens right after
    the forward pass for that same step, so the value the row reads is the inference time for
    that step -- not an average and not the previous step's.

    Wrapping ``policy.forward`` is done here because this module is the project's only SB3 seam.
    The wrap is idempotent: calling it twice does not nest two timers.
    """
    policy = model.policy
    if getattr(policy, "_srpdik_instrumented", False):
        return
    import time as _time

    original_forward = policy.forward

    def timed_forward(*args, **kwargs):
        started = _time.perf_counter()
        try:
            return original_forward(*args, **kwargs)
        finally:
            clock.policy_inference_time_ms = (_time.perf_counter() - started) * 1000.0

    policy.forward = timed_forward
    policy._srpdik_instrumented = True


def describe_policy(model) -> dict:
    """Shape/parameter summary for the run manifest and the training preflight."""
    policy = model.policy
    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    return {
        "policy_class": type(policy).__name__,
        "observation_dim": int(np.prod(model.observation_space.shape)),
        "action_dim": int(np.prod(model.action_space.shape)),
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "device": str(model.device),
        "n_steps": int(model.n_steps),
        "batch_size": int(model.batch_size),
    }
