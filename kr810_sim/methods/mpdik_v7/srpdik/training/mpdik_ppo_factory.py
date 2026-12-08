"""The single seam between KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D and Stable-Baselines3.

Mirrors ``srpdik.training.ppo_factory`` (the legacy SR-PPO seam) but is pinned to the MPDIK-V6
20-D target-aware observation / 7-D absolute-DLS-seed action spaces via
``srpdik.mpdik_config.MPDIKPPOConfig``. SB3 imports are deferred into functions so importing this
module never requires torch.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from srpdik.exceptions import SRPDIKConfigError
from srpdik.mpdik_config import MPDIKPPOConfig
from srpdik.mpdik_constants import ACTION_DIM, OBSERVATION_DIM


def _activation_class(name: str):
    import torch.nn as nn

    table = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "gelu": nn.GELU}
    if name not in table:
        raise SRPDIKConfigError(f"unsupported activation {name!r}; known: {sorted(table)}")
    return table[name]


def build_policy_kwargs(config: MPDIKPPOConfig) -> Dict[str, Any]:
    return {
        "net_arch": {
            "pi": list(config.actor_hidden_layers),
            "vf": list(config.critic_hidden_layers),
        },
        "activation_fn": _activation_class(config.activation),
    }


def assert_spaces(env) -> None:
    """The env must present exactly the locked 20-D observation and 7-D bounded action."""
    observation_space = env.observation_space
    action_space = env.action_space
    if tuple(observation_space.shape) != (OBSERVATION_DIM,):
        raise SRPDIKConfigError(
            f"environment observation space {observation_space.shape} != ({OBSERVATION_DIM},)"
        )
    if tuple(action_space.shape) != (ACTION_DIM,):
        raise SRPDIKConfigError(f"environment action space {action_space.shape} != ({ACTION_DIM},)")
    low = np.asarray(action_space.low, dtype=np.float64)
    high = np.asarray(action_space.high, dtype=np.float64)
    if not (np.allclose(low, -1.0) and np.allclose(high, 1.0)):
        raise SRPDIKConfigError(f"action space must be [-1, 1]^{ACTION_DIM}; got low={low}, high={high}")


def create_mpdik_ppo(
    env,
    config: MPDIKPPOConfig,
    *,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    verbose: int = 0,
    tensorboard_log: Optional[str] = None,
):
    """Construct an SB3 ``PPO`` from the validated MPDIK config, bound to ``env``."""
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
        ent_coef=config.ent_coef,
        use_sde=False,
        policy_kwargs=build_policy_kwargs(config),
        seed=int(config.seed if seed is None else seed),
        device=str(device or config.device),
        verbose=int(verbose),
        tensorboard_log=tensorboard_log,
    )


def load_mpdik_ppo(path: Union[str, Path], env=None, *, device: str = "cpu", **kwargs):
    from stable_baselines3 import PPO

    if env is not None:
        assert_spaces(env)
    return PPO.load(str(path), env=env, device=device, **kwargs)


def predict_action(model, observation, *, deterministic: bool = True) -> np.ndarray:
    action, _ = model.predict(np.asarray(observation), deterministic=bool(deterministic))
    return np.asarray(action)


def describe_policy(model) -> dict:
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
