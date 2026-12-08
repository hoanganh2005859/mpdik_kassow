"""PPO training layer for SR-PPO-DLS.

Everything here sits *above* the locked Phase-1 stack and never reaches into it: the policy
proposes a bounded residual, the Phase-1 environment applies the residual mapping, the safety
filter and the full locked DLS solve. This package only decides *which* episodes are sampled,
*how* observations are normalized, *when* checkpoints and curriculum transitions happen, and
*what* is logged.

Stable-Baselines3 is used for PPO itself and is reached exclusively through
``srpdik.training.ppo_factory`` and ``srpdik.training.trainer``, so no other module -- and in
particular no CLI -- depends on SB3 internals.
"""

from srpdik.training.config import (
    CurriculumConfig,
    PPOConfig,
    StageConfig,
    TrainingConfig,
    load_curriculum_config,
    load_ppo_config,
    load_training_config,
)

__all__ = [
    "CurriculumConfig",
    "PPOConfig",
    "StageConfig",
    "TrainingConfig",
    "load_curriculum_config",
    "load_ppo_config",
    "load_training_config",
]
