"""The PPO seam for MPDIK-PPO-DLS.

Stable-Baselines3 is reached exclusively through ``srpdik.training.mpdik_ppo_factory``, so no
other module -- and in particular no CLI -- depends on SB3 internals. SB3/torch imports are
deferred into functions, so importing this package never requires torch.

The legacy SR-PPO training layer (curriculum, sampler, normalization, multiseed, paired
evaluation, baseline cache) is not part of this package.
"""

from srpdik.training.mpdik_ppo_factory import (
    assert_spaces,
    build_policy_kwargs,
    create_mpdik_ppo,
    describe_policy,
    load_mpdik_ppo,
    predict_action,
)

__all__ = [
    "assert_spaces",
    "build_policy_kwargs",
    "create_mpdik_ppo",
    "describe_policy",
    "load_mpdik_ppo",
    "predict_action",
]
