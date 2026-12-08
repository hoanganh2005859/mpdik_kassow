"""kr810_mpdik: the KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D runtime for the Kassow
KR810 on Dataset V5.

Everything above the locked ``srpdik`` stack: dataset path resolution, the Dataset V5 loader,
the fixed 630-trial scheduler, the training loop, periodic checkpoints, the checkpoint
evaluator, the ranking policy, best-model selection, the evaluator and the report writer.

V7 is a reward-only revision of V6, which itself kept V5's environment step semantics -- every
waypoint always runs a full DLS baseline solve first (seeded from the waypoint's own starting
seed); PPO is only ever consulted after that baseline fails, and then only proposes an absolute
joint seed for one rescue attempt at a time (up to 1000 attempts, one full DLS solve each).
Rescue's first observation is built from the waypoint's own starting seed; after each finite
rescue failure, ``q_current`` is updated to that attempt's own ``result.q_solution`` to build the
next observation, and each individual DLS solve starts from the absolute seed PPO just produced
for that attempt -- never from the waypoint's own starting seed and never from the failed baseline
-- stopping the instant one succeeds. Observation is V6's 20-D target-aware schema (dropping V5's
28-D rescue-attempt-context fields, ``previous_ppo_action``/``attempt_progress``), unchanged in
V7. What V7 actually changes is only the reward: V6's unbounded paper ``TCR + TPR`` formula is
replaced by V7's bounded, normalized ``TCR_bounded + TPR_normalized + r_attempt + r_continuity``
formula (see REWARD_V7.md / MIGRATION_V6_TO_V7.md). The single success standard is unchanged:
``configs/standard.json`` -- 0.0001 m / 0.1 deg, both required, both compared with ``<=``. There
is no other tier and no way to change it from a CLI.

Everything outside the algorithm is unchanged from V1-V6: the dataset is selected by path only,
trials are dealt by a fixed per-environment partition, ``n_envs`` is 4, periodic checkpoints are
written every 51200 timesteps, and the best model is chosen by evaluating every checkpoint. The
internal reproducibility seed is locked to 11 and is not a CLI parameter. A V5 checkpoint
(observation_dim=28) is rejected outright by
``kr810_mpdik.checkpoint.assert_mpdik_v7_compatible``.
"""

__all__ = ["__version__"]

__version__ = "7.0.0"
