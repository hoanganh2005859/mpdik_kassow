"""Gymnasium wrappers that turn the Phase-1 environment into a training environment.

Two responsibilities, deliberately kept out of ``SRPPODLSEnv`` itself so the locked Phase-1
environment is not touched:

- **Task selection.** ``SamplingWrapper`` asks the :class:`~srpdik.training.sampler.EpisodeSampler`
  for the next plan and passes it to ``reset(options=...)``. Because the plan fixes trial,
  episode kind, start waypoint and horizon, the environment's own RNG is never consulted -- the
  entire episode distribution is a function of the sampler seed.
- **Observation normalization + instrumentation.** ``NormalizingWrapper`` whitens the 62-D
  observation and folds it into the running statistics *only while the normalizer is in training
  mode*, and records one row per step for the CSV logs.

Order matters: sampling is the inner wrapper (it owns ``reset``), normalization the outer one (it
must see every observation, including the one ``reset`` returns).

The step-record payload is assembled from the environment's ``info`` dict, which carries solver
metrics and task identity only. No dataset content and no protected field can reach a log through
this path because none is ever present in ``info``.

**Timing caveat, recorded not hidden.** Phase 1 does not instrument the observation build and the
safety filter separately, and this phase does not modify it to do so. Each row therefore carries
the total ``env_step_time_ms``, the solver's own ``dls_solve_time_ms``, and their difference as
``env_overhead_time_ms`` (observation + safety probes + the aligned baseline solve). Policy
inference time is measured by the callback and read off the run clock.
"""

import time
from typing import Optional

import gymnasium as gym
import numpy as np

from srpdik.constants import ACTION_DIM, OBSERVATION_DIM
from srpdik.training.normalization import ObservationNormalizer
from srpdik.training.run_state import RunClock
from srpdik.training.sampler import EpisodeSampler

#: |a_i| at or above this counts as a saturated joint command.
SATURATION_THRESHOLD = 0.99

#: Phase 1 puts the episode's *task identity* under ``info["episode"]``. Gymnasium and SB3 reserve
#: that exact key for ``Monitor``'s ``{"r", "l", "t"}`` roll-up, and SB3 feeds anything it finds
#: there straight into ``ep_info_buffer`` -- where a dict of trial ids raises ``KeyError: 'r'``.
#: Rather than change the locked Phase-1 environment, the training stack renames the key on the
#: way out, below ``Monitor``, so both conventions survive intact.
SRPDIK_EPISODE_KEY = "srpdik_episode"


def _rekey_episode_info(info: dict) -> dict:
    """Move Phase 1's task-identity ``episode`` entry out of Gymnasium's reserved key."""
    if isinstance(info, dict) and "episode" in info:
        info[SRPDIK_EPISODE_KEY] = info.pop("episode")
    return info


class SamplingWrapper(gym.Wrapper):
    """Drives ``reset`` from a deterministic episode sampler."""

    def __init__(
        self,
        env: gym.Env,
        sampler: EpisodeSampler,
        *,
        clock: Optional[RunClock] = None,
        recorder=None,
    ) -> None:
        super().__init__(env)
        self.sampler = sampler
        self.clock = clock if clock is not None else RunClock()
        self.recorder = recorder
        self.current_plan = None
        self._forced_plans = None
        self._forced_cursor = 0

    def use_plans(self, plans) -> None:
        """Replay a fixed list of plans (deterministic evaluation), cycling if it runs out."""
        self._forced_plans = list(plans) if plans else None
        self._forced_cursor = 0

    def _next_plan(self):
        if self._forced_plans:
            plan = self._forced_plans[self._forced_cursor % len(self._forced_plans)]
            self._forced_cursor += 1
            return plan
        return self.sampler.next_plan()

    def reset(self, *, seed=None, options=None):
        plan = self._next_plan()
        self.current_plan = plan
        self.clock.episode_index = plan.episode_index

        observation, info = self.env.reset(seed=seed, options=plan.as_options())
        _rekey_episode_info(info)
        info["episode_plan"] = plan.as_row()

        if self.recorder is not None:
            row = plan.as_row()
            row["global_timestep"] = self.clock.global_timestep
            row["phase"] = self.clock.phase
            self.recorder.record_episode(row)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        _rekey_episode_info(info)
        if self.current_plan is not None:
            info["episode_plan"] = self.current_plan.as_row()
        return observation, reward, terminated, truncated, info


class NormalizingWrapper(gym.Wrapper):
    """Normalizes observations and records per-step training metrics.

    ``normalizer`` may be ``None``, in which case observations pass through untouched and only
    the instrumentation runs -- so a run with normalization disabled takes exactly the same code
    path everywhere else.
    """

    def __init__(
        self,
        env: gym.Env,
        normalizer: Optional[ObservationNormalizer] = None,
        *,
        clock: Optional[RunClock] = None,
        recorder=None,
    ) -> None:
        super().__init__(env)
        self.normalizer = normalizer
        self.clock = clock if clock is not None else RunClock()
        self.recorder = recorder

        if normalizer is not None:
            limit = float(normalizer.clip_range)
            self.observation_space = gym.spaces.Box(
                low=-limit, high=limit, shape=(OBSERVATION_DIM,), dtype=np.float32
            )

    # ---- observation handling --------------------------------------------------------

    def _transform(self, observation: np.ndarray, *, update: bool) -> np.ndarray:
        if self.normalizer is None:
            return np.asarray(observation, dtype=np.float32)
        return self.normalizer.normalize(observation, update=update)

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        return self._transform(observation, update=True), info

    def step(self, action):
        started = time.perf_counter()
        observation, reward, terminated, truncated, info = self.env.step(action)
        step_time_ms = (time.perf_counter() - started) * 1000.0

        # The environment emits a zeros placeholder when a trajectory ends; folding it into the
        # running statistics would pull the mean toward a state that was never observed.
        placeholder = bool(info.get("terminal_observation_is_placeholder", False))
        normalized = self._transform(observation, update=not placeholder)

        if self.recorder is not None:
            self.recorder.record_step(
                self._step_row(action, reward, terminated, truncated, info, step_time_ms)
            )
        return normalized, reward, terminated, truncated, info

    # ---- instrumentation ---------------------------------------------------------------

    def _step_row(self, action, reward, terminated, truncated, info, step_time_ms) -> dict:
        """Flatten one transition into the columns the CSV logs expect."""
        action_array = np.asarray(action, dtype=np.float64).reshape(-1)
        finite_action = bool(np.all(np.isfinite(action_array)))
        absolute = np.abs(action_array) if finite_action else np.full(ACTION_DIM, np.nan)
        saturated = int(np.sum(absolute >= SATURATION_THRESHOLD)) if finite_action else 0

        safety = info.get("safety", {})
        reward_info = info.get("reward", {})
        components = reward_info.get("components", {})
        hybrid = info.get("hybrid", {})
        baseline = info.get("baseline", {})
        plan = info.get("episode_plan", {})

        dls_time_ms = float(hybrid.get("solve_time_ms", float("nan")))
        overhead_ms = step_time_ms - dls_time_ms if np.isfinite(dls_time_ms) else float("nan")

        labels = self.clock.as_labels()
        return {
            "labels": labels,
            "episode_index": plan.get("episode_index", labels["episode_index"]),
            "waypoint_index": info.get("waypoint_index"),
            "mode": info.get("mode"),
            "finite_action": finite_action,
            "reward_total": float(reward),
            "reward_finite": bool(np.isfinite(reward)),
            "components": components,
            "safety": safety,
            "hybrid": hybrid,
            "baseline": baseline,
            "action": {
                "norm": float(np.linalg.norm(action_array)) if finite_action else float("nan"),
                "max_abs": float(np.max(absolute)) if finite_action else float("nan"),
                "saturated_joints": saturated,
                "saturation_rate": saturated / float(ACTION_DIM),
                "per_joint": action_array.tolist(),
            },
            "timing": {
                "env_step_time_ms": step_time_ms,
                "dls_solve_time_ms": dls_time_ms,
                "env_overhead_time_ms": overhead_ms,
                "policy_inference_time_ms": self.clock.policy_inference_time_ms,
            },
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
