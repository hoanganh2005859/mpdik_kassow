"""Deterministic training-episode sampler over the development split.

The sampler decides *only* the task identity of an episode -- which trial, which start waypoint,
which of the two modes and which horizon. It never touches solver state, never reads a protected
reference, and cannot widen split access: it is constructed from a ``DatasetV2`` that was already
screened by the fail-closed split guard, and it re-asserts ``development`` on its own.

Two episode kinds (design section 12):

- **Initialization** -- ``q_initial -> waypoint 0``. ``is_first_waypoint = 1``, ``beta_init``
  applies. The environment reports ``mode = "initialization"`` only here.
- **Tracking window** -- ``q_base,s -> waypoint s`` for ``s > 0``, reached by the Phase-1 locked
  DLS prefix burn-in. ``is_first_waypoint = 0``, ``beta_track`` applies.

The mix comes from ``initialization_episode_fraction`` in the config; no ratio is hard-coded in
this module.

**Determinism is by episode index, not by call order.** Episode *i* draws from a generator seeded
with ``(run seed, stage_id, i)``, so the same seed always yields the same sequence, a resumed run
that continues at index *i* draws exactly what an uninterrupted run would have drawn, and a
skipped/retried episode cannot shift every later draw.

**Known limitation (recorded, not fixed here).** The tracking-window reset uses the Phase-1
locked-DLS prefix burn-in (design strategy 2), which biases the reset distribution toward the
baseline. It is left unchanged in this phase and must be ablated against hybrid prefix burn-in.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from srpdik.constants import (
    MODE_INITIALIZATION,
    MODE_TRACKING,
    SPLIT_DEVELOPMENT,
    TRIAL_DIFFICULTIES,
    WAYPOINTS_PER_TRAJECTORY,
)
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.data.split_guard import assert_split_access_allowed
from srpdik.exceptions import EnvironmentError_
from srpdik.utils.seeding import derive_seed

EPISODE_KIND_INITIALIZATION = "initialization"
EPISODE_KIND_TRACKING = "tracking"


@dataclass(frozen=True)
class EpisodePlan:
    """One sampled task. Carries identity and window geometry, never content."""

    episode_index: int
    stage_id: str
    trial_id: str
    trajectory_id: str
    difficulty: str
    episode_kind: str
    start_waypoint: int
    horizon: int
    expected_mode: str
    seed: int

    def as_options(self) -> dict:
        """The ``options`` dict handed to ``SRPPODLSEnv.reset``."""
        return {
            "trial_id": self.trial_id,
            "episode_kind": self.episode_kind,
            "start_waypoint": self.start_waypoint,
            "horizon": self.horizon,
        }

    def as_row(self) -> dict:
        """Flat record for ``logs/episode_samples.csv``."""
        return {
            "episode_index": self.episode_index,
            "stage_id": self.stage_id,
            "trial_id": self.trial_id,
            "trajectory_id": self.trajectory_id,
            "difficulty": self.difficulty,
            "episode_kind": self.episode_kind,
            "start_waypoint": self.start_waypoint,
            "horizon": self.horizon,
            "expected_mode": self.expected_mode,
            "seed": self.seed,
        }


class EpisodeSampler:
    """Index-addressable, seed-deterministic episode sampler for the development split."""

    def __init__(
        self,
        dataset: DatasetV2,
        *,
        seed: int,
        initialization_episode_fraction: float,
        horizon: int,
        max_burn_in_waypoints: int,
        trajectory_limit: Optional[int] = None,
        trial_limit: Optional[int] = None,
        balance_difficulties: bool = True,
        stage_id: str = "default",
        namespace: str = "srpdik.training.sampler",
    ) -> None:
        # Re-assert the split independently of how the dataset was constructed.
        assert_split_access_allowed(dataset.split, path=dataset.root, training_mode=True)
        if dataset.split != SPLIT_DEVELOPMENT:
            raise EnvironmentError_(
                f"the training sampler may only read {SPLIT_DEVELOPMENT!r}, got {dataset.split!r}"
            )

        if not 0.0 <= float(initialization_episode_fraction) <= 1.0:
            raise EnvironmentError_(
                "initialization_episode_fraction must be in [0, 1], got "
                f"{initialization_episode_fraction!r}"
            )

        self.dataset = dataset
        self.seed = int(seed)
        self.initialization_episode_fraction = float(initialization_episode_fraction)
        self.horizon = int(horizon)
        self.max_burn_in_waypoints = int(max_burn_in_waypoints)
        self.balance_difficulties = bool(balance_difficulties)
        self.stage_id = str(stage_id)
        self.namespace = namespace
        self.trajectory_limit = trajectory_limit
        self.trial_limit = trial_limit

        self._pool: List = self._build_pool(trajectory_limit, trial_limit)
        self._by_difficulty: Dict[str, List] = {
            difficulty: [t for t in self._pool if t.difficulty == difficulty]
            for difficulty in TRIAL_DIFFICULTIES
        }
        self._active_difficulties = [
            difficulty for difficulty in TRIAL_DIFFICULTIES if self._by_difficulty[difficulty]
        ]
        self._cursor = 0

    # ---- pool ------------------------------------------------------------------------

    def _build_pool(self, trajectory_limit: Optional[int], trial_limit: Optional[int]) -> List:
        """Trials this sampler may draw, after the development trajectory/trial filters.

        Both filters take a stable *sorted* prefix rather than a random subset, so a run
        restricted to N trajectories is reproducible from the config alone.
        """
        trials = sorted(self.dataset.trials(), key=lambda t: t.trial_id)

        if trajectory_limit is not None:
            allowed = set(sorted({t.trajectory_id for t in trials})[: int(trajectory_limit)])
            trials = [t for t in trials if t.trajectory_id in allowed]

        if trial_limit is not None:
            limit = int(trial_limit)
            if self.balance_difficulties:
                # Take an even prefix per difficulty so a small trial budget does not collapse
                # onto whichever difficulty happens to sort first.
                per_difficulty: Dict[str, List] = {d: [] for d in TRIAL_DIFFICULTIES}
                for trial in trials:
                    per_difficulty[trial.difficulty].append(trial)
                selected: List = []
                index = 0
                while len(selected) < limit:
                    added = False
                    for difficulty in TRIAL_DIFFICULTIES:
                        bucket = per_difficulty[difficulty]
                        if index < len(bucket) and len(selected) < limit:
                            selected.append(bucket[index])
                            added = True
                    if not added:
                        break
                    index += 1
                trials = sorted(selected, key=lambda t: t.trial_id)
            else:
                trials = trials[:limit]

        if not trials:
            raise EnvironmentError_(
                "episode sampler pool is empty after applying trajectory/trial limits "
                f"(trajectory_limit={trajectory_limit}, trial_limit={trial_limit})"
            )
        return trials

    @property
    def pool_size(self) -> int:
        return len(self._pool)

    def pool_summary(self) -> dict:
        """Counts for the run manifest -- identity only, no sample content."""
        return {
            "num_trials": len(self._pool),
            "num_trajectories": len({t.trajectory_id for t in self._pool}),
            "by_difficulty": {
                difficulty: len(self._by_difficulty[difficulty])
                for difficulty in TRIAL_DIFFICULTIES
            },
            "trajectory_limit": self.trajectory_limit,
            "trial_limit": self.trial_limit,
            "balance_difficulties": self.balance_difficulties,
        }

    # ---- stage control ------------------------------------------------------------------

    def set_stage(
        self,
        *,
        stage_id: str,
        horizon: int,
        initialization_episode_fraction: float,
        reset_cursor: bool = True,
    ) -> None:
        """Switch to a curriculum stage. The stage id is part of every later episode seed."""
        self.stage_id = str(stage_id)
        self.horizon = int(horizon)
        self.initialization_episode_fraction = float(initialization_episode_fraction)
        if reset_cursor:
            self._cursor = 0

    @property
    def cursor(self) -> int:
        return self._cursor

    def set_cursor(self, index: int) -> None:
        """Position the sequence, e.g. when resuming mid-stage."""
        self._cursor = max(0, int(index))

    # ---- sampling --------------------------------------------------------------------

    def episode_seed(self, episode_index: int) -> int:
        return derive_seed(self.namespace, self.seed, self.stage_id, int(episode_index))

    def plan(self, episode_index: int) -> EpisodePlan:
        """The plan for a given episode index. Pure: no internal state is consumed."""
        index = int(episode_index)
        seed = self.episode_seed(index)
        rng = np.random.default_rng(seed)

        if self.balance_difficulties and self._active_difficulties:
            difficulty = self._active_difficulties[index % len(self._active_difficulties)]
            candidates = self._by_difficulty[difficulty]
        else:
            candidates = self._pool
        trial = candidates[int(rng.integers(len(candidates)))]

        if rng.random() < self.initialization_episode_fraction:
            episode_kind = EPISODE_KIND_INITIALIZATION
            start_waypoint = 0
            expected_mode = MODE_INITIALIZATION
        else:
            episode_kind = EPISODE_KIND_TRACKING
            expected_mode = MODE_TRACKING
            start_waypoint = self._sample_start_waypoint(rng)

        return EpisodePlan(
            episode_index=index,
            stage_id=self.stage_id,
            trial_id=trial.trial_id,
            trajectory_id=trial.trajectory_id,
            difficulty=trial.difficulty,
            episode_kind=episode_kind,
            start_waypoint=start_waypoint,
            horizon=self.horizon,
            expected_mode=expected_mode,
            seed=seed,
        )

    def _sample_start_waypoint(self, rng: np.random.Generator) -> int:
        """A window start in ``[1, min(max_start, burn_in_budget)]``.

        The burn-in budget is a *cost* bound, not a curriculum knob: every start waypoint ``s``
        costs ``s`` locked-DLS solves at reset, so an unbounded start would make short-horizon
        stages dominated by their own resets.
        """
        max_start = max(0, WAYPOINTS_PER_TRAJECTORY - self.horizon)
        if max_start < 1:
            return 0
        upper = min(max_start, max(1, self.max_burn_in_waypoints))
        if upper <= 1:
            return 1
        return int(rng.integers(1, upper + 1))

    def next_plan(self) -> EpisodePlan:
        """Advance the sequence by one and return that plan."""
        plan = self.plan(self._cursor)
        self._cursor += 1
        return plan

    def plans(self, count: int, *, start_index: int = 0) -> List[EpisodePlan]:
        """A fixed, reproducible list of plans -- used for deterministic evaluation sets."""
        return [self.plan(start_index + i) for i in range(int(count))]

    def mode_counts(self, plans: Sequence[EpisodePlan]) -> Dict[str, int]:
        return {
            MODE_INITIALIZATION: sum(1 for p in plans if p.expected_mode == MODE_INITIALIZATION),
            MODE_TRACKING: sum(1 for p in plans if p.expected_mode == MODE_TRACKING),
        }
