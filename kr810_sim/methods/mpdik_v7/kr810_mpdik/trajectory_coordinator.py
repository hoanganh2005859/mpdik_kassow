"""Trial/waypoint bookkeeping around the fixed scheduler.

The coordinator is what the environments actually hold. It:

- deals trials via :class:`~kr810_mpdik.deterministic_trial_scheduler.DeterministicTrialScheduler`
  (fixed partition per environment, ascending, wrapping -- no randomness, no permutation);
- accumulates the dataset-coverage statistics the training summary must report: dataset pass
  count, per-trial visit counts, waypoint visit counts, unique trials and unique waypoints
  visited, and how many times each partition has repeated;
- serializes everything into the checkpoint so ``--resume`` continues the same schedule instead
  of restarting the walk from trial 0.

Waypoint order is owned by the environment and is always 0 -> 199; the coordinator only counts.
Because a trial's waypoints are always visited in order, the set of distinct waypoints ever
visited for a trial is exactly ``0 .. max_waypoint_reached``, which is what
``unique_waypoints_visited`` sums -- no 126000-entry set has to be stored.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from kr810_mpdik.deterministic_trial_scheduler import (
    SCHEDULER_STATE_VERSION,
    TRIAL_ORDER,
    WAYPOINT_ORDER,
    DeterministicTrialScheduler,
    make_scheduler,
)

COORDINATOR_STATE_VERSION = "mpdik-trajectory-coordinator-v3.0.0"


@dataclass
class TrialProgress:
    """Where a single trial currently is: which waypoint, and what seeded it."""

    trial_index: int
    waypoint_index: int = 0
    q_seed_source: str = "trial_initial"
    waypoints_succeeded: int = 0
    waypoints_failed: int = 0


@dataclass
class TrajectoryCoordinator:
    """The scheduler plus dataset-coverage statistics. Passed to the env as ``scheduler``."""

    num_trials: int = 630
    n_envs: int = 4
    scheduler: DeterministicTrialScheduler = field(default=None, repr=False)
    _waypoint_visits: int = field(init=False, default=0)
    _waypoint_successes: int = field(init=False, default=0)
    _waypoint_failures: int = field(init=False, default=0)
    _max_waypoint_reached: List[int] = field(init=False, default_factory=list, repr=False)
    _waypoint_visits_per_trial: List[int] = field(init=False, default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.num_trials = int(self.num_trials)
        self.n_envs = int(self.n_envs)
        if self.scheduler is None:
            self.scheduler = make_scheduler(num_trials=self.num_trials, n_envs=self.n_envs)
        self._max_waypoint_reached = [-1] * self.num_trials
        self._waypoint_visits_per_trial = [0] * self.num_trials

    # -- the interface the environment uses -------------------------------------------------

    def next_trial(self, env_rank: int = 0) -> int:
        return self.scheduler.next_trial(env_rank)

    def partition_for(self, env_rank: int) -> List[int]:
        return self.scheduler.partition_for(env_rank)

    @property
    def partitions(self) -> List[List[int]]:
        return self.scheduler.partitions

    # -- statistics -------------------------------------------------------------------------

    def record_waypoint(self, trial_index: int, waypoint_index: int, success: bool) -> None:
        """Count one completed waypoint attempt (success or timeout)."""
        trial = int(trial_index)
        waypoint = int(waypoint_index)
        self._waypoint_visits += 1
        if success:
            self._waypoint_successes += 1
        else:
            self._waypoint_failures += 1
        if 0 <= trial < self.num_trials:
            self._waypoint_visits_per_trial[trial] += 1
            if waypoint > self._max_waypoint_reached[trial]:
                self._max_waypoint_reached[trial] = waypoint

    def record_waypoints(self, records: Iterable[dict]) -> int:
        """Count a batch of waypoint records drained from the environments."""
        count = 0
        for record in records:
            self.record_waypoint(
                record.get("trial_index", -1),
                record.get("waypoint_index", -1),
                bool(record.get("success", False)),
            )
            count += 1
        return count

    @property
    def unique_waypoints_visited(self) -> int:
        return int(sum(m + 1 for m in self._max_waypoint_reached if m >= 0))

    def statistics(self) -> dict:
        stats = dict(self.scheduler.statistics())
        stats.update(
            {
                "waypoint_visit_count": int(self._waypoint_visits),
                "waypoint_success_count": int(self._waypoint_successes),
                "waypoint_failure_count": int(self._waypoint_failures),
                "unique_waypoints_visited": self.unique_waypoints_visited,
                "waypoint_visit_count_per_trial": list(self._waypoint_visits_per_trial),
                "max_waypoint_index_reached_per_trial": list(self._max_waypoint_reached),
            }
        )
        return stats

    def summary(self) -> dict:
        """The compact coverage block written into the training summary."""
        stats = self.statistics()
        return {
            "trial_order": TRIAL_ORDER,
            "waypoint_order": WAYPOINT_ORDER,
            "random_trial_sampling": False,
            "shuffle_trials": False,
            "shuffle_waypoints": False,
            "n_envs": self.n_envs,
            "num_trials": self.num_trials,
            "dataset_pass_count": stats["dataset_pass_count"],
            "trials_issued": stats["trials_issued"],
            "unique_trials_visited": stats["unique_trials_visited"],
            "unique_waypoints_visited": stats["unique_waypoints_visited"],
            "waypoint_visit_count": stats["waypoint_visit_count"],
            "waypoint_success_count": stats["waypoint_success_count"],
            "waypoint_failure_count": stats["waypoint_failure_count"],
            "partition_pass_counts": stats["partition_pass_counts"],
            "partition_sizes": stats["partition_sizes"],
            "min_trial_visit_count": stats["min_trial_visit_count"],
            "max_trial_visit_count": stats["max_trial_visit_count"],
            "trial_visit_count": stats["trial_visit_count"],
            "waypoint_visit_count_per_trial": stats["waypoint_visit_count_per_trial"],
        }

    # -- resume ------------------------------------------------------------------------------

    def state(self) -> dict:
        state = dict(self.scheduler.state())
        state.update(
            {
                "coordinator_state_version": COORDINATOR_STATE_VERSION,
                "waypoint_visits": int(self._waypoint_visits),
                "waypoint_successes": int(self._waypoint_successes),
                "waypoint_failures": int(self._waypoint_failures),
                "max_waypoint_reached": list(self._max_waypoint_reached),
                "waypoint_visits_per_trial": list(self._waypoint_visits_per_trial),
            }
        )
        return state

    def load_state(self, state: Optional[Dict]) -> None:
        if not state:
            return
        self.scheduler.load_state(state)
        self._waypoint_visits = int(state.get("waypoint_visits", 0))
        self._waypoint_successes = int(state.get("waypoint_successes", 0))
        self._waypoint_failures = int(state.get("waypoint_failures", 0))
        reached = list(state.get("max_waypoint_reached", []))
        if len(reached) == self.num_trials:
            self._max_waypoint_reached = [int(v) for v in reached]
        per_trial = list(state.get("waypoint_visits_per_trial", []))
        if len(per_trial) == self.num_trials:
            self._waypoint_visits_per_trial = [int(v) for v in per_trial]


def make_coordinator(
    *,
    num_trials: int = 630,
    n_envs: int = 4,
    resume_state: Optional[dict] = None,
) -> TrajectoryCoordinator:
    """Build the coordinator, restoring a checkpoint's scheduler position when resuming."""
    coordinator = TrajectoryCoordinator(num_trials=int(num_trials), n_envs=int(n_envs))
    if resume_state:
        coordinator.load_state(resume_state)
    return coordinator


def scheduler_state_versions() -> dict:
    """The two state-format versions a checkpoint carries, for manifest recording."""
    return {
        "scheduler_state_version": SCHEDULER_STATE_VERSION,
        "coordinator_state_version": COORDINATOR_STATE_VERSION,
    }
