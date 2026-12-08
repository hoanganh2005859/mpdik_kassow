"""The fixed, non-random trial scheduler for the 630 Dataset V5 trial-runs.

V2 dealt trials from a per-epoch permutation derived from the PPO seed. V3 removes randomness
from trial selection entirely: the 630 trials are split across the ``n_envs`` environments by a
fixed rule, and each environment walks its own partition in strictly ascending order, forever.

With ``n_envs = 4``::

    env 0 : 0, 4,  8, ..., 628   (158 trials)
    env 1 : 1, 5,  9, ..., 629   (158 trials)
    env 2 : 2, 6, 10, ..., 626   (157 trials)
    env 3 : 3, 7, 11, ..., 627   (157 trials)

Rules, all enforced here:

- environment ``r`` only ever receives trials ``r, r + n_envs, r + 2 * n_envs, ...``;
- inside a partition the order is ascending and never changes between passes;
- after its last trial an environment wraps to the first trial of its own partition;
- the union of the four partitions is exactly ``0 .. 629``, with no trial in two partitions;
- waypoints inside a trial are always visited 0 -> 199 (owned by the environment, not here);
- the reproducibility seed is not read by this module at all -- trial selection is a pure
  function of ``(env_rank, position)``.

The scheduler also carries the visit statistics the training summary must report
(``dataset_pass_count``, per-trial visit counts, waypoint visit counts, per-partition pass
counts) and serializes its whole position for ``--resume``.
"""

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from srpdik.exceptions import TrainingConfigError

SCHEDULER_STATE_VERSION = "mpdik-fixed-partition-scheduler-v3.0.0"
TRIAL_ORDER = "deterministic_fixed_partition_by_env"
WAYPOINT_ORDER = "sequential_0_to_199"


def build_partitions(num_trials: int, n_envs: int) -> List[List[int]]:
    """The fixed partition table: ``partitions[r] == [r, r + n_envs, ...]`` ascending."""
    if int(num_trials) < 1:
        raise TrainingConfigError(f"num_trials must be >= 1, got {num_trials}")
    if int(n_envs) < 1:
        raise TrainingConfigError(f"n_envs must be >= 1, got {n_envs}")
    if int(n_envs) > int(num_trials):
        raise TrainingConfigError(
            f"n_envs {n_envs} exceeds num_trials {num_trials}: an environment would own no trial"
        )
    return [list(range(rank, int(num_trials), int(n_envs))) for rank in range(int(n_envs))]


def assert_partition_cover(partitions: List[List[int]], num_trials: int) -> None:
    """Every trial appears exactly once across the partitions, each partition ascending."""
    seen: Dict[int, int] = {}
    problems: List[str] = []
    for rank, partition in enumerate(partitions):
        if list(partition) != sorted(partition):
            problems.append(f"partition {rank} is not in ascending order")
        for trial in partition:
            if trial in seen:
                problems.append(
                    f"trial_index {trial} appears in partition {seen[trial]} and partition {rank}"
                )
            seen[trial] = rank
    missing = [t for t in range(int(num_trials)) if t not in seen]
    if missing:
        problems.append(f"trial_index values never scheduled: {missing[:10]}...")
    extra = [t for t in seen if not (0 <= t < int(num_trials))]
    if extra:
        problems.append(f"trial_index values outside [0, {num_trials}): {extra[:10]}")
    if problems:
        raise TrainingConfigError(
            "deterministic trial partition is invalid:\n  - " + "\n  - ".join(problems)
        )


@dataclass
class DeterministicTrialScheduler:
    """Fixed per-environment trial partition with resumable position and visit statistics."""

    num_trials: int = 630
    n_envs: int = 4
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _partitions: List[List[int]] = field(init=False, default_factory=list, repr=False)
    _cursors: List[int] = field(init=False, default_factory=list)
    _partition_passes: List[int] = field(init=False, default_factory=list)
    _trials_issued: int = field(init=False, default=0)
    _trial_visits: List[int] = field(init=False, default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.num_trials = int(self.num_trials)
        self.n_envs = int(self.n_envs)
        self._partitions = build_partitions(self.num_trials, self.n_envs)
        assert_partition_cover(self._partitions, self.num_trials)
        self._cursors = [0] * self.n_envs
        self._partition_passes = [0] * self.n_envs
        self._trials_issued = 0
        self._trial_visits = [0] * self.num_trials

    # -- partition table -------------------------------------------------------------------

    @property
    def partitions(self) -> List[List[int]]:
        return [list(p) for p in self._partitions]

    def partition_for(self, env_rank: int) -> List[int]:
        return list(self._partitions[int(env_rank) % self.n_envs])

    # -- dealing ---------------------------------------------------------------------------

    def next_trial(self, env_rank: int = 0) -> int:
        """The next trial for ``env_rank``: its partition, ascending, wrapping at the end."""
        rank = int(env_rank)
        if not (0 <= rank < self.n_envs):
            raise TrainingConfigError(
                f"env_rank {rank} out of range [0, {self.n_envs}) for the fixed trial partition"
            )
        with self._lock:
            partition = self._partitions[rank]
            cursor = self._cursors[rank]
            if cursor >= len(partition):
                cursor = 0
                self._cursors[rank] = 0
                self._partition_passes[rank] += 1
            trial_index = int(partition[cursor])
            self._cursors[rank] = cursor + 1
            self._trials_issued += 1
            self._trial_visits[trial_index] += 1
            return trial_index

    def peek(self, env_rank: int) -> int:
        """The trial ``next_trial(env_rank)`` would return, without consuming it."""
        rank = int(env_rank)
        partition = self._partitions[rank]
        cursor = self._cursors[rank]
        return int(partition[cursor % len(partition)])

    # -- statistics ------------------------------------------------------------------------

    @property
    def trial_visit_counts(self) -> List[int]:
        return list(self._trial_visits)

    @property
    def dataset_pass_count(self) -> float:
        """Completed passes over the whole 630-trial set (trials issued / 630)."""
        return float(self._trials_issued) / float(self.num_trials)

    def statistics(self) -> dict:
        visited = [i for i, c in enumerate(self._trial_visits) if c > 0]
        return {
            "trial_order": TRIAL_ORDER,
            "waypoint_order": WAYPOINT_ORDER,
            "random_trial_sampling": False,
            "shuffle_trials": False,
            "n_envs": self.n_envs,
            "num_trials": self.num_trials,
            "partition_sizes": [len(p) for p in self._partitions],
            "partition_first_trials": [p[0] for p in self._partitions],
            "partition_last_trials": [p[-1] for p in self._partitions],
            "partition_pass_counts": list(self._partition_passes),
            "trials_issued": int(self._trials_issued),
            "dataset_pass_count": self.dataset_pass_count,
            "unique_trials_visited": len(visited),
            "trial_visit_count": list(self._trial_visits),
            "min_trial_visit_count": min(self._trial_visits) if self._trial_visits else 0,
            "max_trial_visit_count": max(self._trial_visits) if self._trial_visits else 0,
        }

    # -- resume ----------------------------------------------------------------------------

    def state(self) -> dict:
        """The full resumable scheduler position (JSON-serializable)."""
        with self._lock:
            return {
                "scheduler_state_version": SCHEDULER_STATE_VERSION,
                "trial_order": TRIAL_ORDER,
                "waypoint_order": WAYPOINT_ORDER,
                "num_trials": self.num_trials,
                "n_envs": self.n_envs,
                "cursors": list(self._cursors),
                "partition_passes": list(self._partition_passes),
                "trials_issued": int(self._trials_issued),
                "trial_visits": list(self._trial_visits),
            }

    def load_state(self, state: Optional[dict]) -> None:
        """Restore a position saved by :meth:`state`. Refuses a state from a different layout."""
        if not state:
            return
        version = str(state.get("scheduler_state_version", ""))
        if version and version != SCHEDULER_STATE_VERSION:
            raise TrainingConfigError(
                f"scheduler state version {version!r} != {SCHEDULER_STATE_VERSION!r}; "
                "this checkpoint was written by a different scheduler and cannot be resumed"
            )
        num_trials = int(state.get("num_trials", self.num_trials))
        n_envs = int(state.get("n_envs", self.n_envs))
        if num_trials != self.num_trials or n_envs != self.n_envs:
            raise TrainingConfigError(
                "cannot resume the trial scheduler: the checkpoint was written with "
                f"num_trials={num_trials}, n_envs={n_envs}, but this run uses "
                f"num_trials={self.num_trials}, n_envs={self.n_envs}. The trial partition would "
                "change, so the resumed run would not continue the same schedule."
            )
        with self._lock:
            cursors = list(state.get("cursors", self._cursors))
            passes = list(state.get("partition_passes", self._partition_passes))
            visits = list(state.get("trial_visits", self._trial_visits))
            if len(cursors) != self.n_envs or len(passes) != self.n_envs:
                raise TrainingConfigError(
                    f"scheduler state has {len(cursors)} cursors / {len(passes)} pass counters "
                    f"for {self.n_envs} environments"
                )
            if len(visits) != self.num_trials:
                raise TrainingConfigError(
                    f"scheduler state has {len(visits)} trial visit counters, expected "
                    f"{self.num_trials}"
                )
            for rank, cursor in enumerate(cursors):
                if not (0 <= int(cursor) <= len(self._partitions[rank])):
                    raise TrainingConfigError(
                        f"scheduler cursor {cursor} out of range for partition {rank} "
                        f"(size {len(self._partitions[rank])})"
                    )
            self._cursors = [int(c) for c in cursors]
            self._partition_passes = [int(p) for p in passes]
            self._trials_issued = int(state.get("trials_issued", 0))
            self._trial_visits = [int(v) for v in visits]


def make_scheduler(
    *,
    num_trials: int = 630,
    n_envs: int = 4,
    resume_state: Optional[dict] = None,
) -> DeterministicTrialScheduler:
    """Build the fixed scheduler, optionally restoring a checkpoint's position."""
    scheduler = DeterministicTrialScheduler(num_trials=int(num_trials), n_envs=int(n_envs))
    if resume_state:
        scheduler.load_state(resume_state)
    return scheduler
