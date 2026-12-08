"""The locked warm-start recovery policy, ported from mpdik_kassow ``algorithms/warm_start_dls.py``.

Both the pure-DLS baseline chain and the hybrid chain must advance under *identical* recovery
semantics, otherwise the paired comparison silently varies more than the seed and the whole
experiment loses its meaning. This module is that one shared definition.

Priority order after a waypoint solve (deterministic):

1. the solve's own ``q_solution``, when finite -- the locked solver never advances past a
   non-finite step, so this is the best state it reached before giving up;
2. otherwise the last waypoint that converged successfully in this trial;
3. otherwise the trial's own ``q_initial``.

An ordinary waypoint failure never ends the sequence: propagation and recovery are precisely
what the research measures (design section 12.3).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from srpdik.dls.solver import DLSResult


def recover_next_seed(
    result: DLSResult,
    last_successful_q: Optional[np.ndarray],
    trial_q_initial: np.ndarray,
) -> np.ndarray:
    """The locked recovery choice for the next waypoint's base seed."""
    candidate = result.q_solution
    if candidate is not None and np.all(np.isfinite(candidate)):
        return np.asarray(candidate, dtype=np.float64).copy()
    if last_successful_q is not None:
        return np.asarray(last_successful_q, dtype=np.float64).copy()
    return np.asarray(trial_q_initial, dtype=np.float64).copy()


@dataclass
class SequentialChain:
    """One warm-start chain (baseline or hybrid) advancing under the locked recovery policy.

    ``success`` here is the locked solver's own termination criterion, matching the source
    warm-start implementation exactly -- not the separately-classified standard tier.
    """

    q_trial_initial: np.ndarray
    q_current: np.ndarray
    last_successful_q: Optional[np.ndarray] = None
    previous_failed: bool = False
    waypoints_processed: int = 0

    @classmethod
    def start(cls, q_trial_initial: np.ndarray) -> "SequentialChain":
        q = np.asarray(q_trial_initial, dtype=np.float64).copy()
        return cls(q_trial_initial=q.copy(), q_current=q.copy())

    def advance(self, result: DLSResult) -> dict:
        """Fold a completed solve into the chain and move to the next base seed.

        Returns a small record noting whether this waypoint recovered from a previous failure
        and whether the solver produced a non-finite state (a fatal condition the caller must
        surface, never quietly continue past).
        """
        non_finite = not np.all(np.isfinite(result.q_solution))
        recovered = bool(self.previous_failed and result.success)

        if non_finite:
            # Defensive: the locked solver is designed never to reach here.
            return {
                "recovered": recovered,
                "non_finite": True,
                "q_next": self.q_current.copy(),
            }

        if result.success:
            self.last_successful_q = np.asarray(result.q_solution, dtype=np.float64).copy()
            self.q_current = self.last_successful_q.copy()
            self.previous_failed = False
        else:
            self.previous_failed = True
            self.q_current = recover_next_seed(
                result, self.last_successful_q, self.q_trial_initial
            )

        self.waypoints_processed += 1
        return {"recovered": recovered, "non_finite": False, "q_next": self.q_current.copy()}
