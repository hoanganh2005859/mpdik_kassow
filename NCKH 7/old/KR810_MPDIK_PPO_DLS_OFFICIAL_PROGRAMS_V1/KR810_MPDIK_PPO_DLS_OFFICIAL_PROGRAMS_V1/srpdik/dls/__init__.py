"""The locked pure-DLS solver: an immutable dependency of the SR-PPO-DLS experiment.

Nothing here may be retuned. SR-PPO-DLS changes only the *seed* handed to
``solve_dls_until_converged``; the math, config, thresholds, stagnation rule and failure
reasons are fixed by ``configs/dls_locked.json``.
"""

from srpdik.dls.locked_config import load_locked_dls_config, locked_config_hash
from srpdik.dls.solver import (
    DLSFailureReason,
    DLSResult,
    DLSStepResult,
    dls_single_update,
    solve_dls_until_converged,
)

__all__ = [
    "DLSFailureReason",
    "DLSResult",
    "DLSStepResult",
    "dls_single_update",
    "load_locked_dls_config",
    "locked_config_hash",
    "solve_dls_until_converged",
]
