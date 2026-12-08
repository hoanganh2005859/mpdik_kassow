"""The locked pure-DLS solver for the Kassow KR810, plus the single "standard" success test.

Nothing here may be retuned: the math, the resolved parameters, the stagnation rule and the
failure reasons are fixed by ``configs/dls_locked.json``; the single success threshold is fixed
by ``configs/standard.json``.
"""

from srpdik.dls.locked_config import load_locked_dls_config, locked_config_hash
from srpdik.dls.solver import (
    DLSFailureReason,
    DLSResult,
    DLSStepResult,
    dls_single_update,
    solve_dls_until_converged,
)
from srpdik.dls.standard_success import standard_success_from_errors

__all__ = [
    "DLSFailureReason",
    "DLSResult",
    "DLSStepResult",
    "dls_single_update",
    "load_locked_dls_config",
    "locked_config_hash",
    "solve_dls_until_converged",
    "standard_success_from_errors",
]
