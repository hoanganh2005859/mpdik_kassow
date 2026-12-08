"""Loader and integrity check for the locked pure-DLS snapshot (``configs/dls_locked.json``).

Fail-closed: a missing file, a missing required field, ``immutable != true``, a wrong candidate
name, or resolved-parameter drift away from the recorded snapshot all raise SRPDIKConfigError.
This module only reads; it never rewrites the lock to match a changed implementation.
"""

from pathlib import Path
from typing import Optional, Union

from srpdik.constants import OFFICIAL_DLS_CANDIDATE_ID
from srpdik.exceptions import SRPDIKConfigError
from srpdik.paths import config_path
from srpdik.utils.checksum import sha256_payload
from srpdik.utils.json_io import load_json

REQUIRED_LOCK_FIELDS = (
    "candidate_name",
    "immutable",
    "resolved_parameters",
    "pose_error_convention",
    "pose_error_frame",
    "jacobian_frame",
    "end_effector_site",
    "adaptive_damping_policy",
    "clipping_policy",
    "joint_limit_policy",
    "stagnation_window",
    "minimum_relative_improvement",
    "coarse_standard_strict_thresholds",
    "lock_format_version",
)

#: Every solver parameter the ported solver reads. A lock missing any of these is rejected
#: rather than silently defaulted, so a truncated lock can never change solver behavior.
REQUIRED_RESOLVED_PARAMETERS = (
    "clip_to_operational_limits",
    "damping_mode",
    "joint_limit_avoidance",
    "lambda_default",
    "lambda_max",
    "lambda_min",
    "max_iterations",
    "max_joint_step_rad",
    "null_space_gain",
    "orientation_success_threshold_deg",
    "orientation_weight",
    "position_success_threshold_m",
    "position_weight",
    "singularity_sigma_threshold",
    "step_scale",
)

#: The resolved parameter values recorded when cand_D_pure_dls was locked in mpdik_kassow.
#: Duplicated here (not read from the file) so that an edit to configs/dls_locked.json is
#: detected instead of silently accepted.
EXPECTED_RESOLVED_PARAMETERS = {
    "clip_to_operational_limits": True,
    "damping_mode": "adaptive",
    "joint_limit_avoidance": False,
    "lambda_default": 0.01,
    "lambda_max": 0.2,
    "lambda_min": 0.0001,
    "max_iterations": 300,
    "max_joint_step_rad": 0.1,
    "null_space_gain": 0.0,
    "orientation_success_threshold_deg": 1.0,
    "orientation_weight": 0.2,
    "position_success_threshold_m": 0.001,
    "position_weight": 1.0,
    "singularity_sigma_threshold": 0.03,
    "step_scale": 1.0,
}

_LOCK_FILENAME = "dls_locked.json"


def load_dls_lock(path: Optional[Union[str, Path]] = None) -> dict:
    """Load and verify the full lock document. Returns the verified lock dict.

    Raises SRPDIKConfigError listing every problem found, not just the first.
    """
    lock_path = Path(path) if path is not None else config_path(_LOCK_FILENAME)
    lock = load_json(lock_path)

    problems = []
    missing = [field for field in REQUIRED_LOCK_FIELDS if field not in lock]
    if missing:
        problems.append(f"missing required field(s): {missing}")
    if lock.get("immutable") is not True:
        problems.append('lock must declare "immutable": true')
    if lock.get("candidate_name") != OFFICIAL_DLS_CANDIDATE_ID:
        problems.append(
            f"candidate_name {lock.get('candidate_name')!r} is not the official candidate "
            f"{OFFICIAL_DLS_CANDIDATE_ID!r}"
        )

    resolved = lock.get("resolved_parameters")
    if not isinstance(resolved, dict):
        problems.append("resolved_parameters must be a JSON object")
    else:
        missing_params = [k for k in REQUIRED_RESOLVED_PARAMETERS if k not in resolved]
        if missing_params:
            problems.append(f"resolved_parameters missing key(s): {missing_params}")
        drift = {
            key: {"expected": expected, "found": resolved.get(key)}
            for key, expected in EXPECTED_RESOLVED_PARAMETERS.items()
            if key in resolved and resolved[key] != expected
        }
        if drift:
            problems.append(f"resolved_parameters drifted from the locked snapshot: {drift}")

    if problems:
        raise SRPDIKConfigError(
            f"locked DLS snapshot verification failed ({lock_path}):\n- " + "\n- ".join(problems)
        )
    return lock


def load_locked_dls_config(path: Optional[Union[str, Path]] = None) -> dict:
    """Return the verified ``resolved_parameters`` -- the solver config actually used.

    Fail-closed: never returns an unverified config.
    """
    return dict(load_dls_lock(path)["resolved_parameters"])


def load_success_tiers(path: Optional[Union[str, Path]] = None) -> dict:
    """Return the locked coarse/standard/strict success thresholds."""
    return dict(load_dls_lock(path)["coarse_standard_strict_thresholds"])


def locked_config_hash(path: Optional[Union[str, Path]] = None) -> str:
    """Stable SHA256 over the verified resolved parameters.

    This is the ``dls_config_hash`` component of every baseline-cache key: a baseline computed
    under different solver parameters can never be paired with a hybrid result.
    """
    return sha256_payload(load_locked_dls_config(path))
