"""Loader and integrity check for the locked pure-DLS snapshot (``configs/dls_locked.json``)
and the single-source-of-truth success standard (``configs/standard.json``).

Fail-closed: a missing file, a missing required field, ``immutable != true``, a wrong candidate
name, resolved-parameter drift away from the recorded V2 snapshot, or any deviation of
``configs/standard.json`` from the locked 0.1 mm / 0.1 deg standard all raise SRPDIKConfigError.
This module only reads; it never rewrites the lock to match a changed implementation, and it
exposes no parameter a CLI or caller could use to override the two success thresholds.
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

#: The resolved parameter values for the V2 runtime package. Identical to the locked V1
#: pure-DLS snapshot in every field except the two success thresholds, which are tightened from
#: 0.001 m / 1.0 deg (V1) to the single "standard" success definition of 0.0001 m / 0.1 deg (see
#: configs/standard.json). Duplicated here (not read from the file) so that an edit to
#: configs/dls_locked.json is detected instead of silently accepted.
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
    "orientation_success_threshold_deg": 0.1,
    "orientation_weight": 0.2,
    "position_success_threshold_m": 0.0001,
    "position_weight": 1.0,
    "singularity_sigma_threshold": 0.03,
    "step_scale": 1.0,
}

_LOCK_FILENAME = "dls_locked.json"
_STANDARD_FILENAME = "standard.json"

#: The one and only success standard this package recognizes.
_EXPECTED_STANDARD_NAME = "standard"
_EXPECTED_POSITION_THRESHOLD_M = 0.0001
_EXPECTED_ORIENTATION_THRESHOLD_DEG = 0.1


def verify_standard_config(path: Optional[Union[str, Path]] = None) -> dict:
    """Load and verify ``configs/standard.json``, the single source of truth for success.

    Raises SRPDIKConfigError unless the file declares exactly one tier named ``"standard"`` with
    ``position_threshold_m == 0.0001``, ``orientation_threshold_deg == 0.1``, both comparisons
    ``"<="``, and ``require_both == true``.
    """
    standard_path = Path(path) if path is not None else config_path(_STANDARD_FILENAME)
    standard = load_json(standard_path)

    problems = []
    if standard.get("name") != _EXPECTED_STANDARD_NAME:
        problems.append(f"name must be {_EXPECTED_STANDARD_NAME!r}, found {standard.get('name')!r}")
    if standard.get("position_threshold_m") != _EXPECTED_POSITION_THRESHOLD_M:
        problems.append(
            f"position_threshold_m must be {_EXPECTED_POSITION_THRESHOLD_M!r}, "
            f"found {standard.get('position_threshold_m')!r}"
        )
    if standard.get("orientation_threshold_deg") != _EXPECTED_ORIENTATION_THRESHOLD_DEG:
        problems.append(
            f"orientation_threshold_deg must be {_EXPECTED_ORIENTATION_THRESHOLD_DEG!r}, "
            f"found {standard.get('orientation_threshold_deg')!r}"
        )
    if standard.get("position_comparison") != "<=":
        problems.append("position_comparison must be '<='")
    if standard.get("orientation_comparison") != "<=":
        problems.append("orientation_comparison must be '<='")
    if standard.get("require_both") is not True:
        problems.append("require_both must be true")

    if problems:
        raise SRPDIKConfigError(
            f"standard success config verification failed ({standard_path}):\n- "
            + "\n- ".join(problems)
        )
    return standard


def load_dls_lock(path: Optional[Union[str, Path]] = None) -> dict:
    """Load and verify the full lock document. Returns the verified lock dict.

    Also cross-checks that ``resolved_parameters``' two success thresholds equal the single
    standard declared by ``configs/standard.json``, so the two files can never drift apart.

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
            problems.append(f"resolved_parameters drifted from the locked V2 snapshot: {drift}")

    if problems:
        raise SRPDIKConfigError(
            f"locked DLS snapshot verification failed ({lock_path}):\n- " + "\n- ".join(problems)
        )

    standard_path = (
        config_path(_STANDARD_FILENAME) if path is None else lock_path.parent / _STANDARD_FILENAME
    )
    standard = verify_standard_config(standard_path)

    cross_problems = []
    if resolved.get("position_success_threshold_m") != standard["position_threshold_m"]:
        cross_problems.append(
            "resolved_parameters.position_success_threshold_m does not match "
            "configs/standard.json position_threshold_m"
        )
    if resolved.get("orientation_success_threshold_deg") != standard["orientation_threshold_deg"]:
        cross_problems.append(
            "resolved_parameters.orientation_success_threshold_deg does not match "
            "configs/standard.json orientation_threshold_deg"
        )
    if cross_problems:
        raise SRPDIKConfigError(
            f"dls_locked.json / standard.json threshold mismatch ({lock_path}):\n- "
            + "\n- ".join(cross_problems)
        )

    return lock


def load_locked_dls_config(path: Optional[Union[str, Path]] = None) -> dict:
    """Return the verified ``resolved_parameters`` -- the solver config actually used.

    Fail-closed: never returns an unverified config. The two success thresholds are locked to
    the single "standard" definition (0.0001 m / 0.1 deg); there is no parameter here, and no
    CLI flag anywhere in this package, that can override them.
    """
    return dict(load_dls_lock(path)["resolved_parameters"])


def locked_config_hash(path: Optional[Union[str, Path]] = None) -> str:
    """Stable SHA256 over the verified resolved parameters.

    This is the ``dls_config_hash`` component of every run manifest: a result computed under
    different solver parameters can never be silently mixed with another run.
    """
    return sha256_payload(load_locked_dls_config(path))
