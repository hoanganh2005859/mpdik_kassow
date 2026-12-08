"""Validated loaders for the locked evaluation protocol and the Kaggle runtime defaults.

Two files, two jobs:

- ``configs/evaluation/dataset_v2_dev_locked.json`` -- the *protocol*. Success thresholds,
  waypoint partitioning, bootstrap design, gate thresholds, tolerances, split lockout. Hashed into
  every run's ``evaluation_config.json`` so a result can always be traced to the rules that
  produced it.
- ``configs/evaluation/kaggle_runtime.json`` -- the *runtime*. Control-panel defaults, benchmark
  candidate grid, auto-resolution policy, local safety caps.

Both are validated eagerly and fail closed: a missing key, a non-positive tolerance, an
out-of-order waypoint bin or a split-lockout that permits ``frozen_test`` is an error at load
time, not a surprise mid-run.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from srpdik.constants import (
    SPLIT_DEVELOPMENT,
    SPLIT_FROZEN_TEST,
    WAYPOINTS_PER_TRAJECTORY,
)
from srpdik.exceptions import SRPDIKConfigError
from srpdik.paths import config_dir
from srpdik.utils.checksum import sha256_payload
from srpdik.utils.json_io import load_json

PROTOCOL_H8_WINDOW = "h8_window"
PROTOCOL_FULL400 = "full400"
PROTOCOL_BOTH = "both"
KNOWN_PROTOCOLS = (PROTOCOL_H8_WINDOW, PROTOCOL_FULL400, PROTOCOL_BOTH)
#: The protocols that actually execute (``both`` expands to these, in this order).
EXECUTABLE_PROTOCOLS = (PROTOCOL_H8_WINDOW, PROTOCOL_FULL400)

METHOD_PURE_DLS = "pure_dls"
METHOD_ZERO_ACTION = "zero_action_srppo_dls"
METHOD_TRAINED_DETERMINISTIC = "trained_srppo_dls_deterministic"
METHOD_TRAINED_STOCHASTIC = "trained_srppo_dls_stochastic"

DEFAULT_PROTOCOL_CONFIG = "dataset_v2_dev_locked.json"
DEFAULT_KAGGLE_RUNTIME_CONFIG = "kaggle_runtime.json"


def evaluation_config_dir() -> Path:
    """``configs/evaluation/`` under the project root."""
    return config_dir() / "evaluation"


def _require(payload: dict, key: str, source: str):
    if key not in payload:
        raise SRPDIKConfigError(f"missing required key {key!r} in {source}")
    return payload[key]


def _positive(value, name: str, source: str) -> float:
    number = float(value)
    if not number > 0.0:
        raise SRPDIKConfigError(f"{name} must be > 0 in {source}, got {number!r}")
    return number


def _non_negative(value, name: str, source: str) -> float:
    number = float(value)
    if number < 0.0:
        raise SRPDIKConfigError(f"{name} must be >= 0 in {source}, got {number!r}")
    return number


def _positive_int(value, name: str, source: str) -> int:
    number = int(value)
    if number <= 0:
        raise SRPDIKConfigError(f"{name} must be a positive integer in {source}, got {value!r}")
    return number


@dataclass(frozen=True)
class WaypointBin:
    """One inclusive waypoint-depth bucket used for grouped reporting."""

    name: str
    start: int
    end: int

    def contains(self, waypoint_index: int) -> bool:
        return self.start <= int(waypoint_index) <= self.end

    def as_dict(self) -> dict:
        return {"name": self.name, "start": self.start, "end": self.end}


@dataclass(frozen=True)
class ProtocolSpec:
    """One executable protocol: how many waypoints, starting where."""

    name: str
    horizon: int
    window_start_waypoint: int
    windows_per_trajectory: int

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "horizon": self.horizon,
            "window_start_waypoint": self.window_start_waypoint,
            "windows_per_trajectory": self.windows_per_trajectory,
        }


@dataclass(frozen=True)
class EvaluationProtocolConfig:
    """The locked evaluation protocol, fully validated."""

    schema_version: str
    method_version: str
    split: str
    dataset_version: str
    waypoints_per_trajectory: int

    position_tolerance_m: float
    orientation_tolerance_deg: float
    require_finite: bool

    initialization_waypoints: Tuple[int, int]
    warm_start_waypoints: Tuple[int, int]
    all_waypoints: Tuple[int, int]
    headline_partition: str

    waypoint_bins: Tuple[WaypointBin, ...]
    protocols: Dict[str, ProtocolSpec]

    primary_methods: Tuple[str, ...]
    optional_diagnostic_methods: Tuple[str, ...]
    reference_method: str
    candidate_method: str

    zero_action_position_tolerance_m: float
    zero_action_orientation_tolerance_deg: float
    zero_action_iteration_tolerance: int
    zero_action_joint_tolerance_rad: float
    zero_action_required: bool

    bootstrap_resample_unit: str
    bootstrap_num_resamples: int
    bootstrap_seed: int
    bootstrap_confidence_level: float
    bootstrap_paired: bool
    bootstrap_minimum_units: int

    accuracy_position_rmse_worse_tolerance_mm: float
    accuracy_orientation_rmse_worse_tolerance_deg: float
    cost_iteration_overhead_tolerance: float
    cost_runtime_overhead_ratio_tolerance: float

    min_trained_warm_start_success_rate: float
    min_success_improvement_pp: float
    require_rescue_exceeds_degradation: bool
    require_zero_action_identity: bool
    max_safety_violations: int
    max_continuity_violations: int
    require_accuracy_not_materially_worse: bool
    require_cost_within_tolerance: bool
    require_ci_lower_bound_above_zero: bool

    max_joint_jump_rad: float
    max_delta_norm_rad: float

    allowed_splits: Tuple[str, ...]
    validation_requires_explicit_authorization: bool
    frozen_test_permitted: bool

    require_artifact_env_hash_match: bool
    compared_components: Tuple[str, ...]

    policy_deterministic: bool
    torch_num_threads: int

    historical_reference: Dict[str, object]
    source_path: str
    config_hash: str
    raw: dict = field(repr=False, default_factory=dict)

    # ---- derived helpers -------------------------------------------------------------

    def bin_for(self, waypoint_index: int) -> Optional[str]:
        """Name of the waypoint bin containing ``waypoint_index``, or None if uncovered."""
        for bucket in self.waypoint_bins:
            if bucket.contains(waypoint_index):
                return bucket.name
        return None

    def is_initialization_waypoint(self, waypoint_index: int) -> bool:
        low, high = self.initialization_waypoints
        return low <= int(waypoint_index) <= high

    def is_warm_start_waypoint(self, waypoint_index: int) -> bool:
        low, high = self.warm_start_waypoints
        return low <= int(waypoint_index) <= high

    def executable_protocols(self, requested: str) -> Tuple[ProtocolSpec, ...]:
        """Expand a ``--protocol`` value into the ordered protocol specs to run."""
        key = str(requested).strip().lower()
        if key not in KNOWN_PROTOCOLS:
            raise SRPDIKConfigError(
                f"unknown protocol {requested!r}; known: {sorted(KNOWN_PROTOCOLS)}"
            )
        names = EXECUTABLE_PROTOCOLS if key == PROTOCOL_BOTH else (key,)
        missing = [name for name in names if name not in self.protocols]
        if missing:
            raise SRPDIKConfigError(
                f"protocol(s) {missing} requested but not defined in {self.source_path}"
            )
        return tuple(self.protocols[name] for name in names)

    def methods_for(self, include_stochastic: bool) -> Tuple[str, ...]:
        """The method list to execute, primary first, diagnostic last."""
        methods = tuple(self.primary_methods)
        if include_stochastic:
            methods = methods + tuple(self.optional_diagnostic_methods)
        return methods

    def as_dict(self) -> dict:
        """The raw payload, for embedding verbatim in a run's ``evaluation_config.json``."""
        return dict(self.raw)


def _load_waypoint_bins(payload: dict, source: str) -> Tuple[WaypointBin, ...]:
    raw_bins = _require(payload, "waypoint_bins", source)
    if not isinstance(raw_bins, list) or not raw_bins:
        raise SRPDIKConfigError(f"waypoint_bins must be a non-empty list in {source}")
    bins: List[WaypointBin] = []
    for entry in raw_bins:
        name = str(_require(entry, "name", source))
        start = int(_require(entry, "start", source))
        end = int(_require(entry, "end", source))
        if start < 0 or end < start:
            raise SRPDIKConfigError(
                f"waypoint bin {name!r} has an invalid range [{start}, {end}] in {source}"
            )
        bins.append(WaypointBin(name=name, start=start, end=end))
    bins.sort(key=lambda item: item.start)
    for previous, nxt in zip(bins, bins[1:]):
        if nxt.start <= previous.end:
            raise SRPDIKConfigError(
                f"waypoint bins {previous.name!r} and {nxt.name!r} overlap in {source}"
            )
    return tuple(bins)


def _load_protocols(payload: dict, source: str) -> Dict[str, ProtocolSpec]:
    raw = _require(payload, "protocols", source)
    if not isinstance(raw, dict) or not raw:
        raise SRPDIKConfigError(f"protocols must be a non-empty object in {source}")
    specs: Dict[str, ProtocolSpec] = {}
    for name, entry in raw.items():
        if name.startswith("_"):
            continue
        specs[name] = ProtocolSpec(
            name=name,
            horizon=_positive_int(_require(entry, "horizon", source), f"{name}.horizon", source),
            window_start_waypoint=int(entry.get("window_start_waypoint", 0)),
            windows_per_trajectory=_positive_int(
                entry.get("windows_per_trajectory", 1), f"{name}.windows_per_trajectory", source
            ),
        )
    for name in EXECUTABLE_PROTOCOLS:
        if name not in specs:
            raise SRPDIKConfigError(f"protocol {name!r} must be defined in {source}")
    return specs


def _range_pair(payload: dict, key: str, source: str) -> Tuple[int, int]:
    raw = _require(payload, key, source)
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise SRPDIKConfigError(f"{key} must be a [start, end] pair in {source}")
    low, high = int(raw[0]), int(raw[1])
    if low < 0 or high < low:
        raise SRPDIKConfigError(f"{key} has an invalid range [{low}, {high}] in {source}")
    return low, high


def load_evaluation_config(
    path: Optional[Union[str, Path]] = None,
) -> EvaluationProtocolConfig:
    """Load and validate the locked Dataset-v2 development evaluation protocol."""
    config_file = (
        Path(path)
        if path is not None
        else evaluation_config_dir() / DEFAULT_PROTOCOL_CONFIG
    )
    payload = load_json(config_file)
    source = str(config_file)

    dataset = _require(payload, "dataset", source)
    lockout = _require(payload, "split_lockout", source)
    success = _require(payload, "success", source)
    partition = _require(payload, "waypoint_partition", source)
    methods = _require(payload, "methods", source)
    identity = _require(payload, "zero_action_identity", source)
    bootstrap = _require(payload, "bootstrap", source)
    tolerances = _require(payload, "tolerances", source)
    gates = _require(payload, "gates", source)
    continuity = _require(payload, "continuity", source)
    dls_identity = _require(payload, "dls_identity", source)
    determinism = _require(payload, "determinism", source)

    split = str(_require(dataset, "split", source))
    allowed = tuple(str(item) for item in _require(lockout, "allowed_splits", source))
    if split not in allowed:
        raise SRPDIKConfigError(
            f"dataset.split {split!r} is not in split_lockout.allowed_splits {list(allowed)} "
            f"in {source}"
        )
    if split != SPLIT_DEVELOPMENT:
        raise SRPDIKConfigError(
            f"the locked evaluation protocol must target {SPLIT_DEVELOPMENT!r}, got {split!r} "
            f"in {source}"
        )
    if SPLIT_FROZEN_TEST in allowed:
        raise SRPDIKConfigError(
            f"split_lockout.allowed_splits must never contain {SPLIT_FROZEN_TEST!r} ({source})"
        )
    if bool(_require(lockout, "frozen_test_permitted", source)):
        raise SRPDIKConfigError(
            f"split_lockout.frozen_test_permitted must be false ({source})"
        )

    waypoints_per_trajectory = _positive_int(
        dataset.get("waypoints_per_trajectory", WAYPOINTS_PER_TRAJECTORY),
        "dataset.waypoints_per_trajectory",
        source,
    )

    primary = tuple(str(item) for item in _require(methods, "primary", source))
    for required_method in (METHOD_PURE_DLS, METHOD_ZERO_ACTION, METHOD_TRAINED_DETERMINISTIC):
        if required_method not in primary:
            raise SRPDIKConfigError(
                f"methods.primary must include {required_method!r} in {source}"
            )
    reference_method = str(_require(methods, "reference_method", source))
    candidate_method = str(_require(methods, "candidate_method", source))
    if reference_method not in primary or candidate_method not in primary:
        raise SRPDIKConfigError(
            f"methods.reference_method/candidate_method must both appear in methods.primary "
            f"({source})"
        )

    resample_unit = str(_require(bootstrap, "resample_unit", source))
    if resample_unit not in ("trajectory", "trial"):
        raise SRPDIKConfigError(
            f"bootstrap.resample_unit must be 'trajectory' or 'trial' (never 'waypoint' -- "
            f"waypoints inside a warm-start chain are serially dependent); got "
            f"{resample_unit!r} in {source}"
        )
    confidence = float(_require(bootstrap, "confidence_level", source))
    if not 0.5 < confidence < 1.0:
        raise SRPDIKConfigError(
            f"bootstrap.confidence_level must be in (0.5, 1.0), got {confidence!r} in {source}"
        )

    config = EvaluationProtocolConfig(
        schema_version=str(_require(payload, "schema_version", source)),
        method_version=str(payload.get("method_version", "")),
        split=split,
        dataset_version=str(_require(dataset, "version", source)),
        waypoints_per_trajectory=waypoints_per_trajectory,
        position_tolerance_m=_positive(
            _require(success, "position_tolerance_m", source), "success.position_tolerance_m", source
        ),
        orientation_tolerance_deg=_positive(
            _require(success, "orientation_tolerance_deg", source),
            "success.orientation_tolerance_deg",
            source,
        ),
        require_finite=bool(success.get("require_finite", True)),
        initialization_waypoints=_range_pair(partition, "initialization_waypoints", source),
        warm_start_waypoints=_range_pair(partition, "warm_start_waypoints", source),
        all_waypoints=_range_pair(partition, "all_waypoints", source),
        headline_partition=str(partition.get("headline_partition", "warm_start")),
        waypoint_bins=_load_waypoint_bins(payload, source),
        protocols=_load_protocols(payload, source),
        primary_methods=primary,
        optional_diagnostic_methods=tuple(
            str(item) for item in methods.get("optional_diagnostic", ())
        ),
        reference_method=reference_method,
        candidate_method=candidate_method,
        zero_action_position_tolerance_m=_non_negative(
            identity.get("position_tolerance_m", 1e-9), "zero_action.position_tolerance_m", source
        ),
        zero_action_orientation_tolerance_deg=_non_negative(
            identity.get("orientation_tolerance_deg", 1e-9),
            "zero_action.orientation_tolerance_deg",
            source,
        ),
        zero_action_iteration_tolerance=int(identity.get("iteration_tolerance", 0)),
        zero_action_joint_tolerance_rad=_non_negative(
            identity.get("joint_tolerance_rad", 1e-9), "zero_action.joint_tolerance_rad", source
        ),
        zero_action_required=bool(identity.get("required", True)),
        bootstrap_resample_unit=resample_unit,
        bootstrap_num_resamples=_positive_int(
            _require(bootstrap, "num_resamples", source), "bootstrap.num_resamples", source
        ),
        bootstrap_seed=int(_require(bootstrap, "seed", source)),
        bootstrap_confidence_level=confidence,
        bootstrap_paired=bool(bootstrap.get("paired", True)),
        bootstrap_minimum_units=_positive_int(
            bootstrap.get("minimum_units_for_ci", 3), "bootstrap.minimum_units_for_ci", source
        ),
        accuracy_position_rmse_worse_tolerance_mm=_non_negative(
            _require(tolerances, "accuracy_position_rmse_worse_tolerance_mm", source),
            "tolerances.accuracy_position_rmse_worse_tolerance_mm",
            source,
        ),
        accuracy_orientation_rmse_worse_tolerance_deg=_non_negative(
            _require(tolerances, "accuracy_orientation_rmse_worse_tolerance_deg", source),
            "tolerances.accuracy_orientation_rmse_worse_tolerance_deg",
            source,
        ),
        cost_iteration_overhead_tolerance=_non_negative(
            _require(tolerances, "cost_iteration_overhead_tolerance", source),
            "tolerances.cost_iteration_overhead_tolerance",
            source,
        ),
        cost_runtime_overhead_ratio_tolerance=_positive(
            _require(tolerances, "cost_runtime_overhead_ratio_tolerance", source),
            "tolerances.cost_runtime_overhead_ratio_tolerance",
            source,
        ),
        min_trained_warm_start_success_rate=float(
            _require(gates, "min_trained_warm_start_success_rate", source)
        ),
        min_success_improvement_pp=float(_require(gates, "min_success_improvement_pp", source)),
        require_rescue_exceeds_degradation=bool(
            gates.get("require_rescue_exceeds_degradation", True)
        ),
        require_zero_action_identity=bool(gates.get("require_zero_action_identity", True)),
        max_safety_violations=int(gates.get("max_safety_violations", 0)),
        max_continuity_violations=int(gates.get("max_continuity_violations", 0)),
        require_accuracy_not_materially_worse=bool(
            gates.get("require_accuracy_not_materially_worse", True)
        ),
        require_cost_within_tolerance=bool(gates.get("require_cost_within_tolerance", True)),
        require_ci_lower_bound_above_zero=bool(
            gates.get("require_ci_lower_bound_above_zero", True)
        ),
        max_joint_jump_rad=_positive(
            _require(continuity, "max_joint_jump_rad", source), "continuity.max_joint_jump_rad", source
        ),
        max_delta_norm_rad=_positive(
            _require(continuity, "max_delta_norm_rad", source), "continuity.max_delta_norm_rad", source
        ),
        allowed_splits=allowed,
        validation_requires_explicit_authorization=bool(
            lockout.get("validation_requires_explicit_authorization", True)
        ),
        frozen_test_permitted=False,
        require_artifact_env_hash_match=bool(
            dls_identity.get("require_artifact_env_hash_match", True)
        ),
        compared_components=tuple(
            str(item) for item in dls_identity.get("compared_components", ())
        ),
        policy_deterministic=bool(determinism.get("policy_deterministic", True)),
        torch_num_threads=_positive_int(
            determinism.get("torch_num_threads", 1), "determinism.torch_num_threads", source
        ),
        historical_reference=dict(payload.get("historical_reference", {})),
        source_path=source,
        config_hash=sha256_payload(payload),
        raw=payload,
    )

    low, high = config.warm_start_waypoints
    if low == 0:
        raise SRPDIKConfigError(
            f"waypoint_partition.warm_start_waypoints must exclude waypoint 0 (the "
            f"initialization problem); got [{low}, {high}] in {source}"
        )
    return config


@dataclass(frozen=True)
class KaggleEvaluationRuntime:
    """Kaggle control-panel defaults, benchmark grid and auto-resolution policy."""

    schema_version: str
    control_panel_defaults: Dict[str, object]
    benchmark_devices: Tuple[str, ...]
    benchmark_policy_batch_sizes: Tuple[int, ...]
    benchmark_dls_worker_counts: Tuple[int, ...]
    benchmark_warmup_iterations: int
    benchmark_measure_iterations: int
    benchmark_probe_waypoints: int
    benchmark_probe_trials: int
    benchmark_verify_determinism: bool
    benchmark_skip_cuda_if_unavailable: bool
    benchmark_max_total_seconds: float
    device_order: Tuple[str, ...]
    dls_workers_default: int
    dls_workers_max: int
    policy_batch_size_default: int
    policy_batch_size_max: int
    export_zip_name: str
    export_working_root: str
    export_include_parquet: bool
    max_local_trials: int
    max_local_waypoints_total: int
    max_local_protocols: int
    never_batch_sequential_waypoints: bool
    source_path: str
    config_hash: str
    raw: dict = field(repr=False, default_factory=dict)

    def as_dict(self) -> dict:
        return dict(self.raw)


def load_kaggle_runtime(
    path: Optional[Union[str, Path]] = None,
) -> KaggleEvaluationRuntime:
    """Load and validate the Kaggle evaluation runtime defaults."""
    config_file = (
        Path(path)
        if path is not None
        else evaluation_config_dir() / DEFAULT_KAGGLE_RUNTIME_CONFIG
    )
    payload = load_json(config_file)
    source = str(config_file)

    defaults = _require(payload, "control_panel_defaults", source)
    benchmark = _require(payload, "benchmark", source)
    auto = _require(payload, "auto_resolution", source)
    export = _require(payload, "export", source)
    caps = _require(payload, "local_safety_caps", source)
    policy = _require(payload, "execution_policy", source)

    if bool(defaults.get("RUN_EVALUATION", False)):
        raise SRPDIKConfigError(
            f"control_panel_defaults.RUN_EVALUATION must default to false so a long full400 "
            f"sweep is never started by simply running the notebook ({source})"
        )
    if not bool(policy.get("never_batch_sequential_waypoints_within_trajectory", False)):
        raise SRPDIKConfigError(
            f"execution_policy.never_batch_sequential_waypoints_within_trajectory must be true: "
            f"waypoints inside a trajectory are serially dependent ({source})"
        )

    batch_sizes = tuple(
        _positive_int(item, "benchmark.policy_batch_sizes", source)
        for item in _require(benchmark, "policy_batch_sizes", source)
    )
    worker_counts = tuple(
        _positive_int(item, "benchmark.dls_worker_counts", source)
        for item in _require(benchmark, "dls_worker_counts", source)
    )
    if not batch_sizes or not worker_counts:
        raise SRPDIKConfigError(
            f"benchmark.policy_batch_sizes and benchmark.dls_worker_counts must be non-empty "
            f"({source})"
        )

    return KaggleEvaluationRuntime(
        schema_version=str(_require(payload, "schema_version", source)),
        control_panel_defaults=dict(defaults),
        benchmark_devices=tuple(str(item) for item in _require(benchmark, "devices", source)),
        benchmark_policy_batch_sizes=batch_sizes,
        benchmark_dls_worker_counts=worker_counts,
        benchmark_warmup_iterations=int(benchmark.get("warmup_iterations", 2)),
        benchmark_measure_iterations=_positive_int(
            benchmark.get("measure_iterations", 8), "benchmark.measure_iterations", source
        ),
        benchmark_probe_waypoints=_positive_int(
            benchmark.get("probe_waypoints", 8), "benchmark.probe_waypoints", source
        ),
        benchmark_probe_trials=_positive_int(
            benchmark.get("probe_trials", 4), "benchmark.probe_trials", source
        ),
        benchmark_verify_determinism=bool(benchmark.get("verify_determinism_against_serial", True)),
        benchmark_skip_cuda_if_unavailable=bool(benchmark.get("skip_cuda_if_unavailable", True)),
        benchmark_max_total_seconds=_positive(
            benchmark.get("max_total_seconds", 900), "benchmark.max_total_seconds", source
        ),
        device_order=tuple(str(item) for item in auto.get("device_order", ("cuda", "cpu"))),
        dls_workers_default=_positive_int(
            auto.get("dls_workers_default", 1), "auto_resolution.dls_workers_default", source
        ),
        dls_workers_max=_positive_int(
            auto.get("dls_workers_max", 4), "auto_resolution.dls_workers_max", source
        ),
        policy_batch_size_default=_positive_int(
            auto.get("policy_batch_size_default", 16),
            "auto_resolution.policy_batch_size_default",
            source,
        ),
        policy_batch_size_max=_positive_int(
            auto.get("policy_batch_size_max", 128),
            "auto_resolution.policy_batch_size_max",
            source,
        ),
        export_zip_name=str(_require(export, "zip_name", source)),
        export_working_root=str(export.get("working_root", "/kaggle/working")),
        export_include_parquet=bool(export.get("include_parquet", True)),
        max_local_trials=_positive_int(
            caps.get("max_local_trials", 4), "local_safety_caps.max_local_trials", source
        ),
        max_local_waypoints_total=_positive_int(
            caps.get("max_local_waypoints_total", 4096),
            "local_safety_caps.max_local_waypoints_total",
            source,
        ),
        max_local_protocols=_positive_int(
            caps.get("max_local_protocols", 2), "local_safety_caps.max_local_protocols", source
        ),
        never_batch_sequential_waypoints=True,
        source_path=source,
        config_hash=sha256_payload(payload),
        raw=payload,
    )


def assert_evaluation_split_allowed(
    split: str,
    config: EvaluationProtocolConfig,
    *,
    validation_authorized: bool = False,
) -> str:
    """Local, fail-closed split check layered on top of ``srpdik.data.split_guard``.

    Returns the canonical split name. Raises ``SRPDIKConfigError`` before any dataset path is
    built when the request is outside the locked protocol.
    """
    from srpdik.data.split_guard import canonicalize_split

    canonical = canonicalize_split(split)
    if canonical == SPLIT_FROZEN_TEST:
        raise SRPDIKConfigError(
            "frozen_test evaluation is not implemented and is refused by the locked protocol; "
            "a frozen run requires its own dedicated, ledger-gated path"
        )
    if canonical not in config.allowed_splits:
        if canonical == "validation" and validation_authorized:
            return canonical
        raise SRPDIKConfigError(
            f"split {canonical!r} is not permitted by {config.source_path} "
            f"(allowed: {list(config.allowed_splits)})"
            + (
                "; validation additionally requires explicit authorization"
                if canonical == "validation"
                else ""
            )
        )
    return canonical
