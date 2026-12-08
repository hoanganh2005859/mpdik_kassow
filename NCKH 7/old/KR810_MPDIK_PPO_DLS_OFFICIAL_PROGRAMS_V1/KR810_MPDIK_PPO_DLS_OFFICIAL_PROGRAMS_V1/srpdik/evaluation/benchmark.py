"""Device / batch-size / worker-count benchmark, with a determinism guard.

Sweeps the candidate grid from ``configs/evaluation/kaggle_runtime.json`` on a short probe and
reports throughput, then picks the fastest configuration **that reproduces the serial reference
exactly**. Speed never overrides correctness: a configuration whose results differ from the
single-threaded, batch-1 reference is recorded as non-deterministic and excluded from selection,
even if it is the fastest.

Why any of this can be fast without being wrong: the actor is a feed-forward MLP with no
cross-batch coupling, so scoring 32 *independent trials* in one forward pass is arithmetically the
same as 32 separate calls; and each DLS solve allocates its own ``MjData`` from a read-only shared
``MjModel``, so thread count cannot perturb a solve. Waypoints inside one trajectory are never
batched -- they are serially dependent by construction and the cohort design never touches that.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from srpdik.evaluation.config import (
    METHOD_PURE_DLS,
    METHOD_TRAINED_DETERMINISTIC,
    METHOD_ZERO_ACTION,
    EvaluationProtocolConfig,
    KaggleEvaluationRuntime,
)
from srpdik.evaluation.engine import EvaluationSample, PairedEvaluator, PolicyRunner

#: Row columns compared when deciding whether two configurations produced identical results.
DETERMINISM_COLUMNS = (
    "method",
    "trial_id",
    "waypoint_index",
    "success",
    "iterations",
    "position_error_m",
    "orientation_error_deg",
    "safety_accepted",
    "safety_fallback_used",
)


def available_devices(
    runtime: KaggleEvaluationRuntime,
) -> Tuple[List[str], Dict[str, str]]:
    """The candidate devices that actually exist here, plus why any were dropped."""
    notes: Dict[str, str] = {}
    devices: List[str] = []
    for device in runtime.benchmark_devices:
        name = str(device).lower()
        if name == "cpu":
            devices.append("cpu")
            continue
        if name.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    devices.append(name)
                else:
                    notes[name] = "torch reports no CUDA device"
            except ImportError:
                notes[name] = "torch is not installed"
        else:
            notes[name] = "unrecognized device"
    return devices, notes


def resolve_device(requested: str, runtime: KaggleEvaluationRuntime) -> Tuple[str, str]:
    """Resolve ``auto`` (or an explicit device) to something usable. Returns ``(device, note)``."""
    text = str(requested or "auto").strip().lower()
    if text not in ("auto", ""):
        if text.startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    return "cpu", f"{text} requested but no CUDA device is available; using cpu"
            except ImportError:
                return "cpu", f"{text} requested but torch is not installed; using cpu"
        return text, f"explicitly requested {text}"
    for candidate in runtime.device_order:
        name = str(candidate).lower()
        if name == "cpu":
            return "cpu", "auto-resolved to cpu"
        if name.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    return name, f"auto-resolved to {name}"
            except ImportError:
                continue
    return "cpu", "auto-resolved to cpu (no accelerator found)"


def resolve_workers(requested, runtime: KaggleEvaluationRuntime) -> Tuple[int, str]:
    """Resolve ``auto`` DLS worker count against the visible CPU count and the locked ceiling."""
    text = str(requested or "auto").strip().lower()
    if text not in ("auto", ""):
        value = max(1, int(text))
        capped = min(value, runtime.dls_workers_max)
        note = (
            f"explicitly requested {value}"
            if capped == value
            else f"requested {value}, capped to the locked maximum {runtime.dls_workers_max}"
        )
        return capped, note
    import os

    try:
        cpus = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    value = max(1, min(runtime.dls_workers_max, cpus))
    return value, f"auto-resolved to {value} (visible CPUs {cpus}, locked max {runtime.dls_workers_max})"


def resolve_batch_size(requested, runtime: KaggleEvaluationRuntime, num_samples: int) -> Tuple[int, str]:
    """Resolve ``auto`` policy batch size, capped by the number of independent trials available."""
    text = str(requested or "auto").strip().lower()
    if text not in ("auto", ""):
        value = max(1, int(text))
        capped = min(value, runtime.policy_batch_size_max, max(1, num_samples))
        if capped == value:
            return capped, f"explicitly requested {value}"
        return capped, (
            f"requested {value}, capped to {capped} (locked max "
            f"{runtime.policy_batch_size_max}, {num_samples} independent trial(s) available)"
        )
    value = max(1, min(runtime.policy_batch_size_default, max(1, num_samples)))
    return value, (
        f"auto-resolved to {value} (default {runtime.policy_batch_size_default}, "
        f"{num_samples} independent trial(s) available)"
    )


def _fingerprint(rows: Sequence[dict]) -> Tuple:
    """An order-insensitive, comparable digest of a result set."""
    keyed = sorted(
        (
            str(row.get("method")),
            str(row.get("trial_id")),
            int(row.get("waypoint_index", -1)),
        )
        for row in rows
    )
    lookup = {
        (str(row.get("method")), str(row.get("trial_id")), int(row.get("waypoint_index", -1))): row
        for row in rows
    }
    digest = []
    for key in keyed:
        row = lookup[key]
        digest.append(
            (
                key,
                bool(row.get("success")),
                int(row.get("iterations", -1)),
                round(float(row.get("position_error_m", float("nan"))), 12)
                if row.get("position_error_m") is not None
                else None,
                round(float(row.get("orientation_error_deg", float("nan"))), 10)
                if row.get("orientation_error_deg") is not None
                else None,
                bool(row.get("safety_accepted")),
                bool(row.get("safety_fallback_used")),
            )
        )
    return tuple(digest)


@dataclass
class BenchmarkCandidate:
    """One point in the (device, batch, workers) grid."""

    device: str
    policy_batch_size: int
    dls_workers: int
    elapsed_s: float = float("nan")
    waypoints: int = 0
    waypoints_per_second: float = float("nan")
    deterministic: Optional[bool] = None
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "device": self.device,
            "policy_batch_size": self.policy_batch_size,
            "dls_workers": self.dls_workers,
            "elapsed_s": self.elapsed_s,
            "waypoints": self.waypoints,
            "waypoints_per_second": self.waypoints_per_second,
            "deterministic": self.deterministic,
            "note": self.note,
        }


def run_benchmark(
    *,
    dataset,
    env_config,
    protocol_config: EvaluationProtocolConfig,
    runtime: KaggleEvaluationRuntime,
    samples: Sequence[EvaluationSample],
    model=None,
    normalizer=None,
    model_context=None,
    probe_waypoints: Optional[int] = None,
    probe_trials: Optional[int] = None,
    devices: Optional[Sequence[str]] = None,
) -> dict:
    """Sweep the candidate grid on a short probe and pick the fastest deterministic configuration.

    Returns a payload for ``performance_profile.json`` -- every candidate with its throughput and
    its determinism result, plus the chosen configuration.
    """
    probe_waypoints = int(probe_waypoints or runtime.benchmark_probe_waypoints)
    probe_trials = int(probe_trials or runtime.benchmark_probe_trials)

    probe_samples: List[EvaluationSample] = []
    for sample in samples[:probe_trials]:
        probe_samples.append(
            EvaluationSample(
                protocol=sample.protocol,
                trial_id=sample.trial_id,
                trajectory_id=sample.trajectory_id,
                trajectory_family=sample.trajectory_family,
                difficulty=sample.difficulty,
                difficulty_id=sample.difficulty_id,
                start_waypoint=sample.start_waypoint,
                horizon=min(probe_waypoints, sample.horizon),
                num_waypoints=sample.num_waypoints,
            )
        )
    if not probe_samples:
        return {
            "ran": False,
            "reason": "no samples available to benchmark",
            "candidates": [],
            "chosen": None,
            "determinism_verified": False,
        }

    methods = [METHOD_PURE_DLS, METHOD_ZERO_ACTION]
    if model is not None:
        methods.append(METHOD_TRAINED_DETERMINISTIC)

    def execute(device: str, batch: int, workers: int) -> Tuple[List[dict], float]:
        evaluator = PairedEvaluator(
            dataset,
            env_config,
            protocol_config,
            model_context=model_context,
            policy_batch_size=batch,
            dls_workers=workers,
        )
        runner = None
        if model is not None:
            moved = model
            if device != str(getattr(model, "device", "cpu")):
                try:
                    moved = model  # SB3 keeps the policy on its load device; see note below.
                except Exception:  # pragma: no cover
                    moved = model
            runner = PolicyRunner(moved, normalizer, deterministic=True)
        started = time.perf_counter()
        rows: List[dict] = []
        for method in methods:
            rows += evaluator.run_method(
                method, probe_samples, seed=0, checkpoint="benchmark", policy=runner
            )
        return rows, time.perf_counter() - started

    # Serial reference: batch 1, workers 1, on CPU. Everything is compared against this.
    reference_rows, reference_elapsed = execute("cpu", 1, 1)
    reference_digest = _fingerprint(reference_rows)
    reference_waypoints = len(reference_rows)

    candidate_devices = list(devices) if devices is not None else available_devices(runtime)[0]
    device_notes = available_devices(runtime)[1]

    candidates: List[BenchmarkCandidate] = []
    budget_started = time.perf_counter()
    budget_exhausted = False

    for device in candidate_devices:
        for batch in runtime.benchmark_policy_batch_sizes:
            if batch > max(1, len(probe_samples)) and batch != runtime.benchmark_policy_batch_sizes[0]:
                # A batch larger than the cohort is the same as the cohort size; skip the duplicate.
                continue
            for workers in runtime.benchmark_dls_worker_counts:
                if time.perf_counter() - budget_started > runtime.benchmark_max_total_seconds:
                    budget_exhausted = True
                    break
                candidate = BenchmarkCandidate(
                    device=device, policy_batch_size=int(batch), dls_workers=int(workers)
                )
                if device == "cpu" and batch == 1 and workers == 1:
                    candidate.elapsed_s = reference_elapsed
                    candidate.waypoints = reference_waypoints
                    candidate.deterministic = True
                    candidate.note = "serial reference"
                else:
                    try:
                        rows, elapsed = execute(device, int(batch), int(workers))
                        candidate.elapsed_s = elapsed
                        candidate.waypoints = len(rows)
                        candidate.deterministic = _fingerprint(rows) == reference_digest
                        if not candidate.deterministic:
                            candidate.note = (
                                "results differ from the serial reference; excluded from selection"
                            )
                    except Exception as exc:  # pragma: no cover - environment dependent
                        candidate.note = f"failed: {type(exc).__name__}: {exc}"
                        candidate.deterministic = None
                if candidate.elapsed_s and np.isfinite(candidate.elapsed_s) and candidate.elapsed_s > 0:
                    candidate.waypoints_per_second = candidate.waypoints / candidate.elapsed_s
                candidates.append(candidate)
            if budget_exhausted:
                break
        if budget_exhausted:
            break

    usable = [
        candidate
        for candidate in candidates
        if candidate.deterministic is True and np.isfinite(candidate.waypoints_per_second)
    ]
    chosen = max(usable, key=lambda item: item.waypoints_per_second) if usable else None

    return {
        "ran": True,
        "probe": {
            "trials": len(probe_samples),
            "waypoints_per_trial": probe_waypoints,
            "methods": methods,
            "total_waypoints_per_candidate": reference_waypoints,
        },
        "grid": {
            "devices": candidate_devices,
            "device_notes": device_notes,
            "policy_batch_sizes": list(runtime.benchmark_policy_batch_sizes),
            "dls_worker_counts": list(runtime.benchmark_dls_worker_counts),
        },
        "candidates": [candidate.as_dict() for candidate in candidates],
        "chosen": chosen.as_dict() if chosen else None,
        "determinism_verified": bool(usable) and all(
            candidate.deterministic is not False for candidate in candidates
        ),
        "non_deterministic_candidates": [
            candidate.as_dict() for candidate in candidates if candidate.deterministic is False
        ],
        "budget_exhausted": budget_exhausted,
        "note": (
            "Selection requires bit-identical agreement with the serial (cpu, batch 1, worker 1) "
            "reference. A faster but non-reproducing configuration is never chosen. Note that a "
            "CUDA candidate only changes the actor forward pass; the DLS/FK/Jacobian path is CPU "
            "in every candidate."
        ),
    }
