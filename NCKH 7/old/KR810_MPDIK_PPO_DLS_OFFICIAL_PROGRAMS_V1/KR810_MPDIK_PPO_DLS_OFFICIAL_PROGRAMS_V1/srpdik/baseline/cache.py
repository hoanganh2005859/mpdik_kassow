"""Pure-DLS baseline cache with hash-keyed alignment (design section 17.2).

A paired reward is only meaningful if the baseline it is compared against solved *the same
task, from the same base seed, under the same solver config*. This module makes that
structural: a lookup is keyed by

    dataset fingerprint | split | trajectory_id | trial_id | waypoint_id |
    q_base fingerprint  | dls_config_hash | metric implementation version

and a key mismatch is a hard error, never a silent recompute against different settings.

Two things are worth being explicit about.

**Why q_base is part of the key.** The design's baseline ``B_k`` is pure *warm-start* DLS, whose
seed at waypoint k is the baseline's own previous solution. Once the hybrid arm diverges, the
two arms are at different base configurations, so a per-waypoint baseline row is only reusable
for the base seed it was computed from. Including the seed fingerprint means a stale row can
never be silently paired with a different state. The consequence is that in a sequential rollout
the baseline chain must be advanced alongside the hybrid chain, which
``BaselineCache.solve`` does deterministically.

**Determinism.** The locked solver is a pure function of (model, seed, target, config), so a
cache miss is filled by simply running it. Nothing is sampled, so a rebuilt cache is identical
to a loaded one.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from srpdik.dls.solver import DLSResult, solve_dls_until_converged
from srpdik.dls.success_tiers import classify_success
from srpdik.exceptions import BaselineCacheError
from srpdik.kinematics.model_loader import ModelContext
from srpdik.utils.checksum import sha256_payload

#: Bump when the recorded metric set or its computation changes, so old caches are rejected
#: rather than reinterpreted.
METRIC_IMPLEMENTATION_VERSION = "baseline-metrics-v1.0.0"

#: Rounding used for the seed fingerprint. Well below solver tolerances, but coarse enough that
#: last-bit float noise does not fragment the cache.
_SEED_FINGERPRINT_DECIMALS = 12


def seed_fingerprint(q: np.ndarray) -> str:
    """Stable fingerprint of a base seed vector."""
    q_arr = np.asarray(q, dtype=np.float64)
    if not np.all(np.isfinite(q_arr)):
        raise BaselineCacheError("cannot fingerprint a non-finite seed")
    return sha256_payload(np.round(q_arr, _SEED_FINGERPRINT_DECIMALS).tolist())[:32]


@dataclass(frozen=True)
class BaselineKey:
    """Everything that must match for a baseline row to be poolable with a hybrid result."""

    dataset_fingerprint: str
    split: str
    trajectory_id: str
    trial_id: str
    waypoint_id: int
    seed_fingerprint: str
    dls_config_hash: str
    metric_version: str = METRIC_IMPLEMENTATION_VERSION

    def as_tuple(self) -> Tuple:
        return (
            self.dataset_fingerprint,
            self.split,
            self.trajectory_id,
            self.trial_id,
            int(self.waypoint_id),
            self.seed_fingerprint,
            self.dls_config_hash,
            self.metric_version,
        )

    def digest(self) -> str:
        return sha256_payload(list(self.as_tuple()))

    def as_dict(self) -> dict:
        return {
            "dataset_fingerprint": self.dataset_fingerprint,
            "split": self.split,
            "trajectory_id": self.trajectory_id,
            "trial_id": self.trial_id,
            "waypoint_id": int(self.waypoint_id),
            "seed_fingerprint": self.seed_fingerprint,
            "dls_config_hash": self.dls_config_hash,
            "metric_version": self.metric_version,
        }


@dataclass(frozen=True)
class BaselineRecord:
    """Per-waypoint pure-DLS metrics. Holds no protected reference solution.

    ``q_solution`` here is the *baseline's own* DLS output -- a solver result, not a dataset
    reference. It is used solely to advance the baseline warm-start chain, and is never exposed
    to the observation builder or used as a PPO/DLS seed.
    """

    key: BaselineKey
    success: bool
    standard_success: bool
    iterations: int
    position_error_m: float
    orientation_error_rad: float
    orientation_error_deg: float
    minimum_joint_limit_margin: float
    sigma_min: float
    failure_reason: Optional[str]
    q_solution: np.ndarray

    def as_result(self) -> DLSResult:
        """Re-expose the record as a DLSResult so the reward sees one uniform type."""
        return DLSResult(
            q_solution=np.asarray(self.q_solution, dtype=np.float64).copy(),
            success=self.success,
            iterations=self.iterations,
            position_error_m=self.position_error_m,
            orientation_error_rad=self.orientation_error_rad,
            orientation_error_deg=self.orientation_error_deg,
            solve_time_ms=0.0,
            sigma_min=self.sigma_min,
            condition_number=float("nan"),
            damping=float("nan"),
            joint_limit_violation=False,
            minimum_joint_limit_margin=self.minimum_joint_limit_margin,
            failure_reason=self.failure_reason,
        )

    def as_row(self) -> dict:
        row = self.key.as_dict()
        row.update(
            {
                "success": self.success,
                "standard_success": self.standard_success,
                "iterations": self.iterations,
                "position_error_m": self.position_error_m,
                "orientation_error_rad": self.orientation_error_rad,
                "orientation_error_deg": self.orientation_error_deg,
                "minimum_joint_limit_margin": self.minimum_joint_limit_margin,
                "sigma_min": self.sigma_min,
                "failure_reason": self.failure_reason,
                "q_solution": np.asarray(self.q_solution, dtype=np.float64).tolist(),
            }
        )
        return row


class BaselineCache:
    """In-memory (optionally disk-backed) store of pure-DLS baseline rows.

    A cache instance is bound to one dataset fingerprint, split and DLS config hash. Any key
    that disagrees with that binding is rejected, so a cache built for one configuration can
    never be consumed under another.
    """

    def __init__(
        self,
        model_context: ModelContext,
        dls_config: dict,
        dls_config_hash: str,
        dataset_fingerprint: str,
        split: str,
        success_tiers: dict,
    ) -> None:
        self.model_context = model_context
        self.dls_config = dls_config
        self.dls_config_hash = dls_config_hash
        self.dataset_fingerprint = dataset_fingerprint
        self.split = split
        self.success_tiers = success_tiers
        self._rows: Dict[str, BaselineRecord] = {}
        self.hits = 0
        self.misses = 0

    # ---- key handling ----------------------------------------------------------------

    def make_key(
        self,
        trajectory_id: str,
        trial_id: str,
        waypoint_id: int,
        q_base: np.ndarray,
    ) -> BaselineKey:
        return BaselineKey(
            dataset_fingerprint=self.dataset_fingerprint,
            split=self.split,
            trajectory_id=trajectory_id,
            trial_id=trial_id,
            waypoint_id=int(waypoint_id),
            seed_fingerprint=seed_fingerprint(q_base),
            dls_config_hash=self.dls_config_hash,
        )

    def _assert_key_compatible(self, key: BaselineKey) -> None:
        problems = []
        if key.dataset_fingerprint != self.dataset_fingerprint:
            problems.append(
                f"dataset fingerprint {key.dataset_fingerprint!r} != {self.dataset_fingerprint!r}"
            )
        if key.split != self.split:
            problems.append(f"split {key.split!r} != {self.split!r}")
        if key.dls_config_hash != self.dls_config_hash:
            problems.append(f"DLS config hash {key.dls_config_hash!r} != {self.dls_config_hash!r}")
        if key.metric_version != METRIC_IMPLEMENTATION_VERSION:
            problems.append(
                f"metric version {key.metric_version!r} != {METRIC_IMPLEMENTATION_VERSION!r}"
            )
        if problems:
            raise BaselineCacheError(
                "baseline key is not compatible with this cache: " + "; ".join(problems)
            )

    # ---- lookup / build ---------------------------------------------------------------

    def solve(
        self,
        key: BaselineKey,
        q_base: np.ndarray,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
    ) -> BaselineRecord:
        """Return the baseline row for ``key``, computing it with the locked solver on a miss.

        The seed passed here must be the *baseline chain's* own base configuration -- never the
        hybrid's, and never a dataset reference solution.
        """
        self._assert_key_compatible(key)
        if seed_fingerprint(q_base) != key.seed_fingerprint:
            raise BaselineCacheError(
                "q_base does not match the seed fingerprint in the key; refusing to pair a "
                "baseline computed from a different seed"
            )

        digest = key.digest()
        cached = self._rows.get(digest)
        if cached is not None:
            self.hits += 1
            return cached

        self.misses += 1
        result = solve_dls_until_converged(
            self.model_context, q_base, target_position, target_rotation, self.dls_config
        )
        record = BaselineRecord(
            key=key,
            success=bool(result.success),
            standard_success=bool(classify_success(result, self.success_tiers)["standard"]),
            iterations=int(result.iterations),
            position_error_m=float(result.position_error_m),
            orientation_error_rad=float(result.orientation_error_rad),
            orientation_error_deg=float(result.orientation_error_deg),
            minimum_joint_limit_margin=float(result.minimum_joint_limit_margin),
            sigma_min=float(result.sigma_min),
            failure_reason=result.failure_reason,
            q_solution=np.asarray(result.q_solution, dtype=np.float64).copy(),
        )
        self._rows[digest] = record
        return record

    def get(self, key: BaselineKey) -> BaselineRecord:
        """Strict lookup: raises on a miss instead of computing a substitute."""
        self._assert_key_compatible(key)
        record = self._rows.get(key.digest())
        if record is None:
            raise BaselineCacheError(
                f"no baseline row for key {key.as_dict()}; the cache is incomplete or stale"
            )
        return record

    def __len__(self) -> int:
        return len(self._rows)

    # ---- persistence -------------------------------------------------------------------

    def save(self, path: Path) -> Path:
        """Write the cache as JSON with its binding recorded in the header."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "header": {
                "dataset_fingerprint": self.dataset_fingerprint,
                "split": self.split,
                "dls_config_hash": self.dls_config_hash,
                "metric_version": METRIC_IMPLEMENTATION_VERSION,
                "row_count": len(self._rows),
            },
            "rows": [record.as_row() for record in self._rows.values()],
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def load(self, path: Path) -> int:
        """Load rows from disk, rejecting a cache whose header disagrees with this binding."""
        path = Path(path)
        if not path.is_file():
            raise BaselineCacheError(f"baseline cache file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        header = payload.get("header", {})

        problems = []
        if header.get("dataset_fingerprint") != self.dataset_fingerprint:
            problems.append("dataset fingerprint mismatch")
        if header.get("split") != self.split:
            problems.append("split mismatch")
        if header.get("dls_config_hash") != self.dls_config_hash:
            problems.append("DLS config hash mismatch")
        if header.get("metric_version") != METRIC_IMPLEMENTATION_VERSION:
            problems.append("metric version mismatch")
        if problems:
            raise BaselineCacheError(
                f"refusing to load stale baseline cache {path}: {'; '.join(problems)}"
            )

        loaded = 0
        for row in payload.get("rows", []):
            key = BaselineKey(
                dataset_fingerprint=row["dataset_fingerprint"],
                split=row["split"],
                trajectory_id=row["trajectory_id"],
                trial_id=row["trial_id"],
                waypoint_id=int(row["waypoint_id"]),
                seed_fingerprint=row["seed_fingerprint"],
                dls_config_hash=row["dls_config_hash"],
                metric_version=row["metric_version"],
            )
            self._rows[key.digest()] = BaselineRecord(
                key=key,
                success=bool(row["success"]),
                standard_success=bool(row["standard_success"]),
                iterations=int(row["iterations"]),
                position_error_m=float(row["position_error_m"]),
                orientation_error_rad=float(row["orientation_error_rad"]),
                orientation_error_deg=float(row["orientation_error_deg"]),
                minimum_joint_limit_margin=float(row["minimum_joint_limit_margin"]),
                sigma_min=float(row["sigma_min"]),
                failure_reason=row["failure_reason"],
                q_solution=np.asarray(row["q_solution"], dtype=np.float64),
            )
            loaded += 1
        return loaded
