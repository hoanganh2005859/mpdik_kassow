"""Observation normalization with an explicit freeze policy and a portable manifest.

This is deliberately *not* SB3's ``VecNormalize``. Three requirements it cannot express:

1. **Freeze semantics are a property of the run phase, not of a flag someone remembers to set.**
   Statistics update only while ``training`` is True, and the evaluation/validation paths flip it
   off through :meth:`ObservationNormalizer.frozen`, a context manager that restores the previous
   state even if the caller raises.
2. **The 62-D schema is checked at every boundary.** A checkpoint whose statistics were fitted
   under a different observation layout is refused, not broadcast into place.
3. **Binary flags are excluded by index.** ``previous_standard_success`` (57) and
   ``is_trial_start`` (61) are 0/1 indicators whose meaning is positional; whitening them turns
   "this is a true trial start" into a run-dependent real number and destroys the one feature the
   shared policy uses to tell its two modes apart.

Statistics are accumulated with Chan's parallel variance update, so folding a batch of *n*
observations in one call is numerically identical to folding them one at a time and does not
depend on the batch size.

Split policy: only ``development`` may ever fit statistics. ``fit_split`` is recorded in the
manifest and re-checked on load, so a resumed run cannot quietly inherit statistics that were
fitted on anything else.
"""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from srpdik.constants import (
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    SPLIT_DEVELOPMENT,
)
from srpdik.exceptions import NormalizationError

STATS_FILENAME = "observation_stats.npz"
MANIFEST_FILENAME = "normalization_manifest.json"
NORMALIZATION_VERSION = "obsnorm-v1.0.0"

#: Locked observation indices that are 0/1 indicators and must pass through unwhitened.
DEFAULT_EXCLUDED_INDICES: Tuple[int, ...] = (57, 61)


@dataclass
class RunningStats:
    """Streaming mean/variance over 62-D observations."""

    count: float = 0.0
    mean: np.ndarray = None  # type: ignore[assignment]
    m2: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.mean is None:
            self.mean = np.zeros(OBSERVATION_DIM, dtype=np.float64)
        if self.m2 is None:
            self.m2 = np.zeros(OBSERVATION_DIM, dtype=np.float64)
        self.mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        self.m2 = np.asarray(self.m2, dtype=np.float64).reshape(-1)
        if self.mean.shape != (OBSERVATION_DIM,) or self.m2.shape != (OBSERVATION_DIM,):
            raise NormalizationError(
                f"running statistics must have shape ({OBSERVATION_DIM},); got mean "
                f"{self.mean.shape}, m2 {self.m2.shape}"
            )

    @property
    def variance(self) -> np.ndarray:
        """Population variance. Unit variance until at least two samples exist."""
        if self.count < 2.0:
            return np.ones(OBSERVATION_DIM, dtype=np.float64)
        return self.m2 / self.count

    def update(self, batch: np.ndarray) -> None:
        """Fold a ``(n, 62)`` (or ``(62,)``) batch in with Chan's parallel update."""
        array = np.asarray(batch, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[1] != OBSERVATION_DIM:
            raise NormalizationError(
                f"observation batch must have shape (n, {OBSERVATION_DIM}), got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise NormalizationError(
                "refusing to fold non-finite observations into the normalization statistics"
            )
        n = float(array.shape[0])
        if n == 0.0:
            return

        batch_mean = array.mean(axis=0)
        batch_m2 = ((array - batch_mean) ** 2).sum(axis=0)

        total = self.count + n
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (n / total)
        self.m2 = self.m2 + batch_m2 + (delta ** 2) * (self.count * n / total)
        self.count = total

    def copy(self) -> "RunningStats":
        return RunningStats(count=self.count, mean=self.mean.copy(), m2=self.m2.copy())


class ObservationNormalizer:
    """Applies (and optionally fits) whitening to the locked 62-D observation."""

    def __init__(
        self,
        *,
        clip_range: float = 10.0,
        epsilon: float = 1e-8,
        exclude_indices: Sequence[int] = DEFAULT_EXCLUDED_INDICES,
        stats: Optional[RunningStats] = None,
        fit_split: str = SPLIT_DEVELOPMENT,
        dataset_fingerprint: str = "",
        dataset_version: str = "",
        training: bool = True,
    ) -> None:
        if not np.isfinite(clip_range) or clip_range <= 0.0:
            raise NormalizationError(f"clip_range must be finite and > 0, got {clip_range!r}")
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise NormalizationError(f"epsilon must be finite and > 0, got {epsilon!r}")
        if fit_split != SPLIT_DEVELOPMENT:
            raise NormalizationError(
                f"normalization statistics may only be fitted on {SPLIT_DEVELOPMENT!r}; "
                f"got {fit_split!r}"
            )

        indices = sorted({int(i) for i in exclude_indices})
        for index in indices:
            if not 0 <= index < OBSERVATION_DIM:
                raise NormalizationError(
                    f"exclude index {index} is outside 0..{OBSERVATION_DIM - 1}"
                )

        self.clip_range = float(clip_range)
        self.epsilon = float(epsilon)
        self.exclude_indices: Tuple[int, ...] = tuple(indices)
        self.stats = stats if stats is not None else RunningStats()
        self.fit_split = fit_split
        self.dataset_fingerprint = str(dataset_fingerprint)
        self.dataset_version = str(dataset_version)
        self.training = bool(training)
        self.schema_version = OBSERVATION_SCHEMA_VERSION
        self.version = NORMALIZATION_VERSION

        self._pass_through = np.zeros(OBSERVATION_DIM, dtype=bool)
        if self.exclude_indices:
            self._pass_through[list(self.exclude_indices)] = True

    # ---- state ------------------------------------------------------------------------

    @property
    def count(self) -> float:
        return self.stats.count

    @property
    def mean(self) -> np.ndarray:
        return self.stats.mean.copy()

    @property
    def variance(self) -> np.ndarray:
        return self.stats.variance.copy()

    def set_training(self, training: bool) -> None:
        """Enable or disable statistics updates."""
        self.training = bool(training)

    @contextmanager
    def frozen(self):
        """Temporarily stop updating statistics, restoring the previous mode on exit.

        Used by every evaluation path. Restoration happens in a ``finally``, so an exception
        inside an evaluation cannot leave the normalizer accidentally fitting again.
        """
        previous = self.training
        self.training = False
        try:
            yield self
        finally:
            self.training = previous

    # ---- transform ---------------------------------------------------------------------

    def _check_shape(self, array: np.ndarray) -> np.ndarray:
        values = np.asarray(array, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != OBSERVATION_DIM:
            raise NormalizationError(
                f"observation must have {OBSERVATION_DIM} dimensions "
                f"(schema {self.schema_version}), got shape {np.asarray(array).shape}"
            )
        return values

    def observe(self, observation) -> None:
        """Fold one observation (or batch) into the statistics -- only while training."""
        if not self.training:
            return
        self.stats.update(self._check_shape(observation))

    def normalize(self, observation, *, update: bool = False) -> np.ndarray:
        """Whiten and clip an observation. ``update=True`` also fits, subject to ``training``.

        Excluded indices are copied through verbatim. Returns the same rank as the input:
        a ``(62,)`` input gives a ``(62,)`` output.
        """
        original = np.asarray(observation)
        values = self._check_shape(original)
        if update:
            self.observe(values)

        mean = self.stats.mean
        std = np.sqrt(self.stats.variance + self.epsilon)
        normalized = np.clip((values - mean) / std, -self.clip_range, self.clip_range)
        if self.exclude_indices:
            normalized[:, self._pass_through] = values[:, self._pass_through]

        if not np.all(np.isfinite(normalized)):
            raise NormalizationError("normalized observation contains non-finite values")

        result = normalized.astype(np.float32)
        return result[0] if original.ndim == 1 else result

    # ---- persistence ---------------------------------------------------------------------

    def manifest(self) -> dict:
        """The full manifest payload written next to the statistics."""
        return {
            "normalization_version": self.version,
            "observation_schema_version": self.schema_version,
            "observation_dim": OBSERVATION_DIM,
            "count": float(self.stats.count),
            "mean": self.stats.mean.tolist(),
            "variance": self.stats.variance.tolist(),
            "clip_range": self.clip_range,
            "epsilon": self.epsilon,
            "exclude_indices": list(self.exclude_indices),
            "fit_split": self.fit_split,
            "dataset_fingerprint": self.dataset_fingerprint,
            "dataset_version": self.dataset_version,
        }

    def save(self, directory: Union[str, Path]) -> Path:
        """Write ``observation_stats.npz`` + ``normalization_manifest.json``. Returns the dir."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        np.savez(
            target / STATS_FILENAME,
            count=np.array([self.stats.count], dtype=np.float64),
            mean=self.stats.mean,
            m2=self.stats.m2,
            exclude_indices=np.asarray(self.exclude_indices, dtype=np.int64),
            clip_range=np.array([self.clip_range], dtype=np.float64),
            epsilon=np.array([self.epsilon], dtype=np.float64),
        )
        (target / MANIFEST_FILENAME).write_text(
            json.dumps(self.manifest(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return target

    @classmethod
    def load(
        cls,
        directory: Union[str, Path],
        *,
        expected_schema_version: str = OBSERVATION_SCHEMA_VERSION,
        expected_dataset_fingerprint: Optional[str] = None,
        training: bool = False,
    ) -> "ObservationNormalizer":
        """Load statistics, refusing any schema/dimension/split/dataset mismatch.

        Defaults to ``training=False``: a normalizer that has just been read off disk is for
        applying statistics, and a caller that wants to keep fitting must say so explicitly.
        """
        source = Path(directory)
        stats_path = source / STATS_FILENAME
        manifest_path = source / MANIFEST_FILENAME
        if not stats_path.is_file():
            raise NormalizationError(f"normalization statistics not found: {stats_path}")
        if not manifest_path.is_file():
            raise NormalizationError(f"normalization manifest not found: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        schema = str(manifest.get("observation_schema_version"))
        if schema != expected_schema_version:
            raise NormalizationError(
                f"{manifest_path}: statistics were fitted under observation schema {schema!r}, "
                f"but this run uses {expected_schema_version!r}"
            )
        dim = int(manifest.get("observation_dim", -1))
        if dim != OBSERVATION_DIM:
            raise NormalizationError(
                f"{manifest_path}: observation_dim {dim} != {OBSERVATION_DIM}"
            )
        fit_split = str(manifest.get("fit_split"))
        if fit_split != SPLIT_DEVELOPMENT:
            raise NormalizationError(
                f"{manifest_path}: statistics declare fit_split={fit_split!r}; only "
                f"{SPLIT_DEVELOPMENT!r} is permitted"
            )
        if expected_dataset_fingerprint is not None:
            recorded = str(manifest.get("dataset_fingerprint", ""))
            if recorded and recorded != expected_dataset_fingerprint:
                raise NormalizationError(
                    f"{manifest_path}: statistics were fitted against dataset "
                    f"{recorded[:12]}... but this run uses "
                    f"{expected_dataset_fingerprint[:12]}..."
                )

        try:
            with np.load(stats_path, allow_pickle=False) as archive:
                mean = np.asarray(archive["mean"], dtype=np.float64)
                m2 = np.asarray(archive["m2"], dtype=np.float64)
                count = float(np.asarray(archive["count"], dtype=np.float64).reshape(-1)[0])
                exclude = tuple(int(i) for i in np.asarray(archive["exclude_indices"]).reshape(-1))
                clip_range = float(np.asarray(archive["clip_range"]).reshape(-1)[0])
                epsilon = float(np.asarray(archive["epsilon"]).reshape(-1)[0])
        except (OSError, ValueError, KeyError) as exc:
            # A truncated/corrupted stats file (e.g. a session killed mid-write) must fail
            # closed with a clear refusal, not an unrelated numpy traceback surfacing through the
            # training CLI as an unhandled exception.
            raise NormalizationError(f"corrupt or unreadable normalization statistics: {stats_path} ({exc})") from exc

        if mean.shape != (OBSERVATION_DIM,) or m2.shape != (OBSERVATION_DIM,):
            raise NormalizationError(
                f"{stats_path}: stored statistics have shape mean={mean.shape} m2={m2.shape}, "
                f"expected ({OBSERVATION_DIM},)"
            )

        return cls(
            clip_range=clip_range,
            epsilon=epsilon,
            exclude_indices=exclude,
            stats=RunningStats(count=count, mean=mean, m2=m2),
            fit_split=fit_split,
            dataset_fingerprint=str(manifest.get("dataset_fingerprint", "")),
            dataset_version=str(manifest.get("dataset_version", "")),
            training=training,
        )
