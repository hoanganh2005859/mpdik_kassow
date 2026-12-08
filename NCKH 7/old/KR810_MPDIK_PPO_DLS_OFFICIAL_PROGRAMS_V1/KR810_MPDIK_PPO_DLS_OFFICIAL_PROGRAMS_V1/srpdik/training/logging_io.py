"""Append-only CSV writers for training artifacts.

Training produces five step/episode-level logs plus the evaluation history. They are written as
CSV rather than printed, because a smoke run alone emits thousands of rows and a full run emits
millions -- a terminal is the wrong sink and a scrolled-away number is not evidence.

Design points that matter for later analysis:

- The header is fixed at construction from an explicit column list. A row that carries an unknown
  key is an error, not a silently dropped column, so a log can never gain a field halfway through
  a run and misalign.
- Writers open in append mode and flush every row, so a run killed mid-training still leaves a
  readable, complete-up-to-the-last-row file.
- Nothing here formats or filters by content: no protected dataset field can appear because none
  is ever passed in (the environment's ``info`` carries identity and solver metrics only).
"""

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np


def _scalar(value):
    """Flatten numpy scalars/0-d arrays and booleans into plain CSV-safe values."""
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, np.ndarray):
        return float(value) if value.size == 1 else ";".join(f"{v:.9g}" for v in value.reshape(-1))
    if isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value)
    if value is None:
        return ""
    return value


class CsvLog:
    """A single append-only CSV file with a fixed column set."""

    def __init__(self, path: Union[str, Path], columns: Sequence[str]) -> None:
        self.path = Path(path)
        self.columns: List[str] = list(columns)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._rows_written = 0
        if not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, "w", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow(self.columns)

    @property
    def rows_written(self) -> int:
        return self._rows_written

    def write(self, row: Dict[str, object]) -> None:
        """Append one row. Unknown keys raise; missing keys are written as empty."""
        unknown = sorted(set(row) - set(self.columns))
        if unknown:
            raise KeyError(f"{self.path.name}: unknown column(s) {unknown}")
        values = [_scalar(row.get(column)) for column in self.columns]
        with open(self.path, "a", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(values)
        self._rows_written += 1

    def write_many(self, rows: Iterable[Dict[str, object]]) -> None:
        for row in rows:
            self.write(row)

    def read_rows(self) -> List[Dict[str, str]]:
        """Read the file back -- used by tests and by the smoke report."""
        if not self.path.is_file():
            return []
        with open(self.path, "r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))


TRAINING_METRICS_COLUMNS = (
    "global_timestep",
    "stage_id",
    "stage_local_timestep",
    "iteration",
    "learning_rate",
    "policy_gradient_loss",
    "value_loss",
    "entropy_loss",
    "total_loss",
    "approx_kl",
    "clip_fraction",
    "explained_variance",
    "grad_norm",
    "std",
    "n_updates",
    "fps",
    "elapsed_s",
)

EVALUATION_COLUMNS = (
    "global_timestep",
    "stage_id",
    "stage_local_timestep",
    "num_episodes",
    "num_steps",
    "mean_reward",
    "mean_episode_reward",
    "standard_success_rate",
    "strict_success_rate",
    "baseline_standard_success_rate",
    "rescue_rate",
    "degradation_rate",
    "mean_dls_iterations",
    "mean_baseline_dls_iterations",
    "safety_accept_rate",
    "safety_fallback_rate",
    "action_saturation_rate",
    "mean_action_norm",
    "mean_position_error_m",
    "mean_orientation_error_deg",
    "all_metrics_finite",
    "is_best",
    "selection_score",
    "elapsed_s",
)

EPISODE_SAMPLE_COLUMNS = (
    "global_timestep",
    "episode_index",
    "stage_id",
    "trial_id",
    "trajectory_id",
    "difficulty",
    "episode_kind",
    "start_waypoint",
    "horizon",
    "expected_mode",
    "seed",
    "phase",
)

SAFETY_COLUMNS = (
    "global_timestep",
    "stage_id",
    "episode_index",
    "waypoint_index",
    "mode",
    "accepted",
    "fallback_used",
    "reason",
    "projection_distance",
    "seed_displacement",
    "base_probe_score",
    "proposal_probe_score",
    "base_margin",
    "proposal_margin",
    "base_sigma_min",
    "proposal_sigma_min",
)

ACTION_COLUMNS = (
    "global_timestep",
    "stage_id",
    "episode_index",
    "waypoint_index",
    "mode",
    "action_norm",
    "action_max_abs",
    "saturated_joints",
    "saturation_rate",
    "action_per_joint",
)

STEP_COLUMNS = (
    "global_timestep",
    "stage_id",
    "episode_index",
    "waypoint_index",
    "mode",
    "reward_total",
    "reward_rescue",
    "reward_degradation",
    "reward_error_improvement",
    "reward_iteration_improvement",
    "reward_action_penalty",
    "reward_limit_penalty",
    "reward_singularity_penalty",
    "reward_fallback_penalty",
    "reward_smoothness",
    "hybrid_standard_success",
    "hybrid_strict_success",
    "baseline_standard_success",
    "hybrid_iterations",
    "baseline_iterations",
    "hybrid_failure_reason",
    "baseline_failure_reason",
    "position_error_m",
    "orientation_error_deg",
    "env_step_time_ms",
    "dls_solve_time_ms",
    "env_overhead_time_ms",
    "policy_inference_time_ms",
    "terminated",
    "truncated",
)


def open_training_logs(log_dir: Union[str, Path], *, step_records: bool = True) -> Dict[str, CsvLog]:
    """Create every training log in ``log_dir``. Returns them keyed by short name."""
    directory = Path(log_dir)
    logs = {
        "training_metrics": CsvLog(directory / "training_metrics.csv", TRAINING_METRICS_COLUMNS),
        "evaluation_history": CsvLog(directory / "evaluation_history.csv", EVALUATION_COLUMNS),
        "episode_samples": CsvLog(directory / "episode_samples.csv", EPISODE_SAMPLE_COLUMNS),
    }
    if step_records:
        logs["safety_metrics"] = CsvLog(directory / "safety_metrics.csv", SAFETY_COLUMNS)
        logs["action_metrics"] = CsvLog(directory / "action_metrics.csv", ACTION_COLUMNS)
        logs["step_metrics"] = CsvLog(directory / "step_metrics.csv", STEP_COLUMNS)
    return logs


def summarize_numeric(rows: Sequence[Dict[str, str]], column: str) -> Optional[float]:
    """Mean of a numeric CSV column, ignoring blanks. ``None`` when nothing is parseable."""
    values = []
    for row in rows:
        raw = row.get(column, "")
        if raw in ("", None):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else None
