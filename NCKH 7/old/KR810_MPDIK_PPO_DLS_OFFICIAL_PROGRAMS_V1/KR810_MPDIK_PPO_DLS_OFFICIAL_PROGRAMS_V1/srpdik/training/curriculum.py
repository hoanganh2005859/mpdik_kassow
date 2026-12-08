"""Curriculum over the horizon ladder 1 / 8 / 32 / 128 / 400.

The one rule that makes this correct and is easy to get wrong: **progression is driven by
stage-local timesteps, never by the global counter.** A stage's budget, evaluation interval and
checkpoint interval are all measured from the moment that stage started. The global timestep is
kept for logging, checkpoint naming and the run's overall budget only -- if it ever leaked into a
transition condition, a stage entered late in a run would advance immediately on arrival, and a
resumed run would skip a stage it had barely begun.

A stage advances only when both hold:

1. its stage-local budget is spent, and
2. its acceptance gate passes on the most recent development evaluations.

A failed gate does **not** advance. It applies the stage's ``rollback_policy`` and, while retries
remain, restarts the stage's local counter. This is what keeps a broken stage from silently
promoting itself into a horizon it cannot handle.

State is JSON and round-trips exactly: stage index, stage-local and global timesteps, retry
count, per-stage episode cursor, evaluation history and the curriculum hash. Resume refuses a
state whose hash does not match the curriculum it is being resumed into, because "stage 2" means
nothing against a different ladder.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from srpdik.exceptions import CurriculumError
from srpdik.training.config import CurriculumConfig, StageConfig
from srpdik.utils.json_io import dump_json

CURRICULUM_STATE_VERSION = "curriculum-state-v1.0.0"

STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"


@dataclass
class CurriculumState:
    """Mutable progression state. Every counter that gates a transition is stage-local."""

    curriculum_hash: str
    stage_index: int = 0
    stage_id: str = ""
    stage_local_timestep: int = 0
    global_timestep: int = 0
    stage_retries: int = 0
    stage_episode_cursor: int = 0
    stage_evaluations: int = 0
    status: str = STATUS_IN_PROGRESS
    completed_stages: List[str] = field(default_factory=list)
    history: List[dict] = field(default_factory=list)
    version: str = CURRICULUM_STATE_VERSION

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "curriculum_hash": self.curriculum_hash,
            "stage_index": self.stage_index,
            "stage_id": self.stage_id,
            "stage_local_timestep": self.stage_local_timestep,
            "global_timestep": self.global_timestep,
            "stage_retries": self.stage_retries,
            "stage_episode_cursor": self.stage_episode_cursor,
            "stage_evaluations": self.stage_evaluations,
            "status": self.status,
            "completed_stages": list(self.completed_stages),
            "history": [dict(entry) for entry in self.history],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CurriculumState":
        version = str(payload.get("version", ""))
        if version != CURRICULUM_STATE_VERSION:
            raise CurriculumError(
                f"curriculum state version {version!r} != {CURRICULUM_STATE_VERSION!r}"
            )
        return cls(
            curriculum_hash=str(payload["curriculum_hash"]),
            stage_index=int(payload["stage_index"]),
            stage_id=str(payload.get("stage_id", "")),
            stage_local_timestep=int(payload["stage_local_timestep"]),
            global_timestep=int(payload["global_timestep"]),
            stage_retries=int(payload.get("stage_retries", 0)),
            stage_episode_cursor=int(payload.get("stage_episode_cursor", 0)),
            stage_evaluations=int(payload.get("stage_evaluations", 0)),
            status=str(payload.get("status", STATUS_IN_PROGRESS)),
            completed_stages=list(payload.get("completed_stages", [])),
            history=list(payload.get("history", [])),
        )


class Curriculum:
    """Drives stage progression for one run."""

    def __init__(self, config: CurriculumConfig, state: Optional[CurriculumState] = None) -> None:
        self.config = config
        if state is None:
            state = CurriculumState(
                curriculum_hash=config.config_hash,
                stage_index=0,
                stage_id=config.stage(0).stage_id,
            )
        self._assert_state_matches(state)
        self.state = state

    def _assert_state_matches(self, state: CurriculumState) -> None:
        if state.curriculum_hash != self.config.config_hash:
            raise CurriculumError(
                "curriculum state does not belong to this curriculum: state hash "
                f"{state.curriculum_hash[:12]}... != config hash "
                f"{self.config.config_hash[:12]}.... A stage index is meaningless against a "
                "different ladder; refusing to resume."
            )
        if not 0 <= state.stage_index <= len(self.config):
            raise CurriculumError(
                f"curriculum state stage_index {state.stage_index} out of range "
                f"(0..{len(self.config)})"
            )
        if state.stage_index < len(self.config):
            expected_id = self.config.stage(state.stage_index).stage_id
            if state.stage_id and state.stage_id != expected_id:
                raise CurriculumError(
                    f"curriculum state stage_id {state.stage_id!r} does not match stage "
                    f"{state.stage_index} of this curriculum ({expected_id!r})"
                )

    # ---- current stage --------------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self.state.stage_index >= len(self.config) or self.state.status in (
            STATUS_COMPLETE,
            STATUS_FAILED,
        )

    @property
    def stage(self) -> StageConfig:
        if self.state.stage_index >= len(self.config):
            raise CurriculumError("curriculum has no current stage: every stage is complete")
        return self.config.stage(self.state.stage_index)

    def stage_budget_remaining(self) -> int:
        """Stage-local timesteps left in the current stage (never negative)."""
        return max(0, self.stage.timestep_budget - self.state.stage_local_timestep)

    def stage_budget_exhausted(self) -> bool:
        return self.state.stage_local_timestep >= self.stage.timestep_budget

    # ---- counters --------------------------------------------------------------------

    def record_steps(self, count: int) -> None:
        """Add environment steps to both counters. Only the stage-local one gates progression."""
        steps = int(count)
        if steps < 0:
            raise CurriculumError(f"cannot record a negative step count ({steps})")
        self.state.stage_local_timestep += steps
        self.state.global_timestep += steps

    def set_global_timestep(self, value: int) -> None:
        """Sync the global counter to the model's own counter (SB3 owns it during ``learn``)."""
        self.state.global_timestep = int(value)

    def record_evaluation(self, summary: dict) -> None:
        self.state.stage_evaluations += 1
        self.state.history.append(
            {
                "stage_id": self.state.stage_id,
                "stage_index": self.state.stage_index,
                "stage_local_timestep": self.state.stage_local_timestep,
                "global_timestep": self.state.global_timestep,
                "event": "evaluation",
                "standard_success_rate": float(summary.get("standard_success_rate", float("nan"))),
                "degradation_rate": float(summary.get("degradation_rate", float("nan"))),
                "rescue_rate": float(summary.get("rescue_rate", float("nan"))),
                "safety_fallback_rate": float(summary.get("safety_fallback_rate", float("nan"))),
                "all_metrics_finite": bool(summary.get("all_metrics_finite", False)),
            }
        )

    # ---- gate ------------------------------------------------------------------------

    def evaluate_gate(self, summary: Optional[dict]) -> Tuple[bool, List[str]]:
        """Check the current stage's acceptance gate. Returns ``(passed, failure_reasons)``.

        An absent evaluation is a *failure*, not a pass: a stage may not be promoted on the basis
        of evidence that was never collected.
        """
        gate = self.stage.acceptance_gate
        reasons: List[str] = []

        if self.state.stage_evaluations < int(gate["min_evaluations"]):
            reasons.append(
                f"only {self.state.stage_evaluations} evaluation(s), gate requires "
                f"{gate['min_evaluations']}"
            )
        if summary is None:
            reasons.append("no evaluation summary available")
            return False, reasons

        if bool(gate["require_finite_metrics"]) and not bool(
            summary.get("all_metrics_finite", False)
        ):
            reasons.append("evaluation produced non-finite metrics")

        degradation = float(summary.get("degradation_rate", float("nan")))
        if not np.isfinite(degradation) or degradation > float(gate["max_degradation_rate"]):
            reasons.append(
                f"degradation_rate {degradation:.4f} > max {gate['max_degradation_rate']:.4f}"
            )

        success = float(summary.get("standard_success_rate", float("nan")))
        if not np.isfinite(success) or success < float(gate["min_standard_success_rate"]):
            reasons.append(
                f"standard_success_rate {success:.4f} < min "
                f"{gate['min_standard_success_rate']:.4f}"
            )

        fallback = float(summary.get("safety_fallback_rate", float("nan")))
        if not np.isfinite(fallback) or fallback > float(gate["max_safety_fallback_rate"]):
            reasons.append(
                f"safety_fallback_rate {fallback:.4f} > max "
                f"{gate['max_safety_fallback_rate']:.4f}"
            )

        return (not reasons), reasons

    # ---- transitions ------------------------------------------------------------------

    def advance(self) -> bool:
        """Promote to the next stage, resetting every stage-local counter. True if one remains."""
        completed = self.stage
        self.state.completed_stages.append(completed.stage_id)
        self.state.history.append(
            {
                "stage_id": completed.stage_id,
                "stage_index": self.state.stage_index,
                "stage_local_timestep": self.state.stage_local_timestep,
                "global_timestep": self.state.global_timestep,
                "event": "stage_passed",
            }
        )
        self.state.stage_index += 1
        self.state.stage_local_timestep = 0
        self.state.stage_retries = 0
        self.state.stage_episode_cursor = 0
        self.state.stage_evaluations = 0

        if self.state.stage_index >= len(self.config):
            self.state.stage_id = ""
            self.state.status = STATUS_COMPLETE
            return False
        self.state.stage_id = self.stage.stage_id
        return True

    def fail_stage(self, reasons: List[str]) -> str:
        """Apply the stage's rollback policy after a failed gate. Returns the action taken.

        One of ``"retry"`` (stage-local counters reset, retry budget consumed),
        ``"restore_best_checkpoint"`` (same, and the caller is expected to reload the best
        model), ``"abort"``, or ``"stop"`` when the retry budget is exhausted.
        """
        stage = self.stage
        self.state.history.append(
            {
                "stage_id": stage.stage_id,
                "stage_index": self.state.stage_index,
                "stage_local_timestep": self.state.stage_local_timestep,
                "global_timestep": self.state.global_timestep,
                "event": "gate_failed",
                "reasons": list(reasons),
                "retries_used": self.state.stage_retries,
            }
        )

        if stage.rollback_policy == "abort_run":
            self.state.status = STATUS_FAILED
            return "abort"
        if stage.rollback_policy == "none":
            return "stop"
        if self.state.stage_retries >= stage.max_retries:
            self.state.status = STATUS_FAILED
            return "stop"

        self.state.stage_retries += 1
        self.state.stage_local_timestep = 0
        self.state.stage_evaluations = 0
        return "retry" if stage.rollback_policy == "retry_stage" else "restore_best_checkpoint"

    # ---- persistence -------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        dump_json(path, self.state.as_dict())
        return Path(path)

    @classmethod
    def load(
        cls, path: Union[str, Path], config: CurriculumConfig
    ) -> "Curriculum":
        """Load state and bind it to ``config``, refusing a hash mismatch."""
        source = Path(path)
        if not source.is_file():
            raise CurriculumError(f"curriculum state not found: {source}")
        payload = json.loads(source.read_text(encoding="utf-8"))
        return cls(config, CurriculumState.from_dict(payload))

    # ---- reporting ---------------------------------------------------------------------

    def summary(self) -> Dict[str, object]:
        return {
            "stage_index": self.state.stage_index,
            "stage_id": self.state.stage_id,
            "num_stages": len(self.config),
            "stage_local_timestep": self.state.stage_local_timestep,
            "stage_budget": (
                self.stage.timestep_budget if not self.finished else 0
            ),
            "global_timestep": self.state.global_timestep,
            "stage_retries": self.state.stage_retries,
            "status": self.state.status,
            "completed_stages": list(self.state.completed_stages),
        }
