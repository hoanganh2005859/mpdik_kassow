"""The 630-trial index: metadata parsed from the method result files, plus per-method status.

Every grouping axis comes from `source_trajectory_id`, which is the only place the Dataset V5
build kept the paper's Table 1 structure. Nothing here is invented: a field that the data does
not carry stays `None`.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from .. import config

_CORE_FAMILIES = ("figure8", "free_form", "circle", "helix", "line")
_ANCHORS = ("near_singular", "near_limit", "regular")


@dataclass
class TrialRecord:
    trial_index: int
    source_trajectory_id: str
    family: str
    topology: str
    orientation_mode: str | None     # core only; challenge ids do not carry it
    anchor_class: str | None         # core only
    start_variant: int               # 0, 1, 2 — positional, unlabelled by the paper
    is_core: bool

    # per-method status; None means "no evaluation available"
    mpdik: dict | None = None
    dls: dict | None = None

    @property
    def label(self) -> str:
        return f"{self.trial_index:3d} · {self.source_trajectory_id} · v{self.start_variant}"

    def status(self, method: str) -> str:
        payload = getattr(self, method)
        if payload is None:
            return "Evaluation unavailable"
        return "complete 200/200" if payload["complete"] else (
            f"failed ({payload['successful_waypoints']}/{config.WAYPOINTS_PER_TRIAL})"
        )


def parse_trajectory_id(trajectory_id: str) -> dict:
    """Recover the paper's Table 1 axes from a source_trajectory_id."""
    if trajectory_id.startswith("challenge"):
        return {
            "family": "challenge",
            "orientation_mode": None,
            "anchor_class": None,
            "is_core": False,
        }
    if not trajectory_id.startswith("core_"):
        raise ValueError(f"unrecognised source_trajectory_id: {trajectory_id!r}")

    rest = trajectory_id[len("core_"):]
    for family in _CORE_FAMILIES:
        if rest.startswith(family):
            rest = rest[len(family) + 1:]
            break
    else:
        raise ValueError(f"unknown core family in {trajectory_id!r}")

    orientation_mode = None
    for mode in ("fixed", "variable"):
        if rest.startswith(mode):
            orientation_mode = mode
            rest = rest[len(mode) + 1:]
            break
    if rest.startswith("anchor_"):
        rest = rest[len("anchor_"):]
    anchor_class = next((a for a in _ANCHORS if rest.startswith(a)), None)

    return {
        "family": family,
        "orientation_mode": orientation_mode,
        "anchor_class": anchor_class,
        "is_core": True,
    }


@dataclass
class TrialIndex:
    trials: list[TrialRecord] = field(default_factory=list)
    base_trajectories: list[str] = field(default_factory=list)
    family_of_base: dict[str, str] = field(default_factory=dict)
    representative_trial: dict[str, int] = field(default_factory=dict)
    mpdik_summary: dict | None = None
    mpdik_run: dict | None = None
    dls_summary: dict | None = None
    dls_run: dict | None = None

    def by_index(self, trial_index: int) -> TrialRecord:
        return self.trials[trial_index]

    def variants_of(self, base_trajectory: str) -> list[TrialRecord]:
        return [t for t in self.trials if t.source_trajectory_id == base_trajectory]

    def family_counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for family in config.FAMILIES:
            trials = [t for t in self.trials if t.family == family]
            bases = {t.source_trajectory_id for t in trials}
            out[family] = {"base": len(bases), "trials": len(trials)}
        return out


def build_index() -> TrialIndex:
    """Build the index from the MPDIK trial summary (128 KB) — no large array is read."""
    index = TrialIndex()

    rows: list[dict[str, str]] = []
    with config.MPDIK_TRIAL_CSV.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != config.N_TRIALS:
        raise RuntimeError(f"expected {config.N_TRIALS} trial rows, got {len(rows)}")

    seen: dict[str, int] = {}
    records: list[TrialRecord] = []
    for row in sorted(rows, key=lambda r: int(r["trial_index"])):
        trial_index = int(row["trial_index"])
        trajectory_id = row["source_trajectory_id"]
        parsed = parse_trajectory_id(trajectory_id)
        variant = seen.get(trajectory_id, 0)
        seen[trajectory_id] = variant + 1

        record = TrialRecord(
            trial_index=trial_index,
            source_trajectory_id=trajectory_id,
            family=parsed["family"],
            topology=config.FAMILY_TOPOLOGY[parsed["family"]],
            orientation_mode=parsed["orientation_mode"],
            anchor_class=parsed["anchor_class"],
            start_variant=variant,
            is_core=parsed["is_core"],
            mpdik={
                "complete": row["complete_trajectory_success"].strip().lower() == "true",
                "successful_waypoints": int(row["successful_waypoints"]),
                "failed_waypoints": int(row["failed_waypoints"]),
                "first_failed_waypoint": int(row["first_failed_waypoint"]),
                "position_rmse_mm": float(row["position_rmse_mm_all_waypoints"]),
                "orientation_rmse_deg": float(row["orientation_rmse_deg_all_waypoints"]),
                "max_position_error_mm": float(row["maximum_position_error_mm"]),
                "max_orientation_error_deg": float(row["maximum_orientation_error_deg"]),
                "ppo_rescued_waypoints": int(row["ppo_rescued_waypoints"]),
                "ppo_rescue_used_count": int(row["ppo_rescue_used_count"]),
            },
            dls=None,  # filled below, when results/dls_v2 holds a reproduced run
        )
        records.append(record)

    index.trials = records
    if any(t.start_variant >= config.VARIANTS_PER_TRAJECTORY for t in records):
        raise RuntimeError("a base trajectory has more than 3 trials")

    index.base_trajectories = sorted({t.source_trajectory_id for t in records})
    index.family_of_base = {
        t.source_trajectory_id: t.family for t in records
    }
    for trial in records:
        index.representative_trial.setdefault(trial.source_trajectory_id, trial.trial_index)

    if len(index.base_trajectories) != config.N_BASE_TRAJECTORIES:
        raise RuntimeError(
            f"expected {config.N_BASE_TRAJECTORIES} base trajectories, "
            f"got {len(index.base_trajectories)}"
        )

    index.mpdik_summary = json.loads(config.MPDIK_OVERALL_SUMMARY.read_text())
    index.mpdik_run = json.loads(config.MPDIK_RUN_MANIFEST.read_text())
    _attach_dls(index)
    return index


def _attach_dls(index: TrialIndex) -> None:
    """Attach the reproduced DLS run, if there is one. Absent results stay `None`."""
    if not config.DLS_TRIAL_CSV.exists():
        return

    with config.DLS_TRIAL_CSV.open(newline="", encoding="utf-8") as fh:
        rows = {int(r["trial_index"]): r for r in csv.DictReader(fh)}
    if len(rows) != config.N_TRIALS:
        raise RuntimeError(
            f"{config.DLS_TRIAL_CSV.name} covers {len(rows)} trials, expected {config.N_TRIALS}"
        )

    for trial in index.trials:
        row = rows[trial.trial_index]
        trial.dls = {
            "complete": row["complete_trajectory_success"].strip().lower() == "true",
            "successful_waypoints": int(row["successful_waypoints"]),
            "failed_waypoints": int(row["failed_waypoints"]),
            "first_failed_waypoint": int(row["first_failed_waypoint"]),
            "position_rmse_mm": float(row["position_rmse_mm_all_200"]),
            "orientation_rmse_deg": float(row["orientation_rmse_deg_all_200"]),
            "max_position_error_mm": float(row["maximum_position_error_mm"]),
            "max_orientation_error_deg": float(row["maximum_orientation_error_deg"]),
            "total_iterations": int(row["total_iterations"]),
        }

    for attribute, path in (
        ("dls_summary", config.DLS_OVERALL_SUMMARY),
        ("dls_run", config.DLS_RUN_MANIFEST),
    ):
        if Path(path).exists():
            setattr(index, attribute, json.loads(Path(path).read_text()))
