"""The DLS vs MPDIK comparison, built only from what the two runs recorded.

Nothing here solves, re-runs or estimates anything. The whole-dataset figures are read verbatim
from each run's own `overall_summary.json`; the per-trajectory-run figures come from each run's
own `trial_rmse_630.csv`, which the index already parsed; the failure tables are counted from
each run's own per-waypoint `waypoint_success` flags.

Wording: the benchmark holds **210 base trajectories**, each started from **3 initial states**,
giving **630 trajectory runs** of 200 waypoints. A "trajectory run" is one of those 630 — it is
never a 631st distinct path, and the two words are kept apart everywhere below.
"""

from __future__ import annotations

import html

import numpy as np

from . import config
from .index.trial_index import TrialIndex

METHOD_LABEL = {"mpdik": "MPDIK", "dls": "DLS"}

# Where each run's own summary keeps the same quantity under a different name.
_SUMMARY_KEYS = {
    "mpdik": {
        "runs": "trials_evaluated",
        "position_rmse_mm": "overall_position_rmse_mm",
        "orientation_rmse_deg": "overall_orientation_rmse_deg",
    },
    "dls": {
        "runs": "evaluated_trials",
        "position_rmse_mm": "overall_position_rmse_mm_all_126000",
        "orientation_rmse_deg": "overall_orientation_rmse_deg_all_126000",
    },
}


# -- html tables --------------------------------------------------------------

_BORDER = "1px solid rgba(128,128,128,0.45)"
# `table-layout:fixed` plus explicit column widths: the side panel is narrow, and an auto layout
# widens the whole panel past the window rather than wrapping a long label.
_TABLE = (
    "border-collapse:collapse;width:100%;max-width:100%;table-layout:fixed;"
    "font-size:0.68rem;line-height:1.3;font-variant-numeric:tabular-nums;"
    f"margin:0.3rem 0 0.9rem 0;border:{_BORDER};"
)
_WRAP = "white-space:normal;overflow-wrap:anywhere;"
_HEAD_CELL = (
    f"border:{_BORDER};padding:4px 5px;background:rgba(128,128,128,0.18);"
    f"font-weight:600;{_WRAP}text-align:"
)
_CELL = f"border:{_BORDER};padding:3px 5px;{_WRAP}text-align:"
_ZEBRA = "background:rgba(128,128,128,0.06);"
_HEADING = "font-weight:700;font-size:0.80rem;margin:0.9rem 0 0.1rem 0;"
_NOTE = "font-size:0.66rem;opacity:0.75;margin:0.15rem 0 0 0;"
_SUB = "font-size:0.62rem;opacity:0.7;"


class B(str):
    """A cell to render in bold."""


class Raw(str):
    """A cell whose text is already HTML built here — never external input."""


def _cell(value, align: str, zebra: bool) -> str:
    if isinstance(value, Raw):
        text = str(value)
    else:
        text = html.escape(str(value))
        if isinstance(value, B):
            text = f"<strong>{text}</strong>"
    return f'<td style="{_CELL}{align};{_ZEBRA if zebra else ""}">{text}</td>'


def table(
    headers: list[str],
    rows: list[list],
    widths: list[str],
    align: list[str] | None = None,
) -> str:
    """A framed HTML table, sized for the viser side panel."""
    align = align or (["left"] + ["right"] * (len(headers) - 1))
    cols = "".join(f'<col style="width:{w}">' for w in widths)
    head = "".join(
        f'<th style="{_HEAD_CELL}{a}">{html.escape(h)}</th>' for h, a in zip(headers, align)
    )
    body = "".join(
        "<tr>" + "".join(_cell(v, a, i % 2 == 1) for v, a in zip(row, align)) + "</tr>"
        for i, row in enumerate(rows)
    )
    return (
        f'<table style="{_TABLE}"><colgroup>{cols}</colgroup>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


def heading(text: str, note: str | None = None) -> str:
    out = f'<div style="{_HEADING}">{html.escape(text)}</div>'
    if note:
        out += f'<div style="{_NOTE}">{html.escape(note)}</div>'
    return out


def _fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


# -- figures read from the runs -----------------------------------------------


def _summary(index: TrialIndex, method: str) -> dict | None:
    return index.mpdik_summary if method == "mpdik" else index.dls_summary


def overall(index: TrialIndex, method: str) -> dict | None:
    """The run's own headline numbers, renamed but never recomputed."""
    summary = _summary(index, method)
    if not summary:
        return None
    keys = _SUMMARY_KEYS[method]
    return {
        "runs": summary[keys["runs"]],
        "complete": summary["complete_trajectory_runs"],
        "successful_waypoints": summary["successful_waypoints"],
        "failed_waypoints": summary["failed_waypoints"],
        "position_rmse_mm": summary[keys["position_rmse_mm"]],
        "orientation_rmse_deg": summary[keys["orientation_rmse_deg"]],
    }


# -- the comparison sections ---------------------------------------------------


def overall_html(index: TrialIndex) -> str:
    """The whole-dataset comparison, with each run's own numbers."""
    mpdik, dls = overall(index, "mpdik"), overall(index, "dls")
    if mpdik is None or dls is None:
        missing = "MPDIK" if mpdik is None else "DLS"
        return heading(f"{missing} has no evaluation output — nothing to compare.")

    total = config.N_TRIALS * config.WAYPOINTS_PER_TRIAL
    rows = [
        ["complete trajectory runs",
         f"{dls['complete']} / {config.N_TRIALS}", f"{mpdik['complete']} / {config.N_TRIALS}",
         B(f"+{mpdik['complete'] - dls['complete']}")],
        ["— of the dataset",
         f"{100 * dls['complete'] / config.N_TRIALS:.1f} %",
         f"{100 * mpdik['complete'] / config.N_TRIALS:.1f} %",
         B(f"+{100 * (mpdik['complete'] - dls['complete']) / config.N_TRIALS:.1f} pt")],
        ["successful waypoints",
         _fmt_int(dls["successful_waypoints"]), _fmt_int(mpdik["successful_waypoints"]),
         B(f"+{_fmt_int(mpdik['successful_waypoints'] - dls['successful_waypoints'])}")],
        ["— of 126 000",
         f"{100 * dls['successful_waypoints'] / total:.3f} %",
         f"{100 * mpdik['successful_waypoints'] / total:.3f} %",
         B(f"+{100 * (mpdik['successful_waypoints'] - dls['successful_waypoints']) / total:.3f} pt")],
        ["failed waypoints",
         _fmt_int(dls["failed_waypoints"]), _fmt_int(mpdik["failed_waypoints"]),
         B(f"÷{dls['failed_waypoints'] / max(mpdik['failed_waypoints'], 1):.1f}")],
        ["position RMSE",
         f"{dls['position_rmse_mm']:.4f} mm", f"{mpdik['position_rmse_mm']:.4f} mm",
         B(f"÷{dls['position_rmse_mm'] / mpdik['position_rmse_mm']:.1f}")],
        ["orientation RMSE",
         f"{dls['orientation_rmse_deg']:.5f}°", f"{mpdik['orientation_rmse_deg']:.5f}°",
         B(f"÷{dls['orientation_rmse_deg'] / mpdik['orientation_rmse_deg']:.1f}")],
    ]
    return (
        heading(
            "Whole dataset",
            f"{config.N_BASE_TRAJECTORIES} base trajectories × 3 initial states = "
            f"{config.N_TRIALS} trajectory runs × {config.WAYPOINTS_PER_TRIAL} waypoints",
        )
        + table(
            ["", "DLS", "MPDIK", "MPDIK vs DLS"], rows,
            widths=["37%", "21%", "21%", "21%"],
        )
    )


def agreement_html(index: TrialIndex, dls_ok: np.ndarray, mpdik_ok: np.ndarray) -> str:
    """Who fails where, per family: the two runs' per-waypoint verdicts against each other."""
    if dls_ok.shape != mpdik_ok.shape:
        raise RuntimeError("the two runs do not cover the same waypoint grid")

    family = np.array([t.family for t in index.trials])
    rows = []
    for name in config.FAMILIES:
        sel = family == name
        d, m = dls_ok[sel], mpdik_ok[sel]
        rows.append([
            name,
            _fmt_int(int((~d & m).sum())),
            _fmt_int(int((d & ~m).sum())),
            B(_fmt_int(int((~d & ~m).sum()))),
        ])
    rows.append([
        B("all"),
        B(_fmt_int(int((~dls_ok & mpdik_ok).sum()))),
        B(_fmt_int(int((dls_ok & ~mpdik_ok).sum()))),
        B(_fmt_int(int((~dls_ok & ~mpdik_ok).sum()))),
    ])

    return heading(
        "Failing waypoints by family",
        "the two runs' own verdicts against the 0.1 mm / 0.1° standard, waypoint by waypoint: "
        "how many each side loses that the other one solves, and how many defeat both",
    ) + table(
        ["family", "only DLS fails", "only MPDIK fails", "both fail"], rows,
        widths=["28%", "24%", "26%", "22%"],
    )


def failing_runs_html(index: TrialIndex, dls_ok: np.ndarray, mpdik_ok: np.ndarray) -> str:
    """Every trajectory run that loses a waypoint under either method, in index order.

    A run reaches this table if DLS fails on it, or MPDIK does, or both do. The 493 runs that
    both methods complete 200/200 are left out — they have nothing to compare.
    """
    dls_fail = (~dls_ok).sum(axis=1)
    mpdik_fail = (~mpdik_ok).sum(axis=1)
    both_fail = (~dls_ok & ~mpdik_ok).sum(axis=1)
    failing = np.flatnonzero(dls_fail + mpdik_fail > 0)

    rows = []
    for trial_index in failing:
        record = index.by_index(int(trial_index))
        rows.append([
            Raw(
                f"<strong>{record.trial_index}</strong>"
                f'<br><span style="{_SUB}">{html.escape(record.source_trajectory_id)}'
                f" v{record.start_variant}</span>"
            ),
            _fmt_int(int(dls_fail[trial_index])),
            _fmt_int(int(mpdik_fail[trial_index])),
            B(_fmt_int(int(both_fail[trial_index]))),
        ])
    rows.append([
        B(f"all {len(failing)} runs"),
        B(_fmt_int(int(dls_fail.sum()))),
        B(_fmt_int(int(mpdik_fail.sum()))),
        B(_fmt_int(int(both_fail.sum()))),
    ])

    return (
        heading(
            "Trajectory runs with failing waypoints",
            f"all {len(failing)} of the {config.N_TRIALS} runs where DLS, MPDIK or both lose a "
            f"waypoint, by run index; failing waypoints out of {config.WAYPOINTS_PER_TRIAL}",
        )
        + table(
            ["trajectory run", "DLS fails", "MPDIK fails", "both fail"], rows,
            widths=["40%", "20%", "22%", "18%"],
        )
    )


def trial_html(index: TrialIndex, trial_index: int) -> str:
    """The trajectory run selected in the Replay tab, both methods side by side."""
    record = index.by_index(trial_index)
    if record.mpdik is None or record.dls is None:
        return heading(f"Trajectory run {trial_index} — one method has no result for it.")

    def first_failure(payload: dict) -> str:
        return "-" if payload["first_failed_waypoint"] < 0 else str(payload["first_failed_waypoint"])

    rows = [
        ["successful waypoints",
         B(f"{record.dls['successful_waypoints']} / 200"),
         B(f"{record.mpdik['successful_waypoints']} / 200")],
        ["complete", "yes" if record.dls["complete"] else "no",
         "yes" if record.mpdik["complete"] else "no"],
        ["first failure at", first_failure(record.dls), first_failure(record.mpdik)],
        ["position RMSE", f"{record.dls['position_rmse_mm']:.4f} mm",
         f"{record.mpdik['position_rmse_mm']:.4f} mm"],
        ["max position error", f"{record.dls['max_position_error_mm']:.4f} mm",
         f"{record.mpdik['max_position_error_mm']:.4f} mm"],
        ["orientation RMSE", f"{record.dls['orientation_rmse_deg']:.5f}°",
         f"{record.mpdik['orientation_rmse_deg']:.5f}°"],
        ["solver effort", f"{_fmt_int(record.dls['total_iterations'])} DLS iterations",
         f"{record.mpdik['ppo_rescue_used_count']} PPO rescues, "
         f"{record.mpdik['ppo_rescued_waypoints']} recovered"],
    ]
    return (
        heading(
            f"Selected trajectory run {trial_index}",
            f"{record.source_trajectory_id} · initial state v{record.start_variant}",
        )
        + table(["", "DLS", "MPDIK"], rows, widths=["38%", "31%", "31%"])
    )
