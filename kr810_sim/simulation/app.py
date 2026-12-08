"""KR810 DLS vs MPDIK replay & comparison simulator.

Run:  python -m simulation.app
Then open the URL it prints (default http://localhost:8080).

The robot is moved only by recorded joint vectors through forward kinematics. No IK is solved
here, no DLS or MPDIK step is ever re-run, and no original evaluation file is written.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
import webbrowser

import numpy as np
import viser

from . import compare, config
from .index.trial_index import TrialIndex, build_index
from .replay.loader import TrialData, TrialLoader
from .replay.playback import Playback
from .scene.environment import StudioEnvironment
from .scene.mujoco_scene import MuJoCoScene
from .scene.trajectory_overlay import BenchmarkOverlay, TrialPaths
from .scene.viser_robot import ViserRobot

SPEEDS = {"0.5x": 0.5, "1x": 1.0, "2x": 2.0}
FAMILY_OPTIONS = ("all", *config.FAMILIES)

# One station per method: the same trajectory run replayed side by side, so no method has to be
# chosen. The y offset is the only difference between the two scene subtrees.
STATIONS = (("dls", "DLS", +config.STATION_OFFSET_Y), ("mpdik", "MPDIK", -config.STATION_OFFSET_Y))
METHODS = tuple(method for method, _, _ in STATIONS)


class Station:
    """One robot, its two paths and its own copy of the benchmark overview, at a y offset.

    Everything hangs off a parent frame, so the recorded joint vectors and the recorded target
    positions are used exactly as they are: viser applies the offset, not this code.
    """

    def __init__(self, app: "App", method: str, label: str, offset_y: float) -> None:
        self.method = method
        self.label = label
        prefix = f"/{method}"
        app.server.scene.add_frame(prefix, show_axes=False, position=(0.0, offset_y, 0.0))
        app.server.scene.add_label(
            f"{prefix}/name", label, position=(0.0, 0.0, 1.45), anchor="bottom-center"
        )
        self.robot = ViserRobot(app.server, app.scene, prefix=f"{prefix}/robot")
        self.paths = TrialPaths(
            app.server,
            prefix=f"{prefix}/trial",
            actual_color=config.METHOD_PATH_COLOR[method],
        )
        self.overlay = BenchmarkOverlay(
            app.server,
            app.loader.benchmark.all_target_positions,
            app.index.family_of_base,
            app.index.representative_trial,
            prefix=f"{prefix}/benchmark",
        )
        self.trial: TrialData | None = None


class App:
    def __init__(self, port: int = 8080) -> None:
        self.port = port
        print("loading index ...")
        self.index: TrialIndex = build_index()
        self.loader = TrialLoader()
        self.scene = MuJoCoScene()

        print(f"starting viser on port {port} ...")
        self.server = viser.ViserServer(port=port, label="KR810 DLS vs MPDIK")
        self.server.scene.set_up_direction("+z")
        self.environment = StudioEnvironment(
            self.server, bases=tuple((0.0, offset) for _, _, offset in STATIONS)
        )

        print("drawing both stations and the 210 distinct target paths ...")
        self.stations = {
            method: Station(self, method, label, offset) for method, label, offset in STATIONS
        }

        self._suppress_slider = False
        self._result_by_label: dict[str, int] = {}
        self._compare_tab = None
        self._compare_trial_html = None
        self.playback = Playback(config.WAYPOINTS_PER_TRIAL, self._on_frame)

        self._build_gui()

    # -- GUI ---------------------------------------------------------------
    def _build_gui(self) -> None:
        gui = self.server.gui
        gui.add_markdown(
            f"### KR810 — DLS vs MPDIK\n{config.N_BASE_TRAJECTORIES} base trajectories × 3 "
            f"= {config.N_TRIALS} trajectory runs · {config.WAYPOINTS_PER_TRIAL} waypoints · "
            f"success ≤ {config.POSITION_THRESHOLD_MM} mm **and** ≤ "
            f"{config.ORIENTATION_THRESHOLD_DEG}°\n\n"
            "**DLS** (red path) and **MPDIK** (blue path) replay the same run at the same time, "
            "each labelled in the scene. Green is the target path. The 210-path overview is off "
            "by default — turn it on under **Scene**."
        )

        tabs = gui.add_tab_group()
        with tabs.add_tab("Replay"):
            self._build_replay_tab(gui)
        compare_tab = tabs.add_tab("Compare")
        with compare_tab:
            self._build_compare_tab(gui, compare_tab)
        with tabs.add_tab("Scene"):
            self._build_scene_tab(gui)

        self._refresh_result_options()

    def _build_replay_tab(self, gui) -> None:
        """Two controls: which family, which recorded result. Both methods replay at once."""
        self._family_pick = gui.add_dropdown(
            "family", options=list(FAMILY_OPTIONS), initial_value="all"
        )
        self._result_pick = gui.add_dropdown("result index", options=["-"])
        self._verdict = {
            method: gui.add_text(f"{label} result", initial_value="-", disabled=True)
            for method, label, _ in STATIONS
        }

        self._family_pick.on_update(lambda _: self._refresh_result_options())
        self._result_pick.on_update(lambda _: self._select_trial())

        with gui.add_folder("Playback", expand_by_default=True):
            self._play_button = gui.add_button("▶ Play")
            self._restart_button = gui.add_button("⟲ Restart")
            self._timeline = gui.add_slider(
                "waypoint", min=0, max=config.WAYPOINTS_PER_TRIAL - 1, step=1, initial_value=0
            )
            self._speed_pick = gui.add_dropdown("speed", options=list(SPEEDS), initial_value="1x")

            self._play_button.on_click(lambda _: self._toggle_play())
            self._restart_button.on_click(lambda _: self.playback.restart())
            self._timeline.on_update(self._on_timeline)
            self._speed_pick.on_update(
                lambda _: self.playback.set_speed(SPEEDS[self._speed_pick.value])
            )

        self._out: dict[str, dict[str, object]] = {}
        for method, label, _ in STATIONS:
            with gui.add_folder(f"{label} at this waypoint", expand_by_default=True):
                self._out[method] = {
                    "position": gui.add_text("position error", initial_value="-", disabled=True),
                    "orientation": gui.add_text(
                        "orientation error", initial_value="-", disabled=True
                    ),
                    "status": gui.add_text("waypoint", initial_value="-", disabled=True),
                    "source": gui.add_text("solved by", initial_value="-", disabled=True),
                }

    def _build_compare_tab(self, gui, tab) -> None:
        """DLS vs MPDIK, read from the two runs' own output. Nothing here is recomputed.

        Explicit `order` values keep the selected-run table in place: its handle has no settable
        content, so a new selection removes it and adds it again at the same position.
        """
        self._compare_tab = tab
        gui.add_html(compare.overall_html(self.index), order=1.0)
        # Built here, inside the tab's own `with` block; later selections re-enter it.
        self._compare_trial_html = gui.add_html(compare.trial_html(self.index, 0), order=2.0)

        failures = self._failure_html()
        if failures:
            gui.add_html(failures, order=3.0)

    def _failure_html(self) -> str:
        """Who fails where, counted from the two runs' own per-waypoint verdicts."""
        if not (self.loader.dls.available and self.loader.mpdik.available):
            return ""
        dls_ok = self.loader.dls.waypoint_success
        mpdik_ok = self.loader.mpdik.waypoint_success
        return compare.agreement_html(self.index, dls_ok, mpdik_ok) + compare.failing_runs_html(
            self.index, dls_ok, mpdik_ok
        )

    def _refresh_compare_trial(self, trial_index: int) -> None:
        """Redraw the selected-run table in place, at its fixed position in the tab."""
        if getattr(self, "_compare_tab", None) is None:
            return
        if self._compare_trial_html is not None:
            self._compare_trial_html.remove()
        with self._compare_tab:
            self._compare_trial_html = self.server.gui.add_html(
                compare.trial_html(self.index, trial_index), order=2.0
            )

    def _build_scene_tab(self, gui) -> None:
        counts = self.index.family_counts()
        self._family_toggles = {}
        with gui.add_folder("Target paths", expand_by_default=True):
            for family in config.FAMILIES:
                c = counts[family]
                checkbox = gui.add_checkbox(
                    f"{family} ({c['base']} × 3)", initial_value=True
                )
                checkbox.on_update(self._make_family_handler(family))
                self._family_toggles[family] = checkbox
            # Off by default: two stations means two copies of the 210 paths, which buries the
            # robots. The overview is one click away, and the selected run is always drawn.
            self._overlay_visible = gui.add_checkbox("show all target paths", initial_value=False)
            self._overlay_visible.on_update(lambda _: self._apply_overlay_visibility())
        self._apply_overlay_visibility()

        with gui.add_folder("Environment", expand_by_default=True):
            self._floor_toggle = gui.add_checkbox("floor", initial_value=True)
            self._table_toggle = gui.add_checkbox("mounting table", initial_value=True)
            self._axes_toggle = gui.add_checkbox("world axes", initial_value=True)
            self._floor_toggle.on_update(
                lambda _: self.environment.set_floor_visible(self._floor_toggle.value)
            )
            self._table_toggle.on_update(
                lambda _: self.environment.set_table_visible(self._table_toggle.value)
            )
            self._axes_toggle.on_update(
                lambda _: self.environment.set_axes_visible(self._axes_toggle.value)
            )

        with gui.add_folder("Run identity", expand_by_default=False):
            gui.add_markdown(self._run_identity_markdown())

    def _run_identity_markdown(self) -> str:
        """Both runs, described only from what their own manifests and summaries say."""
        run = self.index.mpdik_run or {}
        mpdik = self.index.mpdik_summary or {}
        dls = self.index.dls_summary or {}
        dls_run = self.index.dls_run or {}
        table4 = config.PAPER_TABLE4["dls"]

        lines = [
            "**MPDIK V7** — official evaluation, read-only.",
            f"- version `{run.get('method_version', '-')}`, checkpoint "
            f"`{run.get('checkpoint_name', '-')}` @ "
            f"{run.get('checkpoint_global_timestep', '-')} steps",
            f"- dataset sha256 `{str(run.get('dataset_npz_sha256', '-'))[:16]}…`",
            f"- {mpdik.get('complete_trajectory_runs', '-')}/"
            f"{mpdik.get('trials_evaluated', '-')} complete · "
            f"{mpdik.get('successful_waypoints', '-')} waypoints · "
            f"{mpdik.get('overall_position_rmse_mm', 0):.4f} mm · "
            f"{mpdik.get('overall_orientation_rmse_deg', 0):.5f}°",
        ]

        if dls:
            lines += [
                "**DLS v2 (baseline)** — reproduced here with the locked solver.",
                f"- config hash `{str(dls_run.get('dls_config_hash', '-'))[:16]}…`, "
                f"{dls_run.get('total_runtime_seconds', 0):.0f} s runtime",
                f"- {dls.get('complete_trajectory_runs', '-')}/"
                f"{dls.get('evaluated_trials', '-')} complete · "
                f"{dls.get('successful_waypoints', '-')} waypoints · "
                f"{dls.get('overall_position_rmse_mm_all_126000', 0):.4f} mm · "
                f"{dls.get('overall_orientation_rmse_deg_all_126000', 0):.5f}°",
                f"- paper Table 4: {table4['successful_waypoints']} waypoints · "
                f"{table4['complete_trajectory_runs']} complete · "
                f"{table4['overall_position_rmse_mm']} mm · "
                f"{table4['overall_orientation_rmse_deg']}°",
            ]
        else:
            lines.append("**DLS v2** — results/dls_v2 is empty, evaluation not reproduced yet.")

        lines.append(
            "*The actual path is FK-reconstructed from the recorded joints; "
            "all errors shown are the recorded evaluation values.*"
        )
        return "\n\n".join(lines)

    def _make_family_handler(self, family: str):
        def handler(_event) -> None:
            visible = self._family_toggles[family].value and self._overlay_visible.value
            for station in self.stations.values():
                station.overlay.set_family_visible(family, visible)
        return handler

    def _apply_overlay_visibility(self) -> None:
        for family, checkbox in self._family_toggles.items():
            visible = checkbox.value and self._overlay_visible.value
            for station in self.stations.values():
                station.overlay.set_family_visible(family, visible)

    def _refresh_result_options(self) -> None:
        """Rebuild the result list for the chosen family. Each label carries its trial_index."""
        family = self._family_pick.value
        trials = [t for t in self.index.trials
                  if family == "all" or t.family == family]
        self._result_by_label = {
            f"{t.trial_index}  ·  {t.source_trajectory_id} v{t.start_variant}": t.trial_index
            for t in trials
        }
        options = list(self._result_by_label)
        self._result_pick.options = options
        if self._result_pick.value not in options:
            # Assigning .value server-side does not fire on_update, so reload explicitly.
            self._result_pick.value = options[0]
        self._select_trial()

    # -- trial selection ---------------------------------------------------
    def _select_trial(self) -> None:
        trial_index = self._result_by_label.get(self._result_pick.value)
        if trial_index is None:
            return
        self._load_trial(self.index.by_index(trial_index))

    def _load_trial(self, record) -> None:
        """Load the same trajectory run for both methods and redraw both stations."""
        self._refresh_compare_trial(record.trial_index)

        for method, station in self.stations.items():
            trial = self.loader.load(record.trial_index, method)
            station.trial = trial
            actual_path = (
                self.scene.ee_positions(trial.q_recorded) if trial.available else None
            )
            station.paths.show(trial.target_position, actual_path)
            self._verdict[method].value = record.status(method)

        self.playback.set_length(config.WAYPOINTS_PER_TRIAL)
        self.playback.restart()
        if hasattr(self, "_play_button"):
            self._play_button.label = "▶ Play"

    # -- per-frame ---------------------------------------------------------
    def _on_timeline(self, _event) -> None:
        if self._suppress_slider:
            return
        self.playback.seek(int(self._timeline.value))

    def _toggle_play(self) -> None:
        self.playback.toggle()
        self._play_button.label = "⏸ Pause" if self.playback.playing else "▶ Play"

    def _on_frame(self, k: int) -> None:
        self._suppress_slider = True
        try:
            self._timeline.value = k
        finally:
            self._suppress_slider = False

        for method in self.stations:
            self._update_station(method, k)

    def _update_station(self, method: str, k: int) -> None:
        """Pose one station's robot at waypoint `k` and fill its own four readouts."""
        station = self.stations[method]
        trial = station.trial
        out = self._out[method]
        if trial is None:
            return

        station.paths.set_cursor(trial.target_position[k])

        if not trial.available:
            out["position"].value = "Evaluation unavailable"
            out["orientation"].value = "Evaluation unavailable"
            out["status"].value = f"no recorded result for {station.label}"
            out["source"].value = "-"
            return

        if not bool(trial.q_valid[k]):
            # No valid recorded configuration: hold the last valid pose, say so, invent nothing.
            out["status"].value = f"{k}: INVALID — no recorded q, holding last valid pose"
            out["source"].value = "-"
            out["position"].value = "-"
            out["orientation"].value = "-"
            return

        station.robot.update(trial.q_recorded[k])

        position_mm = float(trial.position_error_mm[k])
        orientation_deg = float(trial.orientation_error_deg[k])
        ok_position = position_mm <= config.POSITION_THRESHOLD_MM
        ok_orientation = orientation_deg <= config.ORIENTATION_THRESHOLD_DEG
        success = bool(trial.waypoint_success[k])

        out["position"].value = f"{position_mm:.6f} mm {'OK' if ok_position else 'FAIL'}"
        out["orientation"].value = (
            f"{orientation_deg:.6f}° {'OK' if ok_orientation else 'FAIL'}"
        )
        out["status"].value = f"{k}/{config.WAYPOINTS_PER_TRIAL - 1} — " + (
            "success" if success else "failed"
        )
        source = str(trial.waypoint_source[k])
        attempts = int(trial.attempts_used[k])
        out["source"].value = source + (
            f" ({attempts} {trial.attempts_label})" if attempts else ""
        )

    def serve_forever(self, open_browser: bool = True) -> None:
        url = f"http://localhost:{self.port}"
        if open_browser:
            try:
                webbrowser.open(url)
                print(f"ready - opening {url} in your default browser")
            except Exception as exc:  # a headless or locked-down desktop
                print(f"ready - open {url} yourself (could not launch a browser: {exc})")
        else:
            print(f"ready - open {url} in a browser")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            self.playback.shutdown()
            print("\nstopped")


def _port_is_free(port: int) -> bool:
    """True when nothing accepts connections on the port.

    A bind probe is useless here: Windows lets a second socket bind a port whose listener set
    SO_REUSEADDR, which is exactly what the server stack does. Connecting is the reliable test.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser window automatically"
    )
    args = parser.parse_args()

    # viser silently moves to the next free port when the requested one is taken, which makes it
    # easy to open the wrong URL. Refuse instead, and say what is already there.
    if not _port_is_free(args.port):
        print(
            f"error: port {args.port} is already in use - another instance is probably still "
            f"running.\n"
            f"       Open http://localhost:{args.port} to use it, stop it with Ctrl+C in its "
            f"terminal,\n"
            f"       or start this one on a free port:  --port {args.port + 1}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    App(port=args.port).serve_forever(open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
