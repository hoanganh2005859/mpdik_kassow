"""Cartesian path overlays: the whole 630-trial benchmark, and single-trial target/actual paths."""

from __future__ import annotations

import numpy as np
import viser

from .. import config


def _polylines_to_segments(paths: np.ndarray) -> np.ndarray:
    """(N, K, 3) polylines -> (N * (K - 1), 2, 3) line segments."""
    starts = paths[:, :-1, :]
    ends = paths[:, 1:, :]
    return np.stack([starts, ends], axis=2).reshape(-1, 2, 3)


class BenchmarkOverlay:
    """All 210 distinct target paths of the benchmark, one batched line set per family."""

    def __init__(
        self,
        server: viser.ViserServer,
        target_positions: np.ndarray,
        family_of_base: dict[str, str],
        representative_trial: dict[str, int],
        prefix: str = "/benchmark",
    ) -> None:
        self.server = server
        self.prefix = prefix
        self._by_family: dict[str, viser.SceneNodeHandle] = {}
        self.path_count: dict[str, int] = {}

        for family in config.FAMILIES:
            base_ids = sorted(b for b, f in family_of_base.items() if f == family)
            if not base_ids:
                continue
            paths = np.stack(
                [target_positions[representative_trial[b]] for b in base_ids], axis=0
            ).astype(np.float32)
            self.path_count[family] = len(base_ids)
            self._by_family[family] = server.scene.add_line_segments(
                f"{prefix}/{family}",
                points=_polylines_to_segments(paths),
                colors=config.FAMILY_COLOR[family],
                line_width=1.5,
            )

    def set_family_visible(self, family: str, visible: bool) -> None:
        handle = self._by_family.get(family)
        if handle is not None:
            handle.visible = visible

    def set_visible(self, visible: bool) -> None:
        for handle in self._by_family.values():
            handle.visible = visible


class TrialPaths:
    """The target path of one trial plus the FK-reconstructed actual path of one method."""

    def __init__(
        self,
        server: viser.ViserServer,
        prefix: str = "/trial",
        actual_color: tuple[float, float, float] = config.ACTUAL_PATH_COLOR,
    ) -> None:
        self.server = server
        self.prefix = prefix
        self.actual_color = actual_color
        self._target: viser.SceneNodeHandle | None = None
        self._actual: viser.SceneNodeHandle | None = None
        self._cursor: viser.SceneNodeHandle | None = None

    def show(self, target_path: np.ndarray, actual_path: np.ndarray | None) -> None:
        self.clear()
        self._target = self.server.scene.add_spline_catmull_rom(
            f"{self.prefix}/target",
            positions=np.asarray(target_path, dtype=np.float32),
            color=config.TARGET_PATH_COLOR,
            line_width=3.0,
        )
        if actual_path is not None:
            self._actual = self.server.scene.add_spline_catmull_rom(
                f"{self.prefix}/actual_fk_reconstructed",
                positions=np.asarray(actual_path, dtype=np.float32),
                color=self.actual_color,
                line_width=2.0,
            )
        self._cursor = self.server.scene.add_icosphere(
            f"{self.prefix}/target_cursor", radius=0.012, color=config.TARGET_PATH_COLOR
        )
        self._cursor.position = np.asarray(target_path[0], dtype=np.float32)

    def set_cursor(self, position: np.ndarray) -> None:
        if self._cursor is not None:
            self._cursor.position = np.asarray(position, dtype=np.float32)

    def set_visible(self, visible: bool) -> None:
        for handle in (self._target, self._actual, self._cursor):
            if handle is not None:
                handle.visible = visible

    def clear(self) -> None:
        for handle in (self._target, self._actual, self._cursor):
            if handle is not None:
                handle.remove()
        self._target = self._actual = self._cursor = None
