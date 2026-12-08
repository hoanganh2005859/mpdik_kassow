"""The studio environment the robot stands in: sky background, floor, and mounting table.

Pure decoration. Nothing here touches MuJoCo, the benchmark data or the recorded results — the
geometry is chosen only so that every target path stays visible:

* the table top sits exactly at the robot base (z = 0) and is kept small, because 14 % of the
  126 000 target waypoints dip below the base and the closest of them passes 0.149 m from the
  z axis;
* the floor sits at FLOOR_Z = -0.90 m, 0.35 m clear of the lowest target point in the whole
  benchmark (z = -0.547 m), so no path is ever swallowed by it.
"""

from __future__ import annotations

import numpy as np
import viser

# --- palette (sampled from the reference render) ---------------------------
SKY_TOP = (185, 208, 232)
SKY_BOTTOM = (223, 234, 243)
FLOOR_COLOR = (214, 214, 217)
# The reference render has a plain floor: the grid lines are drawn in the plane's own colour
# so they vanish, and depth comes from the cast shadow instead.
FLOOR_LINE_COLOR = FLOOR_COLOR
TABLE_TOP_COLOR = (232, 160, 76)
TABLE_LEG_COLOR = (58, 58, 60)

# --- geometry (metres) -----------------------------------------------------
FLOOR_Z = -0.90
FLOOR_SIZE = 8.0

# Default view: nearly down the +x axis, so the two stations sit at the same distance and neither
# looks smaller than the other; far enough back to hold both envelopes (each reaches 1.0 m in xy,
# z within [-0.55, 1.22]), with a slight y offset to keep some depth in the picture.
CAMERA_POSITION = (4.60, 0.0, 2.00)
CAMERA_LOOK_AT = (0.0, 0.0, 0.35)

TABLE_TOP_SIZE = (0.50, 0.40, 0.08)   # x, y, thickness; the top face is at z = 0
LEG_SECTION = 0.05
LEG_INSET = (0.20, 0.15)              # leg centres, from the base axis


def sky_gradient(height: int = 256, width: int = 4) -> np.ndarray:
    """A vertical top-to-bottom gradient, as a small uint8 image."""
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    top = np.asarray(SKY_TOP, dtype=np.float32)
    bottom = np.asarray(SKY_BOTTOM, dtype=np.float32)
    column = top * (1.0 - t) + bottom * t
    return np.repeat(column[:, None, :], width, axis=1).round().astype(np.uint8)


class StudioEnvironment:
    """Background, floor and mounting tables, with one visibility switch for each.

    `bases` gives the xy position of every robot base in the scene: one mounting table is drawn
    under each, so a two-station layout gets two tables rather than one robot floating.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        prefix: str = "/environment",
        bases: tuple[tuple[float, float], ...] = ((0.0, 0.0),),
    ) -> None:
        self.server = server
        self.prefix = prefix

        server.scene.set_background_image(sky_gradient())

        self.floor = server.scene.add_grid(
            f"{prefix}/floor",
            width=FLOOR_SIZE,
            height=FLOOR_SIZE,
            cell_size=1.0,
            cell_color=FLOOR_LINE_COLOR,
            cell_thickness=1.0,
            section_size=4.0,
            section_color=FLOOR_LINE_COLOR,
            section_thickness=1.0,
            plane_color=FLOOR_COLOR,
            plane_opacity=1.0,
            shadow_opacity=0.18,
            position=(0.0, 0.0, FLOOR_Z),
        )

        thickness = TABLE_TOP_SIZE[2]
        leg_height = -thickness - FLOOR_Z
        leg_centre_z = FLOOR_Z + leg_height / 2.0
        self._table: list[viser.SceneNodeHandle] = []
        self._axes: list[viser.SceneNodeHandle] = []

        for station, (bx, by) in enumerate(bases):
            self._table.append(
                server.scene.add_box(
                    f"{prefix}/table_{station}/top",
                    color=TABLE_TOP_COLOR,
                    dimensions=TABLE_TOP_SIZE,
                    position=(bx, by, -thickness / 2.0),
                )
            )
            for index, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                self._table.append(
                    server.scene.add_box(
                        f"{prefix}/table_{station}/leg_{index}",
                        color=TABLE_LEG_COLOR,
                        dimensions=(LEG_SECTION, LEG_SECTION, leg_height),
                        position=(bx + sx * LEG_INSET[0], by + sy * LEG_INSET[1], leg_centre_z),
                    )
                )
            self._axes.append(
                server.scene.add_frame(
                    f"{prefix}/axes_{station}",
                    axes_length=0.25,
                    axes_radius=0.004,
                    position=(bx, by, 0.0),
                )
            )

        @server.on_client_connect
        def _(client: viser.ClientHandle) -> None:
            client.camera.position = CAMERA_POSITION
            client.camera.look_at = CAMERA_LOOK_AT

    # -- switches ----------------------------------------------------------
    def set_floor_visible(self, visible: bool) -> None:
        self.floor.visible = visible

    def set_table_visible(self, visible: bool) -> None:
        for handle in self._table:
            handle.visible = visible

    def set_axes_visible(self, visible: bool) -> None:
        for handle in self._axes:
            handle.visible = visible
