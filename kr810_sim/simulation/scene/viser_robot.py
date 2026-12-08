"""Renders the KR810 in a viser scene and moves it from recorded joint vectors."""

from __future__ import annotations

import numpy as np
import viser

from .mujoco_scene import MuJoCoScene


class ViserRobot:
    """One scene node per MuJoCo geom; `update(q)` re-poses them from forward kinematics."""

    def __init__(self, server: viser.ViserServer, scene: MuJoCoScene, prefix: str = "/robot") -> None:
        self.server = server
        self.scene = scene
        self.prefix = prefix
        self._nodes: list[tuple[int, viser.SceneNodeHandle]] = []

        for visual in scene.geoms:
            name = f"{prefix}/{visual.name}"
            if visual.kind == "mesh":
                handle = server.scene.add_mesh_simple(
                    name,
                    vertices=visual.vertices,
                    faces=visual.faces,
                    color=visual.color,
                    opacity=visual.opacity,
                    flat_shading=False,
                    side="double",
                )
            elif visual.kind == "cylinder":
                handle = server.scene.add_cylinder(
                    name,
                    radius=visual.radius,
                    height=visual.height,
                    color=visual.color,
                    opacity=visual.opacity,
                )
            else:
                continue
            self._nodes.append((visual.geom_id, handle))

        self.ee_marker = server.scene.add_icosphere(
            f"{prefix}/ee_marker", radius=0.018, color=(0.98, 0.78, 0.10)
        )

        self.update(scene.home_q())

    def update(self, q: np.ndarray) -> None:
        """Forward kinematics on `q`, then push the resulting poses to the browser."""
        self.scene.forward(q)
        positions, quaternions = self.scene.geom_poses()
        with self.server.atomic():
            for geom_id, handle in self._nodes:
                handle.position = positions[geom_id]
                handle.wxyz = quaternions[geom_id]
            ee_position, _ = self.scene.ee_pose()
            self.ee_marker.position = ee_position

    @property
    def visible(self) -> bool:
        return bool(self._nodes) and self._nodes[0][1].visible

    @visible.setter
    def visible(self, value: bool) -> None:
        for _, handle in self._nodes:
            handle.visible = value
        self.ee_marker.visible = value
