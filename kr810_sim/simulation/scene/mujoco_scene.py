"""MuJoCo side of the replay engine.

Forward kinematics only: write q into `data.qpos`, call `mj_forward`, read poses out.
`mj_step` is never called, no actuator or torque is ever touched — the model has `nu == 0`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import mujoco
import numpy as np

from .. import config


@dataclass(frozen=True)
class GeomVisual:
    """One renderable geom of the model, in its own local frame."""

    geom_id: int
    name: str
    kind: str                     # "mesh" or "cylinder"
    color: tuple[float, float, float]
    opacity: float
    vertices: np.ndarray | None   # (V, 3) for meshes
    faces: np.ndarray | None      # (F, 3) for meshes
    radius: float                 # for cylinders
    height: float                 # for cylinders


class MuJoCoScene:
    """Loads kr810.xml, validates it, and turns a joint vector into world poses."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(config.ROBOT_XML))
        self.data = mujoco.MjData(self.model)

        self.joint_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(self.model.njnt)
        ]
        expected = [f"joint_{i}" for i in range(1, config.N_JOINTS + 1)]
        if self.joint_names != expected:
            raise RuntimeError(f"unexpected joint order: {self.joint_names} != {expected}")
        if self.model.nu != 0:
            raise RuntimeError(f"model has {self.model.nu} actuators; replay requires a kinematic model")
        if self.model.nq != config.N_JOINTS or self.model.nv != config.N_JOINTS:
            raise RuntimeError(f"nq={self.model.nq} nv={self.model.nv}, expected {config.N_JOINTS}")

        # qpos addresses of joint_1..joint_7, in the dataset's joint order.
        self.qpos_adr = np.array(
            [
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
                for name in expected
            ],
            dtype=np.int32,
        )

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        if self.ee_site_id < 0:
            raise RuntimeError("site 'ee_site' not found in kr810.xml")

        robot_cfg = json.loads(config.ROBOT_CONFIG.read_text())
        self.joint_lower = np.asarray(robot_cfg["operational_lower_rad"], dtype=np.float64)
        self.joint_upper = np.asarray(robot_cfg["operational_upper_rad"], dtype=np.float64)

        self.geoms = self._collect_geoms()

    # -- geometry ----------------------------------------------------------
    def _collect_geoms(self) -> list[GeomVisual]:
        m = self.model
        out: list[GeomVisual] = []
        for gid in range(m.ngeom):
            gtype = m.geom_type[gid]
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
            rgba = m.geom_rgba[gid]
            color = (float(rgba[0]), float(rgba[1]), float(rgba[2]))
            opacity = float(rgba[3])

            if gtype == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(m.geom_dataid[gid])
                v0, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                f0, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
                vertices = np.asarray(m.mesh_vert[v0 : v0 + vn], dtype=np.float32).reshape(-1, 3)
                faces = np.asarray(m.mesh_face[f0 : f0 + fn], dtype=np.uint32).reshape(-1, 3)
                out.append(GeomVisual(gid, name, "mesh", color, opacity, vertices, faces, 0.0, 0.0))
            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                size = m.geom_size[gid]
                out.append(
                    GeomVisual(gid, name, "cylinder", color, opacity, None, None,
                               float(size[0]), float(2.0 * size[1]))
                )
            # other primitive types are not present in this model; ignore silently
        return out

    # -- kinematics --------------------------------------------------------
    def forward(self, q: np.ndarray) -> None:
        """Write a 7-vector into qpos and run forward kinematics. Never steps dynamics."""
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if q.shape[0] != config.N_JOINTS:
            raise ValueError(f"expected {config.N_JOINTS} joint values, got {q.shape[0]}")
        self.data.qpos[self.qpos_adr] = q
        mujoco.mj_forward(self.model, self.data)

    def geom_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """World positions (ngeom, 3) and wxyz quaternions (ngeom, 4) of every geom."""
        pos = np.asarray(self.data.geom_xpos, dtype=np.float64).copy()
        quat = np.empty((self.model.ngeom, 4), dtype=np.float64)
        for gid in range(self.model.ngeom):
            mujoco.mju_mat2Quat(quat[gid], np.asarray(self.data.geom_xmat[gid]).reshape(9))
        return pos, quat

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """End-effector position (3,) and wxyz quaternion (4,) at the current state."""
        pos = np.asarray(self.data.site_xpos[self.ee_site_id], dtype=np.float64).copy()
        quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, np.asarray(self.data.site_xmat[self.ee_site_id]).reshape(9))
        return pos, quat

    def ee_positions(self, q_sequence: np.ndarray) -> np.ndarray:
        """FK-reconstructed end-effector positions for a (K, 7) joint sequence."""
        q_sequence = np.asarray(q_sequence, dtype=np.float64)
        out = np.empty((q_sequence.shape[0], 3), dtype=np.float64)
        for k in range(q_sequence.shape[0]):
            self.forward(q_sequence[k])
            out[k] = self.data.site_xpos[self.ee_site_id]
        return out

    def home_q(self) -> np.ndarray:
        return np.zeros(config.N_JOINTS, dtype=np.float64)
