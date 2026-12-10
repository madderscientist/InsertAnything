"""viser 场景构建：MuJoCo 几何转网格、力旋量箭头以及批量 GPU 环境的场景同步"""

from typing import Any
from uuid import uuid4

from mujoco._enums import mjtGeom
from mujoco._functions import mju_mat2Quat
from mujoco._structs import MjModel
import numpy as np
import trimesh
import viser


def geom_mesh(model: MjModel, index: int) -> trimesh.Trimesh:
    kind = model.geom_type[index]
    if kind == mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2*model.geom_size[index])
    if kind == mjtGeom.mjGEOM_CYLINDER:
        radius, half_height = model.geom_size[index, :2]
        return trimesh.creation.cylinder(radius=radius, height=2*half_height, sections=64)
    if kind == mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[index]
        vertex, face = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        return trimesh.Trimesh(
            vertices=model.mesh_vert[vertex:vertex+model.mesh_vertnum[mesh]].copy(),
            faces=model.mesh_face[face:face+model.mesh_facenum[mesh]].copy(),
            process=False,
        )
    raise ValueError(f"unsupported insertion geom type: {kind}")


def vector_arrow(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)
    if length < 1e-12:
        return np.zeros((3, 2, 3), dtype=np.float32)
    direction = vector/length
    basis = np.eye(3)[np.argmin(np.abs(direction))]
    side = np.cross(direction, basis)
    side /= np.linalg.norm(side)
    head = min(length*0.3, 0.008)
    base = vector-head*direction
    return np.asarray([[np.zeros(3), vector],
                       [vector, base+head*0.5*side],
                       [vector, base-head*0.5*side]], dtype=np.float32)


def visible_wrench_vector(value: np.ndarray, reference: float) -> np.ndarray:
    return value*(0.03/reference)


class EnvScene:
    """按 GPU 仿真第 0 个世界的实际碰撞体渲染，包含逐回合形状参数与凸台；帧中无 goal/prior 时不显示对应标记"""

    def __init__(self, server: viser.ViserServer | Any, group: Any):
        self.server, self.group, self.model = server, group, group.model
        tool = self.model.body("tool").id
        self.peg_ids = set(np.flatnonzero(self.model.geom_bodyid == tool).tolist())
        self.rim_ids = set(getattr(group, "rim_geom_ids", ()))
        self.root = server.scene.add_frame(f"/env/{uuid4().hex}", show_axes=False)
        self.handles: dict[int, Any] = {}
        self.tip = server.scene.add_frame(f"{self.root.name}/tip", axes_length=0.006, axes_radius=0.0002)
        self.goal = server.scene.add_frame(f"{self.root.name}/goal", axes_length=0.006, axes_radius=0.0002)
        self.prior = server.scene.add_frame(f"{self.root.name}/prior", axes_length=0.004, axes_radius=0.0002)
        self.wrench_frame = server.scene.add_frame(f"{self.root.name}/wrench", show_axes=False)
        self.wrench_vectors = [server.scene.add_line_segments(
            f"{self.wrench_frame.name}/{name}", vector_arrow(np.zeros(3)), color,
            thickness=6., thickness_units="screen", position=(0., offset, 0.))
            for name, color, offset in (("force", (255, 80, 60), 0.008), ("torque", (80, 140, 255), -0.008))]

    def rebuild(self, frame: dict) -> None:
        # 碰撞体尺寸逐回合改写，每回合按当前尺寸重建网格
        size = self.group.sim.model.geom_size[0].detach().cpu().numpy().astype(np.float64)
        for i in range(self.model.ngeom):
            if self.model.geom_type[i] == mjtGeom.mjGEOM_BOX:
                mesh = trimesh.creation.box(extents=2*size[i])
            else:
                mesh = geom_mesh(self.model, i)
            rgba = self.model.geom_rgba[i]
            opacity = 1.0 if i in self.peg_ids else 0.95 if i in self.rim_ids else 0.4
            self.handles[i] = self.server.scene.add_mesh_simple(
                f"{self.root.name}/geom_{i}", mesh.vertices, mesh.faces,
                color=(int(rgba[0]*255), int(rgba[1]*255), int(rgba[2]*255)), opacity=opacity, side="double")
        for handle, key in ((self.prior, "prior"), (self.goal, "goal")):
            handle.visible = key in frame
            if key in frame:
                handle.position = frame[key]
        self.update(frame, static=True)

    def update(self, frame: dict, static: bool = False) -> None:
        with self.server.atomic():
            for i, handle in self.handles.items():
                if not static and i not in self.peg_ids:
                    continue
                position = frame["xpos"][i]
                # 停放到远处的未启用碰撞体不显示
                handle.visible = bool(np.linalg.norm(position) < 0.5)
                q = np.empty(4)
                mju_mat2Quat(q, np.ascontiguousarray(frame["xmat"][i].reshape(-1)))
                handle.position = position
                handle.wxyz = q
            self.tip.position, self.tip.wxyz = frame["tip"], frame["q"]
            self.wrench_frame.position = frame["tip"] + np.array([0.03, 0., 0.02])
            self.wrench_frame.wxyz = frame["q"]
            for handle, value, reference in zip(self.wrench_vectors, (frame["wrench"][:3], frame["wrench"][3:]),
                                                (5., 0.1), strict=True):
                vector = visible_wrench_vector(value, reference)
                length = np.linalg.norm(vector)
                # 撞击力可达数百牛，箭头长度截断在 6 cm
                handle.points = vector_arrow(vector*min(1., 0.06/max(length, 1e-12)))

    def remove(self) -> None:
        self.root.remove()
