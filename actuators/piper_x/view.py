"""PiPER-X 在实时可视化中的部分：厂商可视网格挂到 GPU 仿真的同名刚体上，与回合参数摘要

仿真模型去掉了臂上全部几何体（只保留插头碰撞体），这里另建带网格的厂商模型取网格与其在刚体内的位姿，
世界位姿取仿真第 0 个环境的刚体位姿，因此与物理（含基座偏移/偏航与插头长度随机化）完全一致。
"""

import math
from typing import Any

import mujoco
import torch
import viser

from insertion.transforms import quat_mul, rotate
from visualization.scene import geom_mesh

from .model import REFERENCE_TIP_M
from .piper_x_mujoco.mjcf import ArmModelConfig, build_piper_wrench_mjcf


class ActuatorView:
    # 整臂入镜：基座在孔系 (0, 0.3, 0.2)，肘部最高约 0.56 m
    camera = ((0.70, -0.30, 0.50), (0., 0.12, 0.22))

    def __init__(self, server: viser.ViserServer, title: str):
        del title
        vendor = mujoco.MjModel.from_xml_string(
            build_piper_wrench_mjcf(ArmModelConfig(tip_offset_m=(0., 0., REFERENCE_TIP_M))))
        geoms = [i for i in range(vendor.ngeom) if vendor.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
        self.bodies = [vendor.body(vendor.geom_bodyid[i]).name for i in geoms]
        self.local_p = torch.tensor(vendor.geom_pos[geoms], dtype=torch.float32)
        self.local_q = torch.tensor(vendor.geom_quat[geoms], dtype=torch.float32)
        self.group: Any = None
        self.body_ids: list[int] = []
        root = server.scene.add_frame("/piper_x", show_axes=False)
        self.handles = []
        for i in geoms:
            mesh, rgba = geom_mesh(vendor, i), vendor.geom_rgba[i]
            self.handles.append(server.scene.add_mesh_simple(
                f"{root.name}/{vendor.geom(i).name}", mesh.vertices, mesh.faces,
                color=(int(rgba[0]*255), int(rgba[1]*255), int(rgba[2]*255))))
        self.server = server

    def apply(self, g: Any, ids: torch.Tensor) -> None:
        del g, ids

    def update(self, g: Any) -> None:
        if g is not self.group:
            # 切换形状会换仿真组，刚体编号随场景可能变化
            self.group, self.body_ids = g, [g.model.body(name).id for name in self.bodies]
        xpos = g.sim.data.xpos[:][0, self.body_ids].cpu()
        xquat = g.sim.data.xquat[:][0, self.body_ids].cpu()
        position = (xpos + rotate(xquat, self.local_p)).numpy()
        wxyz = quat_mul(xquat, self.local_q).numpy()
        with self.server.atomic():
            for handle, p, q in zip(self.handles, position, wxyz, strict=True):
                handle.position, handle.wxyz = p, q

    @staticmethod
    def info(g: Any) -> str:
        offset = (g.base_offset[0]*1000).tolist()
        return (f"插头尖端 `{float(g.tip_offset[0])*1000:.1f} mm` | 载荷 `{float(g.payload[0])*1000:.0f} g` | "
                f"基座偏移 `[{offset[0]:+.1f}, {offset[1]:+.1f}, {offset[2]:+.1f}] mm` "
                f"偏航 `{math.degrees(float(g.base_yaw[0])):+.2f}°` | "
                f"关节摩擦 `[{', '.join(f'{v:.3f}' for v in g.joint_friction[0].tolist())}] N·m` | "
                f"惯量倍率 `{float(g.armature_factor[0].mean()):.2f}` | 阻尼倍率 `{float(g.damping_scale[0]):.2f}`")
