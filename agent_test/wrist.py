"""夹爪 RGB 相机。独立的渲染模型保留可视网格，不改变训练环境的接触几何。"""

import math
import xml.etree.ElementTree as ET
from io import BytesIO

import mujoco
import numpy as np
from PIL import Image

from insertion.env import PlantGroup
from insertion.geometry import model_xml


def encode_png(rgb: np.ndarray) -> bytes:
    image = BytesIO()
    Image.fromarray(rgb).save(image, format="PNG")
    return image.getvalue()


def _camera_model(group: PlantGroup) -> mujoco.MjModel:
    root = ET.fromstring(model_xml(group.geometry))
    world = root.find("worldbody")
    assert world is not None
    tool = world.find("body[@name='tool']")
    assert tool is not None
    if group.cfg.actuator == "six_spring":
        ET.SubElement(tool, "camera", name="wrist", pos="0 -0.07 0.05",
                      xyaxes="1 0 0 0 0.10 0.07", fovy="58")
    else:
        from actuators.piper_x.piper_x_mujoco.mjcf import (
            ArmModelConfig,
            build_piper_wrench_mjcf,
        )

        arm = ET.fromstring(build_piper_wrench_mjcf(ArmModelConfig()))
        base = arm.find("worldbody/body[@name='base_link']")
        compiler = root.find("compiler")
        arm_compiler = arm.find("compiler")
        assets = root.find("asset")
        free = tool.find("freejoint")
        assert base is not None and assets is not None and free is not None
        assert compiler is not None and arm_compiler is not None
        compiler.attrib.update(arm_compiler.attrib)
        assets.extend(arm.findall("asset/mesh"))
        world.remove(tool)
        tool.remove(free)
        tool.set("pos", " ".join(map(str, group.model.body("tool").pos)))
        world.append(base)
        mount = base.find(".//body[@name='tool_tip_mount']")
        gripper = base.find(".//body[@name='gripper_base']")
        assert mount is not None and gripper is not None
        mount.append(tool)
        # 夹爪基座系的 +Y、+X、-Z 分别对应工具系的 +X、+Y、+Z。
        ET.SubElement(gripper, "camera", name="wrist", pos="-0.07 0 0.055",
                      xyaxes="0 1 0 0.10 0 -0.07", fovy="58")
    # 侧向照明；多边形孔板的共面盒体在阴影通道中会产生亮纹。
    light = world.find("light")
    assert light is not None
    light.set("pos", "0.15 -0.20 0.25")
    light.set("dir", "-0.15 0.20 -0.25")
    light.set("castshadow", "false")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.site_rgba[:, 3] = 0
    model.vis.map.znear = 0.002 / model.stat.extent
    model.vis.map.zfar = 0.5 / model.stat.extent
    return model


class WristCamera:
    def __init__(self, group: PlantGroup):
        self.group = group
        self.model = _camera_model(group)
        self.data = mujoco.MjData(self.model)
        self.geom_ids = [self.model.geom(group.model.geom(i).name).id for i in range(group.model.ngeom)]
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)

    def _sync_episode(self) -> None:
        g = self.group
        self.model.geom_pos[self.geom_ids] = g.sim.model.geom_pos[0].cpu().numpy()
        self.model.geom_size[self.geom_ids] = g.sim.model.geom_size[0].cpu().numpy()
        if g.cfg.actuator == "piper_x":
            for name in ("base_link", "tool_tip_mount"):
                index = g.model.body(name).id
                body = self.model.body(name)
                body.pos[:] = g.sim.model.body_pos[0, index].cpu().numpy()
                body.quat[:] = g.sim.model.body_quat[0, index].cpu().numpy()

    def _calibration(self) -> dict:
        width, height = self.renderer.width, self.renderer.height
        cam = self.model.camera("wrist").id
        focal = 0.5 * height / math.tan(math.radians(self.model.cam_fovy[cam]) / 2)
        tool = self.data.body("tool")
        local = tool.xmat.reshape(3, 3).T
        offset = (self.group.nominal_offset[0] + self.group.calibration[0]).cpu().numpy()
        # MuJoCo 镜头朝 -Z、+Y 向上；输出 OpenCV 镜头朝 +Z、+Y 向下。
        tcp_from_camera = np.eye(4)
        tcp_from_camera[:3, :3] = local @ self.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])
        tcp_from_camera[:3, 3] = local @ (self.data.cam_xpos[cam] - tool.xpos) - offset
        return {
            "model": "pinhole", "width": width, "height": height,
            "K": [[focal, 0., (width - 1) / 2], [0., focal, (height - 1) / 2], [0., 0., 1.]],
            "distortion": [0., 0., 0., 0., 0.],
            "axes": "OpenCV: +x right, +y down, +z forward",
            "pixel_origin": "top-left pixel center",
            "T_tcp_from_camera": tcp_from_camera.tolist(), "translation_unit": "m",
        }

    def render(self, *, new_episode: bool = False) -> np.ndarray:
        if new_episode:
            self._sync_episode()
        # 只同步物理关节，厂商模型额外的两个手指关节保持闭合。
        self.data.qpos[:self.group.model.nq] = self.group.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_fwdPosition(self.model, self.data)
        if new_episode:
            self.parameters = self._calibration()
        self.renderer.update_scene(self.data, camera="wrist")
        return self.renderer.render()
