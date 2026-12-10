"""把厂商 PiPER-X + PX6D-75A + 夹爪模型嫁接进插孔场景：工具刚体（插头碰撞体）固定在尖端坐标系 T 上"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .piper_x_mujoco import dynamics as reference
from .piper_x_mujoco.mjcf import ArmModelConfig, build_piper_wrench_mjcf

# 尖端坐标系 tool_tip_mount 在 gripper_base 中的位置为 (0, 0, L - GRIPPER_TIP_BASE_M)
GRIPPER_TIP_BASE_M = 0.0403
REFERENCE_TIP_M = reference.DEFAULT_TIP_OFFSET_M[2]
# 夹爪手指开合关节（工具已夹紧）与指尖碰撞不建模
FINGER_JOINTS = ("joint7", "joint8")
# 名义插入位姿：基座竖直、底面高于孔面 0.20 m、与孔水平距离 0.30 m，孔系 x 轴为基座 y 轴（尖端 0.22 m 逆解）。
# 厂商默认插入姿态的 J4 距限位仅 0.29 rad，臂平面内倾斜 16° 即越限；此处 J2–J4 在工作空间内保有 ≥ 0.38 rad
NOMINAL_Q = (0.0, 2.01153742233324, -0.829876749308047, 0.476227653769703, 0.0, 0.0)


def nominal_base_pose(tip_m: float = REFERENCE_TIP_M) -> tuple[np.ndarray, np.ndarray]:
    """基座在孔系中的位姿：名义插入位姿 NOMINAL_Q 下尖端坐标系 T 与孔系原点重合且轴向对齐"""
    p_bt, q_bt = reference.forward_tip_pose(NOMINAL_Q, (0.0, 0.0, tip_m))
    rotation = reference.quat_to_mat(q_bt).T
    return -rotation @ p_bt, reference.mat_to_quat(rotation)


def arm_element() -> ET.Element:
    """厂商模型的 base_link 子树：去掉可视网格、手指关节、关节限位与执行器/传感器（力矩由控制器直接施加）"""
    root = ET.fromstring(build_piper_wrench_mjcf(ArmModelConfig(tip_offset_m=(0.0, 0.0, REFERENCE_TIP_M))))
    base = root.find("worldbody/body[@name='base_link']")
    assert base is not None
    for body in base.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
        for joint in body.findall("joint"):
            if joint.get("name") in FINGER_JOINTS:
                body.remove(joint)
            else:
                joint.set("limited", "false")
                joint.attrib.pop("range", None)
    position, quat = nominal_base_pose()
    base.set("pos", " ".join(f"{v:.12g}" for v in position))
    base.set("quat", " ".join(f"{v:.12g}" for v in quat))
    return base


def mount_arm(scale: float, payload_kg: float, length_m: float, radius_m: float):
    """geometry.model_xml 的挂载回调：整臂接入世界，工具刚体位于尖端 T 系上方 0.05·scale（与浮体约定一致）"""

    def mount(world: ET.Element) -> ET.Element:
        base = arm_element()
        world.append(base)
        tip = base.find(".//body[@name='tool_tip_mount']")
        assert tip is not None
        tool = ET.SubElement(tip, "body", name="tool", pos=f"0 0 {0.05 * scale}")
        com, inertia = payload_inertial(scale, payload_kg, length_m, radius_m)
        ET.SubElement(tool, "inertial", pos=f"0 0 {com}", mass=f"{payload_kg}",
                      diaginertia=" ".join(f"{v:.6g}" for v in inertia))
        return tool

    return mount


def payload_inertial(scale, mass, length, radius):
    """插头为底面在尖端、沿 +Z_T 向上的均匀实心圆柱：工具系质心 Z 与质心惯量对角（标量或张量）"""
    lateral = mass * (3 * radius**2 + length**2) / 12
    return length / 2 - 0.05 * scale, (lateral, lateral, mass * radius**2 / 2)


def downstream_body(model: mujoco.MjModel, tool_id: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """力传感器下游（wrench_sensor 子树，不含工具刚体）在参考尖端偏置下的质量、质心与质心惯量，
    及传感器测量点；均在工具刚体坐标系（原点在尖端上方 0.05·scale）中"""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sensor = model.body("wrench_sensor").id
    origin, frame = data.xpos[tool_id], data.xmat[tool_id].reshape(3, 3)
    members = [b for b in range(model.nbody) if b != tool_id and _descends(model, b, sensor)]
    masses = model.body_mass[members]
    mass = float(masses.sum())
    centers = (data.xipos[members] - origin) @ frame
    com = masses @ centers / mass
    inertia = np.zeros((3, 3))
    for body, center, m in zip(members, centers, masses):
        rotation = frame.T @ data.ximat[body].reshape(3, 3)
        offset = center - com
        inertia += (rotation @ np.diag(model.body_inertia[body]) @ rotation.T
                    + m * (offset @ offset * np.eye(3) - np.outer(offset, offset)))
    site = (data.site_xpos[model.site("paxini_ft_site").id] - origin) @ frame
    return mass, com, inertia, site


def _descends(model: mujoco.MjModel, body: int, ancestor: int) -> bool:
    while body > 0:
        if body == ancestor:
            return True
        body = int(model.body_parentid[body])
    return False


def joint_damping() -> tuple[float, ...]:
    return ArmModelConfig().joint_damping
