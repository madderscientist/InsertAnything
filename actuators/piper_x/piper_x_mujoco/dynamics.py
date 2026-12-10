"""Pure-NumPy PiPER-X kinematics, dynamics, and 200 Hz Cartesian MIT controller.

Zero ROS 2 / C++ dependencies; numerically matches piper_x_driver (C++) and insert.policy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

# Hardware CAN quantization LSBs (PiPER-X V189 MIT protocol)
MIT_KP_LSB = np.array([
    24.75 * 500.0 / 4095.0,
    24.75 * 500.0 / 4095.0,
    28.41 * 500.0 / 4095.0,
    2.10 * 500.0 / 4095.0,
    1.36 * 500.0 / 4095.0,
    1.0 * 500.0 / 4095.0,
], dtype=np.float64)

MIT_KD_LSB = np.array([
    24.75 * 10.0 / 4095.0,
    24.75 * 10.0 / 4095.0,
    28.41 * 10.0 / 4095.0,
    2.10 * 10.0 / 4095.0,
    1.36 * 10.0 / 4095.0,
    1.0 * 10.0 / 4095.0,
], dtype=np.float64)

# URDF physical joint limits (rad)
JOINT_LOWER = np.array([
    -2.6179938779914944, 0.0, -2.9670597283903604,
    -1.5533430342749532, -1.5533430342749532, -2.9670597283903604,
], dtype=np.float64)
JOINT_UPPER = np.array([
    2.6179938779914944, 3.141592653589793, 0.0,
    1.5533430342749532, 1.5533430342749532, 2.9670597283903604,
], dtype=np.float64)

POLICY_PERIOD_S = 0.02
WRENCH_FILTER_TAU_S = 0.015
DEFAULT_TIP_OFFSET_M: tuple[float, float, float] = (0.0, 0.0, 0.22)
# PX6D-75A load reference plane along +Z_link6/+Z_gripper: 7.5 mm arm flange + 24.0 mm sensor (manual §3.1,
# real-robot package piper_x_mujoco 2026-12)
PAXINI_SENSOR_OFFSET_M: tuple[float, float, float] = (0.0, 0.0, 0.0315)

# Decoupled tip-space Cartesian MIT stiffness & complementary modal damping parameters
CARTESIAN_TIP_KP: tuple[float, ...] = (650.0, 650.0, 650.0, 4.8, 4.8, 4.8)
CARTESIAN_CARRIER_LSB_MULT: tuple[int, ...] = (2, 2, 2, 6, 6, 6)
CARTESIAN_TARGET_MODAL_ZETA = 0.75
CARTESIAN_DELAY_COMP_S = 0.008
CARTESIAN_MAX_CAN_RATE = 55.0
CARTESIAN_MODAL_ZETA = 0.44

# Nominal combined terminal body for gripper_with_wrench in driver original link6 frame
# (matches piper_x_driver/config/effectors.yaml -> gripper_with_wrench)
TERMINAL_MASS_KG = 0.6855045871929664
TERMINAL_COM_M = np.array(
    [-5.705747031983824e-07, -0.00022961675774851864, 0.05371977993793518], dtype=np.float64,
)
TERMINAL_INERTIA = np.array([
    [0.0008096560672438821, -3.580522526090361e-07, -9.488250219416789e-08],
    [-3.5805225260903445e-07, 0.0009992348849083908, 2.4990934530161087e-06],
    [-9.488250219416789e-08, 2.499093453016106e-06, 0.000517911882478633],
], dtype=np.float64)
TERMINAL_MAX_JOINT_INERTIA = np.array(
    [0.972, 0.973, 0.273, 0.0291, 0.014274, 0.000872], dtype=np.float64,
)

_R_LINK6_TO_T = np.diag([-1.0, 1.0, -1.0])
_Q_T_FROM_GRIPPER = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
_EYE6 = np.eye(6, dtype=np.float64)


def _export_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _euler_xyz_mat(rpy: Sequence[float]) -> np.ndarray:
    cx, sx = math.cos(rpy[0]), math.sin(rpy[0])
    cy, sy = math.cos(rpy[1]), math.sin(rpy[1])
    cz, sz = math.cos(rpy[2]), math.sin(rpy[2])
    return np.array([
        [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
        [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
        [-sy, cy * sx, cx * cy],
    ], dtype=np.float64)


@dataclass(frozen=True)
class _ArmChain:
    joint_xyz: np.ndarray      # (6, 3)
    joint_rot: np.ndarray      # (6, 3, 3)
    link_mass: np.ndarray      # (6,)
    link_com: np.ndarray       # (6, 3)
    link_inertia: np.ndarray   # (6, 3, 3)


_CHAIN_CACHE: _ArmChain | None = None


def _arm_chain() -> _ArmChain:
    global _CHAIN_CACHE
    if _CHAIN_CACHE is not None:
        return _CHAIN_CACHE
    urdf_path = _export_root() / 'urdf' / 'piper_no_gripper_description.urdf'
    root = ET.parse(urdf_path).getroot()
    links = {el.attrib['name']: el for el in root.findall('link')}
    joints = {el.attrib['name']: el for el in root.findall('joint')}

    j_xyz = np.zeros((6, 3), dtype=np.float64)
    j_rot = np.zeros((6, 3, 3), dtype=np.float64)
    l_mass = np.zeros(6, dtype=np.float64)
    l_com = np.zeros((6, 3), dtype=np.float64)
    l_iner = np.zeros((6, 3, 3), dtype=np.float64)

    for i in range(6):
        j_el = joints[f'joint{i + 1}']
        l_el = links[f'link{i + 1}']
        orig = j_el.find('origin')
        j_xyz[i] = [float(v) for v in orig.attrib.get('xyz', '0 0 0').split()] if orig is not None else 0.0
        rpy = [float(v) for v in orig.attrib.get('rpy', '0 0 0').split()] if orig is not None else [0.0, 0.0, 0.0]
        j_rot[i] = _euler_xyz_mat(rpy)

        iner = l_el.find('inertial')
        assert iner is not None
        i_orig = iner.find('origin')
        l_com[i] = [float(v) for v in i_orig.attrib.get('xyz', '0 0 0').split()] if i_orig is not None else 0.0
        mass_el = iner.find('mass')
        inertia_el = iner.find('inertia')
        assert mass_el is not None and inertia_el is not None
        l_mass[i] = float(mass_el.attrib['value'])
        im = inertia_el.attrib
        ixx, ixy, ixz = float(im['ixx']), float(im['ixy']), float(im['ixz'])
        iyy, iyz, izz = float(im['iyy']), float(im['iyz']), float(im['izz'])
        l_iner[i] = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]

    _CHAIN_CACHE = _ArmChain(j_xyz, j_rot, l_mass, l_com, l_iner)
    return _CHAIN_CACHE


def canonical_quat(q: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('Invalid or zero-norm quaternion')
    unit = arr / norm
    for comp in unit:
        if abs(float(comp)) > 1e-8:
            return -unit if comp < 0.0 else unit
    return unit


def quat_inv(q: Sequence[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_mul(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.asarray(a, dtype=np.float64).reshape(4)
    bw, bx, by, bz = np.asarray(b, dtype=np.float64).reshape(4)
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def rotate(q: Sequence[float] | np.ndarray, v: Sequence[float] | np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=np.float64).reshape(4)
    v_arr = np.asarray(v, dtype=np.float64).reshape(3)
    qv = q_arr[1:4]
    uv = np.cross(qv, v_arr)
    return v_arr + 2.0 * (q_arr[0] * uv + np.cross(qv, uv))


def rotvec_quat(v: Sequence[float] | np.ndarray) -> np.ndarray:
    v_arr = np.asarray(v, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(v_arr))
    scale = 0.5 * float(np.sinc(angle / (2.0 * math.pi)))
    return np.array([math.cos(0.5 * angle), *(v_arr * scale)], dtype=np.float64)


def quat_rotvec(q: Sequence[float] | np.ndarray) -> np.ndarray:
    q_can = canonical_quat(q)
    if q_can[0] < 0.0:
        q_can = -q_can
    qv = q_can[1:4]
    sine = float(np.linalg.norm(qv))
    angle = 2.0 * math.atan2(sine, float(q_can[0]))
    return qv * (angle / max(sine, 1e-12) if sine > 1e-7 else 2.0)


def quat_to_mat(q: Sequence[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = canonical_quat(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def mat_to_quat(rot: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(rot, dtype=np.float64).reshape(3, 3))
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] = -u[:, -1]
        r = u @ vt
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = (0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s)
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = ((r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s)
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = ((r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = ((r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s)
    return canonical_quat(q)


def _fast_fk(q: Sequence[float] | np.ndarray, tool_offset_link6: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    chain = _arm_chain()
    q_arr = np.asarray(q, dtype=np.float64).reshape(6)
    origins = np.zeros((6, 3), dtype=np.float64)
    axes = np.zeros((6, 3), dtype=np.float64)
    centers = np.zeros((7, 3), dtype=np.float64)
    rots = np.zeros((7, 3, 3), dtype=np.float64)

    p = np.zeros(3, dtype=np.float64)
    r = np.eye(3, dtype=np.float64)
    for i in range(6):
        p = p + r @ chain.joint_xyz[i]
        r_j = r @ chain.joint_rot[i]
        cq, sq = math.cos(float(q_arr[i])), math.sin(float(q_arr[i]))
        rz = np.array([[cq, -sq, 0.0], [sq, cq, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        r = r_j @ rz
        origins[i] = p
        axes[i] = r[:, 2]
        rots[i] = r
        centers[i] = p + r @ chain.link_com[i]

    off = np.asarray(tool_offset_link6, dtype=np.float64).reshape(3)
    rots[6] = r
    centers[6] = p + r @ off
    return origins, axes, centers, rots


def forward_kinematics(
    q: Sequence[float] | np.ndarray,
    tool_offset_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """4x4 T_{base_link, tool} for 6 joint angles (tool_offset_m in original link6 frame)."""
    _, _, centers, rots = _fast_fk(q, tool_offset_m)
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rots[5]
    t[:3, 3] = centers[6]
    return t


def link6_rotation_in_base(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """3x3 R_{base_link, link6} (also equals R_{base_link, wrench_sensor})."""
    _, _, _, rots = _fast_fk(q, (0.0, 0.0, 0.0))
    return rots[5].copy()


def _gripper_offset_to_link6(offset_gripper: Sequence[float]) -> tuple[float, float, float]:
    gx, gy, gz = (float(offset_gripper[0]), float(offset_gripper[1]), float(offset_gripper[2]))
    return (-gx, -gy, gz)


def forward_tip_pose(
    q: Sequence[float] | np.ndarray,
    tip_offset_m: Sequence[float] = DEFAULT_TIP_OFFSET_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (p_BT, q_BT_wxyz) where tip_offset_m is in gripper frame (+X left, +Y up, +Z forward)."""
    t = forward_kinematics(q, _gripper_offset_to_link6(tip_offset_m))
    return t[:3, 3].copy(), mat_to_quat(t[:3, :3] @ _R_LINK6_TO_T)


def geometric_jacobian(
    q: Sequence[float] | np.ndarray,
    tool_offset_m: Sequence[float] = (0.0, 0.0, 0.0),
    frame: str = 'base_link',
) -> np.ndarray:
    """6x6 geometric Jacobian [J_v; J_w] at link6 + tool_offset_m (expressed in base_link or gripper)."""
    if frame not in ('base_link', 'gripper'):
        raise ValueError("frame must be 'base_link' or 'gripper'")
    origins, axes, centers, rots = _fast_fk(q, tool_offset_m)
    tip = centers[6]
    j_mat = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        z_i = axes[i]
        r_i = tip - origins[i]
        j_mat[:3, i] = np.cross(z_i, r_i)
        j_mat[3:, i] = z_i
    if frame == 'gripper':
        r_l6_to_grip = np.diag([-1.0, -1.0, 1.0])
        r_gb = r_l6_to_grip @ rots[5].T
        j_mat[:3, :] = r_gb @ j_mat[:3, :]
        j_mat[3:, :] = r_gb @ j_mat[3:, :]
    return j_mat


def joint_inertias(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Diagonal joint-space rigid-body inertias M_ii(q) [kg*m^2] for PiPER-X + gripper_with_wrench."""
    chain = _arm_chain()
    origins, axes, centers, rots = _fast_fk(q, TERMINAL_COM_M)
    masses = np.concatenate([chain.link_mass, [TERMINAL_MASS_KG]])
    out = np.zeros(6, dtype=np.float64)
    for j in range(6):
        z_j = axes[j]
        o_j = origins[j]
        total = 0.0
        for k in range(j, 7):
            v = np.cross(z_j, centers[k] - o_j)
            local_axis = rots[k].T @ z_j
            tk = chain.link_inertia[k] if k < 6 else TERMINAL_INERTIA
            rot_part = float(local_axis @ (tk @ local_axis))
            total += float(masses[k]) * float(v @ v) + rot_part
        out[j] = total
    return out


def max_critical_kd(kp: Sequence[float] | np.ndarray) -> np.ndarray:
    """Worst-case pose diagonal critical damping sqrt(2 * M_ii_max * kp_i) rounded to 0.01."""
    kp_arr = np.maximum(0.0, np.asarray(kp, dtype=np.float64).reshape(6))
    return np.round(np.sqrt(2.0 * TERMINAL_MAX_JOINT_INERTIA * kp_arr), 2)


def resolve_cartesian_damping(
    q: Sequence[float] | np.ndarray,
    cartesian_kp: Sequence[float] | np.ndarray = CARTESIAN_TIP_KP,
    *,
    tip_offset_m: Sequence[float] = DEFAULT_TIP_OFFSET_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive 200 Hz complementary modal damping matrix (6x6) and 20 kHz motor joint_kd (6,).

    Identical to piper_x_driver Controller::compute_cartesian_mit and insert.policy.resolve_cartesian_damping.
    """
    kp_arr = np.asarray(cartesian_kp, dtype=np.float64).reshape(6)
    if np.max(kp_arr) <= 0.0:
        return np.zeros((6, 6), dtype=np.float64), np.zeros(6, dtype=np.float64)
    offset_link6 = _gripper_offset_to_link6(tip_offset_m)
    j_b = geometric_jacobian(q, tool_offset_m=offset_link6, frame='base_link')
    inertias = np.maximum(joint_inertias(q), 1e-6)
    sqrt_m = np.sqrt(inertias)
    inv_sqrt_m = 1.0 / sqrt_m

    reg = 1e-4
    k_q = j_b.T @ (kp_arr[:, None] * j_b)
    c_diag = np.diag(np.linalg.inv(k_q + reg * _EYE6))
    k_schur = np.where(c_diag > 1e-9, np.maximum(0.0, (1.0 / c_diag) - reg), 0.0)
    kd_schur = max_critical_kd(k_schur)

    eigvals, eigvecs = np.linalg.eigh((inv_sqrt_m[:, None] * k_q) * inv_sqrt_m[None, :])
    omega = np.sqrt(np.maximum(eigvals, 0.0))
    sqrt_a_diag = np.sum((eigvecs ** 2) * omega[None, :], axis=1)
    kd_modal = 2.0 * CARTESIAN_MODAL_ZETA * inertias * sqrt_a_diag
    joint_kd = np.clip(np.maximum(2.0 * MIT_KD_LSB, np.maximum(kd_schur, kd_modal)), 0.0, 100.0)

    r_foc = np.sum((eigvecs ** 2) * (joint_kd / inertias)[:, None], axis=0)
    r_target = 2.0 * CARTESIAN_TARGET_MODAL_ZETA * omega + CARTESIAN_DELAY_COMP_S * (omega ** 2)
    r_can = np.clip(r_target - r_foc, 0.0, CARTESIAN_MAX_CAN_RATE)
    scaled_v = sqrt_m[:, None] * eigvecs
    can_kd = (scaled_v * r_can[None, :]) @ scaled_v.T
    return can_kd, joint_kd


def compute_cartesian_mit_command(
    q_meas: Sequence[float] | np.ndarray,
    dq_meas: Sequence[float] | np.ndarray,
    p_target_b: Sequence[float] | np.ndarray,
    q_target_bt: Sequence[float] | np.ndarray,
    *,
    cartesian_kp: Sequence[float] | np.ndarray = CARTESIAN_TIP_KP,
    tip_offset_m: Sequence[float] = DEFAULT_TIP_OFFSET_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute one 200 Hz Cartesian MIT cycle outputs: (kp_foc, q_foc, tau_residual, joint_kd).

    At motor FOC rate (e.g. 1 kHz sim / 20 kHz hardware), apply:
        tau = g_vec + kp_foc * (q_foc - q_true) + tau_residual - joint_kd * dq_true
    """
    q_m = np.asarray(q_meas, dtype=np.float64).reshape(6)
    dq_m = np.asarray(dq_meas, dtype=np.float64).reshape(6)
    kp_arr = np.asarray(cartesian_kp, dtype=np.float64).reshape(6)
    if np.max(kp_arr) <= 0.0:
        z = np.zeros(6, dtype=np.float64)
        return z, q_m.copy(), z.copy(), z.copy()

    offset_link6 = _gripper_offset_to_link6(tip_offset_m)
    p_bt, q_bt = forward_tip_pose(q_m, tip_offset_m=tip_offset_m)
    j_b = geometric_jacobian(q_m, tool_offset_m=offset_link6, frame='base_link')
    e_p = np.asarray(p_target_b, dtype=np.float64).reshape(3) - p_bt
    e_r = quat_rotvec(quat_mul(canonical_quat(q_target_bt), quat_inv(q_bt)))
    can_kd, joint_kd = resolve_cartesian_damping(q_m, kp_arr, tip_offset_m=tip_offset_m)
    tau_cart = j_b.T @ (kp_arr * np.concatenate([e_p, e_r])) - can_kd @ dq_m

    kp_foc = np.asarray(CARTESIAN_CARRIER_LSB_MULT, dtype=np.float64) * MIT_KP_LSB
    dq_fold = np.clip(tau_cart / kp_foc, -0.8, 0.8)
    q_foc = q_m + dq_fold
    tau_residual = tau_cart - kp_foc * dq_fold
    return kp_foc, q_foc, tau_residual, joint_kd


def transform_wrench(
    force: Sequence[float] | np.ndarray,
    moment: Sequence[float] | np.ndarray,
    q_target_source: Sequence[float] | np.ndarray,
    source_to_target_in_target: Sequence[float] | np.ndarray,
) -> np.ndarray:
    f = rotate(q_target_source, force)
    m = rotate(q_target_source, moment)
    return np.concatenate([f, m - np.cross(np.asarray(source_to_target_in_target, dtype=np.float64).reshape(3), f)])


class WrenchFilter:
    """First-order exponential LPF (tau = 15 ms) + rigid-body transport from PX6D-75A to tip frame T."""

    def __init__(
        self,
        tau: float = WRENCH_FILTER_TAU_S,
        sensor_offset_m: Sequence[float] = PAXINI_SENSOR_OFFSET_M,
    ) -> None:
        self.tau = float(tau)
        self.sensor_offset_m = tuple(float(v) for v in sensor_offset_m)
        self.filtered_s = np.zeros(6, dtype=np.float64)
        self.bias_s = np.zeros(6, dtype=np.float64)
        self.initialized = False

    def reset(self) -> None:
        self.filtered_s.fill(0.0)
        self.bias_s.fill(0.0)
        self.initialized = False

    def tare(self) -> np.ndarray:
        self.bias_s = self.filtered_s.copy()
        return self.bias_s.copy()

    def update(self, wrench_gripper: Sequence[float] | np.ndarray, dt: float) -> np.ndarray:
        raw = np.asarray(wrench_gripper, dtype=np.float64).reshape(6)
        if not self.initialized:
            self.filtered_s = raw.copy()
            self.initialized = True
        else:
            alpha = 1.0 - math.exp(-max(float(dt), 0.0) / self.tau)
            self.filtered_s = (1.0 - alpha) * self.filtered_s + alpha * raw
        return self.filtered_s.copy()

    def tip_wrench(self, tip_offset_m: Sequence[float] = DEFAULT_TIP_OFFSET_M) -> np.ndarray:
        w = self.filtered_s - self.bias_s
        ox, oy, oz = (float(tip_offset_m[0]), float(tip_offset_m[1]), float(tip_offset_m[2]))
        sx, sy, sz = self.sensor_offset_m
        # Sensor-to-tip displacement expressed in Tool frame T (+X_T=+X_g, +Y_T=-Y_g, +Z_T=-Z_g)
        r_s_to_t_in_t = np.array([ox - sx, -(oy - sy), -(oz - sz)], dtype=np.float64)
        return transform_wrench(w[:3], w[3:6], _Q_T_FROM_GRIPPER, r_s_to_t_in_t)
