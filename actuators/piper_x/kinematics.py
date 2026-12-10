"""PiPER-X 运动学、关节惯量与 200 Hz 频率分离内环的批量 torch 移植（控制器用 float64）

运动链与标称对角关节惯量对应 piper_x_mujoco.dynamics；decoupled_command 对应真机定型包
piper_x_mujoco/controller.py 的 _update_inner_loop。特征分解改用可被 CUDA Graph 捕获的 Jacobi 内核。
"""
# pyright: reportInvalidTypeForm=false, reportIndexIssue=false, reportOperatorIssue=false, reportArgumentType=false

import numpy as np
import torch
import warp as wp

from ..admittance import (
    ADMITTANCE_ACCEL_FF_GAIN,
    HF_CUTOFF_OMEGA,
    matrix_quat,
    quat_matrix,
    rotation_log,
)
from ..warp_ops import launch, symmetric_eig
from .model import NOMINAL_Q
from .piper_x_mujoco import dynamics as reference

__all__ = ["HF_CUTOFF_OMEGA", "LINK6_TOOL", "PiperKinematics", "ToolFrame", "matrix_quat", "quat_matrix", "rotation_log"]

# 连杆 6 系到工具系 T 的旋转（X_T = -X_l6, Y_T = Y_l6, Z_T = -Z_l6）；尖端在连杆 6 系 (0, 0, L)
LINK6_TOOL = np.diag([-1.0, 1.0, -1.0])
# 真机新版内环：电机高通阻尼截止 22 rad/s、ζ 0.7、10 ms 延迟补偿；任务空间阻尼 ζ 0.85，模态速率上限 22 /s
HF_ZETA, HF_DELAY_COMP_S = 0.70, 0.010
TASK_DAMPING_ZETA, TASK_MAX_RATE = 0.85, 22.0
DLS_DAMPING = 1e-4
JOINT_TORQUE_LIMITS = 8.0 * np.array([4.0, 2.5, 4.0, 1.2, 0.8, 1.0]) * np.array(
    [1.0, 1.0, 1.0, 1.0723, 1.016565, 0.813252])


class PiperKinematics:
    """标称运动链（无夹爪 URDF + 驱动内置末端整体质量）上的批量正运动学、雅可比、关节惯量与控制律"""

    def __init__(self, device: str, dtype: torch.dtype = torch.float64):
        chain = reference._arm_chain()
        self.dtype = dtype
        f64 = {"dtype": dtype, "device": device}
        self.joint_xyz = torch.tensor(chain.joint_xyz, **f64)
        self.joint_rot = torch.tensor(chain.joint_rot, **f64)
        self.masses = torch.tensor(np.append(chain.link_mass, reference.TERMINAL_MASS_KG), **f64)
        self.coms = torch.tensor(np.vstack((chain.link_com, reference.TERMINAL_COM_M)), **f64)
        self.inertias = torch.tensor(np.concatenate((chain.link_inertia, reference.TERMINAL_INERTIA[None])), **f64)
        self.kd_floor = 2 * torch.tensor(reference.MIT_KD_LSB, **f64)
        self.carrier_kp = (torch.tensor(reference.CARTESIAN_CARRIER_LSB_MULT, **f64)
                           * torch.tensor(reference.MIT_KP_LSB, **f64))
        self.tip_kp = torch.tensor(reference.CARTESIAN_TIP_KP, **f64)
        self.link6_tool = torch.tensor(LINK6_TOOL, **f64)
        self.torque_limit = torch.tensor(JOINT_TORQUE_LIMITS, **f64)
        self.eye = torch.eye(6, **f64)
        # 关节 j 的惯量计入其下游连杆 k >= j（k = 6 为末端整体）
        self.downstream = (torch.arange(7)[None, :] >= torch.arange(6)[:, None]).to(**f64)
        self.inserted = torch.tensor(NOMINAL_Q, **f64)

    def chain(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """关节角 (n, 6) → 基座系中各关节原点 (n, 6, 3) 与连杆系旋转 (n, 6, 3, 3)"""
        q = q.to(self.dtype)
        cos, sin = q.cos(), q.sin()
        zero, one = torch.zeros_like(cos), torch.ones_like(cos)
        spin = torch.stack((torch.stack((cos, -sin, zero), -1), torch.stack((sin, cos, zero), -1),
                            torch.stack((zero, zero, one), -1)), -2)
        position = torch.zeros(q.shape[0], 3, dtype=q.dtype, device=q.device)
        rotation = self.eye[:3, :3].expand(q.shape[0], 3, 3)
        origins, rotations = [], []
        for i in range(6):
            position = position + rotation @ self.joint_xyz[i]
            rotation = rotation @ self.joint_rot[i] @ spin[:, i]
            origins.append(position)
            rotations.append(rotation)
        return torch.stack(origins, 1), torch.stack(rotations, 1)

    @staticmethod
    def point(origins: torch.Tensor, rotations: torch.Tensor, link6_point: torch.Tensor) -> torch.Tensor:
        return origins[:, 5] + (rotations[:, 5] @ link6_point.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def jacobian(origins: torch.Tensor, rotations: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
        """点 point 处的几何雅可比 [J_v; J_w] (n, 6, 6)"""
        axes = rotations[..., :, 2]
        linear = torch.linalg.cross(axes, point.unsqueeze(1) - origins)
        return torch.cat((linear, axes), -1).transpose(-1, -2)

    def joint_mass_matrix(self, origins: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
        """标称 6×6 关节质量矩阵 M(q)（含驱动内置的末端整体：力传感器 + 夹爪，不含插头）"""
        frames = torch.cat((rotations, rotations[:, 5:]), 1)
        centers = torch.cat((origins, origins[:, 5:]), 1) + (frames @ self.coms.unsqueeze(-1)).squeeze(-1)
        axes = rotations[..., :, 2]
        lever = centers.unsqueeze(1) - origins.unsqueeze(2)
        mask = self.downstream.unsqueeze(-1)
        velocity = torch.linalg.cross(axes.unsqueeze(2).expand_as(lever), lever) * mask
        local = torch.einsum("nkab,nja->njkb", frames, axes) * mask
        return (torch.einsum("k,nika,njka->nij", self.masses, velocity, velocity)
                + torch.einsum("nika,kab,njkb->nij", local, self.inertias, local))

    def joint_inertias(self, origins: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
        """标称各关节对角惯量 M_ii(q)（含驱动内置的末端整体：力传感器 + 夹爪，不含插头）"""
        return self.joint_mass_matrix(origins, rotations).diagonal(dim1=-2, dim2=-1)

    def motor_damping(self, jacobian: torch.Tensor, mass: torch.Tensor, kp: torch.Tensor) -> torch.Tensor:
        """电机 ESC 高通关节阻尼：M^-1/2 K_q M^-1/2 各模态 r(ω) = ω²/(ω²+ω_c²)·(2ζω + τ_d ω²)"""
        root = mass.sqrt()
        k_q = jacobian.transpose(-1, -2) @ (kp.unsqueeze(-1) * jacobian)
        values, vectors = symmetric_eig(k_q / (root.unsqueeze(-1) * root.unsqueeze(-2)))
        w2 = values.clamp_min(0)
        rate = w2 / (w2 + HF_CUTOFF_OMEGA ** 2) * (2 * HF_ZETA * w2.sqrt() + HF_DELAY_COMP_S * w2)
        kd = mass * (vectors.square() * rate.unsqueeze(-2)).sum(-1)
        return torch.maximum(self.kd_floor, kd).clamp(0, 100)

    def task_inertia(self, origins: torch.Tensor, rotations: torch.Tensor, p_tip: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """尖端雅可比、标称完整质量矩阵 M(q) 与对角惯量 m、可动度 A = J diag(1/m) Jᵀ 与平移/转动等效惯量

        内环任务阻尼、惯量加速度前馈与导纳速度前馈截止频率共用"""
        jacobian = self.jacobian(origins, rotations, p_tip)
        mass_matrix = self.joint_mass_matrix(origins, rotations)
        mass = mass_matrix.diagonal(dim1=-2, dim2=-1).clamp_min(1e-6)
        mobility = (jacobian / mass.unsqueeze(-2)) @ jacobian.transpose(-1, -2)
        trace_v = mobility[:, :3, :3].diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)
        trace_w = mobility[:, 3:, 3:].diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)
        m_eff = torch.where(trace_v > 1e-6, (3 / trace_v.clamp_min(1e-6)).clamp(0.4, 8.0), 1.5)
        i_eff = torch.where(trace_w > 1e-6, (3 / trace_w.clamp_min(1e-6)).clamp(0.005, 0.5), 0.03)
        return jacobian, mass_matrix, mass, mobility, m_eff, i_eff

    def decoupled_command(self, q: torch.Tensor, dq: torch.Tensor, inertia: tuple[torch.Tensor, ...],
                          p_tip: torch.Tensor, r_tip: torch.Tensor, target_p: torch.Tensor, target_r: torch.Tensor,
                          kp: torch.Tensor, feedforward: torch.Tensor | None = None,
                          accel_ff: torch.Tensor | None = None,
                          accel_ff_gain: float = ADMITTANCE_ACCEL_FF_GAIN) -> tuple[torch.Tensor, ...]:
        """真机新版 200 Hz 内环：电机高通阻尼（跟踪 J⁺ v_ff）+ 平移/转动 3×3 解耦任务阻尼
        + 部分完整质量矩阵惯量加速度前馈 + 关节力矩限幅 + 载波折合

        inertia 为 task_inertia 的输出；返回 (carrier_target, residual_torque, joint_kd, carrier_vel, spring_force)"""
        jacobian, mass_matrix, mass, mobility, m_eff, i_eff = inertia
        joint_kd = self.motor_damping(jacobian, mass, kp)
        task_d = 2 * TASK_DAMPING_ZETA * torch.cat(((m_eff * kp[..., :3]).sqrt(), (i_eff * kp[..., 3:]).sqrt()), -1)
        # 两个 3×3 块嵌入块对角 6×6 一起分解；速率超上限的模态按 cap/λ 缩小阻尼（矩阵函数与特征向量选取无关）
        block = torch.zeros_like(mobility)
        block[:, :3, :3] = mobility[:, :3, :3]
        block[:, 3:, 3:] = mobility[:, 3:, 3:]
        s = task_d.sqrt()
        values, vectors = symmetric_eig(s.unsqueeze(-1) * block * s.unsqueeze(-2))
        scale = torch.where(values > TASK_MAX_RATE, TASK_MAX_RATE / values.clamp_min(1e-12), 1.)
        twist = (jacobian @ dq.unsqueeze(-1)).squeeze(-1)
        if feedforward is not None:
            twist = twist - feedforward
        modal = (vectors.transpose(-1, -2) @ (s * twist).unsqueeze(-1)).squeeze(-1)
        damping = s * (vectors @ (scale * modal).unsqueeze(-1)).squeeze(-1)
        spring = kp * torch.cat((target_p - p_tip, rotation_log(target_r @ r_tip.transpose(-1, -2))), -1)
        torque = (jacobian.transpose(-1, -2) @ (spring - damping).unsqueeze(-1)).squeeze(-1)
        if feedforward is not None:
            # 阻尼最小二乘 J⁺ = Jᵀ(JJᵀ + λ²I)⁻¹：导纳参考关节速度与部分惯量加速度前馈共用
            jjt = jacobian @ jacobian.transpose(-1, -2) + DLS_DAMPING * self.eye
            if accel_ff is not None and accel_ff_gain > 0:
                rhs = torch.stack((feedforward, accel_ff), -1)
                sol, _ = torch.linalg.solve_ex(jjt, rhs)
                mapped = jacobian.transpose(-1, -2) @ sol
                carrier_vel, ddq_ref = mapped[..., 0], mapped[..., 1]
                torque = torque + accel_ff_gain * (mass_matrix @ ddq_ref.unsqueeze(-1)).squeeze(-1)
            else:
                sol, _ = torch.linalg.solve_ex(jjt, feedforward.unsqueeze(-1))
                carrier_vel = (jacobian.transpose(-1, -2) @ sol).squeeze(-1)
        else:
            carrier_vel = torch.zeros_like(q)
        torque = torch.maximum(torch.minimum(torque, self.torque_limit), -self.torque_limit)
        fold = (torque / self.carrier_kp).clamp(-0.8, 0.8)
        return q + fold, torque - self.carrier_kp * fold, joint_kd, carrier_vel, spring[:, :3]

    def inverse(self, target_p: torch.Tensor, target_r: torch.Tensor, tip: torch.Tensor,
                iterations: int = 12, start: torch.Tensor | None = None) -> torch.Tensor:
        """高斯-牛顿逆运动学（固定迭代次数，无主机同步），默认从名义插入位姿出发"""
        q = self.inserted.expand(target_p.shape[0], 6) if start is None else start.to(self.dtype)
        for _ in range(iterations):
            origins, rotations = self.chain(q)
            p_tip = self.point(origins, rotations, tip)
            error = torch.cat((target_p - p_tip, rotation_log(
                target_r @ (rotations[:, 5] @ self.link6_tool).transpose(-1, -2))), -1)
            step, _ = torch.linalg.solve_ex(self.jacobian(origins, rotations, p_tip), error)
            q = q + step
        return q


@wp.kernel
def _tool_frame(qpos: wp.array2d(dtype=wp.float32), qvel: wp.array2d(dtype=wp.float32),
                qacc: wp.array2d(dtype=wp.float32), joint_xyz: wp.array(dtype=wp.vec3),
                joint_rot: wp.array(dtype=wp.mat33), point: wp.array(dtype=wp.vec3),
                base_p: wp.array(dtype=wp.vec3), base_r: wp.array(dtype=wp.mat33), link6_tool: wp.mat33,
                position: wp.array(dtype=wp.vec3), quat: wp.array(dtype=wp.vec4),
                rotation: wp.array(dtype=wp.mat33), jacobian: wp.array3d(dtype=wp.float32),
                velocity: wp.array2d(dtype=wp.float32), acceleration: wp.array2d(dtype=wp.float32)):
    i = wp.tid()
    base = base_r[i]
    p = wp.vec3(0.0, 0.0, 0.0)
    r = wp.identity(n=3, dtype=wp.float32)
    for j in range(6):
        p = p + r @ joint_xyz[j]
        c = wp.cos(qpos[i, j])
        s = wp.sin(qpos[i, j])
        r = r @ joint_rot[j] @ wp.mat33(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
    tool = base_p[i] + base @ (p + r @ point[i])
    frame = base @ r @ link6_tool
    position[i] = tool
    rotation[i] = frame
    # Warp 四元数为 (x, y, z, w)；与 transforms.canonical_quat 相同，首个非零分量取正
    q = wp.normalize(wp.quat_from_matrix(frame))
    sign = float(1.0)  # noqa: UP018  Warp 内核中分支内重新赋值的变量须显式构造
    if wp.abs(q[3]) > 1e-8:
        sign = wp.sign(q[3])
    elif wp.abs(q[0]) > 1e-8:
        sign = wp.sign(q[0])
    elif wp.abs(q[1]) > 1e-8:
        sign = wp.sign(q[1])
    elif wp.abs(q[2]) > 1e-8:
        sign = wp.sign(q[2])
    quat[i] = wp.vec4(q[3], q[0], q[1], q[2]) * sign
    # 正向递推（世界系）：ω、α 与关节原点线加速度，含 J̇q̇ 项
    linear_v = wp.vec3(0.0, 0.0, 0.0)
    omega = wp.vec3(0.0, 0.0, 0.0)
    alpha = wp.vec3(0.0, 0.0, 0.0)
    origin_a = wp.vec3(0.0, 0.0, 0.0)
    previous = base_p[i]
    p = wp.vec3(0.0, 0.0, 0.0)
    r = wp.identity(n=3, dtype=wp.float32)
    for j in range(6):
        p = p + r @ joint_xyz[j]
        c = wp.cos(qpos[i, j])
        s = wp.sin(qpos[i, j])
        r = r @ joint_rot[j] @ wp.mat33(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
        origin = base_p[i] + base @ p
        axis = base @ wp.vec3(r[0, 2], r[1, 2], r[2, 2])
        linear = wp.cross(axis, tool - origin)
        for k in range(3):
            jacobian[i, k, j] = linear[k]
            jacobian[i, k + 3, j] = axis[k]
        linear_v += linear * qvel[i, j]
        lever = origin - previous
        origin_a = origin_a + wp.cross(alpha, lever) + wp.cross(omega, wp.cross(omega, lever))
        alpha = alpha + axis * qacc[i, j] + wp.cross(omega, axis * qvel[i, j])
        omega = omega + axis * qvel[i, j]
        previous = origin
    lever = tool - previous
    linear_a = origin_a + wp.cross(alpha, lever) + wp.cross(omega, wp.cross(omega, lever))
    for k in range(3):
        velocity[i, k] = linear_v[k]
        velocity[i, k + 3] = omega[k]
        acceleration[i, k] = linear_a[k]
        acceleration[i, k + 3] = alpha[k]


class ToolFrame:
    """孔系中工具刚体原点的位姿、几何雅可比、旋量速度与加速度（J·q̈ + J̇·q̇）：单个 float32 Warp 内核，每个物理子步多次调用"""

    def __init__(self, device: str):
        chain = reference._arm_chain()
        self.joint_xyz = torch.tensor(chain.joint_xyz, dtype=torch.float32, device=device)
        self.joint_rot = torch.tensor(chain.joint_rot, dtype=torch.float32, device=device)
        self.link6_tool = wp.mat33(*LINK6_TOOL.flatten().tolist())

    def __call__(self, qpos: torch.Tensor, qvel: torch.Tensor, qacc: torch.Tensor, point: torch.Tensor,
                 base_p: torch.Tensor, base_r: torch.Tensor) -> tuple[torch.Tensor, ...]:
        n, device = qpos.shape[0], qpos.device
        outputs = (torch.empty(n, 3, device=device), torch.empty(n, 4, device=device),
                   torch.empty(n, 3, 3, device=device), torch.empty(n, 6, 6, device=device),
                   torch.empty(n, 6, device=device), torch.empty(n, 6, device=device))
        position, quat, rotation, jacobian, velocity, acceleration = outputs
        launch(_tool_frame, n, [
            wp.from_torch(qpos), wp.from_torch(qvel), wp.from_torch(qacc),
            wp.from_torch(self.joint_xyz, dtype=wp.vec3), wp.from_torch(self.joint_rot, dtype=wp.mat33),
            wp.from_torch(point, dtype=wp.vec3), wp.from_torch(base_p, dtype=wp.vec3),
            wp.from_torch(base_r, dtype=wp.mat33), self.link6_tool], [
            wp.from_torch(position, dtype=wp.vec3), wp.from_torch(quat, dtype=wp.vec4),
            wp.from_torch(rotation, dtype=wp.mat33), wp.from_torch(jacobian), wp.from_torch(velocity),
            wp.from_torch(acceleration)], device)
        return outputs
