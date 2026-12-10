"""PiPER-X 200 Hz 控制律（piper_x_mujoco 2026-12-08 定型）：基座系尖端位姿目标 → 电机 MIT 指令

电机层每个物理步按真实状态执行 τ = kp·(q_target − q) + kd·(dq_ref − q̇) + residual（−kd·q̇ 写入
dof_damping 隐式积分，+kd·dq_ref 为 200 Hz 锁存前馈）。
DecoupledMIT 实现频率分离内环；admittance=True 时外环为标量各向同性导纳，力传感器读数经全隐式后向欧拉
驱动参考位姿，内环以 max(800, kp)/max(24, kp) 跟踪参考，任务阻尼作用于尖端速度减去二阶低通参考速度前馈，
并叠加电机参考速度 dq_ref = J⁺[v_ff; ω_ff] 与部分完整质量矩阵惯量加速度前馈 0.5·M(q)·J⁺[a_ff; α_ff]。
"""

import torch

from ..admittance import (
    ADMITTANCE_INERTIA_KGM2,
    ADMITTANCE_MASS_KG,
    AdmittanceOuter,
)
from .kinematics import PiperKinematics

__all__ = ["ADMITTANCE_INERTIA_KGM2", "ADMITTANCE_MASS_KG", "DecoupledMIT"]


class DecoupledMIT:
    """真机新版笛卡尔 MIT：可选导纳外环（每环境参考位姿状态，基座系）+ 频率分离内环

    外环力矩在控制器尖端、工具系坐标轴（传感器读数，外界作用于工具），用延迟实测姿态转到基座系；
    重置后首次更新将参考位姿初始化为实测位姿、滤波器初始化为当前读数、速度前馈清零（与驱动一致）。
    虚拟质量 mass、惯量 inertia 与外环刚度 outer_kp 为逐环境张量（执行器原地写入），默认真机值"""

    def __init__(self, kinematics: PiperKinematics, n: int, dt: float, admittance: bool):
        k = kinematics
        self.kinematics, self.admittance = k, admittance
        self.kp = k.carrier_kp
        self.outer = AdmittanceOuter(n, dt, k.eye.device, k.dtype)
        self.outer.outer_kp.copy_(k.tip_kp.expand(n, 6))
        # 别名，保持外部直接读写与 per_env_state 一致
        self.mass = self.outer.mass
        self.inertia = self.outer.inertia
        self.outer_kp = self.outer.outer_kp
        self.fresh = self.outer.fresh

    def reset(self, ids: torch.Tensor) -> None:
        self.outer.reset(ids)

    def inner_kp(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.outer.inner_kp(ids, enabled=self.admittance)

    def joint_damping(self, joints: torch.Tensor, tip: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        k = self.kinematics
        origins, rotations = k.chain(joints)
        jacobian = k.jacobian(origins, rotations, k.point(origins, rotations, tip))
        return k.motor_damping(jacobian, k.joint_inertias(origins, rotations).clamp_min(1e-6), self.inner_kp(ids))

    def reference(self, target_p: torch.Tensor, target_r: torch.Tensor, p: torch.Tensor, r: torch.Tensor,
                  wrench: torch.Tensor, m_eff: torch.Tensor, i_eff: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.outer.step(target_p, target_r, p, r, wrench, m_eff, i_eff)

    def __call__(self, q: torch.Tensor, dq: torch.Tensor, target_p: torch.Tensor, target_r: torch.Tensor,
                 tip: torch.Tensor, wrench: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        k = self.kinematics
        q, dq = q.to(k.dtype), dq.to(k.dtype)
        origins, rotations = k.chain(q)
        p = k.point(origins, rotations, tip)
        r = rotations[:, 5] @ k.link6_tool
        inertia = k.task_inertia(origins, rotations, p)
        feedforward = accel_ff = None
        if self.admittance:
            assert wrench is not None
            target_p, target_r, feedforward = self.reference(target_p, target_r, p, r, wrench, *inertia[-2:])
            accel_ff = self.outer.acc_ff
        return k.decoupled_command(q, dq, inertia, p, r, target_p, target_r, self.inner_kp(), feedforward, accel_ff)
