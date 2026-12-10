"""标量各向同性导纳外环（真机 2026-12-07 定型版，PiPER-X 与纯净导纳六弹簧共用）

力传感器读数（工具系、控制器尖端，外界作用于工具）经 25 Hz 低通与软死区驱动参考位姿：
全隐式后向欧拉积分、临界阻尼由虚拟质量/惯量与刚度自动导出、限速、滞后限幅防积分饱和、
二阶临界阻尼低通参考速度前馈。
"""

import math

import torch

from insertion.transforms import canonical_quat, quat_rotvec

# 真机导纳外环默认参数（AdmittanceConfig）；虚拟质量/惯量/刚度可逐环境写入，阻尼按临界阻尼自动导出
ADMITTANCE_MASS_KG, ADMITTANCE_INERTIA_KGM2, ADMITTANCE_ZETA = 2.0, 0.06, 1.0
ADMITTANCE_TIP_KP = (650.0, 650.0, 650.0, 4.8, 4.8, 4.8)
ADMITTANCE_MIN_DAMPING = (20.0, 1.0)
ADMITTANCE_INNER_KP = (800.0, 24.0)
ADMITTANCE_ACCEL_FF_GAIN = 0.5
ADMITTANCE_LPF_HZ = 25.0
ADMITTANCE_DEADZONE = (0.35, 0.02)
ADMITTANCE_MAX_SPEED = (0.5, 2.0)
ADMITTANCE_MAX_LAG = (0.05, 0.35)
# 速度前馈截止上限：环路延迟 21 ms + 力低通时间常数；与内环高频截止 22 rad/s
HF_CUTOFF_OMEGA = 22.0
VELOCITY_FF_DELAY_HZ = 1 / (4 * math.pi * (0.021 + 1 / (2 * math.pi * ADMITTANCE_LPF_HZ)))


def matrix_quat(rotation: torch.Tensor) -> torch.Tensor:
    """旋转矩阵 → 规范 wxyz 四元数（Shepperd：取最大对角组合避免相消）"""
    m = rotation
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    t = torch.stack((1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22), -1)
    rows = torch.stack((
        torch.stack((t[..., 0], m21 - m12, m02 - m20, m10 - m01), -1),
        torch.stack((m21 - m12, t[..., 1], m10 + m01, m02 + m20), -1),
        torch.stack((m02 - m20, m10 + m01, t[..., 2], m21 + m12), -1),
        torch.stack((m10 - m01, m02 + m20, m21 + m12, t[..., 3]), -1)), -2)
    index = t.argmax(-1, keepdim=True)
    row = rows.gather(-2, index.unsqueeze(-1).expand(*index.shape, 4)).squeeze(-2)
    return canonical_quat(row / (2 * t.gather(-1, index).clamp_min(1e-30).sqrt()))


def quat_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
        torch.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
        torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1)), -2)


def rotation_log(rotation: torch.Tensor) -> torch.Tensor:
    return quat_rotvec(matrix_quat(rotation))


def deadzone(v: torch.Tensor, width: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return v * ((norm - width).clamp_min(0) / norm.clamp_min(1e-12))


def clamp_norm(v: torch.Tensor, limit: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return v * (limit / norm.clamp_min(limit))


def exp_map(rotvec: torch.Tensor) -> torch.Tensor:
    """旋转向量 → 旋转矩阵（Rodrigues）"""
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    x, y, z = (rotvec / angle.clamp_min(1e-12)).unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack((torch.stack((zero, -z, y), -1), torch.stack((z, zero, -x), -1),
                     torch.stack((-y, x, zero), -1)), -2)
    angle = angle.unsqueeze(-1)
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    return eye + angle.sin() * k + (1 - angle.cos()) * (k @ k)


def strip_outward(v: torch.Tensor, direction: torch.Tensor, over: torch.Tensor) -> torch.Tensor:
    return v - over * (v * direction).sum(-1, keepdim=True).clamp_min(0) * direction


class AdmittanceOuter:
    """逐环境标量各向同性导纳外环（float64 状态，支持 CUDA Graph 捕获）"""

    def __init__(self, n: int, dt: float, device: str | torch.device, dtype: torch.dtype = torch.float64):
        self.dt = dt
        kw = {"dtype": dtype, "device": device}
        self.inner_floor = torch.tensor(
            (ADMITTANCE_INNER_KP[0],) * 3 + (ADMITTANCE_INNER_KP[1],) * 3, **kw).expand(n, 6).clone()
        self.mass = torch.full((n, 1), ADMITTANCE_MASS_KG, **kw)
        self.inertia = torch.full((n, 1), ADMITTANCE_INERTIA_KGM2, **kw)
        self.outer_kp = torch.tensor(ADMITTANCE_TIP_KP, **kw).expand(n, 6).clone()
        self.alpha = 1 - math.exp(-2 * math.pi * ADMITTANCE_LPF_HZ * dt)
        self.p_ref = torch.zeros(n, 3, **kw)
        self.r_ref = torch.eye(3, **kw).expand(n, 3, 3).clone()
        self.v_ref = torch.zeros(n, 3, **kw)
        self.w_ref = torch.zeros(n, 3, **kw)
        # 速度前馈二阶低通两级状态：平移、转动各 (第一级, 输出)；acc_ff 为其连续导数 ω_c(s1 - out)
        self.feedforward = torch.zeros(n, 4, 3, **kw)
        self.acc_ff = torch.zeros(n, 6, **kw)
        self.force = torch.zeros(n, 3, **kw)
        self.moment = torch.zeros(n, 3, **kw)
        self.fresh = torch.ones(n, 1, dtype=torch.bool, device=device)

    def reset(self, ids: torch.Tensor) -> None:
        # 掩码重置会被 CUDA Graph 捕获：不能有主机标量拷贝
        self.fresh.index_fill_(0, ids, True)

    def per_env_state(self) -> list[tuple[torch.Tensor, int]]:
        return [(t, 0) for t in (self.fresh, self.mass, self.inertia, self.outer_kp, self.inner_floor)]

    def inner_kp(self, ids: torch.Tensor | None = None, enabled: bool = True) -> torch.Tensor:
        outer = self.outer_kp if ids is None else self.outer_kp[ids]
        floor = self.inner_floor if ids is None else self.inner_floor[ids]
        return torch.maximum(floor, outer) if enabled else outer

    def damping(self) -> tuple[torch.Tensor, torch.Tensor]:
        d_v = (2 * ADMITTANCE_ZETA * (self.mass * self.outer_kp[:, :3].mean(-1, keepdim=True)).sqrt()).clamp_min(
            ADMITTANCE_MIN_DAMPING[0])
        d_w = (2 * ADMITTANCE_ZETA * (self.inertia * self.outer_kp[:, 3:].mean(-1, keepdim=True)).sqrt()).clamp_min(
            ADMITTANCE_MIN_DAMPING[1])
        return d_v, d_w

    def step(self, target_p: torch.Tensor, target_r: torch.Tensor, p: torch.Tensor, r: torch.Tensor,
             wrench: torch.Tensor, m_eff: torch.Tensor, i_eff: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """推进一个外环步：返回参考位置、参考旋转矩阵与 6 维低通参考速度前馈"""
        dt, fresh = self.dt, self.fresh
        dtype = self.p_ref.dtype
        target_p, target_r, p, r = target_p.to(dtype), target_r.to(dtype), p.to(dtype), r.to(dtype)
        wrench, m_eff, i_eff = wrench.to(dtype), m_eff.to(dtype), i_eff.to(dtype)
        force = (r @ wrench[:, :3].unsqueeze(-1)).squeeze(-1)
        moment = (r @ wrench[:, 3:].unsqueeze(-1)).squeeze(-1)
        self.p_ref.copy_(torch.where(fresh, p, self.p_ref))
        self.r_ref.copy_(torch.where(fresh.unsqueeze(-1), r, self.r_ref))
        self.v_ref.masked_fill_(fresh, 0)
        self.w_ref.masked_fill_(fresh, 0)
        self.feedforward.masked_fill_(fresh.unsqueeze(-1), 0)
        self.force.copy_(torch.where(fresh, force, self.force + self.alpha * (force - self.force)))
        self.moment.copy_(torch.where(fresh, moment, self.moment + self.alpha * (moment - self.moment)))
        self.fresh.fill_(False)
        kp, mass, inertia = self.outer_kp, self.mass, self.inertia
        d_v, d_w = self.damping()
        spring_f = kp[:, :3] * (target_p - self.p_ref) + deadzone(self.force, ADMITTANCE_DEADZONE[0])
        spring_m = (kp[:, 3:] * rotation_log(target_r @ self.r_ref.transpose(-1, -2))
                    + deadzone(self.moment, ADMITTANCE_DEADZONE[1]))
        v = (self.v_ref + dt / mass * spring_f) / (1 + d_v / mass * dt + kp[:, :3] / mass * dt * dt)
        w = (self.w_ref + dt / inertia * spring_m) / (1 + d_w / inertia * dt + kp[:, 3:] / inertia * dt * dt)
        v, w = clamp_norm(v, ADMITTANCE_MAX_SPEED[0]), clamp_norm(w, ADMITTANCE_MAX_SPEED[1])
        p_ref = self.p_ref + v * dt
        r_ref = exp_map(w * dt) @ self.r_ref
        # 滞后超限：参考拉回实测位姿的限幅球面，并去掉参考速度与前馈滤波状态中向外的分量
        lag = p_ref - p
        norm = torch.linalg.vector_norm(lag, dim=-1, keepdim=True)
        direction = lag / norm.clamp_min(1e-12)
        over = norm > ADMITTANCE_MAX_LAG[0]
        p_ref = torch.where(over, p + direction * ADMITTANCE_MAX_LAG[0], p_ref)
        v = strip_outward(v, direction, over)
        feedforward = self.feedforward
        linear = strip_outward(feedforward[:, :2], direction.unsqueeze(1), over.unsqueeze(1))
        lag = rotation_log(r_ref @ r.transpose(-1, -2))
        norm = torch.linalg.vector_norm(lag, dim=-1, keepdim=True)
        direction = lag / norm.clamp_min(1e-12)
        over = norm > ADMITTANCE_MAX_LAG[1]
        r_ref = torch.where(over.unsqueeze(-1), exp_map(direction * ADMITTANCE_MAX_LAG[1]) @ r, r_ref)
        w = strip_outward(w, direction, over)
        angular = strip_outward(feedforward[:, 2:], direction.unsqueeze(1), over.unsqueeze(1))
        # 二阶临界阻尼低通 (ω_c/(s+ω_c))²，截止频率按内环刚度与等效惯量逐环境自动导出
        inner = self.inner_kp()
        omega = torch.cat(((inner[:, :3].mean(-1, keepdim=True) / m_eff).sqrt(),
                           (inner[:, 3:].mean(-1, keepdim=True) / i_eff).sqrt()), -1).clamp_max(HF_CUTOFF_OMEGA)
        cutoff = (0.8 * omega / (2 * math.pi)).clamp_max(VELOCITY_FF_DELAY_HZ)
        a = (1 - torch.exp(-2 * math.pi * cutoff * dt)).unsqueeze(-1)
        target = torch.stack((v, w), 1)
        first = torch.stack((linear[:, 0], angular[:, 0]), 1)
        out = torch.stack((linear[:, 1], angular[:, 1]), 1)
        first = first + a * (target - first)
        out = out + a * (first - out)
        feedforward.copy_(torch.stack((first[:, 0], out[:, 0], first[:, 1], out[:, 1]), 1))
        self.acc_ff.copy_(((2 * math.pi * cutoff).unsqueeze(-1) * (first - out)).flatten(1))
        self.p_ref.copy_(p_ref)
        self.r_ref.copy_(r_ref)
        self.v_ref.copy_(v)
        self.w_ref.copy_(w)
        return p_ref, r_ref, out.flatten(1)
