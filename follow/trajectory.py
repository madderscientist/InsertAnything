"""平滑随机 6D 参考轨迹：随机途经位姿间五次 Hermite 插值（节点加速度为 0，C2 连续）。
各段按运动/静止两态马尔可夫链切换（静止→运动→静止），静止段可成为终点，此后一直停在该位姿；
各段时长按距离与随机速度比例确定，再整体放慢使速度、加速度不超上限。

单独运行查看分布统计与样例曲线：python -m follow.trajectory --n 2000 --plot /tmp/traj.png
"""

import argparse
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from insertion.transforms import (
    canonical_quat,
    quat_inv,
    quat_mul,
    quat_rotvec,
    rotate,
    rotvec_quat,
)

# 每段上检查速度/加速度峰值的采样点数
CHECK_POINTS = 17
# 静止到静止五次曲线：峰值速度 = 15/8·D/T，峰值加速度 = 10/√3·D/T²
PEAK_SPEED = 15 / 8
PEAK_ACCEL = 10 / math.sqrt(3)


@dataclass
class TrajectoryCfg:
    dt: float = 0.02
    xy_range_m: float = 0.04
    z_min_m: float = 0.01
    z_max_m: float = 0.09
    tilt_max_rad: float = math.radians(15)
    yaw_max_rad: float = math.radians(45)
    segment_min_s: float = 0.4
    # 每段峰值速度/加速度占上限的比例在 [此值, 1] 均匀抽取
    speed_fraction_min: float = 0.2
    rotation_probability: float = 0.5
    # 首段静止的概率；运动段后转为静止、静止段后转为运动的概率；每个静止段成为终点的概率
    start_still_probability: float = 0.5
    stop_probability: float = 0.4
    go_probability: float = 0.6
    end_probability: float = 0.1
    hold_min_s: float = 0.2
    hold_max_s: float = 1.5
    speed_max_mps: float = 0.06
    accel_max_mps2: float = 0.5
    # 角量按旋转向量导数限制，|ω| ≤ |dr/dt|，偏保守
    angular_speed_max_rad_s: float = math.radians(30)
    angular_accel_max_rad_s2: float = math.radians(150)
    # 关节空间参考轨迹（PiPER-X 自由空间）：在无奇异点的安全关节箱内变化各关节角，再经正运动学得末端轨迹
    joint_space: bool = False
    joint_low_rad: tuple[float, ...] = (-0.6, 1.35, -1.65, -0.4, -0.6, -1.2)
    joint_high_rad: tuple[float, ...] = (0.6, 2.35, -0.65, 1.0, 0.6, 1.2)
    joint_delta_rad: tuple[float, ...] = (0.20, 0.15, 0.15, 0.25, 0.25, 0.50)
    joint_speed_max_rad_s: float = 0.25
    joint_accel_max_rad_s2: float = 1.5
    # 远距/大间隔捕获：按概率在初始位姿施加随机平移/姿态偏移，并混入纯静态单目标（preview=0）回合
    initial_gap_prob: float = 0.0
    initial_gap_max_m: float = 0.0
    initial_gap_rot_rad: float = 0.0
    static_target_prob: float = 0.0
    failure_position_m: float = 0.03
    failure_rotation_rad: float = math.radians(20)


def uniform(shape: tuple[int, ...], low: float, high: float, generator: torch.Generator | None,
            device: torch.device) -> Tensor:
    return low + (high - low) * torch.rand(shape, generator=generator, device=device)


def random_pose(cfg: TrajectoryCfg, shape: tuple[int, ...], generator: torch.Generator | None,
                device: torch.device) -> tuple[Tensor, Tensor]:
    """工作空间内均匀位置；姿态为绕随机水平轴倾斜后再绕 z 偏航"""
    xy = uniform((*shape, 2), -cfg.xy_range_m, cfg.xy_range_m, generator, device)
    z = uniform((*shape, 1), cfg.z_min_m, cfg.z_max_m, generator, device)
    tilt = uniform(shape, 0., cfg.tilt_max_rad, generator, device)
    azimuth = uniform(shape, -math.pi, math.pi, generator, device)
    yaw = uniform(shape, -cfg.yaw_max_rad, cfg.yaw_max_rad, generator, device)
    zero = torch.zeros_like(tilt)
    tilt_q = rotvec_quat(torch.stack((tilt * azimuth.cos(), tilt * azimuth.sin(), zero), -1))
    yaw_q = rotvec_quat(torch.stack((zero, zero, yaw), -1))
    return torch.cat((xy, z), -1), canonical_quat(quat_mul(yaw_q, tilt_q))


def hermite(x0: Tensor, x1: Tensor, v0: Tensor, v1: Tensor, h: Tensor, tau: Tensor,
            order: int = 0) -> Tensor:
    """端点加速度为 0 的五次 Hermite 及其时间导数；h 为段时长，tau ∈ [0, 1]"""
    t2, t3, t4, t5 = tau**2, tau**3, tau**4, tau**5
    if order == 0:
        basis = (1 - 10*t3 + 15*t4 - 6*t5, tau - 6*t3 + 8*t4 - 3*t5, -4*t3 + 7*t4 - 3*t5, 10*t3 - 15*t4 + 6*t5)
    elif order == 1:
        basis = (-30*t2 + 60*t3 - 30*t4, 1 - 18*t2 + 32*t3 - 15*t4, -12*t2 + 28*t3 - 15*t4, 30*t2 - 60*t3 + 30*t4)
    else:
        basis = (-60*tau + 180*t2 - 120*t3, -36*tau + 96*t2 - 60*t3, -24*tau + 84*t2 - 60*t3,
                 60*tau - 180*t2 + 120*t3)
    b0, b1, b4, b5 = (b.unsqueeze(-1) for b in basis)
    value = b0*x0 + b1*v0*h + b4*v1*h + b5*x1
    return value / h**order


def knot_velocities(x: Tensor, times: Tensor, flow: Tensor, stopped: Tensor) -> Tensor:
    # Catmull-Rom 方向乘随机流畅度：0 为在该点停下，1 为匀顺穿过
    inner = (x[:, 2:] - x[:, :-2]) / (times[:, 2:] - times[:, :-2]).unsqueeze(-1)
    v = torch.zeros_like(x)
    v[:, 1:-1] = inner * flow.unsqueeze(-1)
    return torch.where(stopped.unsqueeze(-1), 0., v)


def sample_hold_mask(cfg: TrajectoryCfg, n: int, segments: int, generator: torch.Generator | None,
                     device: torch.device) -> Tensor:
    """运动/静止/终点马尔可夫链，笛卡尔与关节空间轨迹共用同一启停分布"""
    u = torch.rand((n, segments, 2), generator=generator, device=device)
    hold = torch.empty((n, segments), dtype=torch.bool, device=device)
    still = torch.rand(n, generator=generator, device=device) < cfg.start_still_probability
    ended = torch.zeros_like(still)
    for k in range(segments):
        ended |= still & (u[:, k, 0] < cfg.end_probability)
        hold[:, k] = still | ended
        still = torch.where(hold[:, k], u[:, k, 1] >= cfg.go_probability, u[:, k, 1] < cfg.stop_probability)
    return hold


def eval_hermite_trajectory(cfg: TrajectoryCfg, x: Tensor, v: Tensor, times: Tensor, hold: Tensor,
                            steps: int) -> Tensor:
    """按 50 Hz 评估 6 维五次 Hermite 轨迹；静止段（含终点之后）逐位保持段起点"""
    n, segments = hold.shape
    t = (torch.arange(steps, device=x.device) * cfg.dt).expand(n, steps).contiguous()
    index = torch.searchsorted(times[:, 1:].contiguous(), t, right=True).clamp_max(segments - 1)
    start = times.gather(1, index)
    span = times.gather(1, index + 1) - start

    def at(values: Tensor, offset: int) -> Tensor:
        return values.gather(1, (index + offset).unsqueeze(-1).expand(-1, -1, 6))

    local = ((t - start) / span).clamp(0., 1.)
    traj = hermite(at(x, 0), at(x, 1), at(v, 0), at(v, 1), span.unsqueeze(-1), local)
    return torch.where(hold.gather(1, index).unsqueeze(-1), at(x, 0), traj)


def sample_trajectory(cfg: TrajectoryCfg, start_p: Tensor, start_q: Tensor, steps: int,
                      generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
    """从起始位姿（静止）出发的参考：返回 [n, steps, 3] 位置与 [n, steps, 4] wxyz 四元数"""
    n, device = start_p.shape[0], start_p.device
    horizon = steps * cfg.dt
    segments = math.ceil(horizon / min(cfg.segment_min_s, cfg.hold_min_s)) + 1
    p, q = random_pose(cfg, (n, segments + 1), generator, device)
    x = torch.cat((p, quat_rotvec(q)), -1)
    x[:, 0] = torch.cat((start_p, quat_rotvec(start_q)), -1)
    rotates = torch.rand((n, segments), generator=generator, device=device) < cfg.rotation_probability
    hold = sample_hold_mask(cfg, n, segments, generator, device)
    for k in range(segments):
        x[:, k + 1, 3:] = torch.where(rotates[:, k, None], x[:, k + 1, 3:], x[:, k, 3:])
        x[:, k + 1] = torch.where(hold[:, k, None], x[:, k], x[:, k + 1])
    step = x.diff(dim=1)
    distance = torch.linalg.vector_norm(step[..., :3], dim=-1)
    angle = torch.linalg.vector_norm(step[..., 3:], dim=-1)
    fraction = uniform((n, segments), cfg.speed_fraction_min, 1., generator, device)
    move = torch.stack((torch.full_like(distance, cfg.segment_min_s),
                        PEAK_SPEED * distance / (fraction * cfg.speed_max_mps),
                        PEAK_SPEED * angle / (fraction * cfg.angular_speed_max_rad_s),
                        (PEAK_ACCEL * distance / (fraction * cfg.accel_max_mps2)).sqrt(),
                        (PEAK_ACCEL * angle / (fraction * cfg.angular_accel_max_rad_s2)).sqrt()), -1).amax(-1)
    duration = torch.where(hold, uniform((n, segments), cfg.hold_min_s, cfg.hold_max_s, generator, device), move)
    times = torch.cat((duration.new_zeros(n, 1), duration.cumsum(-1)), -1)
    flow = torch.rand((n, segments - 1), generator=generator, device=device)
    stopped = torch.zeros((n, segments + 1), dtype=torch.bool, device=device)
    stopped[:, 1:] |= hold
    stopped[:, :-1] |= hold
    v = knot_velocities(x, times, flow, stopped)

    # 各段内采样峰值，按 v ∝ 1/c、a ∝ 1/c² 统一放慢
    tau = torch.linspace(0., 1., CHECK_POINTS, device=device).view(1, 1, -1)
    p0, p1, v0, v1 = (t.unsqueeze(2) for t in (x[:, :-1], x[:, 1:], v[:, :-1], v[:, 1:]))
    h = duration.view(n, segments, 1, 1)
    velocity = hermite(p0, p1, v0, v1, h, tau, order=1)
    acceleration = hermite(p0, p1, v0, v1, h, tau, order=2)

    def peak(values: Tensor) -> Tensor:
        return torch.linalg.vector_norm(values, dim=-1).flatten(1).amax(-1)

    scale = torch.stack((torch.ones(n, device=device),
                         peak(velocity[..., :3]) / cfg.speed_max_mps,
                         (peak(acceleration[..., :3]) / cfg.accel_max_mps2).sqrt(),
                         peak(velocity[..., 3:]) / cfg.angular_speed_max_rad_s,
                         (peak(acceleration[..., 3:]) / cfg.angular_accel_max_rad_s2).sqrt()), -1).amax(-1)
    times = times * scale[:, None]
    v = v / scale[:, None, None]
    pose = eval_hermite_trajectory(cfg, x, v, times, hold, steps)
    return pose[..., :3], canonical_quat(rotvec_quat(pose[..., 3:]))


def sample_joint_trajectory(cfg: TrajectoryCfg, kinematics, tip: Tensor, steps: int,
                            generator: torch.Generator | None = None) -> Tensor:
    """关节空间平滑随机轨迹 [n, steps, 6]：每关节在安全箱内按同款启停马尔可夫链运动，
    同时限制关节与末端线/角速度使末端运动节奏与六弹簧自由空间一致"""
    n, device = tip.shape[0], tip.device
    horizon = steps * cfg.dt
    segments = math.ceil(horizon / min(cfg.segment_min_s, cfg.hold_min_s)) + 1
    j_low = torch.tensor(cfg.joint_low_rad, device=device, dtype=torch.float32)
    j_high = torch.tensor(cfg.joint_high_rad, device=device, dtype=torch.float32)
    j_delta = torch.tensor(cfg.joint_delta_rad, device=device, dtype=torch.float32)
    start_q = j_low + (j_high - j_low) * torch.rand((n, 6), generator=generator, device=device)
    lo = torch.maximum(j_low, start_q - j_delta)[:, None, :]
    hi = torch.minimum(j_high, start_q + j_delta)[:, None, :]
    x = lo + (hi - lo) * torch.rand((n, segments + 1, 6), generator=generator, device=device)
    x[:, 0] = start_q
    hold = sample_hold_mask(cfg, n, segments, generator, device)
    for k in range(segments):
        x[:, k + 1] = torch.where(hold[:, k, None], x[:, k], x[:, k + 1])

    dq_step = x.diff(dim=1).abs().amax(-1)
    fraction = uniform((n, segments), cfg.speed_fraction_min, 1., generator, device)
    move = torch.stack((torch.full_like(dq_step, cfg.segment_min_s),
                        PEAK_SPEED * dq_step / (fraction * cfg.joint_speed_max_rad_s),
                        (PEAK_ACCEL * dq_step / (fraction * cfg.joint_accel_max_rad_s2)).sqrt()), -1).amax(-1)
    duration = torch.where(hold, uniform((n, segments), cfg.hold_min_s, cfg.hold_max_s, generator, device), move)
    times = torch.cat((duration.new_zeros(n, 1), duration.cumsum(-1)), -1)
    flow = torch.rand((n, segments - 1), generator=generator, device=device)
    stopped = torch.zeros((n, segments + 1), dtype=torch.bool, device=device)
    stopped[:, 1:] |= hold
    stopped[:, :-1] |= hold
    v = knot_velocities(x, times, flow, stopped)

    tau = torch.linspace(0., 1., CHECK_POINTS, device=device).view(1, 1, -1)
    p0, p1, v0, v1 = (t.unsqueeze(2) for t in (x[:, :-1], x[:, 1:], v[:, :-1], v[:, 1:]))
    h = duration.view(n, segments, 1, 1)
    q_chk = hermite(p0, p1, v0, v1, h, tau, order=0)
    vel = hermite(p0, p1, v0, v1, h, tau, order=1)
    acc = hermite(p0, p1, v0, v1, h, tau, order=2)

    # 在每段 5 个检查点用几何雅可比算末端线/角速度峰值，分块以控制显存
    idx5 = torch.tensor((0, 4, 8, 12, 16), device=device)
    m_pts = segments * 5
    q5 = q_chk[:, :, idx5].reshape(n, m_pts, 6)
    v5 = vel[:, :, idx5].reshape(n, m_pts, 6)
    tip_f = tip.to(q5.dtype)
    tip_v_peak = torch.zeros(n, device=device)
    tip_w_peak = torch.zeros(n, device=device)
    chunk = max(1, 65536 // m_pts)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        b = e - s
        qb = q5[s:e].reshape(b * m_pts, 6)
        vb = v5[s:e].reshape(b * m_pts, 6)
        origins, rotations = kinematics.chain(qb)
        tip_rep = tip_f[s:e, None].expand(b, m_pts, 3).reshape(b * m_pts, 3)
        jac = kinematics.jacobian(origins, rotations, kinematics.point(origins, rotations, tip_rep))
        twist = (jac @ vb.unsqueeze(-1)).squeeze(-1).view(b, m_pts, 6)
        tip_v_peak[s:e] = torch.linalg.vector_norm(twist[..., :3], dim=-1).amax(-1)
        tip_w_peak[s:e] = torch.linalg.vector_norm(twist[..., 3:], dim=-1).amax(-1)

    scale = torch.stack((torch.ones(n, device=device),
                         vel.abs().flatten(1).amax(-1) / cfg.joint_speed_max_rad_s,
                         (acc.abs().flatten(1).amax(-1) / cfg.joint_accel_max_rad_s2).sqrt(),
                         tip_v_peak / cfg.speed_max_mps,
                         tip_w_peak / cfg.angular_speed_max_rad_s), -1).amax(-1)
    times = times * scale[:, None]
    v = v / scale[:, None, None]
    return eval_hermite_trajectory(cfg, x, v, times, hold, steps)


def joint_to_tip_trajectory(q_traj: Tensor, kinematics, tip: Tensor,
                            base_p: Tensor, base_r: Tensor) -> tuple[Tensor, Tensor]:
    """分块正运动学：关节轨迹 [n, steps, 6] → 孔系末端尖端轨迹 ([n, steps, 3], [n, steps, 4] wxyz)"""
    from actuators.piper_x.kinematics import matrix_quat

    n, steps, _ = q_traj.shape
    dtype = q_traj.dtype
    tip_f, bp, br = tip.to(dtype), base_p.to(dtype), base_r.to(dtype)
    p_out = q_traj.new_empty(n, steps, 3)
    q_out = q_traj.new_empty(n, steps, 4)
    chunk = max(1, 65536 // steps)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        b = e - s
        qf = q_traj[s:e].reshape(b * steps, 6)
        origins, rotations = kinematics.chain(qf)
        tip_rep = tip_f[s:e, None].expand(b, steps, 3).reshape(b * steps, 3)
        pt = kinematics.point(origins, rotations, tip_rep).view(b, steps, 3)
        p_out[s:e] = bp[s:e, None] + (br[s:e, None] @ pt.unsqueeze(-1)).squeeze(-1)
        rot = br[s:e, None] @ rotations[:, 5].view(b, steps, 3, 3) @ kinematics.link6_tool
        q_out[s:e] = matrix_quat(rot)
    return p_out, q_out


def statistics(cfg: TrajectoryCfg, p: Tensor, q: Tensor) -> dict[str, Tensor]:
    """50 Hz 有限差分的线/角速度与加速度，以及近似静止的步数比例"""
    speed = torch.linalg.vector_norm(p.diff(dim=1), dim=-1) / cfg.dt
    accel = torch.linalg.vector_norm(p.diff(n=2, dim=1), dim=-1) / cfg.dt**2
    omega = quat_rotvec(quat_mul(q[:, 1:], quat_inv(q[:, :-1]))) / cfg.dt
    return {"speed_mps": speed, "accel_mps2": accel,
            "angular_speed_rad_s": torch.linalg.vector_norm(omega, dim=-1),
            "angular_accel_rad_s2": torch.linalg.vector_norm(omega.diff(dim=1), dim=-1) / cfg.dt,
            "still_fraction": ((speed < 1e-3) & (torch.linalg.vector_norm(omega, dim=-1) < 1e-2)).float()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seconds", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--plot", default=None, help="保存若干样例曲线的 PNG 路径")
    args = parser.parse_args()
    cfg = TrajectoryCfg()
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    start_p, start_q = random_pose(cfg, (args.n,), generator, torch.device(args.device))
    steps = round(args.seconds / cfg.dt)
    p, q = sample_trajectory(cfg, start_p, start_q, steps, generator)
    for name, values in statistics(cfg, p, q).items():
        flat = values.flatten().float()
        quantiles = torch.quantile(flat[torch.randperm(flat.numel(), generator=generator,
                                                       device=flat.device)[:1_000_000]],
                                   torch.tensor([0.5, 0.95], device=flat.device))
        print(f"{name:22s} 均值 {flat.mean():.4f}  p50 {quantiles[0]:.4f}  p95 {quantiles[1]:.4f}  "
              f"最大 {flat.max():.4f}")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        axis = rotate(q, torch.tensor([0., 0., 1.], device=q.device).expand_as(q[..., 1:]))
        tilt = torch.atan2(torch.linalg.vector_norm(axis[..., :2], dim=-1), axis[..., 2])
        yaw = torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
                          1 - 2 * (q[..., 2]**2 + q[..., 3]**2))
        t = torch.arange(steps) * cfg.dt
        figure, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
        for row in range(4):
            for axis, label in zip(range(3), "xyz", strict=True):
                axes[row, 0].plot(t, p[row, :, axis].cpu() * 1000, label=label)
            axes[row, 1].plot(t, torch.rad2deg(tilt[row]).cpu(), label="tilt")
            axes[row, 1].plot(t, torch.rad2deg(yaw[row]).cpu(), label="yaw")
            axes[row, 0].set_ylabel("mm")
            axes[row, 1].set_ylabel("deg")
        axes[0, 0].legend()
        axes[0, 1].legend()
        axes[-1, 0].set_xlabel("s")
        axes[-1, 1].set_xlabel("s")
        figure.tight_layout()
        figure.savefig(args.plot, dpi=100)
        print(f"样例曲线已保存到 {args.plot}")


if __name__ == "__main__":
    main()
