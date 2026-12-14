"""minGRU 记忆 + 当前观测跳连的循环模型：记忆输出与归一化当前观测拼接再进 MLP"""

import copy
import math
from typing import Any, List, Optional, Tuple, cast

import torch
import torch.nn as nn
from rsl_rl.models import RNNModel
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules.distribution import Distribution, GaussianDistribution
from rsl_rl.utils import unpad_trajectories
from torch.distributions import Normal

from .spatial_memory import (
    CHANNELS as SPATIAL_CHANNELS,
    FEATURES as SPATIAL_FEATURES,
    GRID as SPATIAL_GRID,
    REPLAY,
    ExportSpatialMemory,
    SpatialMemory,
)

SKIP_RNN_MODEL = "insertion.model:SkipRNNModel"
GSDE_DISTRIBUTION = "insertion.model:GSDEDistribution"
AR1_REPLAY = "ar1_rollout"
# 50 Hz 控制频率下约 10 s
CHRONO_MAX_STEPS = 500.
# 物理分组有理径向编码：(kind, start, end, scale, bound)，外部仍接收原始 13 维 obs
# dp[0:3] 单位 m；q[3:7] 去冗余 qw 转 2·sgn(qw)·q_xyz（≈rad）；F/F_ref[7:10]、M/M_ref[10:13] 无量纲
INSERTION_OBS_ENCODING: Tuple[Tuple[str, int, int, float, float], ...] = (
    ("vec", 0, 3, 0.010, 0.080),
    ("quat", 3, 7, math.radians(5.0), 0.80),
    ("vec", 7, 10, 0.20, 3.0),
    ("vec", 10, 13, 0.10, 1.5),
)
# 6D 动作均值保方向径向软上限（平移单位 mm，旋转单位 0.5°）：
# - 平移 60 mm：覆盖最软刚度下（K_o=325, K_i=600 N/m + 1.8 N 静摩擦）顶穿 10 N 孔壁摩擦所需的 ~49 mm，
#   同时对齐导纳外环 50 mm 滞后硬限幅（ADMITTANCE_MAX_LAG[0]）并留 ~20% 余量；
# - 旋转 40 单位（20° ≈ 0.35 rad）：精确对齐导纳外环 0.35 rad 滞后硬限幅（ADMITTANCE_MAX_LAG[1]）。
DEFAULT_ACTION_BOUND: Tuple[float, float] = (60.0, 40.0)


def _radial_squash(vec: torch.Tensor, radius: float) -> torch.Tensor:
    return vec / torch.sqrt(1.0 + (vec * vec).sum(dim=-1, keepdim=True) / (radius * radius))


class ObservationEncoder(nn.Module):
    """按物理向量分组做方向保持的有理径向压缩：ρ(x) = (x/s) / sqrt(1 + ||x||²/R²)

    原点处精确斜率 1/s、无需 ε 防除零、严格保持 3D 方向且无穷远处代数饱和；
    四元数去冗余 qw 转为 2·sgn(qw)·q_xyz/||q||，对 q ↔ -q 不变且与旋转动作同轴。
    """

    def __init__(self, spec: List[Tuple[str, int, int, float, float]] | Tuple[Tuple[str, int, int, float, float], ...]) -> None:
        super().__init__()
        self.groups: List[Tuple[str, int, int, float, float]] = [
            (str(k), int(a), int(b), float(s), float(r)) for k, a, b, s, r in spec
        ]
        if not self.groups:
            raise ValueError("obs_encoding must contain at least one group")
        cursor = 0
        out_dim = 0
        for kind, start, end, scale, bound in self.groups:
            if kind not in ("vec", "quat"):
                raise ValueError(f"unsupported obs_encoding group kind: {kind}")
            if start != cursor or end <= start:
                raise ValueError(f"obs_encoding groups must form contiguous slices from 0, got ({start}, {end})")
            if kind == "quat" and end - start != 4:
                raise ValueError("quat obs_encoding group must have width 4")
            if not (math.isfinite(scale) and scale > 0 and math.isfinite(bound) and bound > 0):
                raise ValueError("obs_encoding scale and bound must be finite and positive")
            cursor = end
            out_dim += 3 if kind == "quat" else end - start
        self.input_dim = cursor
        self.output_dim = out_dim

    def encoded_width(self, raw_dims: int) -> int:
        width = 0
        for kind, start, end, _, _ in self.groups:
            if end <= raw_dims:
                width += 3 if kind == "quat" else end - start
            elif start < raw_dims:
                raise ValueError(f"memory_dims={raw_dims} splits obs_encoding group ({start}, {end})")
        return width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        for kind, start, end, scale, bound in self.groups:
            chunk = torch.narrow(x, -1, start, end - start)
            if kind == "quat":
                q_norm = torch.sqrt((chunk * chunk).sum(dim=-1, keepdim=True).clamp_min(1e-12))
                q_unit = chunk / q_norm
                # 与 canonical_quat 一致的字典序首个非零分量定号，含 qw == 0（±180° 偏航）仍严格 q ↔ -q 不变
                sign = torch.ones_like(torch.narrow(q_unit, -1, 0, 1))
                undecided = torch.ones_like(sign, dtype=torch.bool)
                for idx in range(4):
                    comp = torch.narrow(q_unit, -1, idx, 1)
                    nonzero = comp.abs() > 1e-7
                    sign = torch.where(undecided & nonzero, torch.where(comp < 0.0, -1.0, 1.0), sign)
                    undecided = undecided & ~nonzero
                vec = (2.0 * sign) * torch.narrow(q_unit, -1, 1, 3)
            else:
                vec = chunk
            parts.append(_radial_squash(vec, bound) / scale)
        return torch.cat(parts, dim=-1)


class ActionBound(nn.Module):
    """对 6D 动作均值（平移 3D + 旋转 3D）分别做保方向有理径向有界压缩。"""

    def __init__(self, pos_bound: float, rot_bound: float) -> None:
        super().__init__()
        if not (math.isfinite(pos_bound) and pos_bound > 0 and math.isfinite(rot_bound) and rot_bound > 0):
            raise ValueError("action_bound limits must be finite and positive")
        self.pos_bound = float(pos_bound)
        self.rot_bound = float(rot_bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((_radial_squash(torch.narrow(x, -1, 0, 3), self.pos_bound),
                          _radial_squash(torch.narrow(x, -1, 3, 3), self.rot_bound)), dim=-1)


class AR1ContactGate:
    """仅依赖 actor 13 维可观测力旋量的因果滞回门控：自由空间搜索高相关、接触精调切白噪声

    不读取特权孔位、真间隙或形状 ID；前 init_steps 帧（默认 2 帧，覆盖仿真 reset 首帧无真实预载的窗口）
    严格输出 ρ=0，接触首帧立即切 ρ=0，卸载需连续 exit_confirm_steps 帧低残差确认后再平滑退回搜索态
    """

    def __init__(
        self,
        max_rho: float,
        *,
        gate_mode: str = "contact",
        enter_force: float = 0.14,
        exit_force: float = 0.09,
        enter_moment: float = 0.13,
        exit_moment: float = 0.08,
        preload_force: float = 0.35,
        preload_moment: float = 0.30,
        tare_alpha: float = 0.02,
        tare_max_step_force: float = 0.05,
        tare_max_step_moment: float = 0.04,
        enter_rate: float = 1.0,
        exit_rate: float = 0.125,
        exit_confirm_steps: int = 3,
        init_steps: int = 2,
    ) -> None:
        if not (math.isfinite(max_rho) and 0.0 <= max_rho <= 0.98):
            raise ValueError("max_rho must be finite and in [0, 0.98]")
        if gate_mode not in ("contact", "fixed"):
            raise ValueError(f"unsupported AR1 gate_mode: {gate_mode}")
        if not (0.0 < exit_force <= enter_force and 0.0 < exit_moment <= enter_moment
                and preload_force > 0.0 and preload_moment > 0.0):
            raise ValueError("gate force/moment thresholds must satisfy 0 < exit <= enter and preload > 0")
        if not (0.0 <= tare_alpha <= 1.0 and 0.0 < enter_rate <= 1.0 and 0.0 < exit_rate <= 1.0
                and tare_max_step_force > 0.0 and tare_max_step_moment > 0.0):
            raise ValueError("gate rates and EMA delta limits must be in valid bounds")
        if exit_confirm_steps < 1 or init_steps < 1:
            raise ValueError("exit_confirm_steps and init_steps must be >= 1")
        self.max_rho = float(max_rho)
        self.gate_mode = gate_mode
        self.enter_force = float(enter_force)
        self.exit_force = float(exit_force)
        self.enter_moment = float(enter_moment)
        self.exit_moment = float(exit_moment)
        self.preload_force = float(preload_force)
        self.preload_moment = float(preload_moment)
        self.tare_alpha = float(tare_alpha)
        self.tare_max_step_force = float(tare_max_step_force)
        self.tare_max_step_moment = float(tare_max_step_moment)
        self.enter_rate = float(enter_rate)
        self.exit_rate = float(exit_rate)
        self.exit_confirm_steps = int(exit_confirm_steps)
        self.init_steps = int(init_steps)
        self.step_count: torch.Tensor | None = None
        self.tare_force: torch.Tensor | None = None
        self.tare_moment: torch.Tensor | None = None
        self.prev_force: torch.Tensor | None = None
        self.prev_moment: torch.Tensor | None = None
        self.tare_valid: torch.Tensor | None = None
        self.in_contact: torch.Tensor | None = None
        self.quiet_steps: torch.Tensor | None = None
        self.fine_confidence: torch.Tensor | None = None

    def _ensure_state(self, n: int, device: torch.device, dtype: torch.dtype) -> None:
        if self.step_count is not None and self.step_count.shape[0] == n and self.step_count.device == device:
            return
        self.step_count = torch.zeros(n, dtype=torch.long, device=device)
        self.tare_force = torch.zeros(n, 3, dtype=dtype, device=device)
        self.tare_moment = torch.zeros(n, 3, dtype=dtype, device=device)
        self.prev_force = torch.zeros(n, 3, dtype=dtype, device=device)
        self.prev_moment = torch.zeros(n, 3, dtype=dtype, device=device)
        self.tare_valid = torch.zeros(n, dtype=torch.bool, device=device)
        self.in_contact = torch.zeros(n, dtype=torch.bool, device=device)
        self.quiet_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.fine_confidence = torch.zeros(n, dtype=dtype, device=device)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None or self.step_count is None:
            self.step_count = self.tare_force = self.tare_moment = None
            self.prev_force = self.prev_moment = None
            self.tare_valid = self.in_contact = self.quiet_steps = self.fine_confidence = None
            return
        assert (self.tare_force is not None and self.tare_moment is not None
                and self.prev_force is not None and self.prev_moment is not None
                and self.tare_valid is not None and self.in_contact is not None
                and self.quiet_steps is not None and self.fine_confidence is not None)
        d = dones.bool().reshape(-1)
        self.step_count = torch.where(d, 0, self.step_count)
        self.tare_valid = torch.where(d, False, self.tare_valid)
        self.in_contact = torch.where(d, False, self.in_contact)
        self.quiet_steps = torch.where(d, 0, self.quiet_steps)
        self.fine_confidence = torch.where(d, 0.0, self.fine_confidence)
        self.tare_force = torch.where(d[:, None], 0.0, self.tare_force)
        self.tare_moment = torch.where(d[:, None], 0.0, self.tare_moment)
        self.prev_force = torch.where(d[:, None], 0.0, self.prev_force)
        self.prev_moment = torch.where(d[:, None], 0.0, self.prev_moment)

    @torch.no_grad()
    def step(self, actor_obs: torch.Tensor) -> torch.Tensor:
        n = actor_obs.shape[0]
        self._ensure_state(n, actor_obs.device, actor_obs.dtype)
        assert (self.step_count is not None and self.tare_force is not None and self.tare_moment is not None
                and self.prev_force is not None and self.prev_moment is not None
                and self.tare_valid is not None and self.in_contact is not None
                and self.quiet_steps is not None and self.fine_confidence is not None)
        first = self.step_count == 0
        if self.gate_mode == "fixed" or self.max_rho == 0.0:
            rho = torch.where(first, 0.0, self.max_rho).to(actor_obs.dtype)
            self.step_count = self.step_count + 1
            return rho.unsqueeze(-1)
        force = actor_obs[:, 7:10]
        moment = actor_obs[:, 10:13]
        f_norm = torch.linalg.vector_norm(force, dim=-1)
        m_norm = torch.linalg.vector_norm(moment, dim=-1)
        preloaded = (f_norm > self.preload_force) | (m_norm > self.preload_moment)
        zero3 = torch.zeros_like(force)
        # 首帧暂存零偏基准；若首帧自身已带力/力矩预载（真机开局），直接进接触态并冻结 tare
        self.tare_force = torch.where(first[:, None], torch.where(preloaded[:, None], zero3, force), self.tare_force)
        self.tare_moment = torch.where(first[:, None], torch.where(preloaded[:, None], zero3, moment), self.tare_moment)
        self.tare_valid = torch.where(first, ~preloaded, self.tare_valid)
        self.in_contact = torch.where(first, preloaded, self.in_contact)
        self.quiet_steps = torch.where(first, 0, self.quiet_steps)
        self.fine_confidence = torch.where(first, preloaded.to(actor_obs.dtype), self.fine_confidence)
        self.prev_force = torch.where(first[:, None], force, self.prev_force)
        self.prev_moment = torch.where(first[:, None], moment, self.prev_moment)

        df = torch.linalg.vector_norm(force - self.tare_force, dim=-1)
        dm = torch.linalg.vector_norm(moment - self.tare_moment, dim=-1)
        step_df = torch.linalg.vector_norm(force - self.prev_force, dim=-1)
        step_dm = torch.linalg.vector_norm(moment - self.prev_moment, dim=-1)
        entered = (df > self.enter_force) | (dm > self.enter_moment) | preloaded
        low_residual = (df < self.exit_force) & (dm < self.exit_moment) & (~preloaded)
        self.quiet_steps = torch.where(
            first, self.quiet_steps, torch.where(low_residual, self.quiet_steps + 1, 0))
        confirmed_exit = self.quiet_steps >= self.exit_confirm_steps
        next_contact = torch.where(self.in_contact, ~confirmed_exit, entered)
        self.in_contact = torch.where(first, self.in_contact, next_contact)

        # 初始化窗口内（如仿真 hard_start 第 1 帧传感器刷出真实预载）：直接置精调态且若存在强预载则作废首帧零偏
        in_init = self.step_count < self.init_steps
        init_contact = (~first) & in_init & self.in_contact
        self.tare_valid = torch.where(init_contact & preloaded, False, self.tare_valid)
        self.fine_confidence = torch.where(init_contact, torch.ones_like(self.fine_confidence), self.fine_confidence)

        # 预载回合在连续确认卸载后补采自由空间零偏；稳态低残差且低步间变化率时才允许极慢 EMA 跟踪重力残差
        acquire_tare = (~first) & (~self.tare_valid) & (~self.in_contact) & confirmed_exit
        self.tare_force = torch.where(acquire_tare[:, None], force, self.tare_force)
        self.tare_moment = torch.where(acquire_tare[:, None], moment, self.tare_moment)
        self.tare_valid = self.tare_valid | acquire_tare
        steady_free = ((~in_init) & self.tare_valid & (~self.in_contact) & confirmed_exit
                       & (step_df < self.tare_max_step_force) & (step_dm < self.tare_max_step_moment))
        self.tare_force = torch.where(
            steady_free[:, None], self.tare_force + self.tare_alpha * (force - self.tare_force), self.tare_force)
        self.tare_moment = torch.where(
            steady_free[:, None], self.tare_moment + self.tare_alpha * (moment - self.tare_moment), self.tare_moment)

        next_p = torch.where(
            self.in_contact,
            (self.fine_confidence + self.enter_rate).clamp_max(1.0),
            (self.fine_confidence - self.exit_rate).clamp_min(0.0),
        )
        self.fine_confidence = torch.where(in_init, self.fine_confidence, next_p)
        rho = torch.where(in_init, 0.0, self.max_rho * (1.0 - self.fine_confidence))
        self.prev_force = force.clone()
        self.prev_moment = moment.clone()
        self.step_count = self.step_count + 1
        return rho.unsqueeze(-1)


class GSDEDistribution(GaussianDistribution):
    """广义状态相关探索 gSDE，支持两种时间相关模式

    - temporal_mode="block"（默认，兼容历史检查点）：每 resample_steps 步重抽探索矩阵，1 步时为逐帧独立高斯
    - temporal_mode="ar1"：保留状态相关基础尺度 σ(z)，以 6D 一阶自回归 u_t = ρ_t u_{t-1} + √(1-ρ_t²) ξ_t
      按因果接触门控动态调节时间相关，并在 PPO 更新时对截断 rollout 边界内的精确条件高斯计算 log_prob 与 KL
    """

    def __init__(
        self,
        output_dim: int,
        init_std: float = 0.4,
        std_range: tuple[float, float] = (0.02, 1.0),
        resample_steps: int = 25,
        temporal_mode: str = "block",
        max_rho: float | None = None,
        gate_mode: str = "contact",
        gate_enter_force: float = 0.14,
        gate_exit_force: float = 0.09,
        gate_enter_moment: float = 0.13,
        gate_exit_moment: float = 0.08,
        gate_preload_force: float = 0.35,
        gate_preload_moment: float = 0.30,
        gate_tare_alpha: float = 0.02,
        gate_enter_rate: float = 1.0,
        gate_exit_rate: float = 0.125,
        gate_exit_confirm_steps: int = 3,
        gate_init_steps: int = 2,
    ) -> None:
        Distribution.__init__(self, output_dim)
        if resample_steps < 1:
            raise ValueError("resample_steps must be positive")
        if temporal_mode not in ("block", "ar1"):
            raise ValueError(f"unsupported temporal_mode: {temporal_mode}")
        self.init_std = init_std
        self.std_range = (max(float(std_range[0]), 1e-6), float(std_range[1]))
        self.resample_steps = resample_steps
        self.temporal_mode = temporal_mode
        if temporal_mode == "ar1":
            resolved_rho = (float(max_rho) if max_rho is not None
                            else ((resample_steps - 1.0) / (resample_steps + 1.0) if resample_steps > 1 else 0.0))
            self.max_rho = resolved_rho
            self.gate: AR1ContactGate | None = AR1ContactGate(
                resolved_rho,
                gate_mode=gate_mode,
                enter_force=gate_enter_force,
                exit_force=gate_exit_force,
                enter_moment=gate_enter_moment,
                exit_moment=gate_exit_moment,
                preload_force=gate_preload_force,
                preload_moment=gate_preload_moment,
                tare_alpha=gate_tare_alpha,
                enter_rate=gate_enter_rate,
                exit_rate=gate_exit_rate,
                exit_confirm_steps=gate_exit_confirm_steps,
                init_steps=gate_init_steps,
            )
        else:
            self.max_rho = 0.0
            self.gate = None
        self.register_parameter("log_std", None)
        self.features: torch.Tensor | None = None
        self.raw_std: torch.Tensor | None = None
        self.base_mean: torch.Tensor | None = None
        self.base_std: torch.Tensor | None = None
        self.epsilon: torch.Tensor | None = None
        self.prev_u: torch.Tensor | None = None
        self.last_rho: torch.Tensor | None = None
        self.steps = 0
        self._distribution: Normal | None = None
        Normal.set_default_validate_args(False)

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        # 特征单位化后 Σ z_i² = 1，矩阵均匀初始化即得 σ̂ = init_std
        last = cast(nn.Linear, cast(nn.Sequential, mlp)[-1])
        self.log_std = nn.Parameter(torch.full((last.in_features, self.output_dim), math.log(self.init_std)))

    def _base_scale(self, features: torch.Tensor, *, detach_features: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.log_std is not None
        low, high = self.std_range
        # 先对 log_std 做宽界限幅防 exp 溢出 inf，再按单位化特征加权并截断到 std_range
        safe_log_std = self.log_std.clamp(math.log(low) - 2.0, math.log(high) + 2.0)
        z = features.detach() if detach_features else features
        z = z / torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-6)
        variance = z.square() @ (2.0 * safe_log_std).exp()
        if not detach_features:
            std = variance.clamp(low**2, high**2).sqrt()
            return z, std, std
        raw_std = variance.sqrt()
        return z, raw_std, raw_std.clamp(low, high)

    def update_features(
        self,
        mean: torch.Tensor,
        features: torch.Tensor,
        *,
        actor_obs: torch.Tensor | None = None,
        ar1_replay: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        if self.temporal_mode == "ar1":
            _, _, base_std = self._base_scale(features, detach_features=False)
            self.base_mean = mean
            self.base_std = base_std
            if ar1_replay is not None:
                raw_actions, rho_seq, start_u, dones_seq = ar1_replay
                # 截断条件似然（truncated conditional likelihood）：rollout 内部以当前参数 θ 重建 v_{θ,t-1}，
                # 相邻两帧均值与尺度均参与求导；t=0 跨 rollout 截断边界以固定 start_u 作边界条件（与 RNN 隐状态截断一致）
                v_all = (raw_actions - mean) / base_std
                v_prev = torch.cat((start_u.unsqueeze(0), v_all[:-1]), dim=0)
                ep_start = torch.cat((torch.zeros_like(dones_seq[:1]), dones_seq[:-1]), dim=0).unsqueeze(-1)
                rho = torch.where(ep_start, torch.zeros_like(rho_seq), rho_seq)
                cond_mean = mean + base_std * (rho * v_prev)
                cond_std = base_std * torch.sqrt((1.0 - rho.square()).clamp_min(1e-6))
                self._distribution = Normal(cond_mean, cond_std)
                return
            assert self.gate is not None
            if actor_obs is None:
                rho = mean.new_zeros(mean.shape[:-1] + (1,))
            else:
                rho = self.gate.step(actor_obs)
            self.last_rho = rho
            if self.prev_u is None or self.prev_u.shape != mean.shape or self.prev_u.device != mean.device:
                self.prev_u = torch.zeros_like(mean)
            cond_mean = mean + base_std * (rho * self.prev_u)
            cond_std = base_std * torch.sqrt((1.0 - rho.square()).clamp_min(1e-6))
            self._distribution = Normal(cond_mean, cond_std)
            return
        independent = self.resample_steps == 1
        z, raw_std, std = self._base_scale(features, detach_features=not independent)
        self.base_mean = mean
        self.base_std = std
        if independent:
            self._distribution = Normal(mean, std)
            return
        self.features = z
        self.raw_std = raw_std
        self._distribution = Normal(mean, std)

    @property
    def base_entropy(self) -> torch.Tensor:
        """基于基础探索尺度 σ(z) 的熵口径，供 target_std 对偶约束使用，避免搜索端 √(1-ρ²) 虚抬基础尺度"""
        if self.base_std is not None:
            return (0.5 * math.log(2.0 * math.pi * math.e) + self.base_std.log()).sum(dim=-1)
        return self.entropy

    def sample(self) -> torch.Tensor:
        assert self._distribution is not None
        if self.temporal_mode == "ar1":
            assert self.base_mean is not None and self.base_std is not None
            action = self._distribution.sample()
            self.prev_u = ((action - self.base_mean) / self.base_std).detach()
            return action
        if self.resample_steps == 1:
            return self._distribution.sample()
        assert self.features is not None and self.raw_std is not None and self.log_std is not None
        z, mean = self.features, self._distribution.mean
        if self.epsilon is None or self.epsilon.shape[0] != z.shape[0] or self.steps % self.resample_steps == 0:
            self.epsilon = torch.randn(z.shape[0], *self.log_std.shape, device=z.device)
        self.steps += 1
        noise = torch.einsum("nd,nda->na", z, self.epsilon * self.log_std.exp())
        # σ̂ 被截断时同比缩放噪声，使采样与似然一致
        return mean + noise * (self._distribution.stddev / self.raw_std.clamp_min(1e-12))

    def resample(self, dones: torch.Tensor | None = None) -> None:
        if self.temporal_mode == "ar1":
            if self.gate is not None:
                self.gate.reset(dones)
            if self.prev_u is None or dones is None:
                self.prev_u = None
                self.last_rho = None
                return
            self.prev_u = torch.where(dones.bool().reshape(-1, 1), 0.0, self.prev_u)
            return
        if self.epsilon is None or dones is None:
            self.epsilon = None
            return
        fresh = torch.randn_like(self.epsilon)
        self.epsilon = torch.where(dones.bool().view(-1, 1, 1), fresh, self.epsilon)


class MinGRU(nn.Module):
    """多层 minGRU：z = σ(W_z x)，h̃ = tanh(W_h x)，h = (1-z) h + z h̃，接口同 nn.GRU（时间优先）

    门与候选只看本层输入，状态 Jacobian 为 diag(1-z)，范数 < 1，参数微小变化不会经门反馈沿序列放大
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, max_steps: float) -> None:
        super().__init__()
        self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, num_layers
        self.layers = nn.ModuleList(nn.Linear(input_size if k == 0 else hidden_size, 2 * hidden_size)
                                    for k in range(num_layers))
        with torch.no_grad():
            for module in self.layers:
                layer = cast(nn.Linear, module)
                nn.init.xavier_uniform_(layer.weight[:hidden_size])
                nn.init.xavier_uniform_(layer.weight[hidden_size:])
                layer.bias.zero_()
                # chrono 初始化：保留比例 1-z = u/(1+u)，u ~ U(1, T-1)；默认初始化 z≈0.5 记忆只有约 2 步
                layer.bias[:hidden_size] = -torch.empty(hidden_size).uniform_(1, max_steps - 1).log()

    def forward(self, x: torch.Tensor, h0: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if h0 is None:
            h0 = x.new_zeros(self.num_layers, x.shape[1], self.hidden_size)
        last: List[torch.Tensor] = []
        for k, layer in enumerate(self.layers):
            y = layer(x)
            gate = y[..., :self.hidden_size]
            retain = torch.sigmoid(-gate)
            write = torch.sigmoid(gate) * torch.tanh(y[..., self.hidden_size:])
            if x.is_cuda and x.shape[0] > 1 and not torch.jit.is_scripting():  # type: ignore[attr-defined]
                x = self.scan(retain, write, h0[k])
            else:
                h = h0[k]
                out: List[torch.Tensor] = []
                for t in range(x.shape[0]):
                    h = torch.addcmul(write[t], retain[t], h)
                    out.append(h)
                x = torch.stack(out)
            last.append(x[-1])
        return x, torch.stack(last)

    @torch.jit.unused
    def scan(self, retain: torch.Tensor, write: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        # 逐步 Python 循环的上百次小核启动使每轮学习慢一倍；融合核与 rollout 逐步递推逐位一致
        from insertion.linear_scan import LinearScan
        return cast(torch.Tensor, LinearScan.apply(retain, write, h0))


class SkipRNNModel(RNNModel):
    def __init__(self, *args, spatial_memory: bool = False,
                 memory_dims: int | None = None,
                 obs_encoding: list | tuple | None = None,
                 action_bound: list | tuple | None = None, **kwargs) -> None:
        # 兼容旧检查点中序列化的 search_map=False
        if kwargs.pop("search_map", False):
            raise ValueError("search_map has been removed")
        if obs_encoding is not None and kwargs.get("obs_normalization", False):
            raise ValueError("obs_encoding replaces obs_normalization; set obs_normalization=False")
        encoder = ObservationEncoder(obs_encoding) if obs_encoding is not None else None
        self._enc_dim = encoder.output_dim if encoder is not None else 0
        self.map_dim = SPATIAL_FEATURES if spatial_memory else 0
        super().__init__(*args, **kwargs)
        if encoder is not None and encoder.input_dim != self.obs_dim:
            raise ValueError(f"obs_encoding width {encoder.input_dim} != obs_dim {self.obs_dim}")
        self.obs_encoder: ObservationEncoder | None = encoder
        if action_bound is not None:
            if not isinstance(self.distribution, GSDEDistribution):
                raise ValueError("action_bound requires GSDEDistribution")
            if len(action_bound) != 2:
                raise ValueError("action_bound must be a (pos_bound, rot_bound) pair")
            self.action_bound: ActionBound | None = ActionBound(float(action_bound[0]), float(action_bound[1]))
        else:
            self.action_bound = None
        # 记忆只接收观测前 memory_dims 维（如跟随的预瞄只走跳连），其余维度仍进 MLP
        self.memory_dims = self.obs_dim if memory_dims is None else memory_dims
        if not 0 < self.memory_dims <= self.obs_dim:
            raise ValueError(f"memory_dims must be in [1, {self.obs_dim}], got {memory_dims}")
        self.encoded_memory_dims = (
            self.obs_encoder.encoded_width(self.memory_dims) if self.obs_encoder is not None else self.memory_dims)
        # 只借用 rsl_rl RNN 封装的隐状态管理；GRU 的门依赖隐状态，训练中递归权重增长后策略对参数极度敏感
        rnn = self.rnn.rnn
        cast(Any, self.rnn).rnn = MinGRU(self.encoded_memory_dims, rnn.hidden_size, rnn.num_layers, CHRONO_MAX_STEPS)
        self.spatial = SpatialMemory(self.latent_dim) if spatial_memory else None

    def forward(self, obs, masks: torch.Tensor | None = None, hidden_state=None,
                stochastic_output: bool = False) -> torch.Tensor:
        if not isinstance(self.distribution, GSDEDistribution):
            return super().forward(obs, masks, hidden_state, stochastic_output)
        *body, head = self.mlp
        features = self.get_latent(obs, masks, hidden_state, predict_height=stochastic_output)
        for layer in body:
            features = layer(features)
        mean = head(features)
        if self.action_bound is not None:
            mean = self.action_bound(mean)
        if not stochastic_output:
            return mean
        ar1_replay = obs.get_non_tensor(AR1_REPLAY, None) if masks is not None else None
        if masks is not None and self.distribution.temporal_mode == "ar1" and ar1_replay is None:
            raise ValueError("AR(1) gSDE training forward with masks requires AR1_REPLAY")
        self.distribution.update_features(
            mean, features,
            actor_obs=None if masks is not None else obs["actor"],
            ar1_replay=ar1_replay,
        )
        # 训练批次（带 masks）只需分布参数，探索状态按环境保存只用于逐步 rollout
        return mean if masks is not None else self.distribution.sample()

    def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
        super().reset(dones, hidden_state)
        if self.spatial is not None and hidden_state is None:
            self.spatial.reset(dones)
        if isinstance(self.distribution, GSDEDistribution) and hidden_state is None:
            self.distribution.resample(dones)

    def get_latent(self, obs, masks=None, hidden_state=None, *, predict_height=True) -> torch.Tensor:
        current = MLPModel.get_latent(self, obs)
        if self.obs_encoder is not None:
            current = self.obs_encoder(current)
        memory = self.rnn(current[..., :self.encoded_memory_dims], masks, hidden_state)
        if masks is None:
            memory = memory.squeeze(0)
        else:
            current = unpad_trajectories(current, masks)
        if self.spatial is not None:
            tip_xy = -obs["actor"][..., :2]
            if masks is None:
                spatial = self.spatial(memory, tip_xy)
            else:
                spatial = self.spatial(memory, unpad_trajectories(tip_xy, masks), obs.get_non_tensor(REPLAY),
                                       predict_height=predict_height)
            return torch.cat((memory, current, spatial), -1)
        return torch.cat((memory, current), -1)

    def _get_latent_dim(self) -> int:
        return self.latent_dim + (self._enc_dim if self._enc_dim else self.obs_dim) + self.map_dim

    def as_jit(self) -> nn.Module:
        return _JitSpatialSkipRNN(self) if self.spatial is not None else _JitSkipRNN(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        del verbose
        return _OnnxSpatialSkipRNN(self) if self.spatial is not None else _OnnxSkipRNN(self)


class _ExportSkipRNN(nn.Module):
    def __init__(self, model: SkipRNNModel) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.obs_encoder = copy.deepcopy(model.obs_encoder) if model.obs_encoder is not None else nn.Identity()
        self.rnn = copy.deepcopy(model.rnn.rnn)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (model.distribution.as_deterministic_output_module()
                                     if model.distribution is not None else nn.Identity())
        self.action_bound = copy.deepcopy(model.action_bound) if model.action_bound is not None else nn.Identity()
        self.input_size = model.obs_dim
        self.memory_dims = model.encoded_memory_dims
        self.hidden_size = self.rnn.hidden_size
        self.num_layers = self.rnn.num_layers

    def step(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.obs_encoder(self.obs_normalizer(obs))
        memory, hidden = self.rnn(x[..., :self.memory_dims].unsqueeze(0), hidden)
        latent = torch.cat((memory.squeeze(0), x), -1)
        return self.action_bound(self.deterministic_output(self.mlp(latent))), hidden


class _ExportSpatialSkipRNN(_ExportSkipRNN):
    """带空间记忆的部署模型：显式传递网格状态，去掉训练期高度解码头。"""

    def __init__(self, model: SkipRNNModel) -> None:
        super().__init__(model)
        assert model.spatial is not None
        self.spatial = ExportSpatialMemory(model.spatial)
        self.grid_shape = [1, SPATIAL_GRID, SPATIAL_GRID, SPATIAL_CHANNELS]

    def step_spatial(self, obs: torch.Tensor, hidden: torch.Tensor,
                     grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.obs_encoder(self.obs_normalizer(obs))
        memory, hidden = self.rnn(x[..., :self.memory_dims].unsqueeze(0), hidden)
        memory = memory.squeeze(0)
        spatial, grid = self.spatial(memory, -obs[..., :2], grid)
        latent = torch.cat((memory, x, spatial), -1)
        return self.action_bound(self.deterministic_output(self.mlp(latent))), hidden, grid


class _JitSkipRNN(_ExportSkipRNN):
    hidden_state: torch.Tensor

    def __init__(self, model: SkipRNNModel) -> None:
        super().__init__(model)
        self.register_buffer("hidden_state", torch.zeros(self.num_layers, 1, self.hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, hidden = self.step(x, self.hidden_state)
        self.hidden_state[:] = hidden
        return out

    @torch.jit.export
    def reset(self) -> None:
        self.hidden_state[:] = 0.0


class _JitSpatialSkipRNN(_ExportSpatialSkipRNN):
    hidden_state: torch.Tensor
    grid_state: torch.Tensor

    def __init__(self, model: SkipRNNModel) -> None:
        super().__init__(model)
        self.register_buffer("hidden_state", torch.zeros(self.num_layers, 1, self.hidden_size))
        self.register_buffer("grid_state", torch.zeros(1, SPATIAL_GRID, SPATIAL_GRID, SPATIAL_CHANNELS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, hidden, grid = self.step_spatial(x, self.hidden_state, self.grid_state)
        self.hidden_state[:] = hidden
        self.grid_state[:] = grid
        return out

    @torch.jit.export
    def reset(self) -> None:
        self.hidden_state[:] = 0.0
        self.grid_state[:] = 0.0


class _OnnxSkipRNN(_ExportSkipRNN):
    is_recurrent: bool = True

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.step(obs, h_in)

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, self.input_size), torch.zeros(self.num_layers, 1, self.hidden_size)

    @property
    def input_names(self) -> list[str]:
        return ["obs", "h_in"]

    @property
    def output_names(self) -> list[str]:
        return ["actions", "h_out"]


class _OnnxSpatialSkipRNN(_ExportSpatialSkipRNN):
    is_recurrent: bool = True

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor,
                grid_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.step_spatial(obs, h_in, grid_in)

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (torch.zeros(1, self.input_size), torch.zeros(self.num_layers, 1, self.hidden_size),
                torch.zeros(*self.grid_shape))

    @property
    def input_names(self) -> list[str]:
        return ["obs", "h_in", "grid_in"]

    @property
    def output_names(self) -> list[str]:
        return ["actions", "h_out", "grid_out"]
