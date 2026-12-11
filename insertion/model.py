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


class GSDEDistribution(GaussianDistribution):
    """广义状态相关探索 gSDE：噪声 = 单位化末层特征 × 每环境定期重抽的探索矩阵

    每步重采样时直接从 N(μ, σ̂²) 采样，σ̂_j² = Σ_i z_i² σ_ij²，并保留对特征的方差梯度。
    多步复用探索矩阵供已有 PPO 运行使用；此时对角高斯只描述边际探索尺度。
    """

    def __init__(self, output_dim: int, init_std: float = 0.4,
                 std_range: tuple[float, float] = (0.02, 1.0), resample_steps: int = 25) -> None:
        Distribution.__init__(self, output_dim)
        if resample_steps < 1:
            raise ValueError("resample_steps must be positive")
        self.init_std = init_std
        self.std_range = (max(float(std_range[0]), 1e-6), float(std_range[1]))
        self.resample_steps = resample_steps
        self.register_parameter("log_std", None)
        self.features: torch.Tensor | None = None
        self.raw_std: torch.Tensor | None = None
        self.epsilon: torch.Tensor | None = None
        self.steps = 0
        self._distribution: Normal | None = None
        Normal.set_default_validate_args(False)

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        # 特征单位化后 Σ z_i² = 1，矩阵均匀初始化即得 σ̂ = init_std
        last = cast(nn.Linear, cast(nn.Sequential, mlp)[-1])
        self.log_std = nn.Parameter(torch.full((last.in_features, self.output_dim), math.log(self.init_std)))

    def update_features(self, mean: torch.Tensor, features: torch.Tensor) -> None:
        assert self.log_std is not None
        independent = self.resample_steps == 1
        z = features if independent else features.detach()
        z = z / torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-6)
        variance = z.square() @ (2 * self.log_std).exp()
        if independent:
            low, high = self.std_range
            self._distribution = Normal(mean, variance.clamp(low**2, high**2).sqrt())
            return
        self.features = z
        raw_std = variance.sqrt()
        self.raw_std = raw_std
        self._distribution = Normal(mean, raw_std.clamp(*self.std_range))

    def sample(self) -> torch.Tensor:
        assert self._distribution is not None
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
        self.distribution.update_features(mean, features)
        # 训练批次（带 masks）只需分布参数，探索矩阵按环境保存只用于逐步 rollout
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
