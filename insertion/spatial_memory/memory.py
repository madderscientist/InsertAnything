"""尖端局部 minGRU 空间记忆：坐标相对于观测目标，XY 索引顺序与旧概率图一致"""

from contextlib import nullcontext
import copy
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

GRID = 48
CELL_M = 0.001
CHANNELS = 8  # 七个学习通道，以及一个仅表示该格被写过的标志
PATCH = 3
CELLS = PATCH * PATCH
BLOCK = 8
COARSE = GRID // BLOCK
FEATURES = 64
HEIGHT_UNIT_M = 0.01
HEIGHT_TARGET = "spatial_height_m"
REPLAY = "spatial_rollout"


def local_patch(tip_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """取真实格中心。窗口越界部分无效，每个窗口的存储下标仍然唯一。"""
    position = tip_xy / CELL_M + GRID / 2
    cell = position.floor().long()
    corner = (cell - PATCH // 2).clamp(0, GRID - PATCH)
    axis = torch.arange(PATCH, device=tip_xy.device)
    grid_xy = corner.unsqueeze(-2) + torch.cartesian_prod(axis, axis)
    relative = grid_xy.to(position.dtype) + 0.5 - position.unsqueeze(-2)
    valid = (grid_xy - cell.unsqueeze(-2)).abs().amax(-1) <= PATCH // 2
    indices = grid_xy[..., 0] * GRID + grid_xy[..., 1]
    return indices, relative, valid


def cell_centers(indices: torch.Tensor) -> torch.Tensor:
    grid_xy = torch.stack((indices // GRID, indices % GRID), -1)
    return (grid_xy.float() + 0.5 - GRID / 2) * CELL_M


def _coarse_delta(indices: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    bins = (indices // GRID // BLOCK) * COARSE + indices % GRID // BLOCK
    out = delta.new_zeros(*indices.shape[:-1], COARSE**2, CHANNELS)
    return out.scatter_add_(-2, bins.unsqueeze(-1).expand_as(delta), delta)


@torch.no_grad()
def _build_replay_plan(
    cells: torch.Tensor, episode: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """预计算无梯度排序与逆置换索引，避免激活重算时重复执行稳定 argsort 与 scatter"""
    _, envs, _ = cells.shape
    raw_key = (episode.unsqueeze(-1) * GRID**2 + cells).transpose(0, 1).reshape(envs, -1)
    order = raw_key.argsort(dim=1, stable=True)
    env = torch.arange(envs, device=cells.device)[:, None]
    key = raw_key[env, order]
    first = torch.ones_like(key, dtype=torch.bool)
    first[:, 1:] = key[:, 1:] != key[:, :-1]
    inverse = torch.empty_like(order)
    inverse.scatter_(1, order, torch.arange(order.shape[1], device=cells.device).expand_as(order))
    return env, key, order, inverse, first


def _replay_cells(anchor, env, key, order, inverse, first, steps: int, gate, candidate):
    """按预计算 (环境, 回合, 格) 顺序对同格历次写入做前缀仿射递推，保留跨步梯度"""
    envs = env.shape[0]
    initial = anchor[env, key % GRID**2] * (key < GRID**2).unsqueeze(-1)
    a = (1 - gate).transpose(0, 1).reshape(envs, -1, CHANNELS)[env, order]
    b = (gate * candidate).transpose(0, 1).reshape(envs, -1, CHANNELS)[env, order]
    b = b + a * (first.unsqueeze(-1) * initial)
    stride = 1
    while stride < steps:
        same = (key[:, stride:] == key[:, :-stride]).unsqueeze(-1)
        tail = b[:, stride:] + torch.where(same, a[:, stride:] * b[:, :-stride], 0.)
        b = torch.cat((b[:, :stride], tail), 1)
        if stride * 2 < steps:
            a = torch.cat((a[:, :stride], torch.where(same, a[:, stride:] * a[:, :-stride], a[:, stride:])), 1)
        stride *= 2
    before = torch.where(first.unsqueeze(-1), initial, b.roll(1, dims=1))
    shape = (envs, steps, CELLS, CHANNELS)
    after = b[env, inverse].reshape(shape).transpose(0, 1)
    delta = (b - before)[env, inverse].reshape(shape).transpose(0, 1)
    return after, delta


def _scale_grad(x: torch.Tensor, scale: float | torch.Tensor) -> torch.Tensor:
    """保持前向数值恒等，仅将反向梯度按 scale 缩放（scale 须无梯度）"""
    if isinstance(scale, (int, float)):
        if scale == 1.0:
            return x
        if scale == 0.0:
            return x.detach()
    return x.detach() + scale * (x - x.detach())


class SpatialMemory(nn.Module):
    """每格保留有符号特征及写入标志，写门和候选值由时序记忆和格心相对尖端的偏移决定"""

    def __init__(
        self,
        latent_dim: int,
        *,
        normalize_read: bool = False,
        detach_coarse: bool = False,
        detach_memory: bool = False,
        coarse_pooling: str = "sum",
        coarse_grad_scale: float | None = None,
        memory_grad_scale: float | None = None,
    ) -> None:
        super().__init__()
        if coarse_pooling not in ("sum", "masked_mean"):
            raise ValueError(f"unsupported coarse_pooling: {coarse_pooling}")
        resolved_coarse_grad = (0.0 if detach_coarse else 1.0) if coarse_grad_scale is None else float(coarse_grad_scale)
        resolved_memory_grad = (0.0 if detach_memory else 1.0) if memory_grad_scale is None else float(memory_grad_scale)
        if not (math.isfinite(resolved_coarse_grad) and 0.0 <= resolved_coarse_grad <= 1.0):
            raise ValueError("coarse_grad_scale must be finite and in [0, 1]")
        if not (math.isfinite(resolved_memory_grad) and 0.0 <= resolved_memory_grad <= 1.0):
            raise ValueError("memory_grad_scale must be finite and in [0, 1]")
        self.normalize_read = bool(normalize_read)
        self.coarse_pooling = coarse_pooling
        self.coarse_grad_scale = resolved_coarse_grad
        self.memory_grad_scale = resolved_memory_grad
        self.detach_coarse = resolved_coarse_grad == 0.0
        self.detach_memory = resolved_memory_grad == 0.0
        self.coarse_scale = float(BLOCK * BLOCK if (self.normalize_read or coarse_pooling == "masked_mean") else BLOCK)
        self.evidence = nn.Linear(latent_dim, 32)
        self.offset = nn.Linear(2, 32, bias=False)
        self.write = nn.Linear(32, 2 * (CHANNELS - 1))
        read_in = (CELLS + COARSE**2) * CHANNELS + 2
        if self.normalize_read:
            self.read = nn.Sequential(nn.Linear(read_in, FEATURES), nn.ELU(), nn.LayerNorm(FEATURES))
        else:
            self.read = nn.Sequential(nn.Linear(read_in, FEATURES), nn.ELU())
        self.height = nn.Linear(CHANNELS, 1, bias=False)
        nn.init.normal_(self.height.weight, std=0.02)
        # 运行时缓冲按环境数分配；检查点只保存网络，恢复时进入新回合
        self.grid: torch.Tensor | None = None
        self.coarse: torch.Tensor | None = None
        self.patch_prediction: torch.Tensor | None = None
        self.patch_valid: torch.Tensor | None = None

    @property
    def flat_grid(self) -> torch.Tensor:
        assert self.grid is not None
        return self.grid.permute(0, 2, 3, 1).flatten(1, 2)

    def initialize(self, like: torch.Tensor) -> None:
        if self.grid is None or self.grid.shape[0] != like.shape[0] or self.grid.device != like.device:
            self.grid = like.new_zeros(like.shape[0], GRID, GRID, CHANNELS).permute(0, 3, 1, 2)
            self.coarse = like.new_zeros(like.shape[0], COARSE**2, CHANNELS)

    def reset(self, dones=None) -> None:
        self.patch_prediction = self.patch_valid = None
        if dones is None:
            self.grid = self.coarse = None
        elif self.grid is not None and self.coarse is not None:
            ids = dones.reshape(-1).bool().nonzero().flatten()
            self.grid.index_fill_(0, ids, 0.)
            self.coarse.index_fill_(0, ids, 0.)

    def _pool_coarse(self, coarse: torch.Tensor, *, training_replay: bool) -> torch.Tensor:
        if self.coarse_pooling == "masked_mean":
            # 解耦已写内容均值与块覆盖率：前向稀疏块保持满幅度，反向按覆盖率 c_b 缩放使单格系数恒为 coarse_grad_scale / 64
            count = coarse[..., -1:].detach().clamp(0.0, self.coarse_scale)
            mu = coarse[..., :-1] / count.clamp_min(1.0)
            cov = count / self.coarse_scale
            if training_replay:
                mu = _scale_grad(mu, cov * self.coarse_grad_scale if self.coarse_grad_scale > 0.0 else 0.0)
            return torch.cat((mu, cov), dim=-1)
        out = coarse / self.coarse_scale
        return _scale_grad(out, self.coarse_grad_scale) if training_replay else out

    def forward(self, memory, tip_xy, replay=None, *, predict_height=True):
        cells, relative, valid = local_patch(tip_xy)
        # 按 memory_grad_scale 温和缩放空间写入对上游 RNN 的反向回流（0.0 彻底隔离，0.1 轻度协同）
        src_memory = _scale_grad(memory, self.memory_grad_scale) if torch.is_grad_enabled() else memory
        evidence = self.evidence(src_memory).unsqueeze(-2) + self.offset(relative.clamp(-PATCH, PATCH))
        gate, candidate = self.write(torch.nn.functional.elu(evidence)).chunk(2, dim=-1)
        written = torch.ones_like(gate[..., :1])
        gate = torch.cat((gate.sigmoid(), written), -1) * valid.unsqueeze(-1)
        candidate = torch.cat((candidate.tanh(), written), -1)
        if replay is None:
            self.initialize(tip_xy)
            assert self.coarse is not None
            env = torch.arange(tip_xy.shape[0], device=tip_xy.device)[:, None]
            flat = self.flat_grid
            before = flat[env, cells]
            after = before + gate * (candidate - before)
            with torch.no_grad():
                flat[env, cells] = after.detach()
                self.coarse.add_(_coarse_delta(cells, (after - before).detach()))
            coarse = self.coarse
        else:
            anchor, coarse_start, dones = replay
            # 第 t 步的 done 在第 t+1 步清空所有空间记忆；首步状态来自采样起点
            starts = torch.cat((torch.zeros_like(dones[:1]), dones[:-1]), 0)
            episode = starts.long().cumsum(0)
            env, key, order, inverse, first = _build_replay_plan(cells, episode)
            after, delta = checkpoint(
                _replay_cells, anchor, env, key, order, inverse, first, int(cells.shape[0]), gate, candidate,
                use_reentrant=False, preserve_rng_state=False)
            with torch.no_grad() if self.detach_coarse else nullcontext():
                changes = _coarse_delta(cells, delta.detach() if self.detach_coarse else delta).cumsum(0)
                time = torch.arange(cells.shape[0], device=cells.device)[:, None]
                last = torch.where(starts, time, -1).cummax(0).values
                env_ids = torch.arange(cells.shape[1], device=cells.device)
                prefix = changes[(last - 1).clamp_min(0), env_ids]
                coarse = changes + torch.where((last < 0)[..., None, None], coarse_start, -prefix)
        local = after * valid.unsqueeze(-1)
        if replay is not None and predict_height:
            self.patch_prediction = self.height(after).squeeze(-1)
            self.patch_valid = valid
        else:
            self.patch_prediction = self.patch_valid = None
        coarse_feat = self._pool_coarse(coarse, training_replay=replay is not None)
        features = torch.cat((local.flatten(-2), coarse_feat.flatten(-2),
                              (tip_xy / (GRID * CELL_M / 2)).clamp(-2, 2)), -1)
        return self.read(features)

    @torch.no_grad()
    def decoded_surface(self, index: int):
        """返回一个环境的预测高度（米）和已写格掩码，供回放显示"""
        assert self.grid is not None
        grid = self.grid[index].permute(1, 2, 0)
        return self.height(grid).squeeze(-1) * HEIGHT_UNIT_M, grid[..., -1] > 0.5

    def height_loss(self, target_m, mask=None, divisor=None):
        # 图外没有监督；零有效格也返回可微的零损失；多卡传入全局分母 divisor (ΣN_r / world_size)
        assert self.patch_valid is not None and self.patch_prediction is not None
        valid = self.patch_valid
        error = self.patch_prediction - target_m / HEIGHT_UNIT_M
        cost = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=0.1)
        if mask is not None:
            assert divisor is not None
            count = valid.sum(-1).clamp_min(1)
            loss = torch.where(mask, (cost * valid).sum(-1) / count, 0.).sum() / divisor
            mae = torch.where(mask, (error.detach().abs() * valid).sum(-1) / count, 0.).sum() / divisor
            return loss, mae * (1000 * HEIGHT_UNIT_M)
        denom = valid.sum().clamp_min(1) if divisor is None else divisor
        return (cost * valid).sum() / denom, (error.detach().abs() * valid).sum() * (1000 * HEIGHT_UNIT_M) / denom


class ExportSpatialMemory(nn.Module):
    """部署版空间记忆：显式输入/输出 (B, GRID, GRID, CHANNELS) 网格状态，不含训练期高度解码头。"""

    patch_offsets: torch.Tensor

    def __init__(self, source: SpatialMemory) -> None:
        super().__init__()
        self.evidence = copy.deepcopy(source.evidence)
        self.offset = copy.deepcopy(source.offset)
        self.write = copy.deepcopy(source.write)
        self.read = copy.deepcopy(source.read)
        self.grid_size = GRID
        self.cell_m = CELL_M
        self.channels = CHANNELS
        self.patch = PATCH
        self.block = BLOCK
        self.coarse = COARSE
        self.coarse_scale = float(source.coarse_scale)
        self.masked_coarse = source.coarse_pooling == "masked_mean"
        axis = torch.arange(PATCH, dtype=torch.long)
        self.register_buffer("patch_offsets", torch.cartesian_prod(axis, axis), persistent=False)

    def forward(self, memory: torch.Tensor, tip_xy: torch.Tensor,
                grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.patch // 2
        position = tip_xy / self.cell_m + self.grid_size * 0.5
        cell = position.floor().long()
        corner = (cell - half).clamp(0, self.grid_size - self.patch)
        grid_xy = corner.unsqueeze(-2) + self.patch_offsets
        relative = grid_xy.to(position.dtype) + 0.5 - position.unsqueeze(-2)
        valid = (grid_xy - cell.unsqueeze(-2)).abs().amax(-1) <= half
        indices = grid_xy[..., 0] * self.grid_size + grid_xy[..., 1]

        flat = grid.reshape(-1, self.grid_size * self.grid_size, self.channels)
        gather_index = indices.unsqueeze(-1).expand(-1, -1, self.channels)
        before = flat.gather(1, gather_index)

        evidence = self.evidence(memory).unsqueeze(-2) + self.offset(relative.clamp(-self.patch, self.patch))
        gate, candidate = self.write(torch.nn.functional.elu(evidence)).chunk(2, dim=-1)
        written = torch.ones_like(gate[..., :1])
        valid_f = valid.to(gate.dtype).unsqueeze(-1)
        gate = torch.cat((gate.sigmoid(), written), -1) * valid_f
        candidate = torch.cat((candidate.tanh(), written), -1)
        after = before + gate * (candidate - before)

        grid_out = flat.scatter(1, gather_index, after).reshape(-1, self.grid_size, self.grid_size, self.channels)
        coarse = grid_out.reshape(
            -1, self.coarse, self.block, self.coarse, self.block, self.channels
        ).sum(dim=(2, 4)).reshape(-1, self.coarse * self.coarse, self.channels)
        if self.masked_coarse:
            count = torch.narrow(coarse, -1, self.channels - 1, 1)
            mu = torch.narrow(coarse, -1, 0, self.channels - 1) / count.clamp_min(1.0)
            coarse_feat = torch.cat((mu, count / self.coarse_scale), dim=-1)
        else:
            coarse_feat = coarse / self.coarse_scale
        local = after * valid_f
        features = torch.cat((local.flatten(-2), coarse_feat.flatten(-2),
                              (tip_xy / (self.grid_size * self.cell_m * 0.5)).clamp(-2.0, 2.0)), -1)
        return self.read(features), grid_out
