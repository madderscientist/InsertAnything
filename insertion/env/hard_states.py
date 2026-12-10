"""困难状态池：记录持续接触未完成的真实尖端位姿，并按概率从中重置"""

from typing import TYPE_CHECKING, Any

import torch

from ..transforms import tip_pose
from .constants import CONTACT_THRESHOLD_N

if TYPE_CHECKING:
    from simulation.group import SimulationGroup as _HostBase
else:
    _HostBase = object


class HardStartPool(_HostBase):
    if TYPE_CHECKING:
        shape_params: torch.Tensor
        geo: Any
        rim_height: torch.Tensor
        rim_width: torch.Tensor
        surface_max_height: torch.Tensor
        adr: bool
        episode_boundary: torch.Tensor
        initial_minimum_tip_height: Any
        apply_shape: Any
        apply_geom_pos: Any

    def _init_hard_states(self, capacity: int = 4096) -> None:
        self.hard_capacity = capacity
        self.hard_pos = torch.zeros(capacity, 3, device=self.device)
        self.hard_q = torch.tensor([1., 0, 0, 0], device=self.device).repeat(capacity, 1)
        self.hard_valid = torch.zeros(capacity, device=self.device, dtype=torch.bool)
        self.hard_params = self.shape_params[:1].expand(capacity, -1).clone()
        self.hard_rim = torch.zeros(capacity, 2, device=self.device)
        self.hard_slot = 0
        self.hard_start = torch.zeros(self.n, device=self.device, dtype=torch.bool)

    def record_hard_states(self) -> None:
        # 每步抽查少量环境，把持续接触且未到目标的真实尖端位姿写入环形缓冲，全程无主机同步
        k = min(8, self.n)
        idx = torch.randint(0, self.n, (k,), generator=self.generator, device=self.device)
        pos, q, _, _ = self.state()
        tip = tip_pose(pos[idx], q[idx], self.offset[idx])
        tip_z = tip[:, 2]
        if self.cfg.shape_randomization:
            # 围框外低处平面上的卡滞状态同样算作孔外
            inside = self.geometry.definition.opening_contains(
                self.geo, self.shape_params[idx], tip[:, None, :2])[:, 0]
            tip_z = torch.where(inside, tip_z, tip_z.clamp_min(0.))
        # 已入孔超过 1 mm 的状态几乎必成功；只记录挣扎 ≥2 s 仍在板面或孔口的接触状态
        eligible = ((self.step_peak_contact[idx] > CONTACT_THRESHOLD_N) & (self.length[idx] >= 100)
                    & (tip_z > -0.001 * self.cfg.scale))
        slots = (self.hard_slot + torch.arange(k, device=self.device)) % self.hard_capacity
        self.hard_slot = (self.hard_slot + k) % self.hard_capacity
        keep = eligible.unsqueeze(-1)
        self.hard_pos[slots] = torch.where(keep, tip, self.hard_pos[slots])
        self.hard_q[slots] = torch.where(keep, q[idx], self.hard_q[slots])
        # 位姿只在当时的孔形尺寸下有效，回放时一并恢复
        self.hard_params[slots] = torch.where(keep, self.shape_params[idx], self.hard_params[slots])
        self.hard_rim[slots] = torch.where(keep, torch.stack((self.rim_height[idx], self.rim_width[idx]), -1),
                                           self.hard_rim[slots])
        self.hard_valid[slots] = self.hard_valid[slots] | eligible

    def sample_hard_start(self, ids: torch.Tensor, pos: torch.Tensor,
                          q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg, n = self.cfg, len(ids)
        self.hard_start.index_fill_(0, ids, False)
        if not cfg.training or cfg.hard_state_reset_probability == 0:
            return pos, q
        slot = torch.multinomial(self.hard_valid.float() + 1e-12, n, replacement=True,
                                 generator=self.generator)
        hard_pos, hard_q = self.hard_pos[slot].clone(), self.hard_q[slot]
        use = ((self.uniform(n, 1, 0., 1.)[:, 0] < cfg.hard_state_reset_probability * self.difficulty)
               & self.hard_valid[slot] & (hard_pos[:, 2] > self.goal[ids, 2] + 0.002 * cfg.scale))
        if cfg.rough_surface:
            # 新回合地形不同，孔外位姿抬高到不穿透新地形；孔内位姿不受地形影响
            inside = (hard_pos[:, 2] < 0) & self.geometry.definition.opening_contains(
                self.geo, self.shape_params[ids], hard_pos[:, None, :2])[:, 0]
            clear_z = self.initial_minimum_tip_height(
                hard_q, margin=0.0005 * cfg.scale, surface_height=self.surface_max_height[ids], ids=ids)
            hard_pos[:, 2] = torch.where(inside, hard_pos[:, 2], torch.maximum(hard_pos[:, 2], clear_z))
        if cfg.shape_randomization:
            keep = use.unsqueeze(-1)
            self.shape_params[ids] = torch.where(keep, self.hard_params[slot], self.shape_params[ids])
            rim = torch.where(keep, self.hard_rim[slot],
                              torch.stack((self.rim_height[ids], self.rim_width[ids]), -1))
            self.rim_height[ids], self.rim_width[ids] = rim[:, 0], rim[:, 1]
            self.apply_shape(ids)
            self.apply_geom_pos(ids, self.offset[ids] - self.nominal_offset[ids])
        if self.adr:
            # 困难状态池恢复的间隙来自历史混合分布，不计入 ADR 边界探针统计
            self.episode_boundary[ids] = torch.where(use, 0, self.episode_boundary[ids])
        self.hard_start[ids] = use
        return (torch.where(use.unsqueeze(-1), hard_pos, pos),
                torch.where(use.unsqueeze(-1), hard_q, q))
