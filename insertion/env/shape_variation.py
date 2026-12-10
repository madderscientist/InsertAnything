"""孔形参数与围框随机化：逐环境改写盒体尺寸与几何位置"""

from typing import TYPE_CHECKING, Any

import torch

from ..shapes.base import PARKED_OFFSET_M

if TYPE_CHECKING:
    from simulation.group import SimulationGroup as _HostBase
else:
    _HostBase = object


class ShapeVariation(_HostBase):
    if TYPE_CHECKING:
        shape_params: torch.Tensor
        rim_height: torch.Tensor
        rim_width: torch.Tensor
        opening_radius: torch.Tensor
        default_geom_pos: torch.Tensor
        peg_geom_ids: list[int]
        clearance: float
        clearance_floor: float
        clearance_max: float
        adr: bool
        geo: Any

    def _init_shape(self) -> None:
        self.geo = self.geometry.definition.prepare(self.geometry, self.device)
        names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.geom_index = {name: i for i, name in enumerate(names)}
        hole_body = self.model.body("hole").id
        self.rim_geom_ids = [i for i, name in enumerate(names) if name.startswith("rim_")]
        self.plate_geom_ids = [i for i in range(self.model.ngeom)
                               if self.model.geom_bodyid[i] == hole_body and i not in self.rim_geom_ids]
        self.geom_base_pos = self.default_geom_pos.expand(self.n, -1, -1).clone()
        if self.cfg.shape_randomization:
            self.default_geom_size = torch.tensor(self.model.geom_size, device=self.device, dtype=torch.float32)

    def geom_ids_with_prefix(self, prefix: str) -> list[int]:
        return [i for name, i in self.geom_index.items() if name.startswith(prefix)]

    def write_box(self, ids: torch.Tensor, geom_id: int, half: torch.Tensor) -> None:
        # 改写盒体尺寸时同步宽相包围半径与局部包围盒，否则宽相碰撞会漏检
        # 仿真字段均经 [:] 视图在当前流上写入，TorchArray 索引写入会切到 warp 流而无法被图捕获
        self.sim.model.geom_size[:][ids, geom_id] = half
        self.sim.model.geom_rbound[:][ids, geom_id] = torch.linalg.vector_norm(half, dim=-1)
        self.sim.model.geom_aabb[:][ids, geom_id, 1] = half

    def set_box(self, ids: torch.Tensor, name: str, center_xy: torch.Tensor, half_xy: torch.Tensor) -> None:
        """按环境改写盒体的 XY 中心与半尺寸，Z 方向保持建模值"""
        geom_id = self.geom_index[name]
        self.geom_base_pos[ids, geom_id, :2] = center_xy.float()
        z_half = self.default_geom_size[geom_id, 2:].expand(len(ids), 1)
        self.write_box(ids, geom_id, torch.cat((half_xy.float(), z_half), -1))

    def randomize_shape(self, ids: torch.Tensor) -> None:
        cfg, n = self.cfg, len(ids)
        self.shape_params[ids, :3] = self.geometry.definition.sample_params(self.geometry, n, self.uniform).float()
        rim_probability = cfg.rim_probability if self.rim_geom_ids else 0.
        present = self.uniform(n, 1, 0., 1.)[:, 0] < rim_probability * self.difficulty
        height = self.curriculum_uniform(
            n, 1, cfg.rim_height_min_m, cfg.rim_height_max_m, cfg.rim_height_min_m)[:, 0] * cfg.scale
        self.rim_height[ids] = torch.where(present, height, torch.zeros_like(height))
        self.rim_width[ids] = self.uniform(n, 1, cfg.rim_width_min_m, cfg.rim_width_max_m)[:, 0] * cfg.scale
        self.apply_shape(ids)

    def apply_shape(self, ids: torch.Tensor) -> None:
        definition, params = self.geometry.definition, self.shape_params[ids]
        definition.apply_params(self, ids, params)
        self.opening_radius[ids] = definition.opening_radius(self.geo, params)
        if not self.rim_geom_ids:
            return
        centers, half = definition.rim_boxes(self.geo, params, self.rim_width[ids])
        height = self.rim_height[ids, None]
        present = height > 0
        # 围框顶面为孔口 z=0；无围框的环境把围框盒体移到远处
        z = torch.where(present, -height/2, torch.full_like(height, -PARKED_OFFSET_M))
        z_half = torch.where(present, height/2, torch.full_like(height, 1e-3))
        for b, geom_id in enumerate(self.rim_geom_ids):
            self.geom_base_pos[ids, geom_id] = torch.cat((centers[:, b].float(), z), -1)
            self.write_box(ids, geom_id, torch.cat((half[:, b].float(), z_half), -1))

    def apply_geom_pos(self, ids: torch.Tensor, grasp: torch.Tensor) -> None:
        base = self.geom_base_pos[ids]
        geom_pos = self.sim.model.geom_pos[:]
        for geom_id in self.peg_geom_ids:
            geom_pos[ids, geom_id] = base[:, geom_id] + grasp
        if not self.cfg.shape_randomization:
            return
        lowered = torch.zeros_like(grasp)
        lowered[:, 2] = self.rim_height[ids]
        for geom_id in self.plate_geom_ids:
            geom_pos[ids, geom_id] = base[:, geom_id] - lowered
        for geom_id in self.rim_geom_ids:
            geom_pos[ids, geom_id] = base[:, geom_id]
