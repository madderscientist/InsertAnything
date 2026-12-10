"""孔口外凹凸表面：多频随机高度场驱动的微砖块位姿"""

import math
from typing import TYPE_CHECKING, Any

import torch

from ..geometry import rough_surface_tiles
from ..transforms import (quat_mul, rotate,
                         rotvec_quat)

if TYPE_CHECKING:
    from simulation.group import SimulationGroup as _HostBase
else:
    _HostBase = object


class RoughSurface(_HostBase):
    if TYPE_CHECKING:
        shape_params: torch.Tensor
        geo: Any
        geom_base_pos: torch.Tensor
        opening_radius: torch.Tensor
        surface_max_height: torch.Tensor

    def _init_rough_surface(self) -> None:
        tiles = rough_surface_tiles(self.geometry)
        if not tiles:
            self.surf_geom_ids: list[int] = []
            self.surf_slice: slice | None = None
            self.surf_tile_top_z: torch.Tensor | None = None
            self.surf_tile_xy: torch.Tensor | None = None
            self.surf_horiz_radius: torch.Tensor | None = None
            return
        surface_body_id = self.model.body("surface").id
        self.surf_geom_ids = (self.model.geom_bodyid == surface_body_id).nonzero()[0].tolist()
        expected = list(range(self.surf_geom_ids[0], self.surf_geom_ids[-1] + 1))
        if self.surf_geom_ids != expected or len(self.surf_geom_ids) != len(tiles):
            raise RuntimeError("rough surface geoms must form a contiguous slice matching tile specs")
        self.surf_slice = slice(self.surf_geom_ids[0], self.surf_geom_ids[-1] + 1)
        self.surf_xy = torch.tensor(
            [[t.cx, t.cy] for t in tiles], device=self.device, dtype=torch.float32)
        self.surf_sizes = torch.tensor(
            [[t.sx, t.sy, t.sz] for t in tiles], device=self.device, dtype=torch.float32)
        self.surf_horiz_radius = torch.hypot(self.surf_sizes[:, 0], self.surf_sizes[:, 1])
        self.surf_tile_top_z = torch.zeros(self.n, len(tiles), device=self.device, dtype=torch.float32)
        self.surf_tile_xy = self.surf_xy.unsqueeze(0).expand(self.n, -1, -1).clone()
        yaws = torch.tensor([t.yaw for t in tiles], device=self.device, dtype=torch.float32)
        self.surf_q_yaw = torch.stack(
            (torch.cos(yaws / 2), torch.zeros_like(yaws),
             torch.zeros_like(yaws), torch.sin(yaws / 2)), dim=-1)
        u_rows, b_rows, act_rows = [], [], []
        for c_idx in range(2):
            u_c, b_c, a_c = [], [], []
            for t in tiles:
                if c_idx < len(t.guards):
                    gx, gy, gb = t.guards[c_idx]
                    u_c.append([gx, gy, 0.0])
                    b_c.append(gb)
                    a_c.append(1.0)
                else:
                    u_c.append([1.0, 0.0, 0.0])
                    b_c.append(-1e9)
                    a_c.append(0.0)
            u_rows.append(u_c)
            b_rows.append(b_c)
            act_rows.append(a_c)
        self.surf_guard_u = torch.tensor(u_rows, device=self.device, dtype=torch.float32)
        self.surf_guard_b = torch.tensor(b_rows, device=self.device, dtype=torch.float32)
        self.surf_guard_active = torch.tensor(act_rows, device=self.device, dtype=torch.float32)
        inner_flags = [
            min(t.cx * gx + t.cy * gy - gb for gx, gy, gb in t.guards) < 0.0032 * self.cfg.scale
            for t in tiles
        ]
        self.surf_inner_ring = torch.tensor(inner_flags, device=self.device, dtype=torch.bool)
        self.surf_ex = torch.tensor([[1., 0., 0.]], device=self.device, dtype=torch.float32)
        self.surf_ey = torch.tensor([[0., 1., 0.]], device=self.device, dtype=torch.float32)

    def _compute_rough_tiles(
        self, amp: torch.Tensor, wavelengths: torch.Tensor, theta: torch.Tensor,
        phase: torch.Tensor, weights: torch.Tensor,
        jitter_u: torch.Tensor | None = None, stepped_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        n, k_tiles = amp.shape[0], len(self.surf_geom_ids)
        wnum = 2 * math.pi / wavelengths
        kx, ky = wnum * theta.cos(), wnum * theta.sin()
        arg = (self.surf_xy[None, :, 0:1] * kx[:, None, :]
               + self.surf_xy[None, :, 1:2] * ky[:, None, :]
               + phase[:, None, :])
        psi = (weights[:, None, :] * arg.sin()).sum(dim=-1)
        cos_w = weights[:, None, :] * arg.cos()
        dpsi_dx = (cos_w * kx[:, None, :]).sum(dim=-1)
        dpsi_dy = (cos_w * ky[:, None, :]).sum(dim=-1)

        if cfg.rough_step_jitter > 0 and jitter_u is not None:
            base_span = (psi.amax(dim=-1, keepdim=True) - psi.amin(dim=-1, keepdim=True)).clamp_min(1e-6)
            psi = psi + jitter_u * (cfg.rough_step_jitter * base_span)

        psi_min = psi.amin(dim=-1, keepdim=True)
        scale_h = amp / (psi.amax(dim=-1, keepdim=True) - psi_min).clamp_min(1e-6)
        h = scale_h * (psi - psi_min)
        dh_dx, dh_dy = scale_h * dpsi_dx, scale_h * dpsi_dy
        if stepped_mask is not None:
            dh_dx = torch.where(stepped_mask, torch.zeros_like(dh_dx), dh_dx)
            dh_dy = torch.where(stepped_mask, torch.zeros_like(dh_dy), dh_dy)

        outer_slope = math.tan(math.radians(cfg.rough_max_slope_deg))
        inner_slope = min(outer_slope, math.tan(math.radians(5.0)))
        tile_max_slope = torch.where(
            self.surf_inner_ring[None, :],
            torch.full_like(dh_dx, inner_slope),
            torch.full_like(dh_dx, outer_slope),
        )
        slope_cap = (tile_max_slope / torch.hypot(dh_dx, dh_dy).clamp_min(1e-8)).clamp_max(1.0)
        dh_dx, dh_dy = dh_dx * slope_cap, dh_dy * slope_cap

        n_raw = torch.stack((-dh_dx, -dh_dy, torch.ones_like(h)), dim=-1)
        n_surf = n_raw / torch.linalg.vector_norm(n_raw, dim=-1, keepdim=True)
        sin_b = torch.hypot(n_surf[..., 0], n_surf[..., 1])
        beta = torch.atan2(sin_b, n_surf[..., 2])
        ratio = torch.where(sin_b > 1e-6, beta / sin_b.clamp_min(1e-6), torch.ones_like(sin_b))
        rv_tilt = torch.stack(
            (-n_surf[..., 1] * ratio, n_surf[..., 0] * ratio, torch.zeros_like(beta)), dim=-1)
        q_tilt = rotvec_quat(rv_tilt.reshape(-1, 3)).reshape(n, k_tiles, 4)
        q_full = quat_mul(
            q_tilt.reshape(-1, 4),
            self.surf_q_yaw.unsqueeze(0).expand(n, -1, -1).reshape(-1, 4),
        ).reshape(n, k_tiles, 4)

        top_center = torch.cat(
            (self.surf_xy.unsqueeze(0).expand(n, -1, -1), h.unsqueeze(-1)), dim=-1)
        pos = top_center - self.surf_sizes[None, :, 2:3] * n_surf
        flat_q = q_full.reshape(-1, 4)
        ex = rotate(flat_q, self.surf_ex.expand(n * k_tiles, 3)).reshape(n, k_tiles, 3)
        ey = rotate(flat_q, self.surf_ey.expand(n * k_tiles, 3)).reshape(n, k_tiles, 3)
        ez = n_surf
        for c_idx in range(2):
            u_vec = self.surf_guard_u[c_idx]
            b_val = self.surf_guard_b[c_idx]
            act = self.surf_guard_active[c_idx]
            proj_c = (pos * u_vec[None, :, :]).sum(dim=-1)
            extent = (
                (ex * u_vec[None, :, :]).sum(dim=-1).abs() * self.surf_sizes[None, :, 0]
                + (ey * u_vec[None, :, :]).sum(dim=-1).abs() * self.surf_sizes[None, :, 1]
                + (ez * u_vec[None, :, :]).sum(dim=-1).abs() * self.surf_sizes[None, :, 2]
            )
            deficit = (b_val[None, :] - (proj_c - extent)).clamp_min(0.0) * act[None, :]
            pos = pos + deficit.unsqueeze(-1) * u_vec[None, :, :]

        corner_ext_z = (
            ex[..., 2].abs() * self.surf_sizes[None, :, 0]
            + ey[..., 2].abs() * self.surf_sizes[None, :, 1]
            + ez[..., 2].abs() * self.surf_sizes[None, :, 2]
        )
        tile_top_z = pos[..., 2] + corner_ext_z
        excess_z = (tile_top_z.amax(dim=-1, keepdim=True) - amp).clamp_min(0.0)
        pos = torch.cat((pos[..., :2], pos[..., 2:3] - excess_z.unsqueeze(-1)), dim=-1)
        tile_top_z = tile_top_z - excess_z
        # 当瓦片顶面与 z=0 基板共面时将其下沉到基板内部，消除共面重复接触导致的奇异海森矩阵
        coplanar_bury = (tile_top_z <= 5e-5 * cfg.scale).to(pos.dtype) * (0.010 * cfg.scale)
        pos = torch.cat((pos[..., :2], pos[..., 2:3] - coplanar_bury.unsqueeze(-1)), dim=-1)
        tile_top_z = torch.where(coplanar_bury > 0, torch.zeros_like(tile_top_z), tile_top_z)
        return pos, q_full, tile_top_z

    def _randomize_rough_surface(self, ids: torch.Tensor) -> None:
        if self.surf_slice is None or len(ids) == 0:
            self.surface_max_height[ids] = 0
            return
        cfg = self.cfg
        n, k_tiles, m_waves = len(ids), len(self.surf_geom_ids), cfg.rough_num_waves
        wl_min, wl_max = cfg.rough_wavelength_min_m * cfg.scale, cfg.rough_wavelength_max_m * cfg.scale
        wavelengths = self.uniform(n, m_waves, math.log(wl_min), math.log(wl_max)).exp()
        theta = self.uniform(n, m_waves, -math.pi, math.pi)
        phase = self.uniform(n, m_waves, -math.pi, math.pi)
        weights = self.uniform(n, m_waves, 0.2, 1.0)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        amp_scale = self.difficulty if cfg.training else 1.0
        amp = self.uniform(n, 1, cfg.rough_min_amplitude_m * cfg.scale,
                           cfg.rough_max_amplitude_m * cfg.scale) * amp_scale
        if cfg.rough_flat_probability > 0:
            flat_mask = ((ids < round(self.n * cfg.rough_flat_probability)).unsqueeze(-1)
                         if cfg.training and self.n >= 4
                         else self.uniform(n, 1, 0.0, 1.0) < cfg.rough_flat_probability)
            amp = torch.where(flat_mask, torch.zeros_like(amp), amp)
        jitter = self.uniform(n, k_tiles, -0.5, 0.5) if cfg.rough_step_jitter > 0 else None
        stepped = (self.uniform(n, 1, 0.0, 1.0) < cfg.rough_stepped_prob
                   if cfg.rough_stepped_prob > 0 else None)
        pos, q_full, tile_top_z = self._compute_rough_tiles(
            amp, wavelengths, theta, phase, weights, jitter, stepped)
        self.sim.model.geom_pos[:][ids, self.surf_slice] = pos
        self.sim.model.geom_quat[:][ids, self.surf_slice] = q_full
        if self.surf_tile_top_z is not None and self.surf_tile_xy is not None:
            self.surf_tile_top_z[ids] = tile_top_z
            self.surf_tile_xy[ids] = pos[..., :2]
        self.surface_max_height[ids] = tile_top_z.amax(dim=-1).clamp_min(0.0)
