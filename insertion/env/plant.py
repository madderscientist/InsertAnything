"""插入任务的并行仿真组：孔板场景（形状随机化、粗糙面、间隙课程与重建）、回合采样、观测与结算

任务无关的仿真、传感与动作→目标在 simulation.group.SimulationGroup；执行器是 actuators/ 中的 mixin，
由 actuators.compose(cfg.actuator, PlantGroup) 组合成具体仿真组类。
"""

import math

import torch
import warp as wp
from mjlab.managers.event_manager import RecomputeLevel

from simulation.group import SimulationGroup, wrench_deadzone

from ..config import ALL_SHAPES, InsertionCfg
from ..curriculum import ADR_BOUNDARY_FRACTION
from ..geometry import geometry
from ..spatial_memory import SurfaceHeights, cell_centers, local_patch
from ..transforms import (
    actor_observation,
    quat_mul,
    quat_rotvec,
    rotate,
    rotvec_quat,
    tip_pose,
)
from .constants import (
    CLEARANCE_RESET_HEIGHT_M,
    CONTACT_THRESHOLD_N,
)
from .hard_states import HardStartPool
from .rewards import completion_cost_terms, stagnation_level
from .rough_surface import RoughSurface
from .shape_variation import ShapeVariation


class PlantGroup(ShapeVariation, RoughSurface, HardStartPool, SimulationGroup):
    """同一几何的一组并行插入仿真"""

    def __init__(self, shape: str, cfg: InsertionCfg, device: str):
        self.adr = cfg.training and cfg.noise_curriculum and cfg.noise_curriculum_mode == "adr"
        # ADR 按目标间隙建模一次，回合间隙在 [clearance_floor, clearance_max] 内逐环境变化
        self.clearance_max = cfg.active_clearance_levels[0]
        self.clearance = cfg.clearance if self.adr else self.clearance_max
        self.clearance_floor = self.clearance_max
        super().__init__(shape, cfg, device)
        self._init_shape()
        self.shape_params = torch.tensor((*self.geometry.definition.nominal_params(self.geometry), self.clearance),
                                         device=device).expand(self.n, -1).clone()
        self.rim_height = torch.zeros(self.n, device=device)
        self.rim_width = torch.zeros(self.n, device=device)
        self.opening_radius = self.geometry.definition.opening_radius(self.geo, self.shape_params).clone()
        # ADR 边界回合钉住的维度：0 普通回合，1 噪声，2 间隙
        self.episode_boundary = torch.zeros(self.n, dtype=torch.long, device=device)
        self.hold = torch.zeros_like(self.length)
        self.wall_friction = torch.zeros(self.n, device=device)
        self.reference_force = torch.ones(self.n, device=device)
        self.surface_max_height = torch.zeros(self.n, device=device)
        self.tip_ema = torch.zeros(self.n, 3, device=device)
        self._init_hard_states()
        self.reset(self.everyone)

    def build_simulation(self) -> None:
        cfg = self.cfg
        self.geometry = geometry(self.shape, self.clearance, cfg.scale, cfg.circle_sides,
                                 cfg.plate_outer_radius_m, cfg.rough_surface, cfg.hole_depth_m,
                                 cfg.shape_randomization)
        fields = ("geom_friction", "geom_pos", "geom_quat") if cfg.rough_surface else ("geom_friction", "geom_pos")
        if cfg.shape_randomization:
            fields += ("geom_size", "geom_rbound", "geom_aabb")
        ncon, nj = self.geometry.definition.contact_limits(cfg.rough_surface)
        self.create_simulation(ncon, nj, fields)
        self.surface_heights = (SurfaceHeights(self.model, self.body_id, self.device)
                                if cfg.spatial_memory and cfg.training else None)
        self.peg_geom_ids = (self.model.geom_bodyid == self.body_id).nonzero()[0].tolist()
        self.default_geom_pos = torch.tensor(
            self.model.geom_pos, device=self.device, dtype=torch.float32)
        self.peg_polygon = torch.tensor(
            self.geometry.peg_polygon, dtype=torch.float32, device=self.device)
        self.hole_polygon = torch.tensor(
            self.geometry.hole_polygon, dtype=torch.float32, device=self.device)
        self._init_rough_surface()

    def set_clearance(self, clearance: float, *, reset_in_hole: bool = True) -> None:
        if self.adr:
            self.clearance_floor = clearance
            return
        if math.isclose(clearance, self.clearance, rel_tol=0., abs_tol=1e-12):
            return
        qpos = self.sim.data.qpos[:].clone()
        qvel = self.sim.data.qvel[:].clone()
        friction = self.sim.model.geom_friction[:, :, 0].clone()
        self.clearance = clearance
        self.build_simulation()
        self.restore_actuator_model()
        self.sim.model.geom_friction[:, :, 0] = friction
        grasp = self.offset - self.nominal_offset
        everyone = torch.arange(self.n, device=self.device)
        self._init_shape()
        if self.cfg.shape_randomization:
            self.apply_shape(everyone)
        self.apply_geom_pos(everyone, grasp)
        if self.surf_slice is not None:
            self._randomize_rough_surface(everyone)
        self.sim.recompute_constants(RecomputeLevel.set_const)
        self.sim.data.qpos[:] = qpos
        self.sim.data.qvel[:] = qvel
        self.sim.data.xfrc_applied[:] = 0
        self.sim.forward()
        self.applied_wrench = self.sim.data.xfrc_applied[:, self.body_id]
        self.invalidate_graphs()
        if reset_in_hole:
            pos, q, _, _ = self.state()
            in_hole = (tip_pose(pos, q, self.offset)[:, 2] <= CLEARANCE_RESET_HEIGHT_M).nonzero().flatten()
            if len(in_hole):
                self.reset(in_hole)

    def reset_signature(self) -> tuple[float, ...]:
        return (*super().reset_signature(), self.clearance, self.clearance_floor, self.clearance_max)

    def reset_masked(self, done: torch.Tensor) -> None:
        if self.cfg.rough_surface:
            # 粗糙面初始位姿重采样依赖主机判断，只能按结束环境即时执行
            ids = done.nonzero().flatten()
            if len(ids):
                self.reset(ids)
            return
        super().reset_masked(done)

    def reset_state(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """采样并写入 ids 的新回合状态；物理常量与正向运动学由 finish_reset 统一重算"""
        n, cfg = len(ids), self.cfg
        if self.adr:
            u = self.uniform(n, 4, 0., 1.)
            probe = u[:, 0] < ADR_BOUNDARY_FRACTION
            clearance_probe = probe & (u[:, 1] < 0.5)
            noise_probe = probe & ~clearance_probe
            self.episode_boundary[ids] = noise_probe.long() + 2*clearance_probe.long()
            self.episode_noise_scale[ids] = self.noise_floor + torch.where(
                noise_probe, 1., u[:, 2]) * (self.noise_scale - self.noise_floor)
            low, high = math.log(self.clearance_floor), math.log(self.clearance_max)
            self.shape_params[ids, 3] = torch.where(
                clearance_probe, self.clearance_floor, (low + (high-low)*u[:, 3]).exp())
        else:
            self.episode_noise_scale.index_fill_(0, ids, self.noise_scale)
            self.shape_params[:, 3].index_fill_(0, ids, self.clearance)
        self.reset_simulation(ids, mask)
        low_depth, high_depth = cfg.target_depth_bounds_m
        if low_depth == high_depth:
            self.goal[:, 2].index_fill_(0, ids, -low_depth)
        else:
            self.goal[ids, 2] = -self.uniform(n, 1, low_depth, high_depth)[:, 0]
        self.sample_actuator(ids)
        friction = self.curriculum_uniform(n, 1, cfg.plate_friction_min, cfg.plate_friction_max,
                                           (cfg.plate_friction_min + cfg.plate_friction_max) / 2)
        if cfg.dynamics == "nominal":
            friction.fill_(0.4)
        elif cfg.dynamics == "real":
            friction.fill_(0.5)
        self.sim.model.geom_friction[:][ids, :, 0] = friction
        grasp = self.sample_grasp(ids)
        scale = self.episode_noise_scale[ids, None]
        if cfg.shape_randomization:
            self.randomize_shape(ids)
        self.apply_geom_pos(ids, grasp)
        if cfg.rough_surface:
            self._randomize_rough_surface(ids)
        self.calibration[ids] = self.uniform(n, 3, -cfg.tip_calibration_error,
                                            cfg.tip_calibration_error)*scale
        self.bias[ids] = self.uniform(n, 3, -cfg.position_bias, cfg.position_bias)*scale
        if cfg.align_goal_z_to_observation:
            # 将名义目标深度同步平移纵向估计偏差 (h + Z)，使竖直到达实际深度 h 时 obs_z 恰好归零
            self.bias[ids, 2] = self.calibration[ids, 2] - grasp[:, 2]
        self.sample_sensing(ids)
        p_scale = self.pose_scale()
        pos = self.uniform(n, 3, -cfg.initial_xy, cfg.initial_xy) * p_scale
        if cfg.initial_z_near_max_m is not None:
            near = self.uniform(n, 1, 0., 1.)[:, 0] < 0.5
            z_near = cfg.initial_z_min + self.uniform(n, 1, 0., cfg.initial_z_near_max_m - cfg.initial_z_min)[:, 0] * p_scale
            z_far = cfg.initial_z_min + self.uniform(n, 1, cfg.initial_z_near_max_m - cfg.initial_z_min,
                                                     cfg.initial_z_max - cfg.initial_z_min)[:, 0] * p_scale
            pos[:, 2] = torch.where(near, z_near, z_far)
        else:
            pos[:, 2] = cfg.initial_z_min + (self.uniform(n, 1, cfg.initial_z_min, cfg.initial_z_max)[:, 0]
                                             - cfg.initial_z_min) * p_scale
        q = self.sample_initial_orientation(n)
        if cfg.initial_plane_margin or cfg.rough_surface:
            plane_margin = (max(cfg.initial_plane_margin, 0.0005 * cfg.scale)
                            if cfg.rough_surface else cfg.initial_plane_margin)
            surface_h = self.surface_max_height[ids] if cfg.rough_surface else None
            if (cfg.rough_surface and cfg.rough_low_spawn_prob > 0
                    and self.surf_tile_top_z is not None and self.surf_tile_xy is not None
                    and self.surf_horiz_radius is not None):
                poly_r = self.geometry.definition.peg_reach_radius(self.geometry, self.peg_polygon)
                peg_reach = poly_r + self.geometry.peg_length * math.sin(cfg.initial_tilt) + 0.001 * cfg.scale
                d_xy = torch.linalg.vector_norm(
                    pos[:, None, :2] - self.surf_tile_xy[ids], dim=-1)
                overlap = d_xy <= (peg_reach + self.surf_horiz_radius[None, :])
                masked_top = torch.where(
                    overlap, self.surf_tile_top_z[ids], torch.zeros_like(self.surf_tile_top_z[ids]))
                surface_h = masked_top.amax(dim=-1).clamp_min(0.0)
            if mask is not None:
                # 掩码重置需被 CUDA Graph 捕获，不能有主机同步：固定 2 次无分支重采，极少仍超界时回退竖直姿态
                for _ in range(2):
                    minimum_z = self.initial_minimum_tip_height(
                        q, margin=plane_margin, surface_height=surface_h, ids=ids)
                    q = torch.where((minimum_z > cfg.initial_z_max)[:, None],
                                    self.sample_initial_orientation(n), q)
                minimum_z = self.initial_minimum_tip_height(
                    q, margin=plane_margin, surface_height=surface_h, ids=ids)
                invalid = minimum_z > cfg.initial_z_max
                q = torch.where(invalid[:, None], self.identity, q)
                minimum_z = torch.where(
                    invalid, torch.full_like(minimum_z, max(plane_margin, cfg.initial_z_min)), minimum_z)
            else:
                for attempt in range(16):
                    minimum_z = self.initial_minimum_tip_height(
                        q, margin=plane_margin, surface_height=surface_h, ids=ids)
                    invalid = minimum_z > cfg.initial_z_max
                    if not bool(invalid.any()):
                        break
                    if attempt == 15:
                        raise RuntimeError("Cannot sample collision-free initial pose within Z bounds after 16 attempts")
                    q[invalid] = self.sample_initial_orientation(int(invalid.sum()))
            height_fraction = torch.zeros_like(pos[:, 2])
            if cfg.initial_z_max > cfg.initial_z_min:
                height_fraction = (pos[:, 2]-cfg.initial_z_min) / (
                    cfg.initial_z_max-cfg.initial_z_min)
            full_z = minimum_z + height_fraction * (cfg.initial_z_max-minimum_z)
            if cfg.rough_surface and cfg.rough_low_spawn_prob > 0:
                low_mask = self.uniform(n, 1, 0.0, 1.0)[:, 0] < cfg.rough_low_spawn_prob
                low_z = (minimum_z + height_fraction * (0.0025 * cfg.scale)).clamp_max(cfg.initial_z_max)
                pos[:, 2] = torch.where(low_mask, low_z, full_z)
            else:
                pos[:, 2] = full_z
        pos, q = self.sample_hard_start(ids, pos, q)
        if cfg.rough_surface:
            self.tip_ema[ids] = torch.cat((pos[:, :2], pos[:, 2:3].clamp_max(0.0)), dim=-1)
        else:
            self.tip_ema[ids] = pos
        nominal_tip = self.place_tool(ids, pos, q)
        self.clear_episode_buffers(ids)
        self.hold.index_fill_(0, ids, 0)
        if cfg.position_observation_delay:
            self.reset_position_observation(ids, nominal_tip)

    def sample_wall_friction(self, ids: torch.Tensor) -> None:
        cfg, n = self.cfg, len(ids)
        if cfg.dynamics == "real":
            self.wall_friction.index_fill_(0, ids, 0.5 * cfg.wall_friction_force)
        elif cfg.dynamics == "nominal" or cfg.wall_friction_force == 0:
            self.wall_friction.index_fill_(0, ids, 0)
        else:
            self.wall_friction[ids] = self.uniform(n, 1, 0., cfg.wall_friction_force)[:, 0] * self.difficulty
        if cfg.wrench_reference_force_min_n is None or cfg.wrench_reference_force_max_n is None:
            self.reference_force.index_fill_(0, ids, 1.0)
        else:
            low = self.wall_friction[ids].clamp_min(cfg.wrench_reference_force_min_n)
            log_lo = low.log()
            log_hi = math.log(cfg.wrench_reference_force_max_n)
            center = 0.5 * (log_lo + log_hi)
            if cfg.dynamics in ("nominal", "real"):
                self.reference_force[ids] = center.exp()
            else:
                u = self.uniform(n, 1, 0., 1.)[:, 0]
                self.reference_force[ids] = (
                    center + (log_lo + (log_hi - log_lo) * u - center) * self.difficulty).exp()

    def wall_friction_force(self, pos: torch.Tensor, q: torch.Tensor, force_z: torch.Tensor,
                            momentum_z: torch.Tensor) -> torch.Tensor:
        """孔壁轴向静摩擦：抵消执行器轴向力与轴向动量，上限随入孔深度线性建立；记入 wall_force_z 供传感"""
        true_tip = pos + rotate(q, self.offset)
        if self.cfg.shape_randomization:
            in_opening = self.geometry.definition.opening_contains(
                self.geo, self.shape_params, true_tip[:, None, :2])[:, 0].float()
        else:
            in_opening = (true_tip[:, :2].square().sum(-1) <= self.geometry.radius**2).float()
        depth_scale = ((-true_tip[:, 2] - 0.0005) / self.cfg.inserted_load_depth_m).clamp(0., 1.) * in_opening
        max_wall_f = self.wall_friction * depth_scale
        wall_f = (-force_z - momentum_z / 0.005).clamp(-max_wall_f, max_wall_f)
        self.wall_force_z.copy_(wall_f)
        return wall_f

    def pose_scale(self) -> float | torch.Tensor:
        if self.cfg.pose_curriculum_steps is not None:
            return self.pose_difficulty_t
        return self.difficulty

    def sample_initial_orientation(self, n: int) -> torch.Tensor:
        cfg = self.cfg
        p_scale = self.pose_scale()
        yaw = self.uniform(n, 1, -cfg.initial_yaw, cfg.initial_yaw)[:, 0] * p_scale
        if cfg.initial_tilt_sampling == "disk":
            theta = self.uniform(n, 1, 0., 1.)[:, 0].sqrt() * cfg.initial_tilt * p_scale
            az = self.uniform(n, 1, -math.pi, math.pi)[:, 0]
            tilt_q = rotvec_quat(torch.stack((theta * az.cos(), theta * az.sin(), torch.zeros_like(theta)), -1))
            yaw_q = rotvec_quat(torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), -1))
            return quat_mul(yaw_q, tilt_q)
        rv = self.uniform(n, 3, -cfg.initial_tilt, cfg.initial_tilt) * p_scale
        rv[:, 2] = yaw
        return rotvec_quat(rv)

    def minimum_peg_height_offset(self, q: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        # 单位四元数旋转矩阵的第三行，即孔 Z 轴在插头坐标系中的方向
        w, x, y, z = q.unbind(dim=-1)
        local_vertical = torch.stack((2*(x*z-w*y), 2*(y*z+w*x),
                                      1-2*(x.square()+y.square())), dim=-1)
        params = self.shape_params if ids is None else self.shape_params[ids]
        radial_minimum = self.geometry.definition.minimum_peg_projection(
            self.geo, params, local_vertical[:, :2])
        return radial_minimum + (local_vertical[:, 2]*self.geometry.peg_length).clamp_max(0)

    def lowest_point_z(self, tip: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """插头底面最低点高度；孔口外的顶点（如落在围框外低处平面）不低于孔口平面"""
        definition = self.geometry.definition
        vertices = definition.peg_vertices(self.geo, self.shape_params)
        count = vertices.shape[1]
        local = torch.cat((vertices, torch.zeros_like(vertices[..., :1])), -1)
        world = tip[:, None] + rotate(q[:, None].expand(-1, count, -1), local)
        inside = definition.opening_contains(self.geo, self.shape_params, world[..., :2])
        z = world[..., 2]
        return torch.where(inside, z, z.clamp_min(0.)).amin(-1)

    def initial_minimum_tip_height(self, q: torch.Tensor, *,
                                   margin: float | None = None,
                                   surface_height: torch.Tensor | None = None,
                                   ids: torch.Tensor | None = None) -> torch.Tensor:
        lowest = self.minimum_peg_height_offset(q, ids)
        plane = self.cfg.initial_plane_margin if margin is None else margin
        base = plane - lowest if surface_height is None else surface_height + plane - lowest
        return base.clamp_min(self.cfg.initial_z_min)

    def phase(self) -> torch.Tensor:
        # 阶段监督标签（特权信息）：0 悬空，1 贴板但尖端不在开口投影内，2 尖端在开口投影内受阻，3 已入孔 0.5 mm 以上
        pos, q, _, _ = self.state()
        tip = tip_pose(pos, q, self.offset)
        over = (self.geometry.definition.opening_contains(self.geo, self.shape_params, tip[:, None, :2])[:, 0]
                if self.cfg.shape_randomization
                else torch.linalg.vector_norm(tip[:, :2], dim=-1) < self.geometry.radius)
        contact = self.step_peak_contact > CONTACT_THRESHOLD_N
        inserted = over & (tip[:, 2] < -0.0005)
        return torch.where(inserted, 3, torch.where(~contact, 0, torch.where(over, 2, 1)))

    def spatial_height_target(self, actor: torch.Tensor) -> torch.Tensor:
        pos, q, _, _ = self.state()
        observed_offset = (tip_pose(pos, q, self.nominal_offset + self.calibration)
                           - tip_pose(pos, q, self.offset) - self.bias)[:, :2]
        indices, _, _ = local_patch(-actor[:, :2])
        points = cell_centers(indices) - observed_offset[:, None]
        assert self.surface_heights is not None
        with wp.ScopedDevice(self.device), self.warp_on_current_stream():
            return self.surface_heights.sample(self.sim.wp_model, self.sim.wp_data, points,
                                               -self.rim_height[:, None], self.geometry.depth)

    def observations_from_noise(self, noise: torch.Tensor, position_noise: torch.Tensor,
                                rotation_noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos, q, v, omega = self.state()
        true_tip = tip_pose(pos, q, self.offset)
        observed_tip = tip_pose(pos, q, self.nominal_offset + self.calibration)
        noisy_tip = observed_tip + position_noise
        noisy_q = quat_mul(rotvec_quat(rotation_noise), quat_mul(self.rotation_bias_q, q))
        sensed_wrench = self.wrench + self.sensor_bias(q) + noise
        if self.cfg.force_deadzone > 0 or self.cfg.moment_deadzone > 0:
            sensed_wrench = wrench_deadzone(sensed_wrench, self.sensor_deadzone)
        if self.cfg.wrench_reference_force_min_n is not None:
            f_ref = self.reference_force[:, None]
            m_ref = f_ref * (self.cfg.max_moment / self.cfg.max_force)
            sensed_wrench = torch.cat((sensed_wrench[:, :3] / f_ref, sensed_wrench[:, 3:] / m_ref), -1)
        obs = actor_observation(noisy_tip, noisy_q, self.goal + self.bias, self.identity, sensed_wrench)
        if self.cfg.position_observation_delay:
            delayed = self.position_history.gather(
                1, self.position_delay_frames[:, None, None].expand(-1, 1, 3)).squeeze(1)
            obs = torch.cat((delayed, obs[:, 3:]), dim=-1)
        if self.cfg.action_observation:
            obs = torch.cat((obs, self.last_action), -1)
        if self.cfg.privileged_actor:
            obs = torch.cat((obs, self.plant_features()), -1)
        clean = actor_observation(true_tip, q, self.goal, self.identity, self.raw_wrench)
        shape_id = torch.nn.functional.one_hot(
            torch.full((self.n,), ALL_SHAPES.index(self.shape), device=self.device),
            self.cfg.critic_shape_count).float()
        critic = torch.cat((clean, v, omega, *self.critic_head(),
                            self.down_mass, self.down_inertia, self.calibration,
                            quat_rotvec(self.sensor_error), self.bias,
                            self.offset-self.nominal_offset, shape_id), -1)
        if self.cfg.shape_randomization:
            critic = torch.cat((critic, self.shape_params*1000, self.rim_height[:, None]*1000), -1)
        if self.cfg.noise_curriculum_mode == "adr":
            # 同批混合不同噪声水平，力旋量干扰强度不可从其他特权量推断
            critic = torch.cat((critic, self.episode_noise_scale[:, None]), -1)
        tail = self.critic_tail()
        if tail:
            critic = torch.cat((critic, *tail), -1)
        if self.cfg.impedance_delay_ms[1] or self.cfg.target_delay_ms[1]:
            critic = torch.cat((critic, self.impedance_delay[:, None] / 10, self.target_delay[:, None] / 10), -1)
        if self.cfg.wrench_reference_force_min_n is not None:
            critic = torch.cat((critic, self.reference_force[:, None] / self.cfg.max_force,
                                self.wall_friction[:, None] / max(self.cfg.wall_friction_force, 1.0)), -1)
        # 超时不自举且有超时罚分，回报依赖剩余时间；critic 不知道时间只能把它平均掉
        elapsed = self.length / math.ceil(self.cfg.episode_seconds / 0.02)
        return obs, torch.cat((critic, elapsed[:, None]), -1)

    def alignment(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(self.n, 3, device=self.device)
        z[:, 2] = 1
        axis = rotate(q, z)
        tilt = torch.atan2(torch.linalg.vector_norm(axis[:, :2], dim=-1), axis[:, 2])
        count = self.geometry.definition.rotation_order
        if count == 0:
            yaw = torch.zeros_like(tilt)
        else:
            yaw = torch.atan2(2*(q[:, 0]*q[:, 3] + q[:, 1]*q[:, 2]),
                              1 - 2*(q[:, 2]**2 + q[:, 3]**2))
            period = 2 * math.pi / count
            yaw = torch.remainder(yaw + period/2, period) - period/2
        return tilt, yaw.abs()

    def load_force(self) -> torch.Tensor:
        if not self.cfg.inserted_load_cost:
            return super().load_force()
        # 入孔后的轴向力由孔壁承担，按入孔深度削减轴向分量
        pos, q, _, _ = self.state()
        true_tip_z = (pos + rotate(q, self.offset))[:, 2]
        raw_hole_f = rotate(q, self.raw_wrench[:, :3])
        z_weight = (1.0 + true_tip_z / self.cfg.inserted_load_depth_m).clamp(0.0, 1.0)
        weighted_raw_f = torch.cat((
            raw_hole_f[:, :2], (raw_hole_f[:, 2] * z_weight).unsqueeze(-1)), dim=-1)
        return torch.linalg.vector_norm(weighted_raw_f, dim=-1)

    def after_physics(self) -> None:
        if self.cfg.training and self.cfg.hard_state_reset_probability > 0:
            self.record_hard_states()

    def step_outcome(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        cfg = self.cfg
        pos, q, _, _ = self.state()
        tip = tip_pose(pos, q, self.offset)
        xy = torch.linalg.vector_norm(tip[:, :2], dim=-1)
        tilt, yaw = self.alignment(q)
        lowest_z = (self.lowest_point_z(tip, q) if cfg.shape_randomization
                    else tip[:, 2] + self.minimum_peg_height_offset(q))
        z_disp = lowest_z - self.goal[:, 2]
        success = tip[:, 2] <= self.goal[:, 2] + 0.0002
        if cfg.success_opening_required:
            success = success & self.geometry.definition.inserted(self.geo, self.shape_params, tip, q)
        tip_center_z = tip[:, 2]
        if cfg.shape_randomization:
            # 落在围框外低处平面时不算入孔
            center_inside = self.geometry.definition.opening_contains(
                self.geo, self.shape_params, tip[:, None, :2])[:, 0]
            tip_center_z = torch.where(center_inside, tip_center_z, tip_center_z.clamp_min(0.))
        step_force = getattr(self, "step_peak_force", self.peak_force)
        step_moment = getattr(self, "step_peak_moment", self.peak_moment)
        overloaded = (step_force > cfg.max_force) | (step_moment > cfg.max_moment)
        if cfg.training and not cfg.terminate_on_overload:
            success = success & ~overloaded
        self.hold.copy_(torch.where(success, self.hold + 1, torch.zeros_like(self.hold)))
        success = self.hold >= cfg.success_hold_steps
        excessive = cfg.terminate_on_overload & (
            (self.peak_force > cfg.max_force) | (self.peak_moment > cfg.max_moment))
        escaped = ((xy > cfg.workspace_xy_radius_m) | (tip[:, 2] > cfg.workspace_z_max_m * cfg.scale)
                   | (tip[:, 2] < -(self.geometry.depth + (self.rim_height if cfg.shape_randomization else 0.)))
                   | (tilt > math.radians(cfg.escape_tilt_deg)))
        self.length.add_(1)
        tip_ema = getattr(self, "tip_ema", None)
        stagnation = (None if tip_ema is None
                      else stagnation_level(cfg, tip, tip_ema, self.length, self.goal[:, 2]))
        last_raw_wrench = getattr(self, "last_raw_wrench", None)
        timeout = ((self.length >= math.ceil(cfg.episode_seconds / 0.02))
                   if cfg.enable_timeout else torch.zeros_like(success))
        done = success | excessive | escaped | timeout
        success = success & ~excessive & ~escaped
        radius = self.opening_radius if cfg.shape_randomization else self.geometry.radius
        terms = completion_cost_terms(
            cfg, xy, z_disp, -self.goal[:, 2], radius, tilt, yaw,
            self.wrench, actions, self.last_action, success, excessive | escaped, timeout,
            tip_center_z=tip_center_z, hole_force=rotate(q, self.wrench[:, :3]),
            stagnation=stagnation,
            in_contact=(getattr(self, "step_peak_contact", step_force) > CONTACT_THRESHOLD_N),
            overloaded=None if cfg.terminate_on_overload else overloaded,
            wrench_change=(None if last_raw_wrench is None
                           else (self.raw_wrench - last_raw_wrench) * (self.length > 1).unsqueeze(-1)),
            reference_force=(self.reference_force
                             if cfg.wrench_reference_force_min_n is not None else None))
        self.last_reward_terms = terms
        reward = torch.stack(list(terms.values())).sum(0)
        self.last_action.copy_(actions)
        if last_raw_wrench is not None:
            last_raw_wrench.copy_(self.raw_wrench)
        # 安全终止优先于成功判定，仅在未触发成功或安全越界时报告超时
        reason = torch.where(success, 1, torch.where(excessive, 2, torch.where(escaped, 3,
                             torch.where(timeout, 4, 0))))
        info = {"reason": reason, "length": self.length.clone(),
                "tip_z_m": tip[:, 2].clone(), "tilt_rad": tilt.clone(),
                "target_depth_m": -self.goal[:, 2].clone(),
                "peak_force": self.peak_force.clone(), "peak_moment": self.peak_moment.clone(),
                "time_outs": timeout & ~success & ~excessive & ~escaped,
                "hard_start": getattr(self, "hard_start", torch.zeros_like(success)).clone()}
        return reward, done, info
