"""奖励与代价项：完成代价、距离、姿态、载荷、停滞与动作代价"""

import math

import torch

from ..config import InsertionCfg


def completion_cost_terms(
    cfg: InsertionCfg, xy: torch.Tensor, z_disp: torch.Tensor,
    target_depth: torch.Tensor, radius: float | torch.Tensor, tilt: torch.Tensor, yaw: torch.Tensor,
    wrench: torch.Tensor, actions: torch.Tensor, previous_actions: torch.Tensor,
    success: torch.Tensor, safety_failure: torch.Tensor, timeout: torch.Tensor,
    *, tip_center_z: torch.Tensor | None = None,
    hole_force: torch.Tensor | None = None,
    stagnation: torch.Tensor | None = None,
    in_contact: torch.Tensor | None = None,
    overloaded: torch.Tensor | None = None,
    wrench_change: torch.Tensor | None = None,
    reference_force: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    # 奖励 = -dt * Σ 运行成本 + 一次性终端项；各项定义见 REWARD.md
    dt = cfg.physics_dt*cfg.decimation
    distance = position_distance(cfg, xy, z_disp, target_depth, radius)
    orientation = orientation_cost(cfg, z_disp, target_depth, tilt, yaw)
    force, moment = load_costs(cfg, wrench, tip_center_z, hole_force, reference_force)
    magnitude, change = action_costs(cfg, actions, previous_actions, in_contact)
    if stagnation is None:
        stagnation = torch.zeros_like(xy)
    if overloaded is None:
        overloaded = torch.zeros_like(success)
    load_rate = torch.zeros_like(xy)
    if wrench_change is not None:
        cap = cfg.load_cost_cap
        load_rate = (
            (torch.linalg.vector_norm(wrench_change[:, :3], dim=-1)
             / cfg.force_rate_reference_n).clamp_max(cap).square()
            + (torch.linalg.vector_norm(wrench_change[:, 3:], dim=-1)
               / cfg.moment_rate_reference_nm).clamp_max(cap).square())
    inserted_action = torch.zeros_like(xy)
    if cfg.inserted_action_cost_per_second > 0 and tip_center_z is not None:
        # 入孔前 1.5 mm 留出斜插对正空间，-1.5 至 -4.5 mm 线性切入，抑制孔内横向/转动硬拧，不罚 Z 推进
        depth_w = ((-tip_center_z - 0.0015) / 0.003).clamp(0.0, 1.0)
        xy_ref = 0.002 / cfg.translation_limit
        rot_ref = math.radians(1.5) / cfg.rotation_limit
        inserted_action = depth_w * (
            (torch.linalg.vector_norm(actions[:, :2], dim=-1) / xy_ref).clamp_max(cfg.load_cost_cap).square()
            + (torch.linalg.vector_norm(actions[:, 3:], dim=-1) / rot_ref).clamp_max(cfg.load_cost_cap).square())
    excess_action = torch.zeros_like(xy)
    if cfg.excess_action_cost_per_second > 0:
        # 软约束大动作：仅限横向 >5 mm、向上回抽 >5 mm 与转动 >3°，绝不限制向下压入 (-actions_z)
        xy_lim = 0.005 / cfg.translation_limit
        rot_lim = math.radians(3.0) / cfg.rotation_limit
        over_xy = ((torch.linalg.vector_norm(actions[:, :2], dim=-1) - xy_lim).clamp_min(0.0) / xy_lim)
        over_up = ((actions[:, 2] - xy_lim).clamp_min(0.0) / xy_lim)
        over_rot = ((torch.linalg.vector_norm(actions[:, 3:], dim=-1) - rot_lim).clamp_min(0.0) / rot_lim)
        excess_action = (
            over_xy.clamp_max(cfg.load_cost_cap).square()
            + over_up.clamp_max(cfg.load_cost_cap).square()
            + over_rot.clamp_max(cfg.load_cost_cap).square())
    return {
        "time_penalty": torch.full_like(xy, -dt*cfg.time_cost_per_second),
        "position_penalty": -dt*cfg.position_cost_per_second*distance,
        "orientation_penalty": -dt*cfg.orientation_cost_per_second*orientation,
        "force_penalty": -dt*cfg.force_cost_per_second*force.square(),
        "moment_penalty": -dt*cfg.moment_cost_per_second*moment.square(),
        "load_rate_penalty": -dt*cfg.load_rate_cost_per_second*load_rate,
        "stagnation_penalty": -dt*cfg.stagnation_cost_per_second*stagnation,
        "action_penalty": -dt*cfg.action_cost_per_second*magnitude,
        "action_change_penalty": -dt*change,
        "inserted_action_penalty": -dt*cfg.inserted_action_cost_per_second*inserted_action,
        "excess_action_penalty": -dt*cfg.excess_action_cost_per_second*excess_action,
        "completion_bonus": cfg.completion_bonus*success.float(),
        "safety_failure_penalty": -cfg.safety_failure_penalty*safety_failure.float(),
        "overload_penalty": -cfg.overload_penalty*overloaded.float(),
        "timeout_penalty": -cfg.timeout_penalty*(timeout & ~success & ~safety_failure).float(),
    }


def position_distance(cfg: InsertionCfg, xy: torch.Tensor, z_disp: torch.Tensor,
                      target_depth: torch.Tensor, radius: float | torch.Tensor) -> torch.Tensor:
    """D = D_xy + D_z，两项各自饱和于 position_cost_cap/2。"""
    half_cap = 0.5*cfg.position_cost_cap
    if cfg.surface_z_free_m > 0:
        # 板面上方 surface_z_free_m 内的抬升不增加深度成本（第二阶段越障）
        lowest_z = z_disp - target_depth
        z_disp = (target_depth + lowest_z.clamp_max(0.0)
                  + (lowest_z - cfg.surface_z_free_m).clamp_min(0.0))
    remaining = z_disp.clamp_min(0.0)/target_depth
    xy_distance = half_cap*torch.tanh(
        (xy/(radius*cfg.xy_cost_radius_fraction)).square()/half_cap)
    w = cfg.xy_outer_cost_weight
    if w > 0:
        # 远场有界径向斜率，消除近场 tanh 饱和后的零梯度
        eps, r_max = 0.05*radius, cfg.workspace_xy_radius_m
        x2 = xy.clamp(0.0, r_max).square()
        length = (torch.sqrt(r_max*r_max + eps.square()) if isinstance(eps, torch.Tensor)
                  else math.hypot(r_max, eps))
        norm = r_max*r_max / (length + eps)
        outer_xy = half_cap * x2 / ((torch.sqrt(x2 + eps*eps) + eps) * norm)
        xy_distance = (1.0 - w)*xy_distance + w*outer_xy
    z_distance = half_cap*torch.tanh(remaining/half_cap)
    w = cfg.z_outer_cost_weight
    if w > 0:
        # 板面到工作空间顶部线性增长，消除离板后 tanh 饱和的零梯度（否则悬停高空与贴板同价）
        ceiling = cfg.workspace_z_max_m*cfg.scale
        outer_z = half_cap*(z_disp - target_depth).clamp(0.0, ceiling)/ceiling
        z_distance = (1.0 - w)*z_distance + w*outer_z
    return xy_distance + z_distance


def orientation_cost(cfg: InsertionCfg, z_disp: torch.Tensor, target_depth: torch.Tensor,
                     tilt: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """O = [w0 + (1-w0)p]·h(倾角) + w_far·(倾角/逃逸角)² + h(偏航)，p 为最低点入孔前 4 mm 进度。"""
    reference = math.radians(cfg.orientation_cost_reference_deg)
    tilt_error, yaw_error = (tilt/reference).square(), (yaw/reference).square()
    progress = ((target_depth - z_disp) / 0.004).clamp(0, 1)
    tilt_weight = cfg.orientation_free_air_weight + (1.0 - cfg.orientation_free_air_weight) * progress
    cost = tilt_weight * tilt_error / (1 + tilt_error) + yaw_error / (1 + yaw_error)
    if cfg.orientation_far_weight > 0:
        far = (tilt / math.radians(cfg.escape_tilt_deg)).clamp_max(1.0).square()
        cost = cost + cfg.orientation_far_weight * far
    return cost


def load_costs(cfg: InsertionCfg, wrench: torch.Tensor, tip_center_z: torch.Tensor | None,
               hole_force: torch.Tensor | None,
               reference_force: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """归一化超死区力/力矩，上限 load_cost_cap；入孔后渐撤孔系 Fz 与死区。"""
    cap = cfg.load_cost_cap
    moment_norm = torch.linalg.vector_norm(wrench[:, 3:], dim=-1)
    if cfg.inserted_load_cost and tip_center_z is not None and hole_force is not None:
        z_weight = (1.0 + tip_center_z / cfg.inserted_load_depth_m).clamp(0.0, 1.0)
        force_norm = torch.linalg.vector_norm(torch.cat((
            hole_force[:, :2], (hole_force[:, 2] * z_weight).unsqueeze(-1)), dim=-1), dim=-1)
    else:
        z_weight = torch.ones_like(moment_norm)
        force_norm = torch.linalg.vector_norm(wrench[:, :3], dim=-1)
    if reference_force is not None:
        moment_ref = reference_force * (cfg.max_moment / cfg.max_force)
        free_f = reference_force * z_weight
        free_m = 0.3 * moment_ref * z_weight
        force = ((force_norm - free_f) / (2.0 * reference_force)).clamp(0, cap)
        moment = ((moment_norm - free_m) / (2.0 * moment_ref)).clamp(0, cap)
        return force, moment
    free_f = cfg.force_cost_free_n * z_weight
    free_m = cfg.moment_cost_free_nm * z_weight
    force = ((force_norm - free_f) / (cfg.max_force - free_f)).clamp(0, cap)
    moment = ((moment_norm - free_m) / (cfg.max_moment - free_m)).clamp(0, cap)
    return force, moment


def stagnation_level(cfg: InsertionCfg, tip: torch.Tensor, tip_ema: torch.Tensor,
                     length: torch.Tensor, goal_z: torch.Tensor) -> torch.Tensor:
    """未达目标深度时净推进速率低于阈值的平方缺口；原地更新 tip_ema。"""
    dt = cfg.physics_dt * cfg.decimation
    if cfg.rough_surface:
        # 只统计横向与向下进度，板面上方上下弹跳不算推进
        tip = torch.cat((tip[:, :2], tip[:, 2:3].clamp_max(0.0)), dim=-1)
    delta = tip - tip_ema
    speed = torch.linalg.vector_norm(delta, dim=-1) / cfg.stagnation_window_seconds
    tip_ema.add_((1.0 - math.exp(-dt / cfg.stagnation_window_seconds)) * delta)
    warmup = (length.to(tip.dtype) * dt / cfg.stagnation_window_seconds).clamp(0.0, 1.0)
    not_at_goal = (tip[:, 2] > goal_z + 0.0005).to(tip.dtype)
    return warmup * not_at_goal * (1.0 - speed / cfg.stagnation_speed_threshold_mps).clamp(0.0, 1.0).square()


def action_costs(cfg: InsertionCfg, actions: torch.Tensor, previous_actions: torch.Tensor,
                 in_contact: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 ‖ā‖ 与 w_Δa·‖ā−ā_prev‖（悬空可选平方）；ā 为 tanh 软饱和动作，悬空时 w_Δa 更大。"""
    applied = cfg.action_cost_cap * torch.tanh(actions / cfg.action_cost_cap)
    previous = cfg.action_cost_cap * torch.tanh(previous_actions / cfg.action_cost_cap)
    change = torch.linalg.vector_norm(applied-previous, dim=-1)
    cost = cfg.action_change_cost_per_second*change
    if in_contact is not None and cfg.free_air_action_change_cost_per_second is not None:
        air = change.square() if cfg.free_air_action_change_squared else change
        cost = torch.where(in_contact, cost, cfg.free_air_action_change_cost_per_second*air)
    return torch.linalg.vector_norm(applied, dim=-1), cost
