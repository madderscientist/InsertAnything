"""任务无关的并行仿真组：建仿真、重置与 CUDA Graph、物理子步、腕部力传感、动作→目标、随机化工具

任务子类实现 build_simulation（建场景并调用 create_simulation）、reset_state、observations_from_noise、
step_outcome，并在自己的 __init__ 末尾调用 reset；执行器 mixin 由 actuators.compose 组合在任务类之前。
"""

import logging
import math
from contextlib import nullcontext
from typing import Any

import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from actuators.base import Actuator
from insertion.config import ALL_SHAPES, InsertionCfg
from insertion.transforms import (
    action_target,
    quat_inv,
    rotate,
    rotvec_quat,
    tip_pose,
    transform_wrench,
)

from . import SIMULATION_FAILURE
from .cuda_graph import capture_graph, capture_warp_graph, warp_stream


def play_hysteresis_step(state: torch.Tensor, signal: torch.Tensor,
                         half_width: torch.Tensor) -> torch.Tensor:
    return torch.minimum(torch.maximum(state, signal-half_width), signal+half_width)


def wrench_deadzone(wrench: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    """对力(3)和力矩(3)分别施加各向同性软死区：模长不超过 width 时归零，超出部分连续平移。"""
    force, moment = wrench[..., :3], wrench[..., 3:]
    wf, wm = width[..., :1], width[..., 1:2]
    fn = torch.linalg.vector_norm(force, dim=-1, keepdim=True)
    mn = torch.linalg.vector_norm(moment, dim=-1, keepdim=True)
    return torch.cat((
        force * ((fn - wf).clamp_min(0.) / fn.clamp_min(1e-12)),
        moment * ((mn - wm).clamp_min(0.) / mn.clamp_min(1e-12)),
    ), -1)


class SimulationGroup(Actuator):
    """同一工具形状的一组并行仿真"""

    geometry: Any
    wall_friction: torch.Tensor

    def __init__(self, shape: str, cfg: InsertionCfg, device: str):
        self.cfg, self.device, self.n = cfg, device, cfg.envs_per_shape
        self.shape = shape
        self.last_reward_terms: dict[str, torch.Tensor] = {}
        self.build_simulation()
        self.generator = torch.Generator(device=device).manual_seed(
            cfg.seed + ALL_SHAPES.index(shape) * 10007)
        self.difficulty = 0.0 if cfg.training else 1.0
        self.constants: dict[tuple[float, ...], torch.Tensor] = {}
        self.noise_scale = cfg.noise_scale(0)
        # ADR 收拢阶段的回合噪声系数下限
        self.noise_floor = 0.0
        self.episode_noise_scale = torch.full((self.n,), self.noise_scale, device=device)
        self.nominal_offset = torch.tensor([0, 0, -0.05 * cfg.scale],
                                           device=device).expand(self.n, 3)
        self.offset = self.nominal_offset.clone()
        self.sensor_offset = torch.tensor([0, 0, 0.03 * cfg.scale],
                                          device=device).repeat(self.n, 1)
        self.com_offset = torch.zeros(self.n, 3, device=device)
        self.identity = torch.tensor([1., 0, 0, 0], device=device).expand(self.n, 4)
        self.goal = torch.zeros(self.n, 3, device=device)
        self.length = torch.zeros(self.n, device=device, dtype=torch.long)
        self.position_delay_frames = torch.zeros_like(self.length)
        self.position_history = torch.zeros(self.n, 2, 3, device=device)
        self.position_history_length = torch.full_like(self.length, -1)
        self.peak_force = torch.zeros(self.n, device=device)
        self.peak_moment = torch.zeros_like(self.peak_force)
        self.step_peak_force = torch.zeros_like(self.peak_force)
        self.step_peak_moment = torch.zeros_like(self.peak_force)
        self.last_action = torch.zeros(self.n, 6, device=device)
        self.wrench = torch.zeros(self.n, 6, device=device)
        self.wrench_bias = torch.zeros_like(self.wrench)
        self.gravity_force = torch.zeros(self.n, 1, device=device)
        self.gravity_moment = torch.zeros(self.n, 3, device=device)
        self.raw_wrench = torch.zeros_like(self.wrench)
        self.last_raw_wrench = torch.zeros_like(self.wrench)
        self.filtered_sensor = torch.zeros_like(self.wrench)
        self.hysteresis_sensor = torch.zeros_like(self.wrench)
        self.hysteresis_half_width = torch.tensor(
            [cfg.max_force*cfg.wrench_hysteresis_fraction/2]*3
            + [cfg.max_moment*cfg.wrench_hysteresis_fraction/2]*3,
            device=device)
        # 逐环境传感器滞回半宽与力/力矩观测死区
        self.sensor_hysteresis = torch.zeros_like(self.wrench)
        self.sensor_deadzone = torch.zeros(self.n, 2, device=device)
        # MuJoCo 约束之外由任务施加的轴向接触力（如孔壁摩擦），计入传感
        self.wall_force_z = torch.zeros(self.n, device=device)
        # 传感器下游（工具侧）刚体：质量、质心（工具系，相对工具原点）与绕质心的工具系对角惯量
        self.down_mass = torch.zeros(self.n, 1, device=device)
        self.down_inertia = torch.zeros(self.n, 3, device=device)
        self.calibration = torch.zeros(self.n, 3, device=device)
        self.sensor_error = self.identity.clone()
        self.rotation_bias_q = self.identity.clone()
        self.bias = torch.zeros(self.n, 3, device=device)
        self.delay = torch.zeros(self.n, device=device, dtype=torch.long)
        self.targets_p = torch.zeros(3, self.n, 3, device=device)
        self.targets_q = self.identity.unsqueeze(0).repeat(3, 1, 1)
        self.physics_p_goal = torch.zeros(self.n, 3, device=device)
        self.physics_q_goal = self.identity.clone()
        # 执行器内环：物理步计数、零阶保持相位、反馈/目标延迟（ms）与上一策略目标
        self.tick = torch.zeros_like(self.length)
        self.zoh_phase = torch.zeros_like(self.length)
        self.zoh_period = (round(1 / (cfg.impedance_rate_hz * cfg.physics_dt))
                           if cfg.impedance_rate_hz is not None else 1)
        self.impedance_delay = torch.zeros_like(self.length)
        self.target_delay = torch.zeros_like(self.length)
        self.previous_p_goal = torch.zeros(self.n, 3, device=device)
        self.previous_q_goal = self.identity.clone()
        # 当前策略步内的物理子步序号（主机整数，CUDA Graph 按子步展开捕获）
        self.substep = 0
        self.step_peak_contact = torch.zeros(self.n, device=device)
        self.step_contact_overflow = torch.zeros(self.n, device=device, dtype=torch.bool)
        self.init_actuator()
        # 使用张量视图避免 TorchArray 索引写入触发跨流切换，以便被 CUDA Graph 捕获
        self.applied_wrench = self.sim.data.xfrc_applied[:, self.body_id]
        self.reset_request = torch.zeros(self.n, device=device, dtype=torch.bool)
        self.everyone = torch.arange(self.n, device=device)
        self.step_actions = torch.zeros(self.n, 6, device=device)
        self.observation_noise = (torch.zeros(self.n, 6, device=device),
                                  torch.zeros(self.n, 3, device=device),
                                  torch.zeros(self.n, 3, device=device))
        self.invalidate_graphs()

    # ---- 任务实现 ----
    def build_simulation(self) -> None:
        """建场景并调用 create_simulation；仿真重建（如换间隙）时再次调用"""
        raise NotImplementedError

    def reset_state(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """采样并写入 ids 的新回合状态；物理常量与正向运动学由 finish_reset 统一重算"""
        raise NotImplementedError

    def observations_from_noise(self, noise: torch.Tensor, position_noise: torch.Tensor,
                                rotation_noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def step_outcome(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """策略步结算：奖励、结束标志与信息字典（含 reason、time_outs）"""
        raise NotImplementedError

    def after_physics(self) -> None:
        """物理推进后、结算前的任务记录"""

    # ---- 随机化工具 ----
    def uniform(self, n: int, columns: int, low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(n, columns, generator=self.generator,
                                             device=self.device)

    def constant(self, *values: float) -> torch.Tensor:
        # 重置中复用的设备常量只创建一次，避免每次从分页内存同步拷贝
        tensor = self.constants.get(values)
        if tensor is None:
            tensor = self.constants[values] = torch.tensor(values, device=self.device)
        return tensor

    def curriculum_uniform(self, n: int, columns: int, low: float, high: float,
                           center: float) -> torch.Tensor:
        # 课程难度把采样区间向 center 线性收缩，评估时难度为 1 即全幅
        return center + (self.uniform(n, columns, low, high) - center) * self.difficulty

    def normal(self, n: int, columns: int, std: float) -> torch.Tensor:
        if std == 0:
            return torch.zeros(n, columns, device=self.device)
        return torch.randn(n, columns, generator=self.generator, device=self.device) * std

    def unit_vector(self, n: int) -> torch.Tensor:
        azimuth = self.uniform(n, 1, -math.pi, math.pi)
        z = self.uniform(n, 1, -1., 1.)
        xy = (1-z.square()).clamp_min(0).sqrt()
        return torch.cat((xy*azimuth.cos(), xy*azimuth.sin(), z), dim=-1)

    def sample_wrench_bias(self, n: int, amplitude: float) -> torch.Tensor:
        if self.cfg.wrench_bias_distribution == "per_axis":
            return self.uniform(n, 3, -amplitude, amplitude)
        return SimulationGroup.unit_vector(self, n)*self.uniform(n, 1, 0., amplitude)

    def prepare_model(self, model) -> None:
        """任务在建批量仿真前调整模型（默认不变）"""

    # ---- 仿真构建与重置 ----
    def create_simulation(self, nconmax: int, njmax: int, fields: tuple[str, ...]) -> None:
        """由执行器把工具挂进场景并建批量仿真；fields 为任务需逐环境改写的模型字段"""
        cfg = self.cfg
        self.model = self.build_actuator_model()
        self.prepare_model(self.model)
        self.body_id = self.model.body("tool").id
        self.sim = Simulation(
            self.n, SimulationCfg(nconmax=nconmax, njmax=njmax,
                                 mujoco=MujocoCfg(timestep=cfg.physics_dt, gravity=(0, 0, 0),
                                                 iterations=50, ls_iterations=20)),
            model=self.model, device=self.device,
        )
        # 工具质量与惯量由每种执行器逐回合随机化
        expanded = ("body_mass", "body_inertia", *fields)
        expanded += tuple(name for name in self.actuator_fields() if name not in expanded)
        self.sim.expand_model_fields(expanded)
        self.expanded_fields = expanded
        self.nefc_view = wp.to_torch(self.sim.wp_data.nefc)
        self.nacon_view = wp.to_torch(self.sim.wp_data.nacon)
        self.njmax, self.naconmax = int(self.sim.wp_data.njmax), int(self.sim.wp_data.naconmax)

    def invalidate_graphs(self) -> None:
        """初始化或重建仿真后丢弃全部已捕获的图"""
        for attr in ("physics_graph", "sensor_graph", "physics_rollout_graph", "reset_constants_graph",
                     "masked_reset_graph", "masked_reset_signature", "masked_reset_candidate",
                     "action_graph", "outcome_graph", "outcome_outputs", "physics_graph_signature",
                     "observation_graph", "observation_outputs"):
            setattr(self, attr, None)
        self.outcome_reward_terms = {}

    def warp_on_current_stream(self) -> wp.ScopedStream:
        # 重置中的 torch 与 warp 操作统一排在当前 torch 流上，保证顺序且可整体捕获
        return wp.ScopedStream(warp_stream(torch.cuda.current_stream(self.device)))

    def reset(self, ids: torch.Tensor) -> None:
        with self.warp_on_current_stream():
            self.reset_state(ids)
            self.finish_reset()

    def reset_signature(self) -> tuple[float, ...]:
        """固化进掩码重置图的课程标量"""
        return (self.difficulty, self.noise_scale, self.noise_floor)

    def reset_masked(self, done: torch.Tensor) -> None:
        self.reset_request.copy_(done)
        if not self.cfg.physics_cuda_graph:
            self.masked_reset()
            return
        signature = self.reset_signature()
        if self.masked_reset_graph is not None and signature == self.masked_reset_signature:
            self.masked_reset_graph.replay()
            return
        self.masked_reset()
        if signature == self.masked_reset_candidate:
            with capture_warp_graph(self.device) as graph:
                self.masked_reset(capturing=True)
            self.masked_reset_graph, self.masked_reset_signature = graph, signature
        self.masked_reset_candidate = signature

    def per_env_state(self) -> list[tuple[torch.Tensor, int]]:
        """重置可能改写的逐环境张量及其环境维；广播常量（含 0 步长）不可写而跳过"""
        state = [(self.targets_p, 1), (self.targets_q, 1)]
        tensors = [t for name, t in vars(self).items()
                   if isinstance(t, torch.Tensor) and name not in ("targets_p", "targets_q")]
        tensors += [getattr(self.sim.model, name)[:] for name in self.expanded_fields]
        tensors += [getattr(self.sim.data, name)[:] for name in ("qpos", "qvel", "xfrc_applied")]
        for t in tensors:
            if t.dim() == 0 or 0 in t.stride():
                continue
            if t.shape[0] == self.n:
                state.append((t, 0))
        return state

    def masked_reset(self, capturing: bool = False) -> None:
        mask = self.reset_request
        with nullcontext() if capturing else self.warp_on_current_stream():
            saved = [(t, t.clone(), dim) for t, dim in self.per_env_state()]
            self.reset_state(self.everyone, mask)
            for t, old, dim in saved:
                keep = mask.view(*([1] * dim), -1, *([1] * (t.dim() - dim - 1)))
                t.copy_(torch.where(keep, t, old))
            self.finish_reset(capturing)

    def finish_reset(self, capturing: bool = False) -> None:
        if capturing:
            self.sim.recompute_constants(RecomputeLevel.set_const)
        elif self.reset_constants_graph is not None and self.cfg.physics_cuda_graph:
            self.reset_constants_graph.replay()
        else:
            self.sim.recompute_constants(RecomputeLevel.set_const)
            if self.cfg.physics_cuda_graph:
                with capture_warp_graph(self.device) as graph:
                    self.sim.recompute_constants(RecomputeLevel.set_const)
                self.reset_constants_graph = graph
        mjwarp.forward(self.sim.wp_model, self.sim.wp_data)

    # ---- 回合采样（任务的 reset_state 按自己的顺序调用） ----
    def reset_simulation(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """把 ids（或 mask 选中）环境的 MuJoCo 数据恢复为模型初值"""
        sim = self.sim
        if mask is None:
            sim._reset_mask.fill_(False)
            sim._reset_mask.index_fill_(0, ids, True)
        else:
            sim._reset_mask.copy_(mask)
        mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)

    def sample_grasp(self, ids: torch.Tensor) -> torch.Tensor:
        """夹持位置误差（乘回合噪声系数）写入真实尖端偏置 offset，并返回该误差供任务平移碰撞体"""
        cfg, n = self.cfg, len(ids)
        z_grasp_err = cfg.grasp_position_error if cfg.grasp_z_error is None else cfg.grasp_z_error
        if cfg.grasp_error_distribution == "gaussian":
            grasp_xy = self.normal(n, 2, cfg.grasp_position_error)
            grasp_z = (self.normal(n, 1, z_grasp_err).clamp(-2.5 * z_grasp_err, 2.5 * z_grasp_err)
                       if z_grasp_err > 0 else torch.zeros(n, 1, device=self.device))
            grasp = torch.cat((grasp_xy, grasp_z), dim=-1)
        else:
            grasp = torch.cat((
                self.uniform(n, 2, -cfg.grasp_position_error, cfg.grasp_position_error),
                self.uniform(n, 1, -z_grasp_err, z_grasp_err)), dim=-1)
        grasp = grasp*self.episode_noise_scale[ids, None]
        self.offset[ids] = self.nominal_offset[ids] + grasp
        return grasp

    def sample_sensing(self, ids: torch.Tensor) -> None:
        """力传感器安装旋转误差、姿态观测偏置、力旋量零偏与策略动作延迟"""
        cfg, n = self.cfg, len(ids)
        scale = self.episode_noise_scale[ids, None]
        self.sensor_error[ids] = rotvec_quat(self.uniform(
            n, 3, -cfg.sensor_rotation_error, cfg.sensor_rotation_error)*scale)
        self.rotation_bias_q[ids] = rotvec_quat(self.uniform(
            n, 3, -cfg.rotation_bias, cfg.rotation_bias)*scale)
        if cfg.force_bias or cfg.moment_bias:
            f_bias = self.sample_wrench_bias(n, cfg.force_bias) * scale
            m_bias = self.sample_wrench_bias(n, cfg.moment_bias) * scale
            # 在腕部传感器系注入静态零偏并伴随变换到名义尖端，保留真机横向零偏产生的 r×F 耦合尖端力矩
            r_st = self.nominal_offset[ids] + self.calibration[ids] - self.sensor_offset[ids]
            tip_bias = transform_wrench(f_bias, m_bias, self.sensor_error[ids],
                                        rotate(self.sensor_error[ids], r_st))
            if cfg.moment_bias > 0:
                m_cap = 1.5 * cfg.moment_bias * scale
                m_norm = torch.linalg.vector_norm(tip_bias[:, 3:], dim=-1, keepdim=True).clamp_min(1e-12)
                tip_bias = torch.cat((tip_bias[:, :3],
                                      tip_bias[:, 3:] * torch.minimum(torch.ones_like(m_norm), m_cap / m_norm)), -1)
            self.wrench_bias[ids] = tip_bias
        else:
            self.wrench_bias.index_fill_(0, ids, 0)
        if (cfg.gravity_residual_force_n > 0 or cfg.gravity_residual_moment_nm > 0) and cfg.dynamics != "nominal":
            self.gravity_force[ids] = self.uniform(
                n, 1, -cfg.gravity_residual_force_n, cfg.gravity_residual_force_n) * scale
            self.gravity_moment[ids] = self.uniform(
                n, 3, -cfg.gravity_residual_moment_nm, cfg.gravity_residual_moment_nm) * scale
        else:
            self.gravity_force.index_fill_(0, ids, 0)
            self.gravity_moment.index_fill_(0, ids, 0)
        if cfg.wrench_hysteresis_fraction == 0 or cfg.dynamics == "nominal":
            self.sensor_hysteresis.index_fill_(0, ids, 0)
        elif cfg.dynamics == "real":
            self.sensor_hysteresis[ids] = self.hysteresis_half_width * 0.5
        else:
            self.sensor_hysteresis[ids] = self.uniform(n, 6, 0., 1.) * self.hysteresis_half_width * scale
        if (cfg.force_deadzone == 0 and cfg.moment_deadzone == 0) or cfg.dynamics == "nominal":
            self.sensor_deadzone.index_fill_(0, ids, 0)
        elif cfg.dynamics == "real":
            self.sensor_deadzone[ids] = self.constant(cfg.force_deadzone, cfg.moment_deadzone) * 0.5
        else:
            self.sensor_deadzone[ids] = (
                self.uniform(n, 2, 0., 1.) * self.constant(cfg.force_deadzone, cfg.moment_deadzone) * scale)
        self.delay[ids] = torch.randint(0, 3, (n,), generator=self.generator, device=self.device)
        if cfg.dynamics == "nominal":
            self.delay.index_fill_(0, ids, 0)
        elif cfg.dynamics == "real":
            self.delay.index_fill_(0, ids, 1)

    def sensor_bias(self, q: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        """工具系尖端力旋量偏置：常值零偏 + 相对竖直去皮姿态的重力补偿残差（f_g·Δĝ 与 m_g×Δĝ）"""
        cfg = self.cfg
        wb = self.wrench_bias if ids is None else self.wrench_bias[ids]
        if cfg.gravity_residual_force_n == 0 and cfg.gravity_residual_moment_nm == 0:
            return wb
        g_tare = self.constant(0.0, 0.0, -1.0).expand(len(q), 3)
        dg = rotate(quat_inv(q), g_tare) - g_tare
        gf = self.gravity_force if ids is None else self.gravity_force[ids]
        gm = self.gravity_moment if ids is None else self.gravity_moment[ids]
        b_f = gf * dg
        b_m = torch.linalg.cross(gm, dg)
        return wb + torch.cat((b_f, b_m), dim=-1)

    def place_tool(self, ids: torch.Tensor, pos: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """真实尖端置于 pos、姿态 q 且静止；策略目标与执行器状态从此处开始，返回控制器认为的尖端位置"""
        body_pos = pos - rotate(q, self.offset[ids])
        self.sim.data.qvel[:].index_fill_(0, ids, 0)
        self.sim.data.xfrc_applied[:].index_fill_(0, ids, 0)
        self.set_tool_pose(ids, body_pos, q)
        nominal_tip = tip_pose(body_pos, q, self.nominal_offset[ids] + self.calibration[ids])
        self.targets_p[:, ids] = nominal_tip.unsqueeze(0)
        self.targets_q[:, ids] = q.unsqueeze(0)
        for p_goal, q_goal in ((self.physics_p_goal, self.physics_q_goal),
                               (self.previous_p_goal, self.previous_q_goal)):
            p_goal[ids] = nominal_tip
            q_goal[ids] = q
        self.reset_actuator_state(ids, nominal_tip, q)
        self.reset_control_timing(ids)
        return nominal_tip

    def clear_episode_buffers(self, ids: torch.Tensor) -> None:
        for buffer in (self.length, self.peak_force, self.peak_moment,
                       self.step_peak_force, self.step_peak_moment,
                       self.last_action, self.wrench, self.raw_wrench, self.last_raw_wrench,
                       self.filtered_sensor, self.tick,
                       self.hysteresis_sensor, self.wall_force_z, self.step_peak_contact):
            buffer.index_fill_(0, ids, 0)

    def reset_control_timing(self, ids: torch.Tensor) -> None:
        cfg, n = self.cfg, len(ids)
        # 名义动力学无延迟；实机动力学取实测典型值：闭环反馈 18 ms（受配置区间裁剪）、目标 10 ms
        typical = {"nominal": (0, 0), "real": (18, 10)}.get(cfg.dynamics)
        for index, (buffer, (low, high)) in enumerate(((self.impedance_delay, cfg.impedance_delay_ms),
                                                       (self.target_delay, cfg.target_delay_ms))):
            if high == 0:
                continue
            if typical is None:
                buffer[ids] = torch.randint(low, high + 1, (n,), generator=self.generator, device=self.device)
            else:
                buffer.index_fill_(0, ids, min(max(typical[index], low), high))
        if self.zoh_period > 1 and self.per_env_zoh_phase:
            self.zoh_phase[ids] = torch.randint(0, self.zoh_period, (n,), generator=self.generator,
                                                device=self.device)

    def reset_position_observation(self, ids: torch.Tensor, observed_tip: torch.Tensor) -> None:
        n = len(ids)
        if self.cfg.dynamics == "nominal":
            self.position_delay_frames.index_fill_(0, ids, 0)
        else:
            self.position_delay_frames[ids] = torch.randint(
                0, 2, (n,), generator=self.generator, device=self.device)
        position_noise = self.normal(n, 3, self.cfg.position_noise)*self.episode_noise_scale[ids, None]
        error = self.goal[ids] + self.bias[ids] - observed_tip - position_noise
        self.position_history[ids] = error[:, None, :].expand(-1, 2, -1)
        self.position_history_length[ids] = self.length[ids]

    # ---- 执行器使用的工具侧采样与接触 ----
    def sample_down_mass(self, ids: torch.Tensor) -> None:
        """传感器下游质量与惯量（按配置范围）；下游几何由 sample_sensor_geometry 给出"""
        cfg, n = self.cfg, len(ids)
        self.down_mass[ids] = self.curriculum_uniform(
            n, 1, cfg.down_mass_min_kg, cfg.down_mass_max_kg, (cfg.down_mass_min_kg + cfg.down_mass_max_kg) / 2)
        down_parts = self.uniform(n, 3, 0.00015, 0.00035)
        self.down_inertia[ids] = (down_parts.sum(-1, keepdim=True)-down_parts) * cfg.scale**2
        if cfg.dynamics == "nominal":
            self.down_mass.index_fill_(0, ids, 0.3)
            self.down_inertia.index_fill_(0, ids, 0.0005 * cfg.scale**2)
        elif cfg.dynamics == "real":
            self.down_mass.index_fill_(0, ids, 0.6)

    def sample_sensor_geometry(self, ids: torch.Tensor) -> None:
        """传感器沿轴位于尖端上方 d，下游质心在传感器下方 fraction·d 并有横向偏移；sensor_tip_min_m 为 None 时保持旧模型"""
        cfg, n = self.cfg, len(ids)
        if cfg.sensor_tip_min_m is None:
            return
        fixed = cfg.dynamics in ("nominal", "real")
        mid = lambda low, high: torch.full((n, 1), (low + high) / 2, device=self.device)
        spread = lambda low, high: self.curriculum_uniform(n, 1, low, high, (low + high) / 2)
        d = (mid(cfg.sensor_tip_min_m, cfg.sensor_tip_max_m) if fixed else
             spread(cfg.sensor_tip_min_m, cfg.sensor_tip_max_m)) * cfg.scale
        fraction = (mid(cfg.com_fraction_min, cfg.com_fraction_max) if fixed else
                    spread(cfg.com_fraction_min, cfg.com_fraction_max))
        lateral = (torch.zeros(n, 2, device=self.device) if fixed else
                   self.curriculum_uniform(n, 2, -cfg.com_lateral_m, cfg.com_lateral_m, 0.) * cfg.scale)
        sensor_z = self.nominal_offset[ids, 2:] + d
        self.sensor_offset[ids] = torch.cat((torch.zeros_like(lateral), sensor_z), -1)
        self.com_offset[ids] = torch.cat((lateral, sensor_z - fraction * d), -1)
        # 细杆近似：横向 m*d^2/12，轴向按 2–3.5 cm 半径
        transverse = self.down_mass[ids] * d**2 / 12 * (1.0 if fixed else self.uniform(n, 1, 0.6, 1.4))
        axial = self.down_mass[ids] * (2.5e-4 if fixed else
                                       self.uniform(n, 1, 1e-4, 4e-4)) * cfg.scale**2
        self.down_inertia[ids] = torch.cat((transverse, transverse, axial), -1)

    def sample_wall_friction(self, ids: torch.Tensor) -> None:
        """任务的附加接触（如孔壁摩擦）参数；默认无"""

    def wall_friction_force(self, pos: torch.Tensor, q: torch.Tensor, force_z: torch.Tensor,
                            momentum_z: torch.Tensor) -> torch.Tensor:
        """任务施加在工具上的附加轴向接触力（世界 z），须同时记入 wall_force_z；默认无"""
        return torch.zeros_like(force_z)

    def delayed_goal(self) -> tuple[torch.Tensor, torch.Tensor]:
        """执行器在本物理子步看到的策略目标：新目标在策略步内延迟 target_delay 毫秒才到达（回合开始于策略步边界）"""
        goal_p, goal_q = self.physics_p_goal, self.physics_q_goal
        if self.cfg.target_delay_ms[1]:
            late = (torch.remainder(self.tick, self.cfg.decimation) < self.target_delay).unsqueeze(-1)
            goal_p = torch.where(late, self.previous_p_goal, goal_p)
            goal_q = torch.where(late, self.previous_q_goal, goal_q)
        return goal_p, goal_q

    # ---- 传感与观测 ----
    def update_sensor(self) -> None:
        q, acc, alpha_local, omega_local, constraint_f, contact_m = self.tool_dynamics()
        wall_vec = torch.zeros_like(constraint_f)
        wall_vec[:, 2] = self.wall_force_z
        contact_f = constraint_f + wall_vec
        # 孔壁摩擦作用于真实尖端 offset，同步计入关于工具原点的接触力矩避免倾斜时出现虚假尖端力矩
        contact_m = contact_m + torch.linalg.cross(rotate(q, self.offset), wall_vec)
        self.step_peak_contact.copy_(torch.maximum(
            self.step_peak_contact, torch.linalg.vector_norm(contact_f, dim=-1)))
        inertial_m = rotate(q, self.down_inertia * alpha_local
                            + torch.linalg.cross(omega_local, self.down_inertia * omega_local))
        r = self.com_offset
        acc_com = acc + rotate(q, torch.linalg.cross(alpha_local, r) + torch.linalg.cross(
            omega_local, torch.linalg.cross(omega_local, r)))
        inertial_f = self.down_mass * acc_com
        f = contact_f - inertial_f
        # 关于刚体原点的力矩；等效机械臂惯量不计入腕部传感器负载
        m_origin = contact_m - inertial_m - torch.linalg.cross(rotate(q, r), inertial_f)
        wrist = transform_wrench(f, m_origin, quat_inv(q), self.sensor_offset)
        alpha = 1 - math.exp(-self.cfg.physics_dt / self.cfg.filter_seconds)
        self.filtered_sensor += alpha * (wrist - self.filtered_sensor)
        self.hysteresis_sensor.copy_(play_hysteresis_step(
            self.hysteresis_sensor, self.filtered_sensor, self.sensor_hysteresis))
        r_st = self.nominal_offset + self.calibration - self.sensor_offset
        self.wrench.copy_(transform_wrench(self.hysteresis_sensor[:, :3],
                                          self.hysteresis_sensor[:, 3:],
                                          self.sensor_error, rotate(self.sensor_error, r_st)))
        self.raw_wrench.copy_(transform_wrench(wrist[:, :3], wrist[:, 3:],
                                              self.identity, self.offset - self.sensor_offset))

    def load_force(self) -> torch.Tensor:
        """计入单步峰值载荷的力大小"""
        return torch.linalg.vector_norm(self.raw_wrench[:, :3], dim=-1)

    def physics_sensor(self) -> None:
        self.update_sensor()
        # 缓冲已满时约束会被静默丢弃，必须当作仿真失败处理
        self.step_contact_overflow.logical_or_(
            (self.nefc_view >= self.njmax) | (self.nacon_view >= self.naconmax))
        step_force_norm = self.load_force()
        force_norm = torch.linalg.vector_norm(self.raw_wrench[:, :3], dim=-1)
        moment_norm = torch.linalg.vector_norm(self.raw_wrench[:, 3:], dim=-1)
        self.step_peak_force.copy_(torch.maximum(self.step_peak_force, step_force_norm))
        self.step_peak_moment.copy_(torch.maximum(self.step_peak_moment, moment_norm))
        self.peak_force.copy_(torch.maximum(self.peak_force, force_norm))
        self.peak_moment.copy_(torch.maximum(self.peak_moment, moment_norm))

    def observations(self) -> tuple[torch.Tensor, torch.Tensor]:
        noise_scale = torch.tensor([self.cfg.force_noise]*3 + [self.cfg.moment_noise]*3,
                                   device=self.device)
        noise = torch.randn(self.n, 6, generator=self.generator,
                            device=self.device) * noise_scale*self.episode_noise_scale[:, None]
        position_noise = self.normal(self.n, 3, self.cfg.position_noise)*self.episode_noise_scale[:, None]
        rotation_noise = self.normal(self.n, 3, self.cfg.rotation_noise)*self.episode_noise_scale[:, None]
        self.record_position_observation(position_noise)
        if not self.cfg.observation_cuda_graph:
            return self.observations_from_noise(noise, position_noise, rotation_noise)
        for target, value in zip(self.observation_noise,
                                 (noise, position_noise, rotation_noise), strict=True):
            target.copy_(value)
        if self.observation_graph is None:
            self.observations_from_noise(*self.observation_noise)
            with capture_graph(self.device) as graph:
                outputs = self.observations_from_noise(*self.observation_noise)
            self.observation_graph, self.observation_outputs = graph, outputs
        self.observation_graph.replay()
        assert self.observation_outputs is not None
        # 克隆输出缓冲区，防止外部持有引用时被后续图重放覆盖
        actor, critic = self.observation_outputs
        return actor.clone(), critic.clone()

    def record_position_observation(self, position_noise: torch.Tensor) -> None:
        if not self.cfg.position_observation_delay:
            return
        pos, q, _, _ = self.state()
        observed_tip = tip_pose(pos, q, self.nominal_offset + self.calibration)
        error = self.goal + self.bias - observed_tip - position_noise
        advanced = self.length != self.position_history_length
        history = torch.cat((error[:, None, :], self.position_history[:, :1]), dim=1)
        self.position_history.copy_(torch.where(
            advanced[:, None, None], history, self.position_history))
        self.position_history_length.copy_(self.length)

    # ---- 策略步 ----
    def advance_physics(self) -> None:
        cfg = self.cfg
        signature = (cfg.decimation, cfg.physics_dt, cfg.dynamics, cfg.filter_seconds)
        use_graph = (cfg.physics_cuda_graph and self.physics_graph is not None
                     and self.physics_graph_signature == signature)
        if use_graph and self.physics_rollout_graph is not None and not self.sim.nan_guard.enabled:
            self.physics_rollout_graph.replay()
            return
        self.physics_rollout_graph = None
        for substep in range(cfg.decimation):
            self.substep = substep
            if use_graph:
                assert self.physics_graph is not None
                self.physics_graph.replay()
            else:
                self.physics_control()
            self.sim.step()
            if use_graph:
                assert self.sensor_graph is not None
                self.sensor_graph.replay()
            else:
                self.physics_sensor()
        if cfg.physics_cuda_graph and not use_graph:
            # 先完成首步真实预热再捕获计算图，图捕获本身不推进仿真步
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                control_graph, sensor_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(control_graph, stream=stream):
                    self.physics_control()
                with torch.cuda.graph(sensor_graph, stream=stream):
                    self.physics_sensor()
                torch.cuda.current_stream(self.device).wait_stream(stream)
            self.physics_graph, self.sensor_graph = control_graph, sensor_graph
            self.physics_graph_signature = signature
            if self.sim.use_cuda_graph and self.sim.step_graph is not None and not self.sim.nan_guard.enabled:
                self.physics_rollout_graph = self.capture_rollout_graph()

    def capture_rollout_graph(self) -> torch.cuda.CUDAGraph:
        with capture_warp_graph(self.device) as rollout_graph:
            for substep in range(self.cfg.decimation):
                self.substep = substep
                self.physics_control()
                mjwarp.step(self.sim.wp_model, self.sim.wp_data)
                self.physics_sensor()
        return rollout_graph

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        if not torch.isfinite(actions).all():
            raise FloatingPointError("non-finite policy action; no silent reset")
        return self.finalize(*self.launch(actions))

    def launch(self, actions: torch.Tensor) -> tuple:
        # 只排队 GPU 工作、不做主机同步，使多个形状组可在不同 CUDA 流上并发
        if self.cfg.physics_cuda_graph:
            self.step_actions.copy_(actions)
            if self.action_graph is None:
                self.prepare_actions(self.step_actions)
                with capture_graph(self.device) as graph:
                    self.prepare_actions(self.step_actions)
                self.action_graph = graph
            else:
                self.action_graph.replay()
        else:
            self.prepare_actions(actions)
        self.advance_physics()
        invalid = ~(torch.isfinite(self.sim.data.qpos[:]).all(-1) & torch.isfinite(self.sim.data.qvel[:]).all(-1)
                    & torch.isfinite(self.raw_wrench).all(-1)) | self.step_contact_overflow
        self.after_physics()
        reward, done, info = self.outcome(actions)
        return reward, done, info, invalid, self.last_reward_terms

    def finalize(self, reward: torch.Tensor, done: torch.Tensor, info: dict, invalid: torch.Tensor,
                 terms: dict) -> tuple[torch.Tensor, torch.Tensor, dict]:
        self.last_reward_terms = terms
        failures = int(invalid.sum())
        if failures > 0.01 * self.n:
            raise FloatingPointError(f"invalid physical state in {self.shape}: {failures}/{self.n} environments")
        if failures:
            # 孔内接触偶发数值发散：仅终止该环境并按安全失败处罚，由上层正常重置
            logging.warning("MuJoCo divergence or contact overflow in %s: terminating %d environment(s) as safety failures.",
                            self.shape, failures)
            reward = torch.where(invalid, -self.cfg.safety_failure_penalty, reward)
            done = done | invalid
            info = {key: torch.where(invalid, 0, value).to(value.dtype) if value.is_floating_point()
                    else value for key, value in info.items()}
            info["reason"] = torch.where(invalid, SIMULATION_FAILURE, info["reason"])
            info["time_outs"] = info["time_outs"] & ~invalid
            terms = {key: torch.where(invalid, 0., value) for key, value in self.last_reward_terms.items()}
            terms["safety_failure_penalty"] = torch.where(
                invalid, -self.cfg.safety_failure_penalty, terms["safety_failure_penalty"])
            self.last_reward_terms = terms
        info["simulation_failure"] = invalid
        return reward, done, info

    def outcome(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        if not self.cfg.physics_cuda_graph:
            return self.step_outcome(actions)
        if self.outcome_graph is None:
            result = self.step_outcome(self.step_actions)
            terms = self.last_reward_terms
            with capture_graph(self.device) as graph:
                self.outcome_outputs = self.step_outcome(self.step_actions)
            self.outcome_reward_terms = self.last_reward_terms
            self.last_reward_terms = terms
            self.outcome_graph = graph
            return result
        self.outcome_graph.replay()
        self.last_reward_terms = self.outcome_reward_terms
        assert self.outcome_outputs is not None
        reward, done, info = self.outcome_outputs
        # 图输出下次重放会被覆盖，不能泄露给 rollout 或终局信息的持有者
        return reward.clone(), done.clone(), {key: value.clone() for key, value in info.items()}

    def action_goal(self, pos: torch.Tensor, q: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """策略动作 → 孔系尖端位姿目标：实测尖端位姿上的笛卡尔增量"""
        cfg = self.cfg
        return action_target(tip_pose(pos, q, self.nominal_offset + self.calibration),
                             q, actions, cfg.translation_limit, cfg.rotation_limit)

    def prepare_actions(self, actions: torch.Tensor) -> None:
        self.step_peak_force.zero_()
        self.step_peak_moment.zero_()
        self.step_peak_contact.zero_()
        self.step_contact_overflow.zero_()
        pos, q, _, _ = self.state()
        p_target, q_target = self.action_goal(pos, q, actions)
        self.targets_p.copy_(torch.cat((p_target.unsqueeze(0), self.targets_p[:2]), 0))
        self.targets_q.copy_(torch.cat((q_target.unsqueeze(0), self.targets_q[:2]), 0))
        ids = torch.arange(self.n, device=self.device)
        self.previous_p_goal.copy_(self.physics_p_goal)
        self.previous_q_goal.copy_(self.physics_q_goal)
        self.physics_p_goal.copy_(self.targets_p[self.delay, ids])
        self.physics_q_goal.copy_(self.targets_q[self.delay, ids])