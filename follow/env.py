"""跟随任务的并行仿真组与 rsl_rl 向量环境：执行器跟踪随机 6D 参考轨迹

各量都以当前参考系为准，插入是参考静止于孔的特例（前 13 维与插入逐位同义）：
位置误差 R_refᵀ(p_ref − p̂)、姿态误差 q̂⁻¹q_ref、工具系力旋量、上一步动作、参考步进 T_ref(t−1)⁻¹T_ref(t)
共 MEMORY_DIMS 维进记忆；预瞄 T_ref(t)⁻¹T_ref(t+τ) 只走跳连；动作是沿当前参考系各轴的增量。
场景沿用插入孔板，参考高于板面且偏离超限即终止，全程不接触。
"""

import math
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Callable

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from actuators import compose
from insertion.config import InsertionCfg
from insertion.env.rewards import action_costs
from insertion.geometry import geometry
from insertion.transforms import (
    canonical_quat,
    quat_inv,
    quat_mul,
    quat_rotvec,
    rotate,
    rotvec_quat,
    tip_pose,
)
from simulation import CONTACT_THRESHOLD_N
from simulation.cuda_graph import use_warp_stream_in_torch
from simulation.group import SimulationGroup, wrench_deadzone

from .trajectory import (
    TrajectoryCfg,
    joint_to_tip_trajectory,
    random_pose,
    sample_joint_trajectory,
    sample_trajectory,
)

# 预瞄时刻（策略步，最远 1 s），近密远疏
PREVIEW_STEPS = (1, 2, 3, 4, 6, 8, 12, 16, 25, 50)
# 位姿误差 7 + 力旋量 6 + 上一步动作 6 + 参考步进 6
MEMORY_DIMS = 25
FAILURE_POSITION_M = 0.03
FAILURE_ROTATION_RAD = math.radians(20)
# 跟踪奖励 exp(-误差/尺度)，每秒满分各 1
TRACKING_POSITION_M = 0.005
TRACKING_ROTATION_RAD = math.radians(3)
FAILURE_PENALTY = 10.0
# 参考速度高于此值算运动步（仅用于分段统计）
MOVING_SPEED_MPS = 0.001


def follow_contract() -> dict:
    return {
        "actor": "position error R_ref^T(p_ref - p_hat) 3, canonical q_hat^-1 q_ref 4, tool-frame wrench 6, "
                 "previous action 6, reference step T_ref(t-1)^-1 T_ref(t) 6, preview T_ref(t)^-1 T_ref(t+tau) "
                 "(translation + rotation vector) per tau, then plant features when privileged",
        "memory_dims": MEMORY_DIMS, "preview_steps": PREVIEW_STEPS,
        "action": "increments along the current reference axes, rotation left-multiplied about the nominal tip",
        "failure_position_m": FAILURE_POSITION_M, "failure_rotation_rad": FAILURE_ROTATION_RAD,
        "tracking_position_m": TRACKING_POSITION_M, "tracking_rotation_rad": TRACKING_ROTATION_RAD,
        "failure_penalty": FAILURE_PENALTY, "end_of_trajectory": "time-out, bootstrapped",
    }


class FollowGroup(SimulationGroup):
    if TYPE_CHECKING:
        controller_tip: Callable[[torch.Tensor], torch.Tensor]
        fast_kinematics: Any
        base_p: torch.Tensor
        base_r: torch.Tensor

    def __init__(self, shape: str, cfg: InsertionCfg, trajectory: TrajectoryCfg, device: str):
        if (not trajectory.joint_space and trajectory.initial_gap_max_m == 0
                and trajectory.z_min_m - trajectory.failure_position_m < 0.01 * cfg.scale):
            raise ValueError("reference must stay high enough above the plate to never touch it")
        self.trajectory = trajectory
        self.failure_penalty = FAILURE_PENALTY
        self.episode_steps = math.ceil(cfg.episode_seconds / trajectory.dt)
        super().__init__(shape, cfg, device)
        # 执行器特征里的孔壁摩擦一项，跟随中恒为 0
        self.wall_friction = torch.zeros(self.n, device=device)
        self.episode_gap = torch.zeros(self.n, dtype=torch.bool, device=device)
        length = self.episode_steps + PREVIEW_STEPS[-1] + 1
        self.reference_p = torch.zeros(self.n, length, 3, device=device)
        self.reference_q = self.identity[:, None].repeat(1, length, 1)
        self.reference_offsets = torch.tensor((-1, 0, *PREVIEW_STEPS), device=device)
        self.reset(self.everyone)

    def prepare_model(self, model) -> None:
        if self.trajectory.joint_space or self.trajectory.initial_gap_max_m > 0:
            # 关节空间或大间隔自由跟随覆盖大工作空间，关闭无关孔板碰撞体以防误碰
            mask = model.geom_bodyid == model.body("hole").id
            model.geom_contype[mask] = 0
            model.geom_conaffinity[mask] = 0

    def build_simulation(self) -> None:
        cfg = self.cfg
        self.geometry = geometry(self.shape, cfg.clearance, cfg.scale, cfg.circle_sides,
                                 cfg.plate_outer_radius_m, hole_depth_m=cfg.hole_depth_m)
        ncon, nj = self.geometry.definition.contact_limits(False)
        self.create_simulation(ncon, nj, ())

    def reset_masked(self, done: torch.Tensor) -> None:
        if self.trajectory.joint_space:
            # 关节空间轨迹只为已结束的环境做正运动学，避免每步对整组做全长 FK 与复制
            ids = done.nonzero().flatten()
            if len(ids):
                self.reset(ids)
            return
        super().reset_masked(done)

    def reference_window(self) -> tuple[torch.Tensor, torch.Tensor]:
        """参考在 t-1、t 与各预瞄时刻的位姿，t 为当前步数"""
        index = (self.length[:, None] + self.reference_offsets).clamp(0, self.reference_p.shape[1] - 1)
        p = self.reference_p.gather(1, index[..., None].expand(-1, -1, 3))
        q = self.reference_q.gather(1, index[..., None].expand(-1, -1, 4))
        return p, q

    def reference_features(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        previous = quat_inv(q[:, 0])
        step = torch.cat((rotate(previous, p[:, 1] - p[:, 0]), quat_rotvec(quat_mul(previous, q[:, 1]))), -1)
        current = quat_inv(q[:, 1:2]).expand(-1, len(PREVIEW_STEPS), -1)
        preview = torch.cat((rotate(current, p[:, 2:] - p[:, 1:2]), quat_rotvec(quat_mul(current, q[:, 2:]))), -1)
        return torch.cat((step, preview.flatten(1)), -1)

    @staticmethod
    def pose_error(tip: torch.Tensor, q: torch.Tensor, ref_p: torch.Tensor, ref_q: torch.Tensor) -> torch.Tensor:
        return torch.cat((rotate(quat_inv(ref_q), ref_p - tip), canonical_quat(quat_mul(quat_inv(q), ref_q))), -1)

    def reset_state(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        cfg, n = self.cfg, len(ids)
        self.episode_noise_scale.index_fill_(0, ids, self.noise_scale)
        self.reset_simulation(ids, mask)
        self.sample_actuator(ids)
        self.sample_grasp(ids)
        self.calibration[ids] = self.uniform(n, 3, -cfg.tip_calibration_error, cfg.tip_calibration_error) \
            * self.episode_noise_scale[ids, None]
        self.sample_sensing(ids)
        if self.trajectory.joint_space:
            controller_tip = self.controller_tip(ids)
            q_traj = sample_joint_trajectory(self.trajectory, self.fast_kinematics, controller_tip,
                                             self.reference_p.shape[1], self.generator)
            p, q = joint_to_tip_trajectory(q_traj, self.fast_kinematics, controller_tip,
                                           self.base_p[ids], self.base_r[ids])
            self.reference_p[ids] = p
            self.reference_q[ids] = q
            # 直接写入起始关节角：精确命中起点且无需逆解，任意关节箱构型都不翻分支
            nominal_tip, start_q = p[:, 0], q[:, 0]
            self.sim.data.qvel[:].index_fill_(0, ids, 0)
            self.sim.data.xfrc_applied[:].index_fill_(0, ids, 0)
            self.sim.data.qpos[:][ids] = q_traj[:, 0]
            self.targets_p[:, ids] = nominal_tip.unsqueeze(0)
            self.targets_q[:, ids] = start_q.unsqueeze(0)
            for p_goal, q_goal in ((self.physics_p_goal, self.physics_q_goal),
                                   (self.previous_p_goal, self.previous_q_goal)):
                p_goal[ids] = nominal_tip
                q_goal[ids] = start_q
            self.reset_actuator_state(ids, nominal_tip, start_q)
        else:
            start_p, start_q = random_pose(self.trajectory, (n,), self.generator, torch.device(self.device))
            p, q = sample_trajectory(self.trajectory, start_p, start_q, self.reference_p.shape[1], self.generator)
            if self.trajectory.static_target_prob > 0:
                static = self.uniform(n, 1, 0., 1.)[:, 0] < self.trajectory.static_target_prob
                p = torch.where(static[:, None, None], start_p[:, None], p)
                q = torch.where(static[:, None, None], start_q[:, None], q)
            self.reference_p[ids] = p
            self.reference_q[ids] = q
            spawn_p, spawn_q = start_p, start_q
            if self.trajectory.initial_gap_max_m > 0 and self.trajectory.initial_gap_prob > 0:
                gap_mask = self.uniform(n, 1, 0., 1.)[:, 0] < self.trajectory.initial_gap_prob
                max_m = self.trajectory.initial_gap_max_m
                near = self.uniform(n, 1, 0., 1.)[:, 0] < 0.5
                dist = torch.where(
                    near,
                    self.uniform(n, 1, 0., 0.2 * max_m)[:, 0],
                    self.uniform(n, 1, 0.2 * max_m, max_m)[:, 0],
                ) * self.difficulty
                spawn_p = start_p + torch.where(gap_mask[:, None], self.unit_vector(n) * dist[:, None], 0.)
                if self.trajectory.initial_gap_rot_rad > 0:
                    ang = self.uniform(n, 1, 0., self.trajectory.initial_gap_rot_rad)[:, 0] * self.difficulty
                    rot_delta = rotvec_quat(torch.where(gap_mask[:, None], self.unit_vector(n) * ang[:, None], 0.))
                    spawn_q = canonical_quat(quat_mul(rot_delta, start_q))
                self.episode_gap[ids] = gap_mask
            else:
                self.episode_gap.index_fill_(0, ids, False)
            # 控制器认为的尖端（名义偏置加标定）落在 spawn_p
            tip = spawn_p + rotate(spawn_q, self.offset[ids] - self.nominal_offset[ids] - self.calibration[ids])
            nominal_tip = self.place_tool(ids, tip, spawn_q)
        self.clear_episode_buffers(ids)
        if cfg.position_observation_delay:
            self.reset_position_observation(ids, nominal_tip)

    def reset_position_observation(self, ids: torch.Tensor, observed_tip: torch.Tensor) -> None:
        # 参考由软件即时给出，延迟只作用于测得的尖端位置
        n = len(ids)
        self.position_delay_frames[ids] = torch.randint(0, 2, (n,), generator=self.generator, device=self.device)
        noise = self.normal(n, 3, self.cfg.position_noise) * self.episode_noise_scale[ids, None]
        self.position_history[ids] = (observed_tip + noise)[:, None].expand(-1, 2, -1)
        self.position_history_length[ids] = self.length[ids]

    def record_position_observation(self, position_noise: torch.Tensor) -> None:
        if not self.cfg.position_observation_delay:
            return
        pos, q, _, _ = self.state()
        measured = tip_pose(pos, q, self.nominal_offset + self.calibration) + position_noise
        advanced = self.length != self.position_history_length
        history = torch.cat((measured[:, None], self.position_history[:, :1]), dim=1)
        self.position_history.copy_(torch.where(advanced[:, None, None], history, self.position_history))
        self.position_history_length.copy_(self.length)

    def observations_from_noise(self, noise: torch.Tensor, position_noise: torch.Tensor,
                                rotation_noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        pos, q, v, omega = self.state()
        tip = tip_pose(pos, q, self.nominal_offset + self.calibration)
        measured = tip + position_noise
        if cfg.position_observation_delay:
            measured = self.position_history.gather(
                1, self.position_delay_frames[:, None, None].expand(-1, 1, 3)).squeeze(1)
        measured_q = quat_mul(rotvec_quat(rotation_noise), quat_mul(self.rotation_bias_q, q))
        p, q_window = self.reference_window()
        ref_p, ref_q = p[:, 1], q_window[:, 1]
        reference = self.reference_features(p, q_window)
        sensed_wrench = self.wrench + self.wrench_bias + noise
        if cfg.force_deadzone > 0 or cfg.moment_deadzone > 0:
            sensed_wrench = wrench_deadzone(sensed_wrench, self.sensor_deadzone)
        actor = torch.cat((self.pose_error(measured, measured_q, ref_p, ref_q),
                           sensed_wrench, self.last_action, reference), -1)
        frame = quat_inv(ref_q)
        critic = [self.pose_error(tip, q, ref_p, ref_q), self.raw_wrench, self.last_action, reference,
                  rotate(frame, v), rotate(frame, omega), *self.critic_head(), self.down_mass, self.down_inertia,
                  self.calibration, quat_rotvec(self.sensor_error), self.offset - self.nominal_offset,
                  *self.critic_tail(), self.impedance_delay[:, None] / 10, self.target_delay[:, None] / 10]
        features = self.plant_features()
        if cfg.privileged_actor:
            actor = torch.cat((actor, features), -1)
        return actor, torch.cat((*critic, features), -1)

    def prepare_actions(self, actions: torch.Tensor) -> None:
        _, q = self.reference_window()
        frame = q[:, 1]
        super().prepare_actions(torch.cat((rotate(frame, actions[:, :3]), rotate(frame, actions[:, 3:])), -1))

    def step_outcome(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        cfg = self.cfg
        dt = cfg.physics_dt * cfg.decimation
        pos, q, _, _ = self.state()
        self.length += 1
        p, q_window = self.reference_window()
        ref_p, ref_q = p[:, 1], q_window[:, 1]
        # 奖励按无噪声的名义尖端（控制器认为的尖端）计算
        tip = tip_pose(pos, q, self.nominal_offset + self.calibration)
        position_error = torch.linalg.vector_norm(ref_p - tip, dim=-1)
        rotation_error = torch.linalg.vector_norm(quat_rotvec(quat_mul(quat_inv(q), ref_q)), dim=-1)
        failed = ((position_error > self.trajectory.failure_position_m * cfg.scale)
                  | (rotation_error > self.trajectory.failure_rotation_rad))
        timeout = self.length >= self.episode_steps
        _, change = action_costs(cfg, actions, self.last_action, self.step_peak_contact > CONTACT_THRESHOLD_N)
        terms = {
            "position_tracking": dt * torch.exp(-position_error / (TRACKING_POSITION_M * cfg.scale)),
            "rotation_tracking": dt * torch.exp(-rotation_error / TRACKING_ROTATION_RAD),
            "action_change_penalty": -dt * change,
            "safety_failure_penalty": -self.failure_penalty * failed.float(),
        }
        self.last_reward_terms = terms
        reward = torch.stack(list(terms.values())).sum(0)
        self.last_action.copy_(actions)
        moving = torch.linalg.vector_norm(p[:, 1] - p[:, 0], dim=-1) > MOVING_SPEED_MPS * dt
        info = {"reason": torch.where(failed, 3, torch.where(timeout, 4, 0)),
                "time_outs": timeout & ~failed, "length": self.length.clone(),
                "position_error_m": position_error, "rotation_error_rad": rotation_error,
                "moving": moving, "gap": self.episode_gap.clone()}
        return reward, failed | timeout, info


class FollowEnv(VecEnv):
    def __init__(self, cfg: InsertionCfg, trajectory: TrajectoryCfg, device: str = "cuda:0",
                 curriculum_steps: int = 64000):
        if torch.device(device).type == "cuda":
            use_warp_stream_in_torch(device)
        self.cfg = {"environment": asdict(cfg), "trajectory": asdict(trajectory)}
        self.device = device
        self.group = compose(cfg.actuator, FollowGroup)(cfg.shapes[0], cfg, trajectory, device)
        self.num_envs, self.num_actions = self.group.n, 6
        self.max_episode_length = self.group.episode_steps
        self.episode_length_buf = torch.zeros(self.num_envs, device=device, dtype=torch.long)
        self.curriculum_steps = curriculum_steps
        self.policy_steps = 0

    def get_observations(self) -> TensorDict:
        actor, critic = self.group.observations()
        return TensorDict({"actor": actor, "critic": critic}, [self.num_envs])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if actions.shape != (self.num_envs, 6):
            raise ValueError(f"expected {(self.num_envs, 6)} action, got {actions.shape}")
        group = self.group
        reward, done, info = group.step(actions)
        self.policy_steps += 1
        if group.cfg.training:
            # 难度按 5% 一档推进，掩码重置图只在换档时重新捕获
            group.difficulty = math.floor(20 * min(1., self.policy_steps / self.curriculum_steps)) / 20
        moving = info["moving"].float()

        def masked_mean(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return (values * weight).sum() / weight.sum().clamp_min(1.)

        position_mm, rotation_deg = info["position_error_m"] * 1000, torch.rad2deg(info["rotation_error_rad"])
        logs = {f"reward/{key}": value.mean() for key, value in group.last_reward_terms.items()}
        logs.update({
            "tracking/position_error_mm": position_mm.mean(),
            "tracking/rotation_error_deg": rotation_deg.mean(),
            "tracking/moving_position_error_mm": masked_mean(position_mm, moving),
            "tracking/still_position_error_mm": masked_mean(position_mm, 1 - moving),
            "tracking/moving_rotation_error_deg": masked_mean(rotation_deg, moving),
            "tracking/still_rotation_error_deg": masked_mean(rotation_deg, 1 - moving),
            "tracking/moving_fraction": moving.mean(),
            "episode/failures_per_1000_env_steps": (info["reason"] == 3).float().mean() * 1000,
            "episode/simulation_failures": info["simulation_failure"].float().sum(),
            "curriculum/difficulty": torch.tensor(group.difficulty, device=self.device),
        })
        group.reset_masked(done)
        self.episode_length_buf.copy_(group.length)
        return self.get_observations(), reward, done, {"time_outs": info["time_outs"], "log": logs}
