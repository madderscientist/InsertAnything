"""六弹簧浮体执行器：单一自由刚体经 6D 阻抗弹簧（或 200 Hz 隐式导纳外环 + 1 kHz 解耦内环）驱动

支持 tip_com（质心在名义尖端）、静摩擦死区、内环状态反馈延迟、增益系旋转与导纳内环刚度随机化。
"""

import math
from typing import TYPE_CHECKING

import torch
from mujoco import MjModel

from insertion.geometry import build_model
from insertion.transforms import (
    canonical_quat,
    quat_inv,
    quat_mul,
    quat_rotvec,
    rotate,
    rotvec_quat,
)

from ..admittance import (
    ADMITTANCE_INERTIA_KGM2,
    ADMITTANCE_INNER_KP,
    AdmittanceOuter,
    matrix_quat,
    quat_matrix,
)
from ..base import PLANT_FEATURES, Actuator

if TYPE_CHECKING:
    from simulation.group import SimulationGroup as _HostBase
else:
    _HostBase = Actuator


class SixSpring(_HostBase):
    def init_actuator(self) -> None:
        cfg, device, n = self.cfg, self.device, self.n
        low, high, rot_low, rot_high = cfg.train_stiffness
        self.plant_center = torch.tensor(
            [math.log(low * high) / 2] * 3 + [math.log(rot_low * rot_high) / 2] * 3, device=device)
        self.stiction_scale = torch.tensor([3.] * 3 + [0.25] * 3, device=device)
        self.k = torch.zeros(n, 6, device=device)
        self.d = torch.zeros_like(self.k)
        self.stiction = torch.zeros_like(self.k)
        self.damping_ratio = torch.ones_like(self.k)
        self.gain_q = self.identity.clone()
        self.mass = torch.ones(n, 1, device=device)
        self.apparent_mass = torch.ones(n, 1, device=device)
        self.inertia = torch.zeros(n, 3, device=device)
        # 本体坐标系中的质心；xfrc_applied 作用于质心
        self.com_local = torch.zeros(n, 3, device=device)
        if cfg.tip_com:
            self.com_local[:, 2] = -0.05 * cfg.scale
        self.held_wrench = torch.zeros(n, 6, device=device)
        self.feedback_history = torch.zeros(n, cfg.impedance_delay_ms[1] + 1, 13, device=device)
        self.adm_period = round(0.005 / cfg.physics_dt)
        self.admittance = (AdmittanceOuter(n, self.adm_period * cfg.physics_dt, device)
                           if cfg.six_admittance else None)
        self.adm_p_ref = torch.zeros(n, 3, device=device)
        self.adm_q_ref = self.identity.clone()
        self.adm_ff = torch.zeros(n, 6, device=device)
        self.inner_kp = torch.zeros(n, 6, device=device)
        self.inner_d = torch.zeros(n, 6, device=device)

    def build_actuator_model(self) -> MjModel:
        return build_model(self.geometry, -0.05 * self.cfg.scale if self.cfg.tip_com else 0.0)

    def _log_sample(self, n: int, columns: int, bounds: tuple[float, ...]) -> torch.Tensor:
        low, high = math.log(bounds[0]), math.log(bounds[1])
        if self.cfg.dynamics in ("nominal", "real"):
            return torch.full((n, columns), math.exp((low + high) / 2), device=self.device)
        return self.curriculum_uniform(n, columns, low, high, (low + high) / 2).exp()

    def sample_actuator(self, ids: torch.Tensor) -> None:
        n, cfg = len(ids), self.cfg
        fixed = cfg.dynamics in ("nominal", "real")
        stiffness_map = {
            "train": cfg.train_stiffness, "soft": (120., 600., 1.5, 3.),
            "stiff": (3000., 5000., 15., 22.), "real": (650., 650., 4.8, 4.8),
            "nominal": (1500., 1500., 8., 8.),
        }
        low, high, rot_low, rot_high = stiffness_map[cfg.dynamics]
        if cfg.dynamics == "train":
            k = torch.cat((self.uniform(n, 3, math.log(low), math.log(high)).exp(),
                           self.uniform(n, 3, math.log(rot_low), math.log(rot_high)).exp()), -1)
            if cfg.training:
                center = self.constant(*[math.sqrt(low * high)] * 3, *[math.sqrt(rot_low * rot_high)] * 3)
                k = center * (k / center) ** self.difficulty
            self.k[ids] = k
        else:
            self.k[ids] = torch.cat((self.uniform(n, 3, low, high), self.uniform(n, 3, rot_low, rot_high)), -1)

        if cfg.tip_com:
            mass_val = self._log_sample(n, 1, (cfg.mass_min_kg, cfg.mass_max_kg))
            self.mass[ids] = mass_val
        else:
            self.mass[ids] = torch.ones(n, 1, device=self.device) if fixed else self.uniform(n, 1, 0.7, 1.5)
        self.apparent_mass[ids] = self.mass[ids]

        if cfg.inertia_min_kgm2 is not None and cfg.inertia_max_kgm2 is not None:
            self.inertia[ids] = self._log_sample(n, 1, (cfg.inertia_min_kgm2, cfg.inertia_max_kgm2)).expand(n, 3) * cfg.scale**2
        elif cfg.dynamics == "nominal":
            self.inertia.index_fill_(0, ids, 0.003 * cfg.scale**2)
        elif cfg.dynamics == "real":
            self.inertia.index_fill_(0, ids, 0.0024 * cfg.scale**2)
        else:
            parts = self.uniform(n, 3, 0.001, 0.0025)
            self.inertia[ids] = (parts.sum(-1, keepdim=True) - parts) * cfg.scale**2

        inertia6 = torch.cat((self.apparent_mass[ids].expand(n, 3), self.inertia[ids]), -1)
        if cfg.dynamics == "nominal":
            self.damping_ratio.index_fill_(0, ids, 1.)
        elif cfg.dynamics == "real" and not cfg.tip_com:
            self.damping_ratio[ids] = self.constant(*[0.35] * 3, *[0.5] * 3)
        else:
            center_d = min(max(1.0, cfg.damping_ratio_min), cfg.damping_ratio_max)
            self.damping_ratio[ids] = self.curriculum_uniform(n, 6, cfg.damping_ratio_min, cfg.damping_ratio_max, center_d)
        self.d[ids] = 2 * torch.sqrt(self.k[ids] * inertia6) * self.damping_ratio[ids]
        self.gain_q[ids] = (self.identity[ids] if fixed
                            else rotvec_quat(self.uniform(n, 3, -cfg.gain_rotation_rad, cfg.gain_rotation_rad)))
        self.sample_down_mass(ids)
        self.sample_sensor_geometry(ids)

        stiction_z = cfg.stiction_force if cfg.stiction_force_z is None else cfg.stiction_force_z
        stiction_xy = cfg.stiction_moment if cfg.stiction_moment_xy is None else cfg.stiction_moment_xy
        upper = [cfg.stiction_force] * 2 + [stiction_z] + [stiction_xy] * 2 + [cfg.stiction_moment]
        if cfg.dynamics == "nominal" or not any(x > 0 for x in upper):
            self.stiction.index_fill_(0, ids, 0)
        elif cfg.dynamics == "real":
            self.stiction[ids] = self.constant(*upper) * 0.5
        else:
            self.stiction[ids] = self.uniform(n, 6, 0., 1.) * self.constant(*upper) * self.difficulty
        self.sample_wall_friction(ids)

        if self.admittance is not None:
            c, stiffness = self.admittance, cfg.piper_admittance_stiffness
            c.mass[ids] = self._log_sample(n, 1, cfg.piper_admittance_mass_kg).double()
            c.inertia[ids] = self._log_sample(n, 1, cfg.piper_admittance_inertia_kgm2).double()
            c.outer_kp[ids] = torch.cat((
                self._log_sample(n, 1, stiffness[:2]).expand(n, 3),
                self._log_sample(n, 1, stiffness[2:]).expand(n, 3)), -1).double()
            if cfg.piper_admittance_inner_stiffness is not None:
                if fixed:
                    c.inner_floor[ids] = self.constant(
                        *([ADMITTANCE_INNER_KP[0]] * 3 + [ADMITTANCE_INNER_KP[1]] * 3)).double()
                else:
                    s = cfg.piper_admittance_inner_stiffness
                    c.inner_floor[ids] = torch.cat((
                        self._log_sample(n, 1, s[:2]).expand(n, 3),
                        self._log_sample(n, 1, s[2:]).expand(n, 3)), -1).double()
            self.k[ids] = c.outer_kp[ids].float()
            d_v, d_w = c.damping()
            self.d[ids] = torch.cat((d_v[ids].expand(n, 3), d_w[ids].expand(n, 3)), -1).float()
            self.apparent_mass[ids] = c.mass[ids].float()
            inner_kp = c.inner_kp(ids).float()
            self.inner_kp[ids] = inner_kp
            phys = torch.cat((self.mass[ids].expand(n, 3), self.inertia[ids]), -1)
            self.inner_d[ids] = 2 * 0.85 * (inner_kp * phys).sqrt()

        self.sim.model.body_mass[:][ids, self.body_id] = self.mass[ids, 0]
        self.sim.model.body_inertia[:][ids, self.body_id] = self.inertia[ids]

    def set_tool_pose(self, ids: torch.Tensor, body_pos: torch.Tensor, q: torch.Tensor) -> None:
        qpos = self.sim.data.qpos[:]
        qpos[ids, :3] = body_pos
        qpos[ids, 3:7] = q

    def reset_actuator_state(self, ids: torch.Tensor, nominal_tip: torch.Tensor, q: torch.Tensor) -> None:
        wrench0 = (self.sensor_bias(q, ids) if self.admittance is not None
                   else torch.zeros(len(ids), 6, device=self.device))
        self.feedback_history[ids] = torch.cat((nominal_tip, q, wrench0), -1).unsqueeze(1)
        self.held_wrench.index_fill_(0, ids, 0)
        if self.admittance is not None:
            self.admittance.reset(ids)
            self.adm_p_ref[ids] = nominal_tip
            self.adm_q_ref[ids] = q
            self.adm_ff.index_fill_(0, ids, 0)

    def per_env_state(self) -> list[tuple[torch.Tensor, int]]:
        state = super().per_env_state()
        if self.admittance is not None:
            state.extend(self.admittance.per_env_state())
        return state

    def restore_actuator_model(self) -> None:
        self.sim.model.body_mass[:, self.body_id] = self.mass[:, 0]
        self.sim.model.body_inertia[:, self.body_id] = self.inertia

    def state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = self.sim.data.qpos[:, :3]
        q = canonical_quat(self.sim.data.qpos[:, 3:7])
        return pos, q, self.sim.data.qvel[:, :3], rotate(q, self.sim.data.qvel[:, 3:6])

    def impedance(self, error: torch.Tensor, velocity: torch.Tensor, part: slice) -> torch.Tensor:
        frame_inv = quat_inv(self.gain_q)
        local_e, local_v = rotate(frame_inv, error), rotate(frame_inv, velocity)
        spring = self.k[:, part] * local_e
        spring = spring.sign() * (spring.abs() - self.stiction[:, part]).clamp_min(0.)
        return rotate(self.gain_q, spring - self.d[:, part] * local_v)

    def tool_dynamics(self) -> tuple[torch.Tensor, ...]:
        _, q, _, _ = self.state()
        data = self.sim.data
        return (q, data.qacc[:, :3], data.qacc[:, 3:6], data.qvel[:, 3:6],
                data.qfrc_constraint[:, :3], rotate(q, data.qfrc_constraint[:, 3:6]))

    def critic_head(self) -> tuple[torch.Tensor, ...]:
        return self.k, self.d, self.apparent_mass, self.inertia

    def critic_tail(self) -> tuple[torch.Tensor, ...]:
        if self.admittance is not None:
            return self.mass, (self.admittance.inertia / ADMITTANCE_INERTIA_KGM2).log2().float()
        return ()

    def plant_features(self) -> torch.Tensor:
        s = self.cfg.scale
        features = torch.cat((
            self.k.log() - self.plant_center, self.damping_ratio - 1,
            self.apparent_mass.log(), self.mass.log(), (self.inertia / (0.003 * s**2)).log(),
            self.down_mass - 0.65, (self.down_inertia / (1e-3 * s**2)).clamp_min(1e-6).log(),
            self.com_offset / (0.1 * s), self.sensor_offset / (0.1 * s),
            self.delay.float().unsqueeze(-1), self.stiction / self.stiction_scale,
            self.wall_friction.unsqueeze(-1) / 2, quat_rotvec(self.gain_q)), -1)
        assert features.shape[-1] == PLANT_FEATURES
        if self.admittance is not None:
            return torch.cat((features, (self.admittance.inertia / ADMITTANCE_INERTIA_KGM2).log2().float()), -1)
        return features

    def _delayed_feedback(self, current: torch.Tensor) -> torch.Tensor:
        if not self.cfg.impedance_delay_ms[1]:
            return current
        length = self.feedback_history.shape[1]
        self.feedback_history[self.everyone, torch.remainder(self.tick, length)] = current
        return self.feedback_history[self.everyone, torch.remainder(self.tick - self.impedance_delay, length)]

    def physics_control(self) -> None:
        cfg = self.cfg
        goal_p, goal_q = self.delayed_goal()
        pos, q, v, omega = self.state()
        r_ct = rotate(q, self.nominal_offset + self.calibration)
        p_tip = pos + r_ct
        v_tip = v + torch.linalg.cross(omega, r_ct)

        if self.admittance is not None:
            # 200 Hz 隐式导纳外环 + 1 kHz 解耦内环：位姿与外力反馈按 impedance_delay_ms 延迟，本地阻尼零延迟
            sensed = self._delayed_feedback(torch.cat((p_tip, q, self.wrench + self.sensor_bias(q)), -1))
            sensed_p, sensed_q, sensed_wrench = sensed.split((3, 4, 6), -1)
            if self.substep % self.adm_period == 0:
                p_ref, r_ref, ff = self.admittance.step(
                    goal_p, quat_matrix(goal_q), sensed_p, quat_matrix(sensed_q),
                    sensed_wrench, self.mass, self.inertia[:, :1])
                self.adm_p_ref.copy_(p_ref.float())
                self.adm_q_ref.copy_(matrix_quat(r_ref).float())
                self.adm_ff.copy_(ff.float())
            angular_error = quat_rotvec(quat_mul(self.adm_q_ref, quat_inv(sensed_q)))
            drive_f = self.inner_kp[:, :3] * (self.adm_p_ref - sensed_p) + self.inner_d[:, :3] * self.adm_ff[:, :3]
            drive_f = drive_f.sign() * (drive_f.abs() - self.stiction[:, :3]).clamp_min(0.)
            force = (drive_f - self.inner_d[:, :3] * v_tip).clamp(-40, 40)
            drive_m = self.inner_kp[:, 3:] * angular_error + self.inner_d[:, 3:] * self.adm_ff[:, 3:]
            drive_m = drive_m.sign() * (drive_m.abs() - self.stiction[:, 3:]).clamp_min(0.)
            moment_tip = (drive_m - self.inner_d[:, 3:] * omega).clamp(-3, 3)
        else:
            sensed = self._delayed_feedback(torch.cat((p_tip, q, v_tip, omega), -1))
            sensed_p, sensed_q, sensed_v, sensed_w = sensed.split((3, 4, 3, 3), -1)
            angular_error = quat_rotvec(quat_mul(goal_q, quat_inv(sensed_q)))
            force = self.impedance(goal_p - sensed_p, sensed_v, slice(0, 3)).clamp(-40, 40)
            moment_tip = self.impedance(angular_error, sensed_w, slice(3, 6)).clamp(-3, 3)
            if self.zoh_period > 1:
                update = (torch.remainder(self.tick + self.zoh_phase, self.zoh_period) == 0).unsqueeze(-1)
                self.held_wrench.copy_(torch.where(update, torch.cat((force, moment_tip), -1), self.held_wrench))
                force, moment_tip = self.held_wrench[:, :3], self.held_wrench[:, 3:]

        self.tick.add_(1)
        wall_f = self.wall_friction_force(pos, q, force[:, 2], self.mass[:, 0] * v[:, 2])
        wall_vec = torch.zeros_like(force)
        wall_vec[:, 2] = wall_f
        self.applied_wrench[:, :3].copy_(force + wall_vec)
        com_world = rotate(q, self.com_local) if cfg.tip_com else torch.zeros_like(r_ct)
        # 孔壁摩擦作用于真实尖端 offset，驱动力作用于控制器名义尖端 r_ct，均换算到刚体质心 com_world
        self.applied_wrench[:, 3:].copy_(
            moment_tip + torch.linalg.cross(r_ct - com_world, force)
            + torch.linalg.cross(rotate(q, self.offset) - com_world, wall_vec))

    def advance_physics(self) -> None:
        if self.admittance is None:
            super().advance_physics()
            return
        if self.physics_rollout_graph is not None and not self.sim.nan_guard.enabled:
            self.physics_rollout_graph.replay()
            return
        for substep in range(self.cfg.decimation):
            self.substep = substep
            self.physics_control()
            self.sim.step()
            self.physics_sensor()
        if (self.cfg.physics_cuda_graph and self.sim.use_cuda_graph and self.sim.step_graph is not None
                and not self.sim.nan_guard.enabled):
            self.physics_rollout_graph = self.capture_rollout_graph()

