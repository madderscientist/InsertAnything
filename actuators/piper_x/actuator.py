"""PiPER-X 整臂执行器：厂商六轴臂 + PX6D-75A 力传感器 + 夹爪模型，由真机 200 Hz 解耦/导纳 MIT 控制器驱动

控制律（control.py `DecoupledMIT`）在基座系中按真机定型包逐项计算：
关节反馈延迟 impedance_delay_ms、策略目标延迟 target_delay_ms，200 Hz 零阶保持（相位固定在策略步边界，
CUDA Graph 静态展开）；电机 FOC 层载波弹簧与残余力矩按 1 kHz 施加，关节阻尼写入 dof_damping 由
implicitfast 隐式积分。重力关闭即理想重力补偿（厂商假设）。

随机化（逐回合，训练时课程从中心展开）：插头尖端到法兰距离（控制器尖端偏置同步、标定误差照常）、插头均匀
圆柱的质量/长度/半径（控制器末端模型只含夹爪与传感器）、关节反射惯量 armature（控制器仍用标称 M）、关节
黏性阻尼、关节库仑摩擦（驱动力矩死区）、基座相对孔位的平移与偏航；导纳控制律另加虚拟质量、惯量与平移/转动刚度。
力传感器已做重力补偿，与关闭重力一致。
"""

import math
from typing import TYPE_CHECKING

import torch
from mujoco import MjModel

from insertion.geometry import build_model
from insertion.transforms import quat_inv, quat_mul, rotate

from ..admittance import ADMITTANCE_INNER_KP
from ..base import Actuator
from .control import ADMITTANCE_INERTIA_KGM2, ADMITTANCE_MASS_KG, DecoupledMIT
from .kinematics import PiperKinematics, ToolFrame, quat_matrix
from .model import (
    GRIPPER_TIP_BASE_M,
    REFERENCE_TIP_M,
    downstream_body,
    joint_damping,
    mount_arm,
    nominal_base_pose,
    payload_inertial,
)

# 孔壁静摩擦抵消轴向动量时使用的名义尖端轴向质量（与六弹簧臂体轴向质量同量级）
AXIAL_MASS_KG = 3.0

if TYPE_CHECKING:
    from simulation.group import SimulationGroup as _HostBase
else:
    _HostBase = Actuator


class PiperX(_HostBase):
    per_env_zoh_phase = False

    def build_actuator_model(self) -> MjModel:
        cfg = self.cfg
        low, high = cfg.piper_payload_kg
        return build_model(self.geometry, mount=mount_arm(cfg.scale, math.sqrt(low * high),
                                                          REFERENCE_TIP_M - sum(cfg.piper_payload_top_m) / 2,
                                                          sum(cfg.piper_payload_radius_m) / 2))

    def actuator_fields(self) -> tuple[str, ...]:
        return ("body_pos", "body_quat", "body_ipos", "dof_armature", "dof_damping")

    def init_actuator(self) -> None:
        cfg, device, n, model = self.cfg, self.device, self.n, self.model
        if model.nq != 6 or model.nv != 6:
            raise RuntimeError("the PiPER-X scene must contain exactly the six arm joints")
        f64 = {"dtype": torch.float64, "device": device}
        self.kinematics = PiperKinematics(device)
        self.period = round(1 / ((cfg.impedance_rate_hz or 200.) * cfg.physics_dt))
        self.controller = DecoupledMIT(self.kinematics, n, self.period * cfg.physics_dt,
                                       cfg.piper_controller == "admittance")
        # 状态与传感每个物理子步评估多次：单个 float32 内核（与 MuJoCo 数据同精度）；重置逆解同用 float32
        self.tool_frame = ToolFrame(device)
        self.fast_kinematics = PiperKinematics(device, torch.float32)
        # 尖端笛卡尔刚度（导纳为逐回合虚拟刚度），供 SmoothPPO 刚度辅助头标签
        self.k = self.kinematics.tip_kp.float().expand(n, 6).clone()
        self.base_id = model.body("base_link").id
        self.mount_id = model.body("tool_tip_mount").id
        position, quat = nominal_base_pose()
        self.nominal_base_p = torch.tensor(position, **f64)
        self.nominal_base_q = torch.tensor(quat, **f64)
        mass, com, inertia, sensor = downstream_body(model, self.body_id)
        self.arm_down_mass = torch.tensor(mass, **f64)
        self.arm_down_com = torch.tensor(com, **f64)
        self.arm_down_inertia = torch.tensor(inertia, **f64)
        self.arm_sensor = torch.tensor(sensor, **f64)
        self.nominal_damping = torch.tensor(joint_damping(), **f64)
        origins, rotations = self.kinematics.chain(self.kinematics.inserted.unsqueeze(0))
        self.inserted_inertia = self.kinematics.joint_inertias(origins, rotations)[0]
        self.armature_max = torch.tensor(cfg.piper_armature_factor_max, **f64)
        self.friction_max = torch.tensor(cfg.piper_joint_friction_nm, **f64)
        self.tip_offset = torch.full((n, 1), REFERENCE_TIP_M, **f64)
        self.payload = torch.full((n, 1), math.sqrt(cfg.piper_payload_kg[0] * cfg.piper_payload_kg[1]), **f64)
        self.payload_top = torch.full((n, 1), sum(cfg.piper_payload_top_m) / 2, **f64)
        self.payload_radius = torch.full((n, 1), sum(cfg.piper_payload_radius_m) / 2, **f64)
        self.payload_com = torch.zeros(n, 3, device=device)
        self.armature_factor = torch.ones(n, 6, **f64)
        self.damping_scale = torch.ones(n, 1, **f64)
        self.joint_friction = torch.zeros(n, 6, **f64)
        self.base_offset = torch.zeros(n, 3, **f64)
        self.base_yaw = torch.zeros(n, 1, **f64)
        self.base_p = self.nominal_base_p.expand(n, 3).clone()
        self.base_q = self.nominal_base_q.expand(n, 4).clone()
        self.base_r = quat_matrix(self.base_q)
        self.base_p32, self.base_r32 = self.base_p.float(), self.base_r.float()
        self.tool_point32 = self.tool_origin().float()
        # 200 Hz 锁存的控制器输出：FOC 载波目标、残余力矩、关节阻尼、参考速度与尖端弹簧力（孔系，供孔壁摩擦）
        self.carrier_target = torch.zeros(n, 6, **f64)
        self.residual_torque = torch.zeros(n, 6, **f64)
        self.joint_kd = torch.zeros(n, 6, **f64)
        self.carrier_vel = torch.zeros(n, 6, **f64)
        self.command_force = torch.zeros(n, 3, **f64)
        self.joint_history = torch.zeros(n, cfg.impedance_delay_ms[1] + 1, 12, device=device)
        self.wrench_history = torch.zeros(n, cfg.impedance_delay_ms[1] + 1, 6, device=device)
        self.bind_views()

    def bind_views(self) -> None:
        # 张量视图：避免 TorchArray 索引写入的跨流切换，可被 CUDA Graph 捕获；重建仿真后须重新绑定
        self.joint_force = self.sim.data.qfrc_applied[:]
        self.joint_damping_view = self.sim.model.dof_damping[:]

    def spread(self, n: int, columns: int, bounds: tuple[float, ...], log: bool = False,
               fixed: bool = False) -> torch.Tensor:
        low, high = (math.log(bounds[0]), math.log(bounds[1])) if log else bounds
        center = (low + high) / 2
        if fixed or self.cfg.dynamics in ("nominal", "real"):
            value = torch.full((n, columns), center, device=self.device)
        else:
            value = self.curriculum_uniform(n, columns, low, high, center)
        return (value.exp() if log else value).double()

    def sample_actuator(self, ids: torch.Tensor) -> None:
        cfg, n = self.cfg, len(ids)
        fixed = cfg.dynamics in ("nominal", "real")
        execution = fixed or cfg.piper_fixed_execution
        tip = self.spread(n, 1, cfg.piper_tip_offset_m)
        if fixed:
            tip.fill_(min(max(REFERENCE_TIP_M, cfg.piper_tip_offset_m[0]), cfg.piper_tip_offset_m[1]))
        self.tip_offset[ids] = tip
        self.payload[ids] = self.spread(n, 1, cfg.piper_payload_kg, log=True)
        self.payload_top[ids] = self.spread(n, 1, cfg.piper_payload_top_m)
        self.payload_radius[ids] = self.spread(n, 1, cfg.piper_payload_radius_m)
        self.armature_factor[ids] = 1 + self.spread(n, 6, (0., 1.), fixed=execution) * (self.armature_max - 1)
        self.damping_scale[ids] = self.spread(n, 1, cfg.piper_joint_damping_scale, log=True, fixed=execution)
        if execution:
            self.joint_friction[ids] = self.friction_max.expand(n, 6) * (0. if cfg.dynamics == "nominal" else 0.5)
            self.base_offset.index_fill_(0, ids, 0)
            self.base_yaw.index_fill_(0, ids, 0)
        else:
            self.joint_friction[ids] = self.uniform(n, 6, 0., 1.).double() * self.friction_max * self.difficulty
            self.base_offset[ids] = self.uniform(
                n, 3, -cfg.piper_base_offset_m, cfg.piper_base_offset_m).double() * self.difficulty
            self.base_yaw[ids] = self.uniform(
                n, 1, -cfg.piper_base_yaw_rad, cfg.piper_base_yaw_rad).double() * self.difficulty
        if cfg.dynamics == "nominal":
            self.armature_factor.index_fill_(0, ids, 1)
        if cfg.piper_controller == "admittance":
            controller, stiffness = self.controller, cfg.piper_admittance_stiffness
            controller.mass[ids] = self.spread(n, 1, cfg.piper_admittance_mass_kg, log=True, fixed=execution)
            controller.inertia[ids] = self.spread(n, 1, cfg.piper_admittance_inertia_kgm2, log=True, fixed=execution)
            controller.outer_kp[ids] = torch.cat((
                self.spread(n, 1, stiffness[:2], log=True, fixed=execution).expand(n, 3),
                self.spread(n, 1, stiffness[2:], log=True, fixed=execution).expand(n, 3)), -1)
            if cfg.piper_admittance_inner_stiffness is not None:
                if execution:
                    controller.outer.inner_floor[ids] = self.constant(
                        *([ADMITTANCE_INNER_KP[0]] * 3 + [ADMITTANCE_INNER_KP[1]] * 3)).double()
                else:
                    inner_s = cfg.piper_admittance_inner_stiffness
                    controller.outer.inner_floor[ids] = torch.cat((
                        self.spread(n, 1, inner_s[:2], log=True).expand(n, 3),
                        self.spread(n, 1, inner_s[2:], log=True).expand(n, 3)), -1)
            self.k[ids] = controller.outer_kp[ids].float()
        self.sample_wall_friction(ids)
        self.write_actuator_model(ids)
        self.update_downstream(ids)

    def write_actuator_model(self, ids: torch.Tensor) -> None:
        n, model = len(ids), self.sim.model
        half = self.base_yaw[ids] / 2
        yaw = torch.cat((half.cos(), torch.zeros(n, 2, dtype=half.dtype, device=self.device), half.sin()), -1)
        # 基座绕孔轴（孔系原点）转过偏航角后再平移
        self.base_q[ids] = quat_mul(yaw, self.nominal_base_q.expand(n, 4))
        self.base_p[ids] = rotate(yaw, self.nominal_base_p.expand(n, 3)) + self.base_offset[ids]
        self.base_r[ids] = quat_matrix(self.base_q[ids])
        self.base_p32[ids] = self.base_p[ids].float()
        self.base_r32[ids] = self.base_r[ids].float()
        self.tool_point32[ids] = self.tool_origin(ids).float()
        model.body_pos[:][ids, self.base_id] = self.base_p[ids].float()
        model.body_quat[:][ids, self.base_id] = self.base_q[ids].float()
        zero = torch.zeros(n, 2, dtype=torch.float64, device=self.device)
        model.body_pos[:][ids, self.mount_id] = torch.cat((zero, self.tip_offset[ids] - GRIPPER_TIP_BASE_M), -1).float()
        com, inertia = self.payload_inertial(ids)
        self.payload_com[ids] = com.float()
        model.body_mass[:][ids, self.body_id] = self.payload[ids, 0].float()
        model.body_ipos[:][ids, self.body_id] = com.float()
        model.body_inertia[:][ids, self.body_id] = inertia.float()
        model.dof_armature[:][ids] = ((self.armature_factor[ids] - 1) * self.inserted_inertia).float()

    def payload_inertial(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """插头（尖端到夹持上端）在工具系中的质心与质心惯量对角"""
        com_z, inertia = payload_inertial(self.cfg.scale, self.payload[ids], self.tip_offset[ids] - self.payload_top[ids],
                                          self.payload_radius[ids])
        com = torch.cat((torch.zeros(len(ids), 2, dtype=torch.float64, device=self.device), com_z), -1)
        return com, torch.cat(inertia, -1)

    def update_downstream(self, ids: torch.Tensor) -> None:
        """传感器下游 = 臂端固定部分（随尖端偏置沿工具轴平移）+ 插头"""
        shift = torch.zeros(len(ids), 3, dtype=torch.float64, device=self.device)
        shift[:, 2:] = self.tip_offset[ids] - REFERENCE_TIP_M
        arm_com = self.arm_down_com + shift
        payload = self.payload[ids]
        payload_com, payload_inertia = self.payload_inertial(ids)
        mass = self.arm_down_mass + payload
        com = (self.arm_down_mass * arm_com + payload * payload_com) / mass
        eye = torch.eye(3, dtype=torch.float64, device=self.device)

        def parallel_axis(m: torch.Tensor | float, offset: torch.Tensor) -> torch.Tensor:
            m = torch.as_tensor(m, dtype=torch.float64, device=self.device).reshape(-1, 1, 1)
            return m * (offset.square().sum(-1)[:, None, None] * eye - offset.unsqueeze(-1) * offset.unsqueeze(-2))

        inertia = (self.arm_down_inertia + parallel_axis(self.arm_down_mass, arm_com - com)
                   + torch.diag_embed(payload_inertia) + parallel_axis(payload, payload_com - com))
        self.down_mass[ids] = mass.float()
        self.com_offset[ids] = com.float()
        self.down_inertia[ids] = inertia.diagonal(dim1=-2, dim2=-1).float()
        self.sensor_offset[ids] = (self.arm_sensor + shift).float()

    def controller_tip(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        """控制器认为的尖端点（连杆 6 系）：标称尖端 (0, 0, L) 加工具系标定误差 diag(-1, 1, -1)·c"""
        tip = self.tip_offset if ids is None else self.tip_offset[ids]
        calibration = (self.calibration if ids is None else self.calibration[ids]).double()
        return torch.cat((-calibration[:, :1], calibration[:, 1:2], tip - calibration[:, 2:]), -1)

    def tool_origin(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        """工具刚体原点（连杆 6 系）：尖端沿 +Z_T（即 -Z_l6）0.05·scale"""
        tip = self.tip_offset if ids is None else self.tip_offset[ids]
        zero = torch.zeros(tip.shape[0], 2, dtype=torch.float64, device=self.device)
        return torch.cat((zero, tip - 0.05 * self.cfg.scale), -1)

    def set_tool_pose(self, ids: torch.Tensor, body_pos: torch.Tensor, q: torch.Tensor) -> None:
        q = q.double()
        offset = torch.zeros(len(ids), 3, dtype=torch.float64, device=self.device)
        offset[:, 2] = -0.05 * self.cfg.scale
        tip = body_pos.double() + rotate(q, offset)
        inverse = quat_inv(self.base_q[ids])
        # 尖端坐标系 T 原点在连杆 6 系 (0, 0, L)
        mount = torch.cat((torch.zeros_like(offset[:, :2]), self.tip_offset[ids]), -1)
        # 每个策略步的整组掩码重置都会求解，float32 已足够（残差 < 1e-6 m）
        joints = self.fast_kinematics.inverse(rotate(inverse, tip - self.base_p[ids]).float(),
                                              quat_matrix(quat_mul(inverse, q)).float(), mount.float())
        self.sim.data.qpos[:][ids] = joints.float()

    def reset_actuator_state(self, ids: torch.Tensor, nominal_tip: torch.Tensor, q: torch.Tensor) -> None:
        joints = self.sim.data.qpos[:][ids].double()
        self.joint_history[ids] = torch.cat((joints, torch.zeros_like(joints)), -1).float().unsqueeze(1)
        if self.cfg.piper_controller == "admittance":
            self.wrench_history[ids] = self.sensor_bias(q, ids).unsqueeze(1)
        else:
            self.wrench_history.index_fill_(0, ids, 0)
        joint_kd = self.controller.joint_damping(joints, self.controller_tip(ids), ids)
        self.joint_kd[ids] = joint_kd
        self.controller.reset(ids)
        self.carrier_target[ids] = joints
        self.residual_torque.index_fill_(0, ids, 0)
        self.carrier_vel.index_fill_(0, ids, 0)
        self.command_force.index_fill_(0, ids, 0)
        self.sim.model.dof_damping[:][ids] = (self.damping_scale[ids] * self.nominal_damping + joint_kd).float()

    def per_env_state(self) -> list[tuple[torch.Tensor, int]]:
        # 掩码重置对整组重采样后只保留结束环境：导纳外环的重置标志与虚拟参数在控制器里，须一并恢复
        state = super().per_env_state()
        c = self.controller
        state.extend((t, 0) for t in (c.fresh, c.mass, c.inertia, c.outer_kp, c.outer.inner_floor))
        return state

    def restore_actuator_model(self) -> None:
        self.write_actuator_model(self.everyone)
        self.bind_views()
        self.joint_damping_view.copy_(self.damping_scale * self.nominal_damping + self.joint_kd)

    def tool_kinematics(self) -> tuple[torch.Tensor, ...]:
        """孔系工具原点：位置、规范四元数、旋转、几何雅可比、J·q̇ 与 J·q̈"""
        data = self.sim.data
        return self.tool_frame(data.qpos[:], data.qvel[:], data.qacc[:], self.tool_point32,
                               self.base_p32, self.base_r32)

    def state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pos, quat, _, _, twist, _ = self.tool_kinematics()
        return pos, quat, twist[:, :3], twist[:, 3:]

    def tool_dynamics(self) -> tuple[torch.Tensor, ...]:
        _, quat, rotation, jacobian, twist, acceleration = self.tool_kinematics()
        local = rotation.transpose(-1, -2)
        # 约束广义力 τ = Jᵀ W：W 为作用于工具原点的孔系力与力矩
        wrench, _ = torch.linalg.solve_ex(jacobian.transpose(-1, -2),
                                          self.sim.data.qfrc_constraint[:].unsqueeze(-1))
        wrench = wrench.squeeze(-1)
        return (quat, acceleration[:, :3], (local @ acceleration[:, 3:].unsqueeze(-1)).squeeze(-1),
                (local @ twist[:, 3:].unsqueeze(-1)).squeeze(-1), wrench[:, :3], wrench[:, 3:])

    def physics_control(self) -> None:
        cfg = self.cfg
        joints, velocity = self.sim.data.qpos[:].double(), self.sim.data.qvel[:].double()
        measured_q, measured_dq = joints, velocity
        bias = (self.sensor_bias(self.state()[1])
                if (cfg.gravity_residual_force_n > 0 or cfg.gravity_residual_moment_nm > 0)
                else self.wrench_bias)
        sensed_wrench = self.wrench + bias
        if cfg.impedance_delay_ms[1]:
            length = self.joint_history.shape[1]
            slot = torch.remainder(self.tick, length)
            read_slot = torch.remainder(self.tick - self.impedance_delay, length)
            self.joint_history[self.everyone, slot] = torch.cat((joints, velocity), -1).float()
            delayed = self.joint_history[self.everyone, read_slot]
            measured_q, measured_dq = delayed.double().split(6, -1)
            if self.cfg.piper_controller == "admittance":
                self.wrench_history[self.everyone, slot] = sensed_wrench
                sensed_wrench = self.wrench_history[self.everyone, read_slot]
        if self.substep % self.period == 0:
            goal_p, goal_q = self.delayed_goal()
            inverse = quat_inv(self.base_q)
            # 导纳外环读力传感器（工具系、控制器尖端，含标定偏置与闭环延迟）
            sensed = (sensed_wrench,) if self.cfg.piper_controller == "admittance" else ()
            carrier, residual, joint_kd, carrier_vel, force = self.controller(
                measured_q, measured_dq, rotate(inverse, goal_p.double() - self.base_p),
                quat_matrix(quat_mul(inverse, goal_q.double())), self.controller_tip(), *sensed)
            self.carrier_target.copy_(carrier)
            self.residual_torque.copy_(residual)
            self.joint_kd.copy_(joint_kd)
            self.carrier_vel.copy_(carrier_vel)
            self.command_force.copy_((self.base_r @ force.unsqueeze(-1)).squeeze(-1))
            self.joint_damping_view.copy_(self.damping_scale * self.nominal_damping + joint_kd)
        drive = (self.controller.kp * (self.carrier_target - joints)
                 + self.joint_kd * self.carrier_vel + self.residual_torque)
        drive = drive.sign() * (drive.abs() - self.joint_friction).clamp_min(0.)
        self.joint_force.copy_(drive)
        self.tick.add_(1)
        pos, q, v, _ = self.state()
        wall_f = self.wall_friction_force(pos, q, self.command_force[:, 2].float(), AXIAL_MASS_KG * v[:, 2])
        wall_vec = torch.zeros(self.n, 3, device=self.device)
        wall_vec[:, 2] = wall_f
        self.applied_wrench[:, :3].copy_(wall_vec)
        # 孔壁摩擦作用于真实尖端 offset，换算到插头质心 payload_com
        arm_wall = rotate(q, self.offset - self.payload_com)
        self.applied_wrench[:, 3:].copy_(torch.linalg.cross(arm_wall, wall_vec))

    def advance_physics(self) -> None:
        # 200 Hz 控制器更新按子步序号静态调度，只能整步捕获，不能逐子步复用同一张图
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

    def critic_tail(self) -> tuple[torch.Tensor, ...]:
        cfg = self.cfg
        friction = self.joint_friction / self.friction_max.clamp_min(1e-3)
        armature = (self.armature_factor - 1) / (self.armature_max - 1).clamp_min(1e-3)
        tail = ((self.tip_offset - 0.2) / 0.05, self.payload.log() - math.log(0.1), (self.payload_top - 0.135) / 0.025,
                (self.payload_radius - 0.0125) / 0.0075, armature - 0.5, self.damping_scale.log(), friction,
                self.base_offset / max(cfg.piper_base_offset_m, 1e-3), self.base_yaw / max(cfg.piper_base_yaw_rad, 1e-3))
        if cfg.piper_controller == "admittance":
            # 导纳虚拟参数：相对真机默认的以 2 为底对数
            c = self.controller
            tail += (torch.cat((c.mass / ADMITTANCE_MASS_KG, c.inertia / ADMITTANCE_INERTIA_KGM2,
                                c.outer_kp[:, :1] / self.kinematics.tip_kp[0],
                                c.outer_kp[:, 3:4] / self.kinematics.tip_kp[3]), -1).log2(),)
        return tuple(x.float() for x in tail)

    def plant_features(self) -> torch.Tensor:
        """执行与动力学特权特征（缩放到 O(1)，供特权跟随 actor 与世界模型上下文）"""
        return torch.cat((*self.critic_tail(), self.delay.float().unsqueeze(-1)), -1)
