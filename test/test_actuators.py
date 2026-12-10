"""执行器：Warp 特征分解、PiPER-X 控制器移植与嫁接模型对照厂商实现、GPU 仿真组与厂商控制循环"""

import math
from typing import Any
import unittest
from dataclasses import replace
from unittest import mock

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch

from actuators.piper_x.control import (
    ADMITTANCE_INERTIA_KGM2,
    ADMITTANCE_MASS_KG,
    DecoupledMIT,
)
from actuators.piper_x.kinematics import LINK6_TOOL, PiperKinematics, matrix_quat
from actuators.piper_x.model import mount_arm, nominal_base_pose
from actuators.piper_x.piper_x_mujoco import (
    ArmModelConfig,
    build_piper_wrench_mjcf,
)
from actuators.piper_x.piper_x_mujoco import controller as real_robot
from actuators.piper_x.piper_x_mujoco import dynamics as reference
from actuators.warp_ops import symmetric_eig
from insertion.config import PURE_PIPER_PLANT, InsertionCfg
from insertion.env import InsertionEnv
from insertion.geometry import build_model, geometry
from insertion.transforms import quat_inv, quat_mul, quat_rotvec, tip_pose

F64 = {"dtype": torch.float64, "device": "cpu"}


def hover_joints(height: float = 0.06) -> np.ndarray:
    """尖端坐标系在孔口正上方 height、与孔系对齐时的关节角"""
    position, quat = nominal_base_pose()
    rotation = reference.quat_to_mat(quat)
    target = torch.tensor(rotation.T @ (np.array([0., 0., height]) - position), **F64)
    joints = PiperKinematics("cpu").inverse(target[None], torch.tensor(rotation.T, **F64)[None],
                                            torch.tensor([[0., 0., reference.DEFAULT_TIP_OFFSET_M[2]]], **F64))
    return joints[0].numpy()


class WarpEigenTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_jacobi_matches_eigh(self):
        generator = torch.Generator().manual_seed(0)
        a = torch.randn(512, 6, 6, generator=generator, dtype=torch.float64)
        matrix = (a @ a.transpose(-1, -2) + 0.1 * torch.eye(6, dtype=torch.float64)).cuda()
        for dtype, tolerance in ((torch.float64, 1e-10), (torch.float32, 1e-4)):
            values, vectors = symmetric_eig(matrix.to(dtype))
            self.assertEqual(values.dtype, dtype)
            rebuilt = vectors @ torch.diag_embed(values) @ vectors.transpose(-1, -2)
            scale = matrix.abs().amax()
            self.assertLess(float((rebuilt.double() - matrix).abs().amax() / scale), tolerance)
            self.assertLess(float((values.double().sort(-1).values - torch.linalg.eigvalsh(matrix)).abs().amax()
                                  / scale), tolerance)


class PiperReferenceTests(unittest.TestCase):
    def test_kinematics_and_inertias_match_vendor(self):
        kinematics = PiperKinematics("cpu")
        rng = np.random.default_rng(0)
        q = kinematics.inserted.numpy() + rng.normal(0, 0.15, (16, 6))
        origins, rotations = kinematics.chain(torch.tensor(q, **F64))
        np.testing.assert_allclose(kinematics.joint_inertias(origins, rotations).numpy(),
                                   np.stack([reference.joint_inertias(x) for x in q]), atol=1e-12)
        quats = matrix_quat(rotations[:, 5] @ kinematics.link6_tool).numpy()
        for i in range(len(q)):
            np.testing.assert_allclose(reference.quat_to_mat(quats[i]),
                                       reference.quat_to_mat(reference.forward_tip_pose(q[i])[1]), atol=1e-12)

    def test_decoupled_controller_matches_real_robot(self):
        """内环与导纳外环对照真机包（其完整质量矩阵换成我们的标称 M(q)，只比较控制律）"""
        kinematics = PiperKinematics("cpu")
        rng = np.random.default_rng(3)
        tool = np.array([0.003, -0.002, 0.22])
        tip = torch.tensor(tool, **F64)[None]
        model, data = real_robot.load_model()
        for inner_kp in (real_robot.DEFAULT_CARTESIAN_KP, (800., 800., 800., 24., 24., 24.)):
            for _ in range(8):
                q = kinematics.inserted.numpy() + rng.normal(0, 0.05, 6)
                dq = rng.normal(0, 0.3, 6)
                origins, rotations = kinematics.chain(torch.tensor(q, **F64)[None])
                mass_matrix = kinematics.joint_mass_matrix(origins, rotations)[0].numpy()

                def full_mass(_model, _data, dst, mass_matrix=mass_matrix):
                    dst[:] = 0
                    dst[:6, :6] = mass_matrix

                vendor = real_robot.PiperCartesianMitController(model)
                vendor.reset(data, q_init=q)
                p, r = vendor.forward_kinematics(data, tool)
                target_p = p + rng.normal(0, 0.003, 3)
                target_r = real_robot._rodrigues(np.array([0.6, -0.48, 0.64]), 0.03) @ r
                # 外环输出（参考位姿、内环刚度、速度前馈与加速度前馈）直接给定，只比较内环
                v_ff, w_ff = rng.normal(0, 0.02, 3), rng.normal(0, 0.2, 3)
                a_ff, alpha_ff = rng.normal(0, 0.5, 3), rng.normal(0, 3.0, 3)
                vendor.admittance.vel_ff_cutoff_pos_hz = 1.0 / (2.0 * math.pi)
                vendor.admittance.vel_ff_cutoff_rot_hz = 1.0 / (2.0 * math.pi)
                vendor.admittance._v_ff.out[:] = v_ff
                vendor.admittance._v_ff.s1[:] = v_ff + a_ff
                vendor.admittance._w_ff.out[:] = w_ff
                vendor.admittance._w_ff.s1[:] = w_ff + alpha_ff
                outer = (target_p, target_r, np.asarray(inner_kp), v_ff, w_ff)
                with (mock.patch.object(real_robot, "_mj_full_mass_matrix", full_mass),
                      mock.patch.object(vendor.admittance, "step", return_value=outer)):
                    vendor._update_inner_loop(data, real_robot.CartesianMitCommand(
                        target_p, real_robot.mat_to_quat_wxyz(target_r), tool, inner_kp), q, dq, np.zeros(6),
                        "link6", 0.)
                p_tip = kinematics.point(origins, rotations, tip)
                carrier, residual, joint_kd, carrier_vel, _ = kinematics.decoupled_command(
                    torch.tensor(q, **F64)[None], torch.tensor(dq, **F64)[None],
                    kinematics.task_inertia(origins, rotations, p_tip), p_tip,
                    rotations[:, 5] @ kinematics.link6_tool,
                    torch.tensor(target_p, **F64)[None], torch.tensor(target_r @ LINK6_TOOL, **F64)[None],
                    torch.tensor(inner_kp, **F64),
                    torch.tensor(np.concatenate((v_ff, w_ff)), **F64)[None],
                    torch.tensor(np.concatenate((a_ff, alpha_ff)), **F64)[None])
                np.testing.assert_allclose(carrier[0].numpy(), vendor._latched_foc_pos, atol=1e-8)
                np.testing.assert_allclose(residual[0].numpy(), vendor._latched_tau_ff, atol=1e-8)
                np.testing.assert_allclose(joint_kd[0].numpy(), vendor._latched_foc_kd, atol=1e-8)
                np.testing.assert_allclose(carrier_vel[0].numpy(), vendor._latched_foc_vel, atol=1e-8)
        # 导纳：同一实测位姿/目标/力序列（含速度与滞后限幅）；包的力在连杆 6 系关于法兰，我们的在工具系关于尖端。
        # 默认真机参数与另一组虚拟质量/惯量/刚度（平移刚度高于内环下限 800，前馈截止随之变化）
        for mass_kg, inertia, kp in ((2.0, 0.06, real_robot.DEFAULT_CARTESIAN_KP),
                                     (3.1, 0.035, (900., 900., 900., 7., 7., 7.))):
            config = real_robot.AdmittanceConfig(mass_kg=mass_kg, inertia_kgm2=inertia)
            vendor = real_robot.CartesianAdmittance()
            ours = DecoupledMIT(kinematics, 1, 0.005, True)
            ours.mass.fill_(mass_kg)
            ours.inertia.fill_(inertia)
            ours.outer_kp.copy_(torch.tensor(kp, **F64))
            p, r = np.array([0.30, 0.0, 0.05]), real_robot._rodrigues(np.array([0., 1., 0.]), 2.5)
            for step in range(400):
                p = p + rng.normal(0, 2e-4, 3)
                axis = rng.normal(0, 1, 3)
                r = real_robot._rodrigues(axis / np.linalg.norm(axis), 0.002) @ r
                target_p = p + (np.array([0.004, -0.002, 0.003]) if step < 200 else np.array([0.08, 0., 0.]))
                target_r = real_robot._rodrigues(np.array([1., 0., 0.]), 0.05 if step < 300 else 0.6) @ r
                force, moment = rng.normal(0, 1.0, 3), rng.normal(0, 0.05, 3)
                m_eff, i_eff = rng.uniform(0.4, 8.0), rng.uniform(0.005, 0.5)
                p_ref, r_ref, _, v_ff, w_ff = vendor.step(real_robot.CartesianMitCommand(
                    target_p, real_robot.mat_to_quat_wxyz(target_r), tool, kp), p, r,
                    np.concatenate((force, moment)), "link6", 0., config, 0.005 * (step + 1), m_eff, i_eff)
                wrench = np.concatenate((LINK6_TOOL @ force, LINK6_TOOL @ (moment - np.cross(tool, force))))
                ours_p, ours_r, feedforward = ours.reference(
                    torch.tensor(target_p, **F64)[None], torch.tensor(target_r @ LINK6_TOOL, **F64)[None],
                    torch.tensor(p, **F64)[None], torch.tensor(r @ LINK6_TOOL, **F64)[None],
                    torch.tensor(wrench, **F64)[None], torch.tensor([[m_eff]], **F64), torch.tensor([[i_eff]], **F64))
                np.testing.assert_allclose(ours_p[0].numpy(), p_ref, atol=1e-12)
                np.testing.assert_allclose(ours_r[0].numpy(), r_ref @ LINK6_TOOL, atol=1e-8)
                np.testing.assert_allclose(feedforward[0].numpy(), np.concatenate((v_ff, w_ff)), atol=1e-10)
                np.testing.assert_allclose(
                    ours.outer.acc_ff[0].numpy(),
                    np.concatenate((vendor.ff_linear_acceleration, vendor.ff_angular_acceleration)), atol=1e-8)

    def test_inverse_kinematics_round_trip(self):
        kinematics = PiperKinematics("cpu")
        rng = np.random.default_rng(1)
        q = kinematics.inserted.numpy() + rng.normal(0, 0.15, (16, 6))
        poses = [reference.forward_tip_pose(x, (0, 0, 0.22)) for x in q]
        solution = kinematics.inverse(torch.tensor(np.stack([p for p, _ in poses]), **F64),
                                      torch.tensor(np.stack([reference.quat_to_mat(r) for _, r in poses]), **F64),
                                      torch.tensor([[0, 0, 0.22]], **F64).expand(16, 3))
        for joints, (p, quat) in zip(solution.numpy(), poses, strict=True):
            back_p, back_q = reference.forward_tip_pose(joints, (0, 0, 0.22))
            np.testing.assert_allclose(back_p, p, atol=1e-10)
            np.testing.assert_allclose(reference.quat_to_mat(back_q), reference.quat_to_mat(quat), atol=1e-10)

    def test_legacy_six_spring_checkpoint_compatibility(self):
        # 旧六弹簧检查点序列化了已退役字段，恢复时应无缝兼容
        cfg = InsertionCfg.from_checkpoint({"actuator": "six_spring", "piper_controller": "cartesian",
                                            "piper_action_space": "cartesian", "target_anchor": "measured",
                                            "arm_inertia": True, "target_lowpass": True, "search_map": True})
        self.assertEqual(cfg.piper_controller, "admittance")
        with self.assertRaises(ValueError):
            InsertionCfg.from_checkpoint({"actuator": "piper_x", "piper_controller": "cartesian"})

    def test_grafted_arm_dynamics_match_vendor_model(self):
        # 同一关节力矩开环 50 ms：嫁接进插孔场景（去网格与手指关节、轻载荷）后的臂与厂商模型一致
        q0 = hover_joints()
        torque = np.array([0.3, -0.5, 0.4, 0.05, -0.04, 0.02])
        vendor = mujoco.MjModel.from_xml_string(build_piper_wrench_mjcf(ArmModelConfig(tip_offset_m=(0, 0, 0.22))))
        vendor.opt.gravity[:] = 0
        vendor.dof_armature[6:8] = 1e4
        vendor_data = mujoco.MjData(vendor)
        vendor_data.qpos[:6] = q0
        grafted = build_model(geometry("square", 0.0005), mount=mount_arm(1.0, 1e-6, 0.06, 0.01))
        grafted.opt.timestep, grafted.opt.integrator = vendor.opt.timestep, vendor.opt.integrator
        grafted.opt.gravity[:] = 0
        grafted.dof_damping[:] = ArmModelConfig().joint_damping
        grafted_data = mujoco.MjData(grafted)
        grafted_data.qpos[:] = q0
        for _ in range(50):
            vendor_data.ctrl[:6] = torque
            vendor_data.ctrl[6:] = 0
            mujoco.mj_step(vendor, vendor_data)
            grafted_data.qfrc_applied[:] = torque
            mujoco.mj_step(grafted, grafted_data)
        self.assertEqual(grafted_data.ncon, 0)
        self.assertGreater(np.abs(vendor_data.qpos[:6] - q0).max(), 0.01)
        np.testing.assert_allclose(grafted_data.qpos, vendor_data.qpos[:6], atol=1e-6)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PiperEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = InsertionCfg(
            actuator="piper_x", shapes=("square",), envs_per_shape=16, training=False, dynamics="nominal",
            hard_state_reset_probability=0.0, initial_xy=0.0, initial_tilt=0.0, initial_yaw=0.0,
            initial_z_min=0.06, initial_z_max=0.06, workspace_z_max_m=0.1, tip_calibration_error=0.0,
            grasp_position_error=0.0, grasp_z_error=0.0, piper_payload_kg=(1e-6, 1e-6),
            piper_tip_offset_m=(0.22, 0.22), impedance_rate_hz=200.0,
            physics_cuda_graph=True, observation_cuda_graph=True)
        cls.env = InsertionEnv(cls.cfg, "cuda:0")
        cls.group: Any = cls.env.groups[0]

    def test_reset_places_tip_by_inverse_kinematics(self):
        group = self.group
        group.reset(group.everyone)
        pos, q, v, _ = group.state()
        tip = tip_pose(pos, q, group.offset)
        torch.testing.assert_close(tip, torch.tensor([[0., 0., 0.06]], device="cuda:0").expand_as(tip),
                                   atol=2e-6, rtol=0)
        self.assertLess(float(quat_rotvec(q).norm(dim=-1).max()), 1e-5)
        self.assertEqual(float(v.abs().max()), 0.)

    def test_tool_frame_matches_mujoco_and_finite_differences(self):
        group = self.group
        group.reset(group.everyone)
        data = group.sim.data
        data.qvel[:] = torch.randn(data.qvel[:].shape, generator=torch.Generator("cuda:0").manual_seed(0),
                                   device="cuda:0") * 0.3
        mjwarp.forward(group.sim.wp_model, group.sim.wp_data)
        pos, q, v, w = group.state()
        torch.testing.assert_close(pos, data.xpos[:, group.body_id], atol=1e-6, rtol=0)
        self.assertLess(float(quat_rotvec(quat_mul(q, quat_inv(data.xquat[:, group.body_id]))).norm(dim=-1).max()),
                        2e-6)
        kinematics = group.kinematics
        joints, rates, h = data.qpos[:].double(), data.qvel[:].double(), 1e-6

        def pose(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            origins, rotations = kinematics.chain(x)
            point = kinematics.point(origins, rotations, group.tool_origin())
            return (group.base_p + (group.base_r @ point.unsqueeze(-1)).squeeze(-1),
                    matrix_quat(group.base_r @ rotations[:, 5] @ kinematics.link6_tool))

        (p_plus, q_plus), (p_minus, q_minus) = pose(joints + rates * h), pose(joints - rates * h)
        torch.testing.assert_close(v.double(), (p_plus - p_minus) / (2 * h), atol=1e-5, rtol=0)
        torch.testing.assert_close(w.double(), quat_rotvec(quat_mul(q_plus, quat_inv(q_minus))) / (2 * h),
                                   atol=1e-5, rtol=0)

    def test_graph_rollout_stays_finite(self):
        env = self.env
        reset_all(env)
        generator = torch.Generator("cuda:0").manual_seed(0)
        for _ in range(5):
            obs, reward, _, _ = env.step(torch.randn(env.num_envs, 6, generator=generator, device="cuda:0"))
            self.assertTrue(bool(torch.isfinite(obs["actor"]).all() & torch.isfinite(obs["critic"]).all()))
            self.assertTrue(bool(torch.isfinite(reward).all()))
        self.assertIsNotNone(self.group.physics_rollout_graph)
        self.assertTrue(math.isfinite(float(self.group.raw_wrench.abs().max())))


def nominal_piper_cfg() -> InsertionCfg:
    """名义动力学（无摩擦、无目标延迟）、悬停 6 cm 的 PiPER-X 导纳环境"""
    return InsertionCfg(
        actuator="piper_x", shapes=("square",), envs_per_shape=16, training=False, dynamics="nominal",
        hard_state_reset_probability=0.0, initial_xy=0.0, initial_tilt=0.0, initial_yaw=0.0,
        initial_z_min=0.06, initial_z_max=0.06, workspace_z_max_m=0.1, tip_calibration_error=0.0,
        grasp_position_error=0.0, grasp_z_error=0.0, piper_payload_kg=(1e-6, 1e-6),
        piper_controller="admittance", force_bias=0.0, moment_bias=0.0, impedance_rate_hz=200.0,
        impedance_delay_ms=(10, 10), target_delay_ms=(0, 0),
        physics_cuda_graph=True, observation_cuda_graph=True)


def reset_all(env: InsertionEnv) -> None:
    for group in env.groups:
        group.reset(group.everyone)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PiperAdmittanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = nominal_piper_cfg()
        cls.env = InsertionEnv(cls.cfg, "cuda:0")

    def test_rotation_pulse_matches_real_robot_package(self):
        # 50 Hz 重锚实测：每步绕孔 x 加 0.5° 倾角增量，倾角与尖端漂移轨迹对照真机包 CPU 仿真（同关节构型、无摩擦无电枢）
        env = self.env
        group: Any = self.env.groups[0]
        reset_all(env)
        joints = group.sim.data.qpos[:][0].double().cpu().numpy()
        pos, q, _, _ = group.state()
        tip = tip_pose(pos, q, group.offset)
        ours = []
        action = torch.tensor([0., 0., 0., 1., 0., 0.], device="cuda:0").expand(env.num_envs, 6)
        for _ in range(50):
            obs, reward, _, _ = env.step(action)
            pos, q1, _, _ = group.state()
            ours.append((float(quat_rotvec(quat_mul(q1, quat_inv(q)))[0, 0]),
                         float((tip_pose(pos, q1, group.offset) - tip)[0].norm())))
        self.assertTrue(bool(torch.isfinite(obs["actor"]).all() & torch.isfinite(reward).all()))
        self.assertIsNotNone(group.physics_rollout_graph)
        model, data = real_robot.load_model()
        model.dof_frictionloss[:] = 0
        model.dof_damping[:6] = group.nominal_damping.cpu().numpy()
        vendor = real_robot.PiperCartesianMitController(model)
        vendor.reset(data, q_init=joints)
        tool = np.array([0., 0., float(group.tip_offset[0])])
        p0, r0 = vendor.forward_kinematics(data, tool)
        axis = group.base_r[0].cpu().numpy().T @ np.array([1., 0., 0.])
        step_rot = real_robot._rodrigues(axis, math.radians(0.5))
        for k in range(50):
            p_cur, r_cur = vendor.forward_kinematics(data, tool)
            command = real_robot.CartesianMitCommand(
                p_cur, real_robot.mat_to_quat_wxyz(step_rot @ r_cur), tool)
            vendor.step_policy(data, command)
            p, r = vendor.forward_kinematics(data, tool)
            self.assertLess(abs(axis @ real_robot._rotation_error_vec(r, r0) - ours[k][0]), math.radians(0.02))
            self.assertLess(abs(np.linalg.norm(p - p0) - ours[k][1]), 5e-5)

    def test_masked_reset_reinitializes_only_done_envs(self):
        # 训练用图捕获的掩码重置：只有结束的环境重新初始化导纳参考（第二次捕获、第三次重放）
        # 虚拟质量/惯量/刚度：未结束环境保留原值，结束环境按名义动力学取真机默认
        env = self.env
        group: Any = self.env.groups[0]
        c = group.controller
        reset_all(env)
        zero = torch.zeros(env.num_envs, 6, device="cuda:0")
        env.step(zero)
        done = torch.zeros(group.n, dtype=torch.bool, device="cuda:0")
        done[::2] = True
        keep = ~done
        marker = torch.arange(1, group.n + 1, dtype=torch.float64, device="cuda:0")[:, None]
        default_kp = torch.tensor(reference.CARTESIAN_TIP_KP, dtype=torch.float64, device="cuda:0").expand(group.n, 6)
        for _ in range(3):
            c.mass.copy_(marker)
            c.inertia.copy_(marker / 20)
            c.outer_kp.copy_(marker * 50)
            group.reset_masked(done)
            torch.testing.assert_close(c.fresh[:, 0], done)
            torch.testing.assert_close(c.mass[keep], marker[keep])
            torch.testing.assert_close(c.inertia[keep], marker[keep] / 20)
            torch.testing.assert_close(c.outer_kp[keep], (marker * 50).expand(-1, 6)[keep])
            # 几何中心经 float32 对数采样，相对误差 ~1e-7
            close = {"rtol": 1e-6, "atol": 0}
            torch.testing.assert_close(c.mass[done], torch.full_like(c.mass[done], ADMITTANCE_MASS_KG), **close)
            torch.testing.assert_close(c.inertia[done], torch.full_like(c.inertia[done], ADMITTANCE_INERTIA_KGM2),
                                       **close)
            torch.testing.assert_close(c.outer_kp[done], default_kp[done], **close)
            torch.testing.assert_close(group.k[done], default_kp[done].float(), **close)
            obs, *_ = env.step(zero)
            self.assertFalse(bool(c.fresh.any()))
        self.assertIsNotNone(group.masked_reset_graph)
        self.assertTrue(bool(torch.isfinite(obs["actor"]).all()))
        reset_all(env)
        torch.testing.assert_close(group.critic_tail()[-1], torch.zeros(group.n, 4, device="cuda:0"),
                                   atol=1e-6, rtol=0)

    def test_randomized_virtual_parameters(self):
        # 随机动力学下对数均匀：落在设定范围内、平移/转动刚度各向同性、critic 尾部与参数一致
        cfg = replace(self.cfg, training=True, dynamics="train", envs_per_shape=256)
        group: Any = InsertionEnv(cfg, "cuda:0").groups[0]
        group.difficulty = 1.
        group.reset(group.everyone)
        c = group.controller
        for value, (low, high) in ((c.mass, cfg.piper_admittance_mass_kg),
                                   (c.inertia, cfg.piper_admittance_inertia_kgm2),
                                   (c.outer_kp[:, :3], cfg.piper_admittance_stiffness[:2]),
                                   (c.outer_kp[:, 3:], cfg.piper_admittance_stiffness[2:])):
            self.assertTrue(bool(((value >= low * (1 - 1e-9)) & (value <= high * (1 + 1e-9))).all()))
            self.assertGreater(float(value.std()), 0.)
            torch.testing.assert_close(value, value[:, :1].expand_as(value))
        torch.testing.assert_close(group.k, c.outer_kp.float())
        torch.testing.assert_close(group.critic_tail()[-1][:, 0], (c.mass[:, 0] / ADMITTANCE_MASS_KG).log2().float())


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PurePiperSixSpringTests(unittest.TestCase):
    def test_tip_com_admittance_decoupling_and_ranges(self):
        with self.assertRaises(ValueError):
            InsertionCfg(inertia_min_kgm2=0.03)
        # 悬空纯 x 平移：轻刚体质心在名义尖端 + 200 Hz 隐式导纳外环，平转耦合为零；real 取中心且无静摩擦/延迟阻尼
        cfg = replace(InsertionCfg(), **{
            **PURE_PIPER_PLANT, "shapes": ("square",), "envs_per_shape": 32, "training": False,
            "dynamics": "real", "hard_state_reset_probability": 0.0, "initial_xy": 0.0, "initial_tilt": 0.0,
            "initial_yaw": 0.0, "initial_z_min": 0.02, "initial_z_max": 0.02, "tip_calibration_error": 0.0,
            "grasp_position_error": 0.0, "grasp_z_error": 0.0, "force_bias": 0.0, "moment_bias": 0.0,
            "physics_cuda_graph": True, "observation_cuda_graph": True})
        env = InsertionEnv(cfg, "cuda:0")
        reset_all(env)
        g: Any = env.groups[0]
        c = g.admittance
        self.assertIsNotNone(c)
        torch.testing.assert_close(c.mass, torch.full_like(c.mass, ADMITTANCE_MASS_KG), rtol=1e-6, atol=0)
        torch.testing.assert_close(c.inertia, torch.full_like(c.inertia, ADMITTANCE_INERTIA_KGM2), rtol=1e-6, atol=0)
        torch.testing.assert_close(g.mass, torch.full_like(g.mass, math.sqrt(0.7 * 1.5)), rtol=1e-6, atol=0)
        torch.testing.assert_close(g.inertia, torch.full_like(g.inertia, math.sqrt(0.003 * 0.008)), rtol=1e-6, atol=0)
        torch.testing.assert_close(g.stiction, torch.zeros_like(g.stiction))
        pos0, q0, _, _ = g.state()
        tip0 = tip_pose(pos0, q0, g.offset)
        for _ in range(25):
            env.step(torch.tensor([1., 0., 0., 0., 0., 0.], device="cuda:0").expand(env.num_envs, 6))
        pos1, q1, _, _ = g.state()
        moved = tip_pose(pos1, q1, g.offset) - tip0
        rot = quat_rotvec(quat_mul(q1, quat_inv(q0))).abs().max()
        self.assertIsNotNone(g.physics_rollout_graph)
        self.assertGreater(float(moved[:, 0].mean()), 0.0025)
        self.assertLess(float(rot), 1e-4)

        # 掩码重置只重置结束环境的导纳参考与虚拟参数
        done = torch.zeros(g.n, dtype=torch.bool, device="cuda:0")
        done[::2] = True
        marker = torch.arange(1, g.n + 1, dtype=torch.float64, device="cuda:0")[:, None]
        for _ in range(3):
            c.mass.copy_(marker)
            g.reset_masked(done)
            torch.testing.assert_close(c.fresh[:, 0], done)
            torch.testing.assert_close(c.mass[~done], marker[~done])
            torch.testing.assert_close(c.mass[done], torch.full_like(c.mass[done], ADMITTANCE_MASS_KG),
                                       rtol=1e-6, atol=0)
            env.step(torch.zeros(env.num_envs, 6, device="cuda:0"))
            self.assertFalse(bool(c.fresh.any()))
        self.assertIsNotNone(g.masked_reset_graph)

        # 随机动力学范围：物理轻刚体 + 导纳虚拟 M/I/K 与真机一致
        rand_cfg = replace(cfg, training=True, dynamics="train", envs_per_shape=256)
        g2: Any = InsertionEnv(rand_cfg, "cuda:0").groups[0]
        g2.difficulty = 1.0
        g2.reset(g2.everyone)
        c2 = g2.admittance
        for value, (low, high) in ((g2.mass, (0.7, 1.5)), (g2.inertia, (0.003, 0.008)),
                                   (c2.mass, (1.0, 4.0)), (c2.inertia, (0.03, 0.12)),
                                   (c2.outer_kp[:, :3], (325.0, 1300.0)), (c2.outer_kp[:, 3:], (2.4, 9.6))):
            self.assertTrue(bool(((value >= low * (1 - 1e-6)) & (value <= high * (1 + 1e-6))).all()))
            self.assertGreater(float(value.std()), 0.)
        torch.testing.assert_close(g2.k, c2.outer_kp.float())
        torch.testing.assert_close(g2.apparent_mass, c2.mass.float())

    def test_six_admittance_stiction_wall_friction_reference_and_sensor_deadzone(self):
        # 六弹簧导纳静摩擦死区：小位移目标（驱动力 < 静摩擦）推不动，大位移目标可推动
        cfg = replace(InsertionCfg(), **{
            **PURE_PIPER_PLANT, "shapes": ("square",), "envs_per_shape": 64, "training": False,
            "dynamics": "real", "hard_state_reset_probability": 0.0, "initial_xy": 0.0, "initial_tilt": 0.0,
            "initial_yaw": 0.0, "initial_z_min": 0.02, "initial_z_max": 0.02, "tip_calibration_error": 0.0,
            "grasp_position_error": 0.0, "grasp_z_error": 0.0, "force_bias": 0.0, "moment_bias": 0.0,
            "force_noise": 0.0, "moment_noise": 0.0,
            "stiction_force": 4.0, "stiction_moment": 0.1, "stiction_moment_xy": 0.4,
            "wall_friction_force": 10.0, "wrench_reference_force_min_n": 3.0,
            "wrench_reference_force_max_n": 15.0,
            "force_deadzone": 0.5, "moment_deadzone": 0.03, "wrench_hysteresis_fraction": 0.02,
            "physics_cuda_graph": True, "observation_cuda_graph": True})
        env = InsertionEnv(cfg, "cuda:0")
        reset_all(env)
        g: Any = env.groups[0]
        # real 模式取一半静摩擦、一半孔壁摩擦、一半传感器死区与滞回
        torch.testing.assert_close(g.stiction[:, :3], torch.full((g.n, 3), 2.0, device="cuda:0"))
        torch.testing.assert_close(g.wall_friction, torch.full((g.n,), 5.0, device="cuda:0"))
        torch.testing.assert_close(g.sensor_deadzone, torch.tensor([[0.25, 0.015]], device="cuda:0").expand(g.n, 2))
        torch.testing.assert_close(g.sensor_hysteresis[:, :3], torch.full((g.n, 3), 0.15, device="cuda:0"))
        self.assertTrue(bool((g.reference_force >= g.wall_friction).all()))
        pos0, q0, _, _ = g.state()
        tip0 = tip_pose(pos0, q0, g.offset)
        # 1 mm 步长 → 内环最大驱动约 800 * 0.001 = 0.8 N < 2.0 N 静摩擦，应几乎不动
        for _ in range(10):
            env.step(torch.tensor([1., 0., 0., 0., 0., 0.], device="cuda:0").expand(g.n, 6))
        pos1, q1, _, _ = g.state()
        self.assertLess(float((tip_pose(pos1, q1, g.offset) - tip0)[:, 0].abs().max()), 1e-4)
        # 10 mm 步长 → 驱动远超 2.0 N 静摩擦，应明显移动
        for _ in range(15):
            env.step(torch.tensor([10., 0., 0., 0., 0., 0.], device="cuda:0").expand(g.n, 6))
        pos2, q2, _, _ = g.state()
        self.assertGreater(float((tip_pose(pos2, q2, g.offset) - tip0)[:, 0].mean()), 0.005)

        # 训练域：wall_friction ∈ [0, 10]，reference_force 严格满足 max(wall_friction, 3.0) <= F_ref <= 15.0，
        # 且 actor 力观测已除以 F_ref（小信号被传感器死区归零）
        train_cfg = replace(cfg, training=True, dynamics="train", envs_per_shape=256)
        env2 = InsertionEnv(train_cfg, "cuda:0")
        g2 = env2.groups[0]
        g2.difficulty = 1.0
        g2.noise_scale = 1.0
        g2.reset(g2.everyone)
        low = g2.wall_friction.clamp_min(3.0)
        self.assertTrue(bool((g2.wall_friction >= 0.0).all() and (g2.wall_friction <= 10.0 + 1e-6).all()))
        self.assertGreater(float(g2.wall_friction.max()), 8.0)
        self.assertTrue(bool(((g2.reference_force >= low - 1e-5) & (g2.reference_force <= 15.0 + 1e-5)).all()))
        self.assertGreater(float(g2.reference_force.std()), 1.0)
        # 检查 actor 观测力归一化与死区生效
        g2.wrench.zero_()
        g2.wrench_bias.zero_()
        g2.sensor_deadzone[:] = torch.tensor([0.5, 0.03], device="cuda:0")
        g2.wrench[:, 2] = 0.4  # 小于 0.5 N 死区 → 应归零
        obs_small, _ = g2.observations_from_noise(
            torch.zeros(g2.n, 6, device="cuda:0"), torch.zeros(g2.n, 3, device="cuda:0"),
            torch.zeros(g2.n, 3, device="cuda:0"))
        torch.testing.assert_close(obs_small[:, 7:10], torch.zeros(g2.n, 3, device="cuda:0"), atol=1e-6, rtol=0)
        g2.wrench[:, 2] = 5.5  # 超死区 5.0 N → 归一化后为 5.0 / reference_force
        obs_big, _ = g2.observations_from_noise(
            torch.zeros(g2.n, 6, device="cuda:0"), torch.zeros(g2.n, 3, device="cuda:0"),
            torch.zeros(g2.n, 3, device="cuda:0"))
        torch.testing.assert_close(obs_big[:, 9], 5.0 / g2.reference_force, atol=1e-5, rtol=1e-5)

        # 验证六弹簧与 PiPER-X 共享的 10–22 ms 反馈延迟 + 内环刚度随机化 + 困难状态池均可稳定运行并捕获 CUDA Graph
        for actuator, extra in (
            ("six_spring", {**PURE_PIPER_PLANT, "stiction_force": 1.8, "stiction_moment_xy": 0.12,
                            "stiction_moment": 0.08}),
            ("piper_x", {"impedance_rate_hz": 200.0, "piper_controller": "admittance",
                         "piper_joint_friction_nm": (0.45, 0.45, 0.78, 0.10, 0.10, 0.06)}),
        ):
            with self.subTest(actuator=actuator):
                dcfg = replace(
                    InsertionCfg(), **{
                        **extra, "actuator": actuator,
                        "shapes": ("rectangle",), "shape_randomization": True, "envs_per_shape": 64,
                        "training": True, "dynamics": "train",
                        "noise_curriculum": True, "noise_curriculum_mode": "adr", "clearance_curriculum": True,
                        "impedance_delay_ms": (10, 22), "target_delay_ms": (0, 15),
                        "piper_admittance_inner_stiffness": (600.0, 1000.0, 15.0, 30.0),
                        "wall_friction_force": 10.0, "wrench_reference_force_min_n": 3.0,
                        "wrench_reference_force_max_n": 15.0,
                        "force_deadzone": 0.5, "moment_deadzone": 0.03, "wrench_hysteresis_fraction": 0.02,
                        "hard_state_reset_probability": 0.15, "success_hold_steps": 30, "episode_seconds": 12.0,
                        "initial_z_min": 0.001, "initial_z_max": 0.01, "initial_plane_margin": 0.001,
                        "physics_cuda_graph": True, "observation_cuda_graph": True,
                    })
                denv = InsertionEnv(dcfg, "cuda:0")
                dg: Any = denv.groups[0]
                dg.difficulty = 1.0
                dg.noise_scale = 1.0
                dg.reset(dg.everyone)
                floor = dg.admittance.inner_floor if actuator == "six_spring" else dg.controller.outer.inner_floor
                self.assertTrue(bool(((floor[:, :3] >= 600.0 - 1e-3) & (floor[:, :3] <= 1000.0 + 1e-3)).all()))
                self.assertTrue(bool(((floor[:, 3:] >= 15.0 - 1e-3) & (floor[:, 3:] <= 30.0 + 1e-3)).all()))
                self.assertGreater(float(floor[:, 0].std()), 10.0)
                self.assertTrue(bool(((dg.impedance_delay >= 10) & (dg.impedance_delay <= 22)).all()))
                dg.hard_valid[:16] = True
                dg.hard_pos[:16] = torch.tensor([0.003, 0.0, 0.002], device="cuda:0")
                with torch.inference_mode():
                    act = torch.tensor([2.0, 0.0, -6.0, 1.5, 0.0, 0.0], device="cuda:0").expand(dg.n, 6)
                    for step in range(25):
                        obs, rew, _, _ = denv.step(act)
                        self.assertTrue(bool(torch.isfinite(obs["actor"]).all() & torch.isfinite(rew).all()))
                        if step in (3, 4, 5):
                            m = torch.zeros(dg.n, dtype=torch.bool, device="cuda:0")
                            m[:16] = True
                            dg.reset_masked(m)
                            # 困难状态恢复的环境不得被标为 ADR 边界探针
                            self.assertTrue(bool((dg.episode_boundary[dg.hard_start] == 0).all()))
                self.assertIsNotNone(dg.physics_rollout_graph)
                self.assertIsNotNone(dg.masked_reset_graph)
                del denv
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
