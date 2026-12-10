import argparse
import math
import unittest

import torch

from actuators.piper_x.kinematics import PiperKinematics, quat_matrix
from actuators.piper_x.model import REFERENCE_TIP_M, nominal_base_pose
from actuators.piper_x.piper_x_mujoco.dynamics import JOINT_LOWER, JOINT_UPPER
from follow.train_follow import follow_config, follow_trajectory
from follow.trajectory import (
    TrajectoryCfg,
    joint_to_tip_trajectory,
    random_pose,
    sample_joint_trajectory,
    sample_trajectory,
    statistics,
)
from follow_wm.world_model import RecurrentActor, WorldModel
from insertion.transforms import canonical_quat, quat_mul, rotate, rotvec_quat


class TrajectoryTest(unittest.TestCase):
    def sample(self, seed: int = 0) -> tuple[TrajectoryCfg, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = TrajectoryCfg()
        generator = torch.Generator().manual_seed(seed)
        start_p, start_q = random_pose(cfg, (256,), generator, torch.device("cpu"))
        p, q = sample_trajectory(cfg, start_p, start_q, 450, generator)
        return cfg, start_p, start_q, p, q

    def test_starts_at_rest_on_start_pose(self) -> None:
        _, start_p, start_q, p, q = self.sample()
        torch.testing.assert_close(p[:, 0], start_p)
        torch.testing.assert_close(q[:, 0], start_q, atol=1e-6, rtol=0)
        torch.testing.assert_close(p[:, 1], start_p, atol=1e-4, rtol=0)

    def test_limits_and_workspace(self) -> None:
        cfg, _, _, p, q = self.sample()
        stats = statistics(cfg, p, q)
        # 各段只在有限点上检查峰值，留 1% 余量
        self.assertLessEqual(stats["speed_mps"].max().item(), cfg.speed_max_mps * 1.01)
        self.assertLessEqual(stats["accel_mps2"].max().item(), cfg.accel_max_mps2 * 1.01)
        self.assertLessEqual(stats["angular_speed_rad_s"].max().item(), cfg.angular_speed_max_rad_s * 1.01)
        self.assertLessEqual(stats["angular_accel_rad_s2"].max().item(), cfg.angular_accel_max_rad_s2 * 1.01)
        self.assertTrue(stats["still_fraction"].mean().item() > 0.02)
        # 穿越节点的 Hermite 可略越出途经点包络
        margin = 0.01
        self.assertLessEqual(p[..., :2].abs().max().item(), cfg.xy_range_m + margin)
        self.assertGreaterEqual(p[..., 2].min().item(), cfg.z_min_m - margin)
        self.assertTrue(torch.isfinite(q).all())
        self.assertLess(torch.linalg.vector_norm(q, dim=-1).sub(1).abs().max().item(), 1e-5)
        self.assertLessEqual(torch.rad2deg(2 * torch.acos(q[..., 0].clamp(-1, 1))).max().item(),
                             math.degrees(cfg.tilt_max_rad + cfg.yaw_max_rad) + 5)

    def test_still_moving_and_end(self) -> None:
        cfg, _, _, p, q = self.sample()
        moving = (statistics(cfg, p, q)["still_fraction"] < 0.5).int()
        stops = (moving.diff(dim=1) == -1).sum(-1)
        self.assertGreater((stops >= 1).float().mean().item(), 0.3)
        # 终点之后逐位不变
        same = (p[:, 1:] == p[:, :-1]).all(-1) & (q[:, 1:] == q[:, :-1]).all(-1)
        self.assertGreater(same.flip(1).int().cumprod(1).sum(1).gt(100).float().mean().item(), 0.1)
        generator = torch.Generator().manual_seed(0)
        frozen = TrajectoryCfg(start_still_probability=1.0, end_probability=1.0)
        start_p, start_q = random_pose(frozen, (8,), generator, torch.device("cpu"))
        p, q = sample_trajectory(frozen, start_p, start_q, 100, generator)
        self.assertTrue(torch.equal(p, start_p[:, None].expand_as(p)))
        self.assertTrue(torch.equal(q, q[:, :1].expand_as(q)))

    def test_deterministic(self) -> None:
        *_, p1, q1 = self.sample(3)
        *_, p2, q2 = self.sample(3)
        torch.testing.assert_close(p1, p2)
        torch.testing.assert_close(q1, q2)

    def test_joint_trajectory_limits_holds_and_fk(self) -> None:
        cfg = follow_trajectory("piper_x")
        self.assertTrue(cfg.joint_space)
        kin = PiperKinematics("cpu", torch.float32)
        bp, bq = nominal_base_pose()
        n, steps = 64, 300
        base_p = torch.tensor(bp, dtype=torch.float32).expand(n, 3)
        base_r = quat_matrix(torch.tensor(bq, dtype=torch.float32)).expand(n, 3, 3)
        tip = torch.tensor([[0., 0., REFERENCE_TIP_M]], dtype=torch.float32).expand(n, 3)
        gen = torch.Generator().manual_seed(7)
        q_traj = sample_joint_trajectory(cfg, kin, tip, steps, gen)
        self.assertEqual(q_traj.shape, (n, steps, 6))
        # 所有关节始终在 URDF 物理限位内，且每关节都在变化
        self.assertTrue(bool((q_traj > torch.tensor(JOINT_LOWER, dtype=torch.float32)).all()))
        self.assertTrue(bool((q_traj < torch.tensor(JOINT_UPPER, dtype=torch.float32)).all()))
        self.assertTrue(bool(((q_traj.amax(1) - q_traj.amin(1)).mean(0) > 0.02).all()))
        p, q = joint_to_tip_trajectory(q_traj, kin, tip, base_p, base_r)
        stats = statistics(cfg, p, q)
        self.assertLessEqual(stats["speed_mps"].max().item(), cfg.speed_max_mps * 1.1)
        self.assertLessEqual(stats["angular_speed_rad_s"].max().item(), cfg.angular_speed_max_rad_s * 1.1)
        self.assertGreater(stats["still_fraction"].mean().item(), 0.05)
        # 冻结参数下逐位保持不变
        frozen = TrajectoryCfg(joint_space=True, start_still_probability=1.0, end_probability=1.0)
        qf = sample_joint_trajectory(frozen, kin, tip[:8], 80, torch.Generator().manual_seed(0))
        pf, rotf = joint_to_tip_trajectory(qf, kin, tip[:8], base_p[:8], base_r[:8])
        self.assertTrue(torch.equal(qf, qf[:, :1].expand_as(qf)))
        self.assertTrue(torch.equal(pf, pf[:, :1].expand_as(pf)))
        self.assertTrue(torch.equal(rotf, rotf[:, :1].expand_as(rotf)))

    def test_follow_configs_and_base_frame_world_model(self) -> None:
        six = follow_config(argparse.Namespace(actuator="six_spring", domain="pure_piper", blind=False,
                                               envs=16, episode_seconds=10.0, seed=1), 0)
        self.assertTrue(six.tip_com)
        self.assertTrue(six.six_admittance)
        self.assertEqual((six.mass_min_kg, six.mass_max_kg), (0.7, 1.5))
        self.assertEqual((six.inertia_min_kgm2, six.inertia_max_kgm2), (0.003, 0.008))
        self.assertEqual(six.impedance_delay_ms, (0, 0))
        self.assertIsNone(six.impedance_rate_hz)
        self.assertEqual(six.piper_admittance_mass_kg, (1.0, 4.0))
        self.assertEqual(six.piper_admittance_inertia_kgm2, (0.03, 0.12))
        self.assertEqual(six.piper_admittance_stiffness, (325.0, 1300.0, 2.4, 9.6))
        piper = follow_config(argparse.Namespace(actuator="piper_x", domain="real2sim", blind=False,
                                                 envs=16, episode_seconds=10.0, seed=1), 0)
        self.assertEqual(piper.piper_controller, "admittance")
        self.assertTrue(piper.privileged_actor)
        # 验证 base_pose=True 世界模型的 SE(3) 等变性（绕基座平移与旋转后预测一致）
        n, feat_dim = 8, 28
        wm = WorldModel(hidden=64, layers=2, input_dim=37 + feat_dim, base_pose=True)
        for p in wm.parameters():
            torch.nn.init.normal_(p, 0.0, 0.05)
        gen = torch.Generator().manual_seed(4)
        q0 = canonical_quat(rotvec_quat(torch.randn(n, 3, generator=gen) * 0.3))
        bq0 = canonical_quat(rotvec_quat(torch.randn(n, 3, generator=gen) * 0.3))
        state = {
            "p": torch.randn(n, 3, generator=gen), "q": q0,
            "v": torch.randn(n, 3, generator=gen) * 0.1, "w": torch.randn(n, 3, generator=gen) * 0.2,
            "wrench": torch.randn(n, 6, generator=gen) * 0.5,
            "queue_p": torch.randn(n, 3, 3, generator=gen),
            "queue_q": canonical_quat(rotvec_quat(torch.randn(n, 3, 3, generator=gen) * 0.3)),
            "goal_p": torch.randn(n, 3, generator=gen),
            "goal_q": canonical_quat(rotvec_quat(torch.randn(n, 3, generator=gen) * 0.3)),
            "phase": torch.zeros(n),
        }
        ctx = {"features": torch.randn(n, feat_dim, generator=gen), "delay": torch.zeros(n, dtype=torch.long),
               "pivot": torch.zeros(n, 3), "slip_omega": torch.zeros(n),
               "base_p": torch.randn(n, 3, generator=gen), "base_q": bq0}
        act = torch.randn(n, 6, generator=gen)
        out1 = wm.step(state, ctx, act, piper)
        # 施加全局刚体变换 (dp, dq)
        dp = torch.tensor([[0.7, -0.4, 0.3]]).expand(n, 3)
        dq = canonical_quat(rotvec_quat(torch.tensor([[0.2, -0.5, 0.8]]))).expand(n, 4)
        xform_p = lambda t: dp + rotate(dq, t)
        xform_q = lambda t: canonical_quat(quat_mul(dq, t))
        state2 = {
            **state,
            "p": xform_p(state["p"]), "q": xform_q(state["q"]),
            "v": rotate(dq, state["v"]), "w": rotate(dq, state["w"]),
            "queue_p": dp[:, None] + rotate(dq[:, None].expand(-1, 3, -1), state["queue_p"]),
            "queue_q": canonical_quat(quat_mul(dq[:, None].expand(-1, 3, -1), state["queue_q"])),
            "goal_p": xform_p(state["goal_p"]), "goal_q": xform_q(state["goal_q"]),
        }
        ctx2 = {**ctx, "base_p": xform_p(ctx["base_p"]), "base_q": xform_q(ctx["base_q"])}
        act2 = torch.cat((rotate(dq, act[:, :3]), rotate(dq, act[:, 3:])), -1)
        out2 = wm.step(state2, ctx2, act2, piper)
        torch.testing.assert_close(out2["p"], xform_p(out1["p"]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out2["q"], xform_q(out1["q"]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out2["v"], rotate(dq, out1["v"]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out2["w"], rotate(dq, out1["w"]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out2["wrench"], out1["wrench"], atol=1e-5, rtol=1e-5)

    def test_pure_piper_sim2real_and_large_gap_actor_compat(self) -> None:
        cfg = follow_config(argparse.Namespace(actuator="six_spring", domain="pure_piper_sim2real", blind=True,
                                               envs=16, episode_seconds=10.0, seed=1), 0)
        self.assertTrue(cfg.tip_com and cfg.six_admittance)
        self.assertEqual(cfg.impedance_delay_ms, (10, 22))
        self.assertEqual(cfg.target_delay_ms, (0, 15))
        self.assertEqual(cfg.piper_admittance_inner_stiffness, (600.0, 1000.0, 15.0, 30.0))
        self.assertEqual((cfg.stiction_force, cfg.stiction_moment_xy, cfg.stiction_moment), (1.8, 0.12, 0.08))
        self.assertEqual((cfg.force_deadzone, cfg.moment_deadzone, cfg.wrench_hysteresis_fraction), (0.5, 0.03, 0.02))
        self.assertEqual((cfg.force_bias, cfg.moment_bias), (0.5, 0.05))
        # 老 b13_nt state_dict 可无缝加载进带 asinh 压缩、无 clip 的新 RecurrentActor，且 10 cm 不饱和
        old = RecurrentActor(85, action_observation=False, step_observation=False)
        new = RecurrentActor(85, action_observation=False, step_observation=False,
                             norm_clip=None, pos_asinh_m=0.01)
        new.load_state_dict(old.state_dict())
        obs_10 = torch.zeros(1, 85)
        obs_10[0, 0], obs_10[0, 3] = 0.01, 1.0
        obs_100 = torch.zeros(1, 85)
        obs_100[0, 0], obs_100[0, 3] = 0.10, 1.0
        self.assertGreater(float(new.inputs(obs_100)[0, 0]), float(new.inputs(obs_10)[0, 0]) * 3.0)
        self.assertAlmostEqual(float(new.inputs(torch.tensor([[0.0005] + [0.0] * 84]))[0, 0]), 0.0005, places=6)


if __name__ == "__main__":
    unittest.main()
