"""孔位搜索：形状随机化、重置、不准确目标点、循环模型与 gSDE"""

from argparse import Namespace
from dataclasses import asdict, replace
import math
from pathlib import Path
import tempfile
from typing import Any
import unittest

from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
import torch
from torch.distributions import Normal

from insertion.policy import load_checkpoint
from export_policy import export, export_onnx
from insertion.config import InsertionCfg
from insertion.env import InsertionEnv, warp_stream
from insertion.model import (
    CHRONO_MAX_STEPS,
    DEFAULT_ACTION_BOUND,
    GSDE_DISTRIBUTION,
    INSERTION_OBS_ENCODING,
    ActionBound,
    MinGRU,
    ObservationEncoder,
    SkipRNNModel,
)
from insertion.ppo import SmoothPPO
from insertion.transforms import rotate, tip_pose
from search_prior.train_search import SEARCH_SHAPES, search_runner
from insertion.contract import contract
from insertion.training import ContinuousRunner, atomic_json, resume_training

SEARCH: dict[str, Any] = dict(initial_xy=0.005, workspace_xy_radius_m=0.025)


class SearchPriorTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_randomized_shapes_insert_only_when_aligned(self):
        cfg = InsertionCfg(shapes=SEARCH_SHAPES, envs_per_shape=16, shape_randomization=True,
                           rim_probability=0.5, training=False, dynamics="nominal", seed=3,
                           grasp_position_error=0., grasp_z_error=0., tip_calibration_error=0.,
                           stiction_force=0., stiction_moment=0., enable_timeout=False,
                           physics_cuda_graph=True, observation_cuda_graph=True)
        env = InsertionEnv(cfg, "cuda:0")
        for g in env.groups:
            with self.subTest(shape=g.shape):
                n = g.n
                shifted = torch.arange(n, device=g.device) >= n // 2
                # 单孔偏移半个孔口半径；双脚偏移一个槽距，一只脚正对中间干扰槽
                offset = g.shape_params[:, 2] if g.shape == "dual" else 0.5 * g.opening_radius
                self.assertGreater(float(g.shape_params[:, 0].std()), 0.)
                with torch.inference_mode():
                    pos = torch.zeros(n, 3, device=g.device)
                    pos[:, 0] = torch.where(shifted, offset, 0.)
                    pos[:, 2] = 0.002
                    q = torch.tensor([1., 0, 0, 0], device=g.device).expand(n, 4)
                    g.sim.data.qpos[:, :3] = pos - rotate(q, g.offset)
                    g.sim.data.qpos[:, 3:7] = q
                    g.sim.data.qvel[:] = 0
                    g.sim.forward()
                    action = torch.zeros(n, 6, device=g.device)
                    action[:, 2] = -1.
                    for _ in range(40):
                        g.step(action)
                    q = g.sim.data.qpos[:, 3:7]
                    tip = g.sim.data.qpos[:, :3] + rotate(q, g.offset)
                    inserted = g.geometry.definition.inserted(g.geo, g.shape_params, tip, q)
                self.assertTrue(bool((tip[~shifted, 2] < -0.01).all()))
                self.assertTrue(bool((tip[shifted, 2] > -(g.rim_height[shifted] + 0.0006)).all()))
                self.assertTrue(bool(inserted[~shifted].all()))
                if g.shape == "dual":
                    self.assertFalse(bool(inserted[shifted].any()))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_domain_randomization_grows_with_curriculum_difficulty(self):
        cfg = InsertionCfg(shapes=("rectangle",), envs_per_shape=256, shape_randomization=True,
                           rim_probability=1.0, tip_com=True, mass_min_kg=0.5, mass_max_kg=1.5, seed=2)
        g: Any = InsertionEnv(cfg, "cuda:0").groups[0]
        ids = torch.arange(g.n, device=g.device)
        g.difficulty = 0.
        tip_z = lambda: tip_pose(g.state()[0], g.state()[1], g.offset)[:, 2]
        g.reset(ids)
        torch.testing.assert_close(tip_z(), torch.full((g.n,), cfg.initial_z_min, device=g.device))
        torch.testing.assert_close(g.damping_ratio, torch.ones_like(g.damping_ratio))
        self.assertTrue(bool((g.rim_height == 0).all()))
        self.assertLess(float(g.apparent_mass.std()), 1e-6)
        g.difficulty = 1.
        g.reset(ids)
        self.assertGreater(float(tip_z().max()), 0.045)
        self.assertLess(float(g.damping_ratio.min()), 0.4)
        self.assertTrue(bool((g.rim_height > 0).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_masked_graph_reset_keeps_running_envs_and_matches_eager(self):
        for shape in ("dual", "pentagon"):
            with self.subTest(shape=shape):
                self.check_masked_graph_reset(shape)

    def check_masked_graph_reset(self, shape: str) -> None:
        cfg = replace(InsertionCfg(shapes=(shape,), envs_per_shape=32, shape_randomization=True,
                                   rim_probability=0.5, hard_state_reset_probability=0.5, training=True,
                                   noise_curriculum=True, noise_curriculum_mode="adr", clearance_curriculum=True,
                                   initial_z_min=0.001, initial_z_max=0.01, initial_plane_margin=0.001,
                                   initial_tilt=math.radians(20), initial_yaw=math.radians(20),
                                   physics_cuda_graph=True, observation_cuda_graph=True, seed=4), **SEARCH)
        env = InsertionEnv(cfg, "cuda:0")
        g = env.groups[0]
        g.difficulty = 0.7
        g.set_clearance(0.0005)
        g.noise_scale, g.noise_floor, g.clearance_max = 0.8, 0.3, 0.001
        g.hard_valid[:16] = True

        def state():
            tensors = {k: v.clone() for k, v in vars(g).items() if isinstance(v, torch.Tensor)}
            # 重置后整组 forward 会按当前 qpos 刷新派生量（与原即时重置相同），故只比较状态量
            tensors.update({k: getattr(g.sim.data, k)[:].clone() for k in ("qpos", "qvel", "xfrc_applied")})
            tensors.update({k: getattr(g.sim.model, k)[:].clone() for k in g.expanded_fields})
            return tensors

        with torch.inference_mode():
            for _ in range(3):
                env.step(torch.full((g.n, 6), 0.2, device=g.device))
            mask = torch.zeros(g.n, dtype=torch.bool, device=g.device)
            mask[[2, 9, 31]] = True
            for _ in range(3):
                before = state()
                g.reset_masked(mask)
                after = state()
                for key, old in before.items():
                    new = after[key]
                    if key in ("targets_p", "targets_q"):
                        old, new = old.transpose(0, 1), new.transpose(0, 1)
                    if old.dim() and old.shape[0] == g.n:
                        self.assertTrue(torch.equal(old[~mask], new[~mask]), key)
                self.assertTrue(bool((g.length[mask] == 0).all()))
            self.assertIsNotNone(g.masked_reset_graph)
            pos, q, _, _ = g.state()
            fresh = mask & ~g.hard_start
            if fresh.any():
                tip = tip_pose(pos, q, g.offset)
                self.assertTrue(bool((tip[fresh, 2] >= g.initial_minimum_tip_height(q)[fresh] - 1e-7).all()))
            # 同一发生器状态下，即时执行与图回放逐位一致
            rng = g.generator.get_state()
            signature = g.masked_reset_signature
            g.masked_reset_signature = None
            g.reset_masked(mask)
            eager = state()
            g.generator.set_state(rng)
            g.masked_reset_signature = signature
            g.reset_masked(mask)
            replay = state()
        for key, value in eager.items():
            self.assertTrue(torch.equal(value, replay[key]), key)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_hard_start_restores_recorded_shape(self):
        cfg = InsertionCfg(shapes=("rectangle",), envs_per_shape=8, shape_randomization=True,
                           hard_state_reset_probability=1.0, seed=5)
        g = InsertionEnv(cfg, "cuda:0").groups[0]
        g.difficulty = 1.
        params = torch.tensor([0.005, 0.002, 0., 0.0004], device=g.device)
        g.hard_params[:] = params
        g.hard_rim[:] = torch.tensor([0.0015, 0.003], device=g.device)
        g.hard_pos[:] = torch.tensor([0.01, 0., 0.003], device=g.device)
        g.hard_valid[:] = True
        ids = torch.arange(g.n, device=g.device)
        g.reset(ids)
        self.assertTrue(bool(g.hard_start.all()))
        torch.testing.assert_close(g.shape_params, params.expand(g.n, -1))
        torch.testing.assert_close(g.rim_height, torch.full((g.n,), 0.0015, device=g.device))
        peg = g.geom_index["peg"]
        torch.testing.assert_close(g.sim.model.geom_size[:, peg, :2],
                                   (params[:2] - params[3]/2).expand(g.n, -1))
        wall = g.geom_index["wall_left"]
        self.assertTrue(bool(torch.allclose(g.sim.model.geom_pos[:, wall, 2],
                                            torch.full((g.n,), -g.geometry.depth/2 - 0.0015, device=g.device))))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_adr_clearance_offsets_polygon_walls_without_gaps(self):
        cfg = InsertionCfg(shapes=("pentagon", "rectangle"), envs_per_shape=256, shape_randomization=True,
                           training=True, noise_curriculum=True, noise_curriculum_mode="adr",
                           clearance_curriculum=True, seed=6)
        env = InsertionEnv(cfg, "cuda:0")
        for g in env.groups:
            g.set_clearance(0.0005)
            g.reset(torch.arange(g.n, device=g.device))
            c = g.shape_params[:, 3]
            self.assertEqual(g.clearance, cfg.clearance)
            self.assertTrue(bool(((c >= 0.0005) & (c <= 0.002 + 1e-9)).all()))
            probe = g.episode_boundary == 2
            self.assertTrue(bool(probe.any()) and bool((c[probe] == 0.0005).all()))
            # 收拢阶段：间隙上限与噪声下限向难侧移动
            g.noise_scale, g.noise_floor, g.clearance_max = 0.8, 0.5, 0.001
            g.reset(torch.arange(g.n, device=g.device))
            c, s = g.shape_params[:, 3], g.episode_noise_scale
            self.assertTrue(bool(((c >= 0.0005) & (c <= 0.001 + 1e-9)).all()))
            self.assertTrue(bool(((s >= 0.5) & (s <= 0.8 + 1e-6)).all()))
            self.assertTrue(bool(torch.allclose(s[g.episode_boundary == 1], torch.tensor(0.8, device=g.device))))
            g.noise_floor, g.clearance_max = 0., 0.002
            g.reset(torch.arange(g.n, device=g.device))
        g, sides = env.groups[0], 5
        half_angle = math.pi/sides
        peg_apothem = g.geometry.radius*g.shape_params[:, 0]*math.cos(half_angle) - cfg.clearance/2
        angles = torch.arange(sides, device=g.device)*2*half_angle + math.pi/2
        vertices = torch.stack((angles.cos(), angles.sin()), -1)
        walls = []
        for i in range(sides):
            gid = g.geom_index[f"wall_{i}"]
            center, half = g.sim.model.geom_pos[:, gid, :2], g.sim.model.geom_size[:, gid, :2]
            w, _, _, z = g.model.geom_quat[gid]
            walls.append((center, half, 2*math.atan2(z, w)))
            # 孔壁内表面到插头对应侧面的距离为半个回合间隙
            torch.testing.assert_close(torch.linalg.vector_norm(center, dim=-1) - half[:, 1] - peg_apothem,
                                       g.shape_params[:, 3]/2)
        # 孔口顶点外侧 0.05 mm 落在孔壁内，内侧 0.05 mm 不在任何孔壁内
        for sign, expected in ((1., True), (-1., False)):
            points = (g.opening_radius[:, None, None] + sign*5e-5)*vertices
            covered = torch.zeros(g.n, sides, dtype=torch.bool, device=g.device)
            for center, half, yaw in walls:
                d = points - center[:, None]
                local = torch.stack((d[..., 0]*math.cos(yaw) + d[..., 1]*math.sin(yaw),
                                     -d[..., 0]*math.sin(yaw) + d[..., 1]*math.cos(yaw)), -1)
                covered |= (local.abs() <= half[:, None]).all(-1)
            self.assertTrue(bool((covered == expected).all()), sign)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_recurrent_actor_critic_trains_resumes_and_exports(self):
        torch.set_num_threads(1)
        cfg = InsertionCfg(envs_per_shape=4, shapes=("square",), episode_seconds=0.08, **SEARCH)
        config = search_runner(Namespace(steps=4, rnn_hidden=64, rnn_layers=2, mini_batches=4,
                                         gsde_resample_steps=25, phase_coef=0.1, phase_lr=1e-3))
        self.assertEqual(config["actor"]["distribution_cfg"]["class_name"], GSDE_DISTRIBUTION)
        metadata = {"environment": asdict(cfg), "runner": config, "contract": contract(cfg)}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            atomic_json(output / "config.json", metadata)
            runner = ContinuousRunner(InsertionEnv(cfg, "cuda:0"), config, output, metadata)
            alg_actor: Any = runner.alg.actor
            alg_critic: Any = runner.alg.critic
            for model in (alg_actor, alg_critic):
                self.assertIsInstance(model.rnn.rnn, MinGRU)
            # 初始保留比例 u/(1+u)，u 铺满 [1, T-1]
            retain = 1 - torch.sigmoid(alg_actor.rnn.rnn.layers[0].bias[:64].detach())
            self.assertGreaterEqual(float(retain.min()), 0.5 - 1e-6)
            self.assertLessEqual(float(retain.max()), 1 - 1 / CHRONO_MAX_STEPS + 1e-6)
            tau = 1 / (1 - retain)
            self.assertLess(float(tau.min()), 50.)
            self.assertGreater(float(tau.max()), 400.)
            before = alg_critic.rnn.rnn.layers[1].weight.detach().clone()
            runner.learn(1)
            self.assertFalse(torch.equal(before, alg_critic.rnn.rnn.layers[1].weight.detach()))
            saved = torch.load(output / "checkpoint.pt", weights_only=True, map_location="cpu")
            self.assertEqual(saved["critic_state_dict"]["phase_head.weight"].shape, (4, 64))
            labels = runner.env.get_observations()["phase"]
            self.assertEqual(labels.dtype, torch.long)
            self.assertTrue(bool(((labels >= 0) & (labels < 4)).all()))
            resumed = ContinuousRunner(InsertionEnv(cfg, "cuda:0"), config, output, metadata)
            resume_training(resumed, cfg, 1)
            resumed_critic: Any = resumed.alg.critic
            torch.testing.assert_close(resumed_critic.rnn.rnn.layers[1].weight.cpu(),
                                       saved["critic_state_dict"]["rnn.rnn.layers.1.weight"])
            # 旧检查点 actor/critic 共用一组：按当前分组切分，critic 恢复与 actor 相同的学习率
            optimizer = saved["optimizer_state_dict"]
            merged = {**optimizer, "param_groups": [{**optimizer["param_groups"][0], "lr": 1e-6, "params": [
                i for group in optimizer["param_groups"] for i in group["params"]]}]}
            resumed.alg.load({**saved, "optimizer_state_dict": merged}, None, True)
            self.assertEqual([g["lr"] for g in resumed.alg.optimizer.param_groups],
                             [1e-6, 1e-6, 1e-3])
            resumed.learn(1)
            _, actor = load_checkpoint(output / "checkpoint.pt", "cuda:0")
            self.assertIsInstance(actor.rnn.rnn, MinGRU)
            self.assertEqual(actor.rnn.rnn.hidden_size, 64)
            self.assertEqual(actor.obs_dim, 13)
            self.assertFalse(any(isinstance(m, torch.nn.LayerNorm) for m in actor.modules()))
            # 导出函数内部逐步校验 TorchScript/ONNX 与原模型的序列数值等价
            export(output / "checkpoint.pt", output / "jit", samples=100)
            export_onnx(output / "checkpoint.pt", output / "onnx", samples=100)

    def test_mingru_update_batch_matches_rollout_across_resets(self):
        # 更新时按回合切分、零初始化的整段计算，须与带异步复位的逐步 rollout 一致（复位后无残留记忆）
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda:0")
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(5)
                n, steps = 6, 12
                obs = TensorDict({"actor": torch.randn(n, 13), "critic": torch.randn(n, 15)}, [n], device=device)
                groups = {"actor": ["actor"], "critic": ["critic"]}
                model: dict[str, Any] = dict(hidden_dims=(8,), rnn_type="gru", rnn_hidden_dim=8, rnn_num_layers=2)
                actor = SkipRNNModel(obs, groups, "actor", 6, **model,
                                     distribution_cfg={"class_name": GSDE_DISTRIBUTION}).to(device)
                critic = SkipRNNModel(obs, groups, "critic", 1, **model).to(device)
                storage = RolloutStorage("rl", n, steps, obs, [6], device=device)
                alg = SmoothPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=1, device=device)
                dones = torch.rand(steps, n, device=device) < 0.25
                with torch.inference_mode():
                    for t in range(steps):
                        step_obs = obs.apply(torch.randn_like)
                        alg.act(step_obs)
                        alg.process_env_step(step_obs, torch.randn(n, device=device), dones[t].long(), {})
                    alg.compute_returns(obs)
                    batch = next(storage.recurrent_mini_batch_generator(1, 1))
                    actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0],
                          stochastic_output=True)
                assert batch.old_distribution_params is not None
                for new, old in zip(actor.output_distribution_params, batch.old_distribution_params, strict=True):
                    torch.testing.assert_close(new, old, atol=1e-6, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_mingru_fused_scan_gradients_match_stepwise(self):
        torch.manual_seed(6)
        rnn = MinGRU(13, 32, 2, CHRONO_MAX_STEPS).cuda()
        x, h0 = torch.randn(64, 5, 13, device="cuda"), torch.randn(2, 5, 32, device="cuda").tanh()
        out, last = rnn(x, h0)
        fused = torch.autograd.grad(out.square().sum() + last.sum(), list(rnn.parameters()))
        h, steps = h0, []
        for t in range(x.shape[0]):
            y, h = rnn(x[t:t + 1], h)
            steps.append(y)
        stepwise = torch.autograd.grad(torch.cat(steps).square().sum() + h.sum(), list(rnn.parameters()))
        torch.testing.assert_close(out, torch.cat(steps), atol=1e-6, rtol=1e-5)
        for a, b in zip(fused, stepwise, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_ppo_single_environment_minibatch_pairs_likelihoods_by_step(self):
        torch.manual_seed(8)
        obs = TensorDict({"actor": torch.randn(1, 13), "critic": torch.randn(1, 15)}, [1])
        groups = {"actor": ["actor"], "critic": ["critic"]}
        model: dict[str, Any] = dict(hidden_dims=(8,), rnn_type="gru", rnn_hidden_dim=8, rnn_num_layers=1)
        actor = SkipRNNModel(obs, groups, "actor", 6, **model,
                             distribution_cfg={"class_name": GSDE_DISTRIBUTION, "resample_steps": 1})
        critic = SkipRNNModel(obs, groups, "critic", 1, **model)
        storage = RolloutStorage("rl", 1, 4, obs, [6])
        alg = SmoothPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=1)
        with torch.inference_mode():
            for _ in range(4):
                alg.act(obs)
                alg.process_env_step(obs, torch.zeros(1), torch.zeros(1, dtype=torch.long), {})
            alg.compute_returns(obs)
            storage.advantages.fill_(1)
        self.assertAlmostEqual(alg.update()["surrogate"], -1.0, places=5)

    def test_critic_rate_on_resume_and_kl_update(self):
        torch.manual_seed(7)
        obs = TensorDict({"actor": torch.randn(4, 13), "critic": torch.randn(4, 15)}, [4])
        groups = {"actor": ["actor"], "critic": ["critic"]}
        model: dict[str, Any] = dict(hidden_dims=(8,), rnn_type="gru", rnn_hidden_dim=8)
        for schedule in ("actor", 3e-5):
            with self.subTest(schedule=schedule):
                actor = SkipRNNModel(obs, groups, "actor", 6, **model, rnn_num_layers=1,
                                     distribution_cfg={"class_name": GSDE_DISTRIBUTION})
                critic = SkipRNNModel(obs, groups, "critic", 1, **model, rnn_num_layers=2)
                storage = RolloutStorage("rl", 4, 4, obs, [6])
                alg = SmoothPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=1,
                                learning_rate=1e-4, critic_learning_rate=schedule)
                saved = alg.save()
                saved["optimizer_state_dict"]["param_groups"][0]["lr"] = 6e-5
                alg.load(saved, None, True)
                critic_rate = 6e-5 if schedule == "actor" else schedule
                self.assertEqual([g["lr"] for g in alg.optimizer.param_groups], [6e-5, critic_rate])
                with torch.inference_mode():
                    for _ in range(4):
                        alg.act(obs)
                        alg.process_env_step(obs, torch.randn(4), torch.zeros(4, dtype=torch.long), {})
                    alg.compute_returns(obs)
                    assert storage.distribution_params is not None
                    storage.distribution_params[0].add_(1.0)  # Force KL above the decrease threshold.
                alg.update()
                actor_rate, critic_rate = [g["lr"] for g in alg.optimizer.param_groups]
                self.assertAlmostEqual(actor_rate, 4e-5)
                self.assertEqual(critic_rate, actor_rate if schedule == "actor" else schedule)

    def test_dual_target_entropy_and_decoupled_std_lr(self):
        torch.manual_seed(9)
        obs = TensorDict({"actor": torch.randn(4, 13), "critic": torch.randn(4, 15)}, [4])
        groups = {"actor": ["actor"], "critic": ["critic"]}
        model: dict[str, Any] = dict(hidden_dims=(8,), rnn_type="gru", rnn_hidden_dim=8)

        def make(init_std: float, **alg_kw):
            actor = SkipRNNModel(obs, groups, "actor", 6, **model, rnn_num_layers=1,
                                 distribution_cfg={"class_name": GSDE_DISTRIBUTION, "init_std": init_std})
            critic = SkipRNNModel(obs, groups, "critic", 1, **model, rnn_num_layers=2)
            storage = RolloutStorage("rl", 4, 4, obs, [6])
            return SmoothPPO(actor, critic, storage, num_learning_epochs=2, num_mini_batches=2,
                             learning_rate=1e-4, **alg_kw)

        def step_update(alg: SmoothPPO, zero_adv: bool = True) -> dict[str, float]:
            with torch.inference_mode():
                for _ in range(4):
                    alg.act(obs)
                    alg.process_env_step(obs, torch.zeros(4), torch.zeros(4, dtype=torch.long), {})
                alg.compute_returns(obs)
                if zero_adv:
                    alg.storage.advantages.zero_()
            return alg.update()

        # 1) 旧未拆分检查点热迁移到 std_lr_scale=0.2 + target_std=0.20，逐张量保留 Adam 动量与主学习率
        legacy = make(0.12)
        step_update(legacy, zero_adv=False)
        saved = legacy.save()
        saved["optimizer_state_dict"]["param_groups"][0]["lr"] = 5e-5
        upgraded = make(0.12, target_std=0.20, entropy_dual_lr=5e-3, entropy_dual_rho=0.02, std_lr_scale=0.2)
        upgraded.load(saved, None, True)
        self.assertEqual([g["lr"] for g in upgraded.optimizer.param_groups], [5e-5, 1e-5, 5e-5])
        log_std_param: Any = getattr(upgraded.actor.distribution, "log_std")
        self.assertEqual(tuple(upgraded.optimizer.state[log_std_param]["exp_avg"].shape), tuple(log_std_param.shape))

        # 2) std 低于 target_std 时，增广拉格朗日对偶 α 抬升并把 std 往上拉
        std_before = float(log_std_param.detach().exp().mean())
        losses = step_update(upgraded)
        self.assertGreater(upgraded.entropy_alpha, 0.0)
        self.assertGreater(losses["entropy_alpha"], 0.0)
        self.assertGreater(float(log_std_param.detach().exp().mean()), std_before)

        # 3) save/load 持久化 entropy_alpha 与解耦学习率比例
        saved_dual = upgraded.save()
        restored = make(0.12, target_std=0.20, entropy_dual_lr=5e-3, entropy_dual_rho=0.02, std_lr_scale=0.2)
        restored.load(saved_dual, None, True)
        self.assertAlmostEqual(restored.entropy_alpha, upgraded.entropy_alpha)
        self.assertEqual(restored.optimizer.param_groups[1]["lr"], restored.optimizer.param_groups[0]["lr"] * 0.2)

        # 4) std 高于 target_std 时，α 平滑衰减回 0，无额外干扰
        with torch.no_grad():
            getattr(restored.actor.distribution, "log_std").fill_(math.log(0.40))
        for _ in range(3):
            step_update(restored)
        self.assertEqual(restored.entropy_alpha, 0.0)

        # 5) 对称路径：从已拆分检查点切回 std_lr_scale=1.0 时逐张量还原 Adam 动量
        unsplit = make(0.12, std_lr_scale=1.0)
        unsplit.load(saved_dual, None, True)
        unsplit_log_std: Any = getattr(unsplit.actor.distribution, "log_std")
        self.assertEqual(tuple(unsplit.optimizer.state[unsplit_log_std]["exp_avg"].shape),
                         tuple(unsplit_log_std.shape))

        # 6) wrench_scale 使 smooth_loss 微扰按 F_ref 缩放，大 F_ref 下微扰幅度更小
        obs_w = TensorDict({"actor": torch.zeros(4, 13), "critic": torch.zeros(4, 15),
                            "free_air": torch.ones(4, 1), "noise_scale": torch.ones(4, 1),
                            "wrench_scale": torch.full((4, 6), 1.0)}, [4])
        actor_s = SkipRNNModel(obs_w, groups, "actor", 6, **model, rnn_num_layers=1,
                               distribution_cfg={"class_name": GSDE_DISTRIBUTION, "init_std": 0.12})
        critic_s = SkipRNNModel(obs_w, groups, "critic", 1, **model, rnn_num_layers=2)
        storage_s = RolloutStorage("rl", 4, 4, obs_w, [6])
        alg_s = SmoothPPO(actor_s, critic_s, storage_s, smooth_coef=1.0, smooth_force_std=1.0, smooth_moment_std=0.1)
        with torch.inference_mode():
            for _ in range(4):
                alg_s.act(obs_w)
                alg_s.process_env_step(obs_w, torch.zeros(4), torch.zeros(4, dtype=torch.long), {})
            alg_s.compute_returns(obs_w)
        batch = next(alg_s.storage.recurrent_mini_batch_generator(1, 1))
        assert batch.observations is not None
        clean = alg_s.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0])
        torch.manual_seed(0)
        loss_unit = float(alg_s.smooth_loss(batch, clean))
        batch.observations["wrench_scale"] = torch.full_like(batch.observations["wrench_scale"], 10.0)
        torch.manual_seed(0)
        loss_scaled = float(alg_s.smooth_loss(batch, clean).detach())
        self.assertGreater(loss_unit, loss_scaled * 5.0)
        # RNN 补零步中 wrench_scale=0 且 free_air=0 时绝不能产生 inf*0=NaN
        batch.observations["wrench_scale"][0] = 0.0
        batch.observations["free_air"][0] = 0.0
        loss_padded = alg_s.smooth_loss(batch, clean)
        self.assertTrue(torch.isfinite(loss_padded).all())
        loss_padded.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in actor_s.parameters() if p.grad is not None))

    def test_radial_obs_encoder_action_bound_and_onnx_jit_export(self):
        import importlib.util
        from insertion.env.rewards import orientation_cost
        from insertion.transforms import rotvec_quat

        # 1) ObservationEncoder: 原点精确斜率 1/s、方向保持、q/-q 不变性、极值有界
        enc = ObservationEncoder(INSERTION_OBS_ENCODING)
        self.assertEqual((enc.input_dim, enc.output_dim), (13, 12))
        eps = 1e-4
        dp_dir = torch.tensor([[0.6, -0.8, 0.0]])
        q_small = rotvec_quat(torch.tensor([[eps, -2 * eps, 0.5 * eps]]))
        x_small = torch.cat((dp_dir * eps, q_small, torch.tensor([[eps, 0., 0., 0., eps, 0.]])), -1)
        y_small = enc(x_small)
        torch.testing.assert_close(y_small[:, :3], dp_dir * eps / 0.010, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(y_small[:, 3:6], torch.tensor([[eps, -2 * eps, 0.5 * eps]]) / math.radians(5.0),
                                   atol=1e-5, rtol=1e-3)
        torch.testing.assert_close(y_small[:, 6:9], torch.tensor([[eps / 0.20, 0., 0.]]), atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(y_small[:, 9:12], torch.tensor([[0., eps / 0.10, 0.]]), atol=1e-6, rtol=1e-4)

        # 大幅 OOD 下严格保方向且有界，且对 q ↔ -q 不变
        big_dp = dp_dir * 5.0
        big_q = rotvec_quat(torch.tensor([[0.3, -0.5, 0.7]]))
        x_pos = torch.cat((big_dp, big_q * 1.7, torch.tensor([[50., -30., 20., 10., -20., 5.]])), -1)
        x_neg = torch.cat((big_dp, -big_q * 0.6, torch.tensor([[50., -30., 20., 10., -20., 5.]])), -1)
        y_pos, y_neg = enc(x_pos), enc(x_neg)
        torch.testing.assert_close(y_pos, y_neg, atol=1e-6, rtol=1e-6)
        # 180° (qw == 0) 边界也须满足 q ↔ -q 不变性
        q_pi = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        x_pi_pos = torch.cat((big_dp, q_pi, torch.zeros(1, 6)), -1)
        x_pi_neg = torch.cat((big_dp, -q_pi, torch.zeros(1, 6)), -1)
        torch.testing.assert_close(enc(x_pi_pos), enc(x_pi_neg), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(y_pos[:, :3] / y_pos[:, :3].norm(dim=-1, keepdim=True), dp_dir, atol=1e-6, rtol=1e-6)
        self.assertLess(float(y_pos[:, :3].norm()), 0.080 / 0.010)
        self.assertLess(float(y_pos[:, 6:9].norm()), 3.0 / 0.20)
        self.assertLess(float(y_pos[:, 9:12].norm()), 1.5 / 0.10)

        # 2) ActionBound: 分别压缩平移/旋转 3D 向量，保方向、原点斜率 1、极值有界
        bound = ActionBound(*DEFAULT_ACTION_BOUND)
        small_a = torch.tensor([[1e-3, -2e-3, 3e-3, -1e-3, 2e-3, -0.5e-3]])
        torch.testing.assert_close(bound(small_a), small_a, atol=1e-7, rtol=1e-5)
        huge_a = torch.tensor([[300., -400., 0., 0., 200., -200.]])
        out_a = bound(huge_a)
        self.assertLess(float(out_a[:, :3].norm()), DEFAULT_ACTION_BOUND[0])
        self.assertLess(float(out_a[:, 3:6].norm()), DEFAULT_ACTION_BOUND[1])
        torch.testing.assert_close(out_a[:, :3] / out_a[:, :3].norm(dim=-1, keepdim=True),
                                   torch.tensor([[0.6, -0.8, 0.0]]), atol=1e-6, rtol=1e-6)

        # 3) SkipRNNModel 集成 + TorchScript & ONNX 导出 + H1/H2 门禁
        torch.manual_seed(11)
        obs = TensorDict({"actor": torch.randn(4, 13)}, [4])
        for spatial in (False, True):
            with self.subTest(spatial=spatial):
                actor = SkipRNNModel(
                    obs, {"actor": ["actor"]}, "actor", 6,
                    hidden_dims=(16, 8), rnn_type="gru", rnn_hidden_dim=16, rnn_num_layers=1,
                    obs_normalization=False,
                    obs_encoding=[list(g) for g in INSERTION_OBS_ENCODING],
                    action_bound=list(DEFAULT_ACTION_BOUND),
                    spatial_memory=spatial,
                    spatial_normalize=spatial,
                    spatial_coarse_pooling="masked_mean" if spatial else "sum",
                    spatial_coarse_grad_scale=1.0 if spatial else None,
                    spatial_memory_grad_scale=0.1 if spatial else None,
                    distribution_cfg={"class_name": GSDE_DISTRIBUTION, "init_std": 0.4},
                ).eval()
                cfg = InsertionCfg(spatial_memory=spatial, escape_tilt_deg=45.0,
                                   wrench_reference_force_min_n=3.0, wrench_reference_force_max_n=15.0)
                runner = search_runner(Namespace(steps=4, rnn_hidden=16, rnn_layers=1, mini_batches=2,
                                                 gsde_resample_steps=25, phase_coef=0.1, phase_lr=1e-3,
                                                 spatial_memory=spatial, height_coef=0.5))
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    ckpt = root / "checkpoint.pt"
                    torch.save({"iter": 7, "actor_state_dict": actor.state_dict(),
                                "infos": {"environment": asdict(cfg), "runner": runner,
                                          "contract": contract(cfg, runner)}}, ckpt)
                    export(ckpt, root / "jit", samples=100)
                    if importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"):
                        rep = export_onnx(ckpt, root / "onnx", samples=100, prune_std=True, check_ood=False)
                        self.assertLess(rep["ood"]["h1_max_action_pos"], DEFAULT_ACTION_BOUND[0] * (1 + 1e-5))
                        self.assertLess(rep["ood"]["h1_max_action_rot"], DEFAULT_ACTION_BOUND[1] * (1 + 1e-5))
                        self.assertLess(rep["ood"]["h2_max_quat_sign_error"], 1e-5)

        # 4) orientation_cost 自由空间下限与大角度远场项
        cfg_ori = InsertionCfg(orientation_free_air_weight=0.15, orientation_far_weight=0.5, escape_tilt_deg=45.0)
        c15 = orientation_cost(cfg_ori, torch.tensor([0.04]), torch.tensor([0.015]),
                               torch.tensor([math.radians(15)]), torch.tensor([0.0]))
        c30 = orientation_cost(cfg_ori, torch.tensor([0.04]), torch.tensor([0.015]),
                               torch.tensor([math.radians(30)]), torch.tensor([0.0]))
        self.assertGreater(float(c15), 0.1)
        self.assertGreater(float(c30 - c15), 0.15)

    def test_gsde_noise_is_state_dependent_consistent_and_matches_likelihood(self):
        torch.manual_seed(0)
        obs = TensorDict({"actor": torch.randn(4096, 13)}, [4096])
        model = SkipRNNModel(obs, {"actor": ["actor"]}, "actor", 6, hidden_dims=(32, 16),
                             distribution_cfg={"class_name": GSDE_DISTRIBUTION, "init_std": 0.4,
                                               "std_range": (0.02, 1.0), "resample_steps": 3},
                             rnn_type="gru", rnn_hidden_dim=16, rnn_num_layers=1)
        dist: Any = model.distribution
        with torch.no_grad():
            first = model(obs, stochastic_output=True)
            mean, std = dist.mean, dist.std
            torch.testing.assert_close(std, torch.full_like(std, 0.4))
            # 探索矩阵保持期间，同一状态得到同一扰动；只复位 GRU 隐状态
            model.rnn.reset()
            second = model(obs, stochastic_output=True)
            torch.testing.assert_close(second, first)
            noise = (first - mean) / std
            self.assertLess(abs(float(noise.mean())), 0.05)
            self.assertLess(abs(float(noise.std()) - 1.), 0.05)
            torch.testing.assert_close(model.get_output_log_prob(first),
                                       Normal(mean, std).log_prob(first).sum(-1))
            # 结束的环境重抽探索矩阵，其余不变
            dones = torch.zeros(4096, dtype=torch.bool)
            dones[:8] = True
            epsilon = dist.epsilon.clone()
            model.reset(dones)
            self.assertFalse(torch.equal(dist.epsilon[:8], epsilon[:8]))
            torch.testing.assert_close(dist.epsilon[8:], epsilon[8:])
            # 每 resample_steps 次采样整体重抽
            model(obs, stochastic_output=True)
            epsilon = dist.epsilon.clone()
            model(obs, stochastic_output=True)
            self.assertFalse(torch.equal(dist.epsilon[8:], epsilon[8:]))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_concurrent_group_streams_match_serial(self):
        cfg = InsertionCfg(envs_per_shape=8, shapes=("square", "triangle", "l"), seed=7,
                           physics_cuda_graph=True, observation_cuda_graph=True, **SEARCH)
        generator = torch.Generator(device="cuda:0").manual_seed(3)
        actions = [torch.randn(24, 6, generator=generator, device="cuda:0") for _ in range(40)]
        outputs = []
        for concurrent in (False, True):
            env = InsertionEnv(cfg, "cuda:0")
            if not concurrent:
                env.launch_groups = lambda chunks, env=env: [
                    g.launch(a) for g, a in zip(env.groups, chunks, strict=True)]
            with torch.inference_mode():
                trace = [env.step(a)[0]["critic"].clone() for a in actions]
            self.assertTrue(all(g.physics_rollout_graph is not None for g in env.groups))
            # 即时重置在组流上分配 Warp 临时数组，只有阻塞流能与 Warp 的空流异步释放排序
            self.assertTrue(all(warp_stream(s).is_blocking for s in env.group_streams))
            outputs.append(torch.stack(trace))
        torch.testing.assert_close(outputs[1], outputs[0])


if __name__ == "__main__":
    unittest.main()
