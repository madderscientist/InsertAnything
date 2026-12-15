"""策略导出、检查点恢复、多卡分布式训练与可视化工具测试"""

from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict, replace
import io
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.models import RNNModel

from export_policy import OfflinePolicy, export_onnx
from insertion.evaluation import evaluate_condition
from insertion.config import InsertionCfg, runner_config
from insertion.env import InsertionEnv
from insertion.curriculum import ADRCurriculum, adaptive_environment_counts
from insertion.training.distributed import run_distributed, validate_layout
from insertion.contract import contract
from insertion.training import (ContinuousRunner, GroupedLogger, LiveInsertionEnv, TrainingStopped,
                                adapt_training_layout, archive_checkpoint, atomic_json, health_state,
                                load_recovery_checkpoint, prepare_runner_config, resize_training,
                                restore_environment_progress, resume_training, validate_training_layout)
from visualization.env_view import live_config
from visualization.scene import vector_arrow, visible_wrench_vector


class PolicyAndViewerTests(unittest.TestCase):
    def test_vector_arrow_geometry(self):
        np.testing.assert_array_equal(vector_arrow(np.zeros(3)), np.zeros((3, 2, 3)))
        for vector in np.eye(3)*0.01:
            points = vector_arrow(vector)
            np.testing.assert_allclose(points[0, 1], vector)
            np.testing.assert_allclose(points[1:, 0], np.tile(vector, (2, 1)))
            self.assertTrue(np.isfinite(points).all())
        np.testing.assert_array_equal(visible_wrench_vector(np.zeros(3), 5.), np.zeros(3))
        np.testing.assert_allclose(visible_wrench_vector(np.array([3., -4., 0.]), 5.),
                                   [0.018, -0.024, 0.])
        self.assertAlmostEqual(float(np.linalg.norm(
            visible_wrench_vector(np.array([1000., 0., 0.]), 5.))), 6.)
        np.testing.assert_allclose(visible_wrench_vector(np.array([0.05, 0., 0.]), 5.),
                                   [0.0003, 0., 0.])

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        cfg = prepare_runner_config(runner_config())["actor"]
        cfg.pop("class_name")
        obs = TensorDict({"actor": torch.zeros(2, 13)}, [2])
        self.actor = RNNModel(obs, {"actor": ["actor"]}, "actor", 6, **cfg).eval()

    def test_state_dependent_std_bounds_and_kl(self):
        distribution = self.actor.distribution
        assert distribution is not None
        outputs = torch.zeros(2, 2, 6)
        outputs[0, 1] = -100
        outputs[1, 1] = 100
        distribution.update(outputs)
        torch.testing.assert_close(distribution.std[0], torch.full((6,), 0.02))
        torch.testing.assert_close(distribution.std[1], torch.ones(6))
        self.assertTrue(torch.isfinite(distribution.entropy).all())
        params = distribution.params
        torch.testing.assert_close(distribution.kl_divergence(params, params), torch.zeros(2))

    @unittest.skipUnless(importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
                         "requires optional ONNX export dependencies")
    def test_onnx_export_contract_recurrent_equivalence_and_vectors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = InsertionCfg()
            checkpoint = root / "checkpoint.pt"
            torch.save({"iter": 42, "actor_state_dict": self.actor.state_dict(),
                        "infos": {"environment": asdict(cfg), "runner": runner_config(),
                                  "contract": contract(cfg)}}, checkpoint)
            output = root / "onnx"
            report = export_onnx(checkpoint, output, 100)
            self.assertLess(report["action_max_absolute_error"], 1e-5)
            manifest = json.loads((output / "contract.json").read_text())
            self.assertEqual(manifest["source"]["iteration"], 42)
            self.assertEqual(manifest["hidden_state"], [1, "batch", 128])
            self.assertEqual(manifest["onnx"]["inputs"], {"obs": [1, 13], "h_in": [1, 1, 128]})
            self.assertFalse(manifest["onnx"]["safety_checks_in_model"])
            # 旧检查点 contract 残留错误 hidden_state 时，导出仍按实际模型刷新
            stale = torch.load(checkpoint, map_location="cpu", weights_only=True)
            stale["infos"]["contract"]["hidden_state"] = [2, "batch", 128]
            torch.save(stale, checkpoint)
            export_onnx(checkpoint, root / "onnx_stale", 100)
            refreshed = json.loads((root / "onnx_stale" / "contract.json").read_text())
            self.assertEqual(refreshed["hidden_state"], [1, "batch", 128])
            with np.load(output / "test_vectors.npz") as vectors:
                self.assertEqual(vectors["obs"].shape, (100, 1, 13))
                self.assertEqual(vectors["h_out"].shape, (100, 1, 1, 128))
                self.assertEqual(np.flatnonzero(vectors["reset"]).tolist(), [0, 37, 74])
            self.assertTrue((output / "DEPLOYMENT_ONNX.md").is_file())

    @torch.inference_mode()
    def test_masked_reset_and_exported_guards(self):
        obs = TensorDict({"actor": torch.randn(2, 13)}, [2])
        self.actor(obs)
        state = self.actor.get_hidden_state()
        assert isinstance(state, torch.Tensor)
        before = state.clone()
        self.actor.reset(torch.tensor([True, False]))
        after = self.actor.get_hidden_state()
        assert isinstance(after, torch.Tensor)
        torch.testing.assert_close(after[:, 0], torch.zeros_like(after[:, 0]))
        torch.testing.assert_close(after[:, 1], before[:, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            torch.jit.script(self.actor.as_jit()).save(str(path / "actor.pt"))
            (path / "contract.json").write_text(json.dumps(contract(InsertionCfg())))
            policy = OfflinePolicy(path)
            p, q = torch.tensor([[0., 0, 0.005]]), torch.tensor([[1., 0, 0, 0]])
            goal, wrench = torch.tensor([[0., 0, -0.02]]), torch.zeros(1, 6)
            first = policy.step(p, q, goal, q, wrench)
            policy.reset()
            again = policy.step(p, q, goal, q, wrench)
            for a, b in zip(first, again, strict=True):
                torch.testing.assert_close(a, b)
            wrench[0, 0] = 31
            with self.assertRaisesRegex(RuntimeError, "force limit"):
                policy.step(p, q, goal, q, wrench)
            wrench.zero_()
            p[:, :2] = 0.03
            with self.assertRaisesRegex(RuntimeError, "workspace"):
                policy.step(p, q, goal, q, wrench)
            policy.metadata.pop("workspace_xy_geometry")
            policy.reset()
            policy.step(p, q, goal, q, wrench)

    def test_live_config_helper(self):
        cfg = InsertionCfg(force_bias=0.5, moment_bias=0.01,
                           shape_env_counts=(15, 17, 16, 16, 16))
        live = live_config(asdict(cfg), "circle")
        self.assertEqual(live.shapes, ("circle",))
        self.assertEqual(live.environment_counts, (1,))
        self.assertTrue(live.training)
        self.assertEqual(live.terminate_on_overload, cfg.terminate_on_overload)
        self.assertEqual(live.position_noise, cfg.position_noise)
        with self.assertRaisesRegex(ValueError, "terminate_on_overload"):
            replace(cfg, terminate_on_overload="invalid")  # type: ignore[arg-type]


class RuntimeAndDistributedTests(unittest.TestCase):
    def test_independent_gsde_likelihood_matches_sampling_and_feature_gradient(self):
        from insertion.model import GSDEDistribution

        dist = GSDEDistribution(1, resample_steps=1)
        dist.init_mlp_weights(torch.nn.Sequential(torch.nn.Linear(2, 1)))
        with torch.no_grad():
            dist.log_std.copy_(torch.tensor([[0.1], [0.4]]).log())
        mean = torch.zeros(3, 1)
        features = torch.tensor([[1., 1.], [1., 1.], [0., 0.]], requires_grad=True)
        dist.update_features(mean, features)
        action = torch.full_like(mean, 0.3)
        features_gradient, scales_gradient = torch.autograd.grad(dist.log_prob(action).sum(), (features, dist.log_std))
        self.assertTrue(torch.isfinite(scales_gradient).all())
        self.assertTrue(torch.isfinite(features_gradient).all())
        self.assertEqual(features_gradient[-1].abs().sum(), 0.)
        with torch.no_grad():
            shift = torch.zeros_like(features)
            shift[0, 0] = 0.001
            dist.update_features(mean, features + shift)
            upper = dist.log_prob(action)[0]
            dist.update_features(mean, features - shift)
            lower = dist.log_prob(action)[0]
            torch.testing.assert_close(features_gradient[0, 0], (upper - lower) / 0.002, atol=1e-4, rtol=0.)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                first, second = dist.sample(), dist.sample()
                torch.manual_seed(7)
                expected = torch.distributions.Normal(mean, dist.std)
                torch.testing.assert_close(first, expected.sample(), rtol=0., atol=0.)
                torch.testing.assert_close(second, expected.sample(), rtol=0., atol=0.)
                self.assertNotEqual(first[-1].item(), second[-1].item())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_start_and_resume_give_new_episodes_the_full_timeout(self):
        torch.set_num_threads(1)
        cfg = InsertionCfg(shapes=("square",), envs_per_shape=8, dynamics="nominal",
                           initial_z_min=0.015, initial_z_max=0.02, episode_seconds=0.12)
        config = runner_config(4)
        metadata = {"environment": asdict(cfg), "runner": config, "contract": contract(cfg)}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for attempt in range(2):
                env = InsertionEnv(cfg, "cuda:0")
                runner = ContinuousRunner(env, config, output, metadata)
                resume_training(runner, cfg, attempt)
                group = env.groups[0]
                self.assertFalse(bool(group.length.any()))
                self.assertTrue(torch.equal(group.position_history_length, group.length))
                actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
                for step in range(1, env.max_episode_length + 1):
                    _, _, done, extras = env.step(actions)
                    terminal = extras["terminal"]
                    self.assertTrue(bool((terminal["length"] == step).all()))
                    self.assertTrue(bool((done.bool() == (step == env.max_episode_length)).all()))
                    self.assertTrue(torch.equal(done.bool(), terminal["time_outs"]))
                if attempt == 0:
                    runner.save(str(output / "checkpoint.pt"))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_captured_termination_statistics_match_eager_without_double_counting(self):
        environments = []
        for capture in (False, True):
            env: Any = LiveInsertionEnv.__new__(LiveInsertionEnv)
            env.device = "cuda:0"
            env.groups = [SimpleNamespace(shape="square", n=7, cfg=InsertionCfg())]
            env.termination_counts = {"square": torch.zeros(7, dtype=torch.int64, device=env.device)}
            env.overload_stages = {"square": torch.zeros(11, dtype=torch.int64, device=env.device)}
            env.capture_termination_stats = capture
            env.termination_inputs = env.termination_graph = None
            environments.append(env)
        for step in range(3):
            terminal = {
                "reason": torch.tensor([1, 2, 2, 2, 3, 4, 0], device="cuda:0"),
                "peak_force": torch.tensor([0., 31., 0., 31., 0., 0., 99.], device="cuda:0"),
                "peak_moment": torch.tensor([0., 0., 3., 3., 0., 0., 99.], device="cuda:0"),
                "tip_z_m": torch.full((7,), 0.003-step*0.004, device="cuda:0"),
                "length": torch.full((7,), 1+step*100, device="cuda:0"),
                "tilt_rad": torch.full((7,), step*0.2, device="cuda:0"),
            }
            dones = torch.tensor([True]*6+[False], device="cuda:0")
            for env in environments:
                env.update_termination_stats(dones, terminal)
            for field in ("termination_counts", "overload_stages"):
                torch.testing.assert_close(getattr(environments[0], field)["square"],
                                           getattr(environments[1], field)["square"])
            self.assertEqual(int(environments[1].termination_counts["square"][0]), 6*(step+1))

    def test_console_metrics_sorted_without_changing_aggregation(self):
        config = prepare_runner_config(runner_config(4))
        config["algorithm"]["rnd_cfg"] = None
        logger = GroupedLogger(None, config, {}, 4, False, 1, 0, "cpu")
        logger.writer = Mock()
        values = {"reward/time_penalty": -0.02, "curriculum/success/square": 0.8,
                  "curriculum/noise_scale": 0.2, "reward/action_penalty": -0.001,
                  "curriculum/success/triangle": 0.9, "curriculum/difficulty": 1.}
        for order in (list(values), list(reversed(values))):
            logger.ep_extras = [{key: torch.tensor(values[key]) for key in order}]
            logger.writer.reset_mock()
            output = io.StringIO()
            with redirect_stdout(output):
                logger.log(it=0, start_it=0, total_it=1, collect_time=1., learn_time=1.,
                           loss_dict={}, learning_rate=0.001, action_std=torch.ones(1),
                           rnd_weight=None, curriculum_logs={"curriculum/success/square": torch.tensor(0.6)})
            rows = [line.strip().split(":", 1)[0] for line in output.getvalue().splitlines()
                    if line.strip().split(":", 1)[0] in values]
            self.assertEqual(rows, sorted(values))
            calls = {call.args[0]: call.args[1] for call in logger.writer.add_scalar.call_args_list}
            self.assertAlmostEqual(float(calls["curriculum/success/square"]), 0.7, places=6)
            self.assertEqual(logger.ep_extras, [])
        logger.ep_extras = [{"reward/time_penalty": -0.02}]
        with redirect_stdout(io.StringIO()) as output:
            logger.log(it=0, start_it=0, total_it=1, collect_time=1., learn_time=1.,
                       loss_dict={}, learning_rate=0.001, action_std=torch.ones(1),
                       rnd_weight=None, print_minimal=True)
        self.assertNotIn("reward/time_penalty:", output.getvalue())

        # Range/vector curriculum metrics render as [min, max] arrays and log /min, /max scalars to TB.
        logger.writer.reset_mock()
        logger.ep_extras = []
        with redirect_stdout(io.StringIO()) as output:
            logger.log(it=3, start_it=0, total_it=10, collect_time=1., learn_time=1.,
                       loss_dict={}, learning_rate=0.001, action_std=torch.ones(1),
                       rnd_weight=None, curriculum_logs={
                           "curriculum/clearance_mm/pentagon": torch.tensor([0.5195, 0.7009]),
                           "curriculum/difficulty/pentagon": torch.tensor([0.35, 0.45]),
                       })
        rendered = output.getvalue()
        self.assertIn("curriculum/clearance_mm/pentagon: [0.5195, 0.7009]", rendered)
        self.assertIn("curriculum/difficulty/pentagon: [0.3500, 0.4500]", rendered)
        calls = {call.args[0]: call.args[1] for call in logger.writer.add_scalar.call_args_list}
        self.assertAlmostEqual(float(calls["curriculum/clearance_mm/pentagon/min"]), 0.5195, places=4)
        self.assertAlmostEqual(float(calls["curriculum/clearance_mm/pentagon/max"]), 0.7009, places=4)
        self.assertAlmostEqual(float(calls["curriculum/difficulty/pentagon/min"]), 0.35, places=4)
        self.assertAlmostEqual(float(calls["curriculum/difficulty/pentagon/max"]), 0.45, places=4)

    def test_nonwriter_rank_does_not_buffer_curriculum_logs(self):
        config = prepare_runner_config(runner_config(4))
        config["algorithm"]["rnd_cfg"] = None
        logger = GroupedLogger(None, config, {}, 4, True, 2, 1, "cpu")
        for iteration in range(3):
            logger.log(it=iteration, start_it=0, total_it=3, collect_time=1., learn_time=1.,
                       loss_dict={}, learning_rate=0.001, action_std=torch.ones(1), rnd_weight=None,
                       curriculum_logs={"curriculum/difficulty": torch.tensor(0.5)})
            self.assertEqual(logger.ep_extras, [])

    def test_heartbeat_reports_active_curriculum_bounds_and_step_noise(self):
        shapes = ("triangle", "hexagon")
        cfg = InsertionCfg(shapes=shapes, shape_randomization=True, clearance_curriculum=True,
                           noise_curriculum=True, noise_curriculum_mode="adr")
        group = SimpleNamespace(shape=shapes[0], clearance=cfg.clearance, difficulty=0.5, noise_scale=0.9)
        adr = ADRCurriculum(shapes, cfg.active_clearance_levels[0], cfg.clearance)
        adr.phi.update(triangle=[0.9, 0.8], hexagon=[0.5, 0.3])
        for curriculum, expected in ((adr, (adr.clearance_for("hexagon"), 0.5, 0.5)),
                                     (None, (cfg.clearance, 0.5, 0.9))):
            with self.subTest(curriculum=type(curriculum).__name__), tempfile.TemporaryDirectory() as directory:
                runner: Any = ContinuousRunner.__new__(ContinuousRunner)
                runner.env = SimpleNamespace(groups=[group], advance_noise_curriculum=lambda: {},
                                             noise_curriculum=curriculum, policy_steps=128, total_transitions=256)
                runner.alg = SimpleNamespace(actor=torch.nn.Identity(), critic=torch.nn.Identity(),
                                             learning_rate=0.001, save=lambda: {})
                runner.output, runner.metadata = Path(directory), {"environment": asdict(cfg)}
                runner.current_learning_iteration, runner.stop_requested, runner.last_saved = 1, False, None
                runner.logger = SimpleNamespace(rewbuffer=[])
                with patch.object(runner, "release_update_cache", return_value={}):
                    runner.save(str(runner.output / "checkpoint.pt"))
                progress = json.loads((runner.output / "heartbeat.json").read_text())
                self.assertEqual(tuple(progress[k] for k in ("clearance", "difficulty", "noise_scale")), expected)

    def test_periodic_checkpoint_every_500_iterations_and_preserves_old_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / "checkpoint.pt"
            torch.save({"iter": 500, "optimizer_state_dict": {"step": 7}}, source)
            for iteration in (0, 1, 499, 501, 999):
                self.assertIsNone(archive_checkpoint(output, iteration))
            target = archive_checkpoint(output, 500)
            assert target is not None
            self.assertEqual(target.name, "checkpoint_00000500.pt")
            self.assertEqual(torch.load(target, weights_only=True)["iter"], 500)
            torch.save({"iter": 1000}, source)
            archive_checkpoint(output, 500)
            self.assertEqual(torch.load(target, weights_only=True)["iter"], 500)
            newer = archive_checkpoint(output, 1000)
            assert newer is not None
            self.assertEqual(torch.load(newer, weights_only=True)["iter"], 1000)
            self.assertFalse(list((output / "checkpoints").glob("*.tmp")))

    def test_training_termination_counts_ignore_unfinished_and_partition_failures(self):
        env: Any = LiveInsertionEnv.__new__(LiveInsertionEnv)
        env.device = "cpu"
        env.groups = [SimpleNamespace(shape="square", n=7, cfg=InsertionCfg())]
        env.termination_counts = {"square": torch.zeros(7, dtype=torch.int64)}
        env.overload_stages = {"square": torch.zeros(11, dtype=torch.int64)}
        env.termination_started = 1.
        env.curriculum_distributed = False
        terminal = {"reason": torch.tensor([1, 2, 2, 2, 3, 4, 0]),
                    "tip_z_m": torch.tensor([0., 0.002, 0., -0.006, 0., 0., 0.]),
                    "length": torch.tensor([1, 5, 25, 101, 1, 1, 1]),
                    "tilt_rad": torch.tensor([0., 0., 0.2, 0.4, 0., 0., 0.]),
                    "peak_force": torch.tensor([0., 31., 0., 31., 0., 0., 99.]),
                    "peak_moment": torch.tensor([0., 0., 3., 3., 0., 0., 99.])}
        env.record_terminations(torch.tensor([True]*6+[False]), terminal)
        counts = env.termination_report()["shapes"]["square"]
        self.assertEqual(list(counts.values()), [6, 1, 1, 1, 1, 1, 1])
        stages = env.termination_report()["overload_stages"]["square"]
        self.assertEqual(list(stages.values()), [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1])
        env.record_terminations(torch.zeros(7, dtype=torch.bool), terminal)
        self.assertEqual(env.termination_report()["shapes"]["square"], counts)

    def test_contract_wrench_bias_keys(self):
        cfg = InsertionCfg(force_bias=0.5, moment_bias=0.01)
        noise = contract(cfg)["training_noise"]
        self.assertEqual(noise["force_bias_max_magnitude_n"], 0.5)
        self.assertEqual(noise["moment_bias_max_magnitude_nm"], 0.01)
        self.assertNotIn("force_bias_half_range_n", noise)
        legacy_noise = contract(replace(cfg, wrench_bias_distribution="per_axis"))["training_noise"]
        self.assertEqual(legacy_noise["force_bias_half_range_n"], 0.5)

    def test_evaluation_per_env_quota_eliminates_survival_bias(self):
        class BiasedDurationEnv:
            def __init__(self, cfg, device):
                del device
                self.cfg = cfg
                self.groups = [SimpleNamespace(shape="square", n=4, offset=torch.zeros(4, 3),
                                               step_peak_contact=torch.zeros(4),
                                               state=lambda: (torch.zeros(4, 3), torch.tensor([[1., 0, 0, 0]]*4), None, None),
                                               minimum_peg_height_offset=lambda q: torch.zeros(4))]
                self.num_envs = 4
                self.max_episode_length = 20
                self.steps = torch.zeros(4, dtype=torch.long)

            def get_observations(self):
                return TensorDict({"actor": torch.zeros(4, 13)}, [4])

            def step(self, actions):
                del actions
                self.steps += 1
                done = torch.tensor([True, True, bool(self.steps[2] >= 20), bool(self.steps[3] >= 20)])
                reason = torch.tensor([1, 1, 4 if done[2] else 0, 4 if done[3] else 0])
                length = self.steps.clone()
                self.steps[done] = 0
                terminal = {"reason": reason, "length": length, "target_depth_m": torch.full((4,), 0.015),
                            "peak_force": torch.tensor([5., 5., 35., 10.]),
                            "peak_moment": torch.tensor([0.1, 0.1, 0.5, 2.5])}
                return self.get_observations(), torch.zeros(4), done, {"terminal": terminal}

        class DummyActor:
            def reset(self, dones=None):
                del dones

            def __call__(self, obs):
                return torch.zeros(obs["actor"].shape[0], 6)

        cfg = InsertionCfg(shapes=("square",), envs_per_shape=4, training=False, terminate_on_overload=True)
        with patch("insertion.evaluation.InsertionEnv", BiasedDurationEnv):
            rows = evaluate_condition(DummyActor(), cfg, "cpu", trials_per_shape=12)  # type: ignore[arg-type]
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(r["success"] for r in rows), 6)

    def test_rough_stage_ppo_preserves_smooth_ppo_invariants_and_contract_hidden_state(self):
        from rsl_rl.storage import RolloutStorage
        from insertion.ppo import SmoothPPO
        from rough_surface.algorithm import RoughStagePPO

        self.assertTrue(issubclass(RoughStagePPO, SmoothPPO))
        obs = TensorDict({"actor": torch.randn(4, 13), "critic": torch.randn(4, 15)}, [4])
        groups = {"actor": ["actor"], "critic": ["critic"]}
        actor = RNNModel(obs, groups, "actor", 6, hidden_dims=(16,), rnn_type="gru",
                         rnn_hidden_dim=16, rnn_num_layers=1, obs_normalization=True,
                         distribution_cfg={"class_name": "HeteroscedasticGaussianDistribution", "init_std": 0.4})
        critic = RNNModel(obs, groups, "critic", 1, hidden_dims=(16,), rnn_type="gru",
                          rnn_hidden_dim=16, rnn_num_layers=1, obs_normalization=True)
        storage = RolloutStorage("rl", 4, 4, obs, [6])
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
        alg = RoughStagePPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2, smooth_coef=0.0)
        # 构造算法即关闭 TF32，保证 rollout 与更新时的旧策略概率一致
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        fake_env = SimpleNamespace(current_wedge_gate=lambda: torch.ones(4))
        alg.attach_rough_escape(fake_env, escape_loss_coef=0.1, lift_target=5.5, lift_scale=10.0)
        norm: Any = actor.obs_normalizer
        count_before = int(norm.count.item())
        with torch.inference_mode():
            for _ in range(4):
                alg.act(obs)
                alg.process_env_step(obs, torch.zeros(4), torch.zeros(4, dtype=torch.long), {})
            # 采样期间观测归一化必须冻结
            self.assertEqual(int(norm.count.item()), count_before)
            alg.compute_returns(obs)
        losses = alg.update()
        self.assertGreater(losses["wedge_escape"], 0)
        # 更新结束后合并整批观测归一化
        self.assertEqual(int(norm.count.item()), count_before + 16)
        custom_runner = runner_config(128)
        custom_runner["actor"].update(rnn_num_layers=1, rnn_hidden_dim=256)
        self.assertEqual(contract(InsertionCfg(), custom_runner)["hidden_state"], [1, "batch", 256])
        self.assertEqual(contract(InsertionCfg())["hidden_state"], [1, "batch", 128])

    def test_sampler_handoff_cooldown_smoothing_and_curriculum_change(self):
        shapes = ("triangle", "pentagon", "hexagon", "l", "rectangle")
        cfg = InsertionCfg(shapes=shapes, shape_randomization=True, envs_per_shape=512,
                           clearance_curriculum=True, noise_curriculum=True,
                           noise_curriculum_mode="adr", adaptive_sampling=True)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            metadata = {"environment": asdict(cfg), "simulation_devices": ["cuda:0", "cuda:1"]}
            atomic_json(output / "config.json", metadata)
            curriculum = {"level": 4, "windows": {
                s: [True] * n + [False] * (1000-n)
                for s, n in zip(cfg.shapes, (600, 800, 800, 800, 800), strict=True)}}
            saved = {"actor_state_dict": {}, "critic_state_dict": {},
                     "optimizer_state_dict": {}, "iter": 10,
                     "infos": {"noise_curriculum_state": curriculum}}
            torch.save(saved, output / "checkpoint.pt")
            with (patch("insertion.training.supervisor.registered_worker_pid", return_value=123),
                  patch("insertion.training.supervisor.os.kill") as kill):
                self.assertFalse(adapt_training_layout(output, 10))
                self.assertFalse(adapt_training_layout(output, 39))
                with self.assertLogs(level="WARNING"):
                    self.assertTrue(adapt_training_layout(output, 40))
                kill.assert_called_once()
                updated = json.loads((output / "config.json").read_text())
                counts = updated["environment"]["shape_env_counts"]
                self.assertEqual(sum(counts), 2560)
                self.assertTrue(all(n % 2 == 0 for n in counts))
                self.assertGreater(counts[0], counts[1])
                self.assertGreater(counts[0] - 512, 64)
                self.assertTrue((output / "sampling_40.json").exists())
                self.assertFalse(adapt_training_layout(output, 69))
                curriculum["windows"] = {
                    s: [True] * n + [False] * (1000-n)
                    for s, n in zip(cfg.shapes, (900, 600, 600, 600, 600), strict=True)}
                torch.save(saved, output / "checkpoint.pt")
                with self.assertLogs(level="WARNING"):
                    self.assertTrue(adapt_training_layout(output, 70))
                state = json.loads((output / "config.json").read_text())["adaptive_sampling_state"]
                for actual, expected in zip(state["failures"], (0.34, 0.24, 0.24, 0.24, 0.24)):
                    self.assertAlmostEqual(actual, expected)
                # 不足 10% 的调整只记录失败率，不重启
                current = tuple(json.loads((output / "config.json").read_text())["environment"]["shape_env_counts"])
                curriculum["windows"] = {
                    s: [True] * n + [False] * (1000-n)
                    for s, n in zip(cfg.shapes, (500, 760, 760, 760, 760), strict=True)}
                torch.save(saved, output / "checkpoint.pt")
                self.assertFalse(adapt_training_layout(output, 100))
                updated = json.loads((output / "config.json").read_text())
                self.assertEqual(tuple(updated["environment"]["shape_env_counts"]), current)
                self.assertNotEqual(adaptive_environment_counts(current, updated[
                    "adaptive_sampling_state"]["failures"], 2), current)
                curriculum["level"] = 5
                for values in curriculum["windows"].values():
                    values.clear()
                torch.save(saved, output / "checkpoint.pt")
                self.assertFalse(adapt_training_layout(output, 130))
                state = json.loads((output / "config.json").read_text())["adaptive_sampling_state"]
                self.assertEqual(state, {"level": 5, "iteration": 130})
                self.assertFalse(adapt_training_layout(output, 160))
                state = json.loads((output / "config.json").read_text())["adaptive_sampling_state"]
                self.assertEqual(state["iteration"], 160)
                self.assertEqual(kill.call_count, 2)

    def test_adr_resume_discards_boundary_counts_only_when_environment_changes(self):
        shape = "triangle"
        cfg = InsertionCfg(shapes=(shape,), shape_randomization=True, clearance_curriculum=True,
                           noise_curriculum=True, noise_curriculum_mode="adr")
        curriculum = ADRCurriculum(cfg.shapes, cfg.active_clearance_levels[0], cfg.active_clearance_levels[-1])
        curriculum.phi[shape] = [0.5, 0.5]
        successes = [True] * (curriculum.boundary_episodes - 1)
        curriculum.update({shape: successes}, {shape: (successes, successes)})
        env: Any = SimpleNamespace(noise_curriculum=curriculum, curriculum_pending=[], groups=[])
        history = curriculum.state_dict()
        saved = {"infos": {"progress": {"policy_steps": 128}, "environment": asdict(cfg),
                           "noise_curriculum_state": history}}
        restore_environment_progress(env, cfg, saved, 0)
        self.assertEqual(curriculum.state_dict(), history)
        # 只改并行布局与随机种子时保留旧回合统计
        relaid = replace(cfg, envs_per_shape=cfg.envs_per_shape * 2, seed=cfg.seed + 1, physics_cuda_graph=True)
        restore_environment_progress(env, relaid, saved, 0)
        self.assertEqual(curriculum.state_dict(), history)
        with self.assertLogs(level="WARNING"):
            restore_environment_progress(env, replace(cfg, episode_seconds=cfg.episode_seconds / 2), saved, 1)
        self.assertEqual(curriculum.phi, history["phi"])
        self.assertFalse(curriculum.windows[shape])
        self.assertEqual(curriculum.boundary[shape], [[0, 0], [0, 0]])
        self.assertFalse(curriculum.update({shape: [False, False]}, {shape: ([False], [False])}))
        self.assertEqual(curriculum.boundary[shape], [[0, 1], [0, 1]])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_biased_nonuniform_ppo_checkpoint_resume(self):
        torch.set_num_threads(1)
        shapes = ("triangle", "pentagon", "hexagon", "l", "rectangle")
        cfg = InsertionCfg(shapes=shapes, shape_randomization=True,
                           envs_per_shape=4, shape_env_counts=(6, 4, 4, 4, 2),
                           episode_seconds=0.08, force_bias=0.5, moment_bias=0.01,
                           clearance_curriculum=True, noise_curriculum=True,
                           noise_curriculum_mode="adr", adaptive_sampling=True,
                           physics_cuda_graph=True, observation_cuda_graph=True)
        config = runner_config(4)
        config["save_interval"] = 1
        config["algorithm"].update(class_name="insertion.ppo:SmoothPPO", smooth_coef=0.05)
        metadata = {"environment": asdict(cfg), "runner": config, "contract": contract(cfg)}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            atomic_json(output / "config.json", metadata)
            runner = ContinuousRunner(InsertionEnv(cfg, "cuda:0"), config, output, metadata)
            assert runner.env.noise_curriculum is not None
            for s in shapes:
                runner.env.noise_curriculum.phi[s] = [0.6, 0.5]
            runner.learn(1)
            saved = torch.load(output / "checkpoint.pt", weights_only=True, map_location="cpu")
            self.assertTrue(saved["optimizer_state_dict"]["state"])
            resumed = ContinuousRunner(InsertionEnv(cfg, "cuda:0"), config, output, metadata)
            resume_training(resumed, cfg, 1)
            assert resumed.env.noise_curriculum is not None
            self.assertEqual(resumed.env.noise_curriculum.phi["triangle"], [0.6, 0.5])
            self.assertEqual(resumed.env.num_envs, 20)
            self.assertTrue(all(bool(g.wrench_bias.abs().sum()) for g in resumed.env.groups))
            for name, value in resumed.alg.actor.state_dict().items():
                torch.testing.assert_close(value.cpu(), saved["actor_state_dict"][name])
            resumed.learn(1)
            heartbeat = json.loads((output / "heartbeat.json").read_text())
            self.assertEqual(list(heartbeat["shape_environment_counts"].values()), [6, 4, 4, 4, 2])
            self.assertTrue(heartbeat["adaptive_sampling"])
            resumed.current_learning_iteration = 500
            resumed.save("unused")
            archived = torch.load(output / "checkpoints" / "checkpoint_00000500.pt",
                                  weights_only=True, map_location="cpu")
            self.assertEqual(archived["iter"], 500)
            self.assertTrue(archived["optimizer_state_dict"]["state"])
            self.assertEqual(archived["infos"]["environment"]["force_cost_per_second"], 1.)

    def test_nonuniform_distributed_layout_validation_without_second_gpu(self):
        cfg = InsertionCfg(envs_per_shape=8, shape_env_counts=(12, 8, 8, 8, 4))
        metadata = {"environment": asdict(cfg), "runner": runner_config(4),
                    "simulation_devices": ["cuda:0", "cuda:1"]}
        with patch("torch.cuda.device_count", return_value=2):
            self.assertEqual(validate_layout(metadata, "cuda:0"), 2)
            metadata["environment"]["shape_env_counts"] = [11, 9, 8, 8, 4]
            with self.assertRaises(ValueError):
                validate_layout(metadata, "cuda:0")

    def test_ppo_batches_use_per_rank_environment_counts(self):
        cfg = InsertionCfg(shapes=("triangle", "hexagon"), envs_per_shape=24, shape_env_counts=(14, 34))
        runner = runner_config(4)
        runner["algorithm"]["num_mini_batches"] = 16
        metadata = {"environment": asdict(cfg), "runner": runner, "simulation_devices": ["cuda:0", "cuda:1"]}
        validate_training_layout(metadata, "cuda:0")  # One PPO rank collects all 48 environments.
        with patch("torch.cuda.device_count", return_value=2):
            with self.assertRaisesRegex(ValueError, "24 environments per PPO rank.*num_mini_batches=16"):
                validate_layout(metadata, "cuda:0")
            metadata["environment"] = asdict(replace(cfg, envs_per_shape=32, shape_env_counts=(18, 46)))
            self.assertEqual(validate_layout(metadata, "cuda:0"), 2)
            metadata["environment"] = asdict(replace(cfg, envs_per_shape=18, shape_env_counts=(16, 20)))
            runner["algorithm"]["num_mini_batches"] = 3
            self.assertEqual(validate_layout(metadata, "cuda:0"), 2)
        runner["algorithm"]["num_mini_batches"] = 0
        with self.assertRaisesRegex(ValueError, "positive integer"):
            validate_training_layout(metadata, "cuda:0")
        # Feed-forward PPO partitions transitions across rollout steps.
        metadata["environment"] = asdict(InsertionCfg(shapes=("triangle",), envs_per_shape=24))
        runner["algorithm"]["num_mini_batches"] = 16
        for model in ("actor", "critic"):
            runner[model]["class_name"] = "MLPModel"
        validate_training_layout(metadata, "cuda:0")

    def test_invalid_batch_counts_rejected_before_prepare_or_resize(self):
        from search_prior.train_search import SEARCH_SHAPES, main as search_main
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            args = ["train_search.py", "--gpus", "2", "--mini-batches", "16",
                    "--prepare-only", "--output", str(output), "--envs-per-shape"]
            per_rank = len(SEARCH_SHAPES) * 8 // 2
            with (patch("sys.argv", args + ["8"]),
                  self.assertRaisesRegex(ValueError, f"{per_rank} environments per PPO rank.*num_mini_batches=16")):
                search_main()
            self.assertFalse(output.exists())
            with patch("sys.argv", args + ["32"]):
                search_main()
            config = (output / "config.json").read_bytes()
            with (patch("torch.cuda.device_count", return_value=2), patch("insertion.training.supervisor.registered_worker_pid") as pid,
                  self.assertRaisesRegex(ValueError, f"{per_rank} environments per PPO rank.*num_mini_batches=16")):
                resize_training(output, 8)
            pid.assert_not_called()
            self.assertEqual(config, (output / "config.json").read_bytes())

    def test_update_cache_released_once_per_simulation_device(self):
        runner: Any = ContinuousRunner.__new__(ContinuousRunner)
        runner.env = SimpleNamespace(groups=[
            SimpleNamespace(device=device) for device in ("cuda:0", "cuda:0", "cuda:1")])
        with (patch("torch.cuda.device", side_effect=lambda _: nullcontext()),
              patch("torch.cuda.memory_allocated", return_value=100),
              patch("torch.cuda.memory_reserved", side_effect=[900, 150, 800, 140]),
              patch("torch.cuda.mem_get_info", return_value=(700, 1000)),
              patch("torch.cuda.empty_cache") as release):
            memory = runner.release_update_cache()
        self.assertEqual(release.call_count, 2)
        self.assertEqual(set(memory), {"cuda:0", "cuda:1"})
        self.assertEqual(memory["cuda:0"]["reserved_before_bytes"], 900)
        self.assertEqual(memory["cuda:0"]["reserved_after_bytes"], 150)
        self.assertEqual(memory["cuda:1"]["reserved_before_bytes"], 800)
        self.assertEqual(memory["cuda:1"]["reserved_after_bytes"], 140)

    def test_watchdog_and_corrupt_checkpoint_recovery(self):
        self.assertEqual(health_state(None, 100, 10, None, 120), "running")
        self.assertEqual(health_state(None, 200, 10, None, 120), "stalled")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            saved = {"actor_state_dict": {}, "critic_state_dict": {},
                     "optimizer_state_dict": {}, "iter": 7, "infos": {}}
            torch.save(saved, output / "previous.pt")
            (output / "checkpoint.pt").write_bytes(b"truncated")
            with self.assertLogs(level="WARNING"):
                recovered = load_recovery_checkpoint(output, "cpu")
            self.assertEqual(recovered["iter"], 7)

    def test_serial_resume_retries_interrupted_checkpoint_recovery(self):
        cfg = InsertionCfg()
        env: Any = SimpleNamespace(device="cpu", groups=[], noise_curriculum=None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner: Any = SimpleNamespace(env=env, output=output, alg=Mock(), current_learning_iteration=0)
            saved = {"actor_state_dict": {}, "critic_state_dict": {}, "optimizer_state_dict": {},
                     "iter": 7, "infos": {"environment": asdict(cfg), "progress": {"policy_steps": 128}}}
            torch.save(saved, output / "previous.pt")
            checkpoint = output / "checkpoint.pt"
            checkpoint.write_bytes(b"truncated")
            replace_path = Path.replace

            def interrupted_replace(source, target):
                if target == checkpoint:
                    raise OSError("interrupted while installing recovery checkpoint")
                return replace_path(source, target)

            with (patch.object(Path, "replace", interrupted_replace), self.assertLogs(level="WARNING"),
                  self.assertRaises(OSError)):
                resume_training(runner, cfg, 1)
            self.assertFalse(checkpoint.exists())
            self.assertEqual((output / "rejected_checkpoint.pt").read_bytes(), b"truncated")
            with self.assertLogs(level="WARNING"):
                resume_training(runner, cfg, 2)
            runner.alg.load.assert_called_once_with(saved, None, True)
            self.assertEqual((runner.current_learning_iteration, env.policy_steps), (8, 128))
            self.assertEqual(torch.load(checkpoint, weights_only=True)["iter"], 7)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA GPUs")
    def test_distributed_training_and_checkpoint_roundtrip(self):
        torch.set_num_threads(1)
        cfg = InsertionCfg(shapes=("triangle", "pentagon", "hexagon", "l", "rectangle"),
                           shape_randomization=True, envs_per_shape=8, episode_seconds=0.08,
                           clearance_curriculum=True, noise_curriculum=True,
                           noise_curriculum_mode="adr",
                           physics_cuda_graph=True, observation_cuda_graph=True)
        config = runner_config(4)
        config["save_interval"] = 1
        metadata = {"environment": asdict(cfg), "runner": config, "contract": contract(cfg),
                    "simulation_devices": ["cuda:0", "cuda:1"], "collection_backend": "distributed"}
        self.assertEqual(validate_layout(metadata, "cuda:0"), 2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            atomic_json(output / "config.json", metadata)
            env = InsertionEnv(cfg, "cuda:0", ("cuda:0", "cuda:1"))
            runner = ContinuousRunner(env, config, output, metadata)
            runner.learn(1)
            del runner, env
            torch.cuda.empty_cache()
            run_distributed(output, "cuda:0", iterations=2, verify=True)
            saved = torch.load(output / "checkpoint.pt", weights_only=True)
            self.assertEqual(saved["iter"], 2)
            self.assertEqual(saved["infos"]["progress"], {"policy_steps": 12, "transitions": 480})
            restored = ContinuousRunner(InsertionEnv(cfg, "cuda:0"), config, output, metadata)
            restored.alg.load(saved, None, True)
            for name, value in restored.alg.actor.state_dict().items():
                torch.testing.assert_close(value, saved["actor_state_dict"][name])
            restored.stop_requested = True
            with self.assertRaises(TrainingStopped):
                restored.save("unused")

    def test_recurrent_mini_batches_shuffle_envs_with_exact_spatial_replay(self):
        from rsl_rl.storage import RolloutStorage

        from insertion.model import DEFAULT_ACTION_BOUND, GSDE_DISTRIBUTION, INSERTION_OBS_ENCODING, SkipRNNModel
        from insertion.ppo import SmoothPPO
        from insertion.spatial_memory import HEIGHT_TARGET

        torch.set_num_threads(1)
        torch.manual_seed(7)
        num_envs, steps, mini_batches = 40, 16, 4
        obs_groups = {"actor": ["actor"], "critic": ["critic"]}
        sample = TensorDict({
            "actor": torch.zeros(num_envs, 13),
            "critic": torch.zeros(num_envs, 20),
            "free_air": torch.ones(num_envs, 1),
            "noise_scale": torch.ones(num_envs, 1),
            "phase": torch.zeros(num_envs, 1, dtype=torch.long),
            "wrench_scale": torch.ones(num_envs, 6),
            HEIGHT_TARGET: torch.zeros(num_envs, 9),
        }, [num_envs])
        actor = SkipRNNModel(
            sample, obs_groups, "actor", 6,
            hidden_dims=(32, 16), activation="elu", obs_normalization=False,
            rnn_type="gru", rnn_hidden_dim=32, rnn_num_layers=1,
            spatial_memory=True, obs_encoding=INSERTION_OBS_ENCODING,
            action_bound=DEFAULT_ACTION_BOUND,
            distribution_cfg={"class_name": GSDE_DISTRIBUTION, "init_std": 0.3,
                              "std_range": (0.02, 1.0), "resample_steps": 5},
        )
        critic = SkipRNNModel(
            sample, obs_groups, "critic", 1,
            hidden_dims=(32, 16), activation="elu", obs_normalization=True,
            rnn_type="gru", rnn_hidden_dim=32, rnn_num_layers=2,
        )
        storage = RolloutStorage("rl", num_envs, steps, sample, [6])
        alg = SmoothPPO(
            actor, critic, storage, num_learning_epochs=2, num_mini_batches=mini_batches,
            learning_rate=1e-4, schedule="adaptive", desired_kl=0.008,
            smooth_coef=0.0125, phase_coef=0.1, height_coef=0.1,
            target_std=0.2, std_lr_scale=0.8, device="cpu",
        )

        # 先跑一步让隐状态与空间网格进入非零初始状态
        warm = sample.clone()
        warm["actor"] = torch.randn(num_envs, 13) * 0.02
        warm["critic"] = torch.randn(num_envs, 20)
        with torch.inference_mode():
            actor(warm, stochastic_output=True)
            critic(warm)
            for _ in range(steps):
                obs = sample.clone()
                obs["actor"] = torch.randn(num_envs, 13) * 0.02
                obs["critic"] = torch.randn(num_envs, 20)
                obs["free_air"] = (torch.rand(num_envs, 1) > 0.5).float()
                obs["phase"] = torch.randint(0, 4, (num_envs, 1))
                obs[HEIGHT_TARGET] = torch.randn(num_envs, 9) * 0.01
                alg.act(obs)
                rewards = torch.randn(num_envs)
                dones = (torch.rand(num_envs) < 0.08).to(torch.uint8)
                alg.process_env_step(obs, rewards, dones, {})
            alg.compute_returns(sample)

        # 验证跨形状混合与零更新回放精确等价（含空间网格与中途 reset）
        seen_first_epoch = []
        max_zero_update_kl = 0.0
        with torch.no_grad():
            for idx, (envs, batch) in enumerate(alg._recurrent_mini_batches()):
                if idx < mini_batches:
                    seen_first_epoch.append(envs)
                    # 每个 minibatch 不应只包含单一连续块（原顺序切片下块号仅有 1 种）
                    blocks = set((envs // (num_envs // 5)).tolist())
                    self.assertGreaterEqual(len(blocks), 3)
                assert alg.spatial_start is not None and batch.observations is not None
                assert batch.old_distribution_params is not None
                grid, coarse = alg.spatial_start
                batch.observations.set_non_tensor(
                    "spatial_rollout", (grid[envs], coarse[envs], alg.storage.dones[:, envs, 0].bool()))
                alg.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0],
                          stochastic_output=True)
                kl = alg.actor.get_kl_divergence(
                    batch.old_distribution_params, alg.actor.output_distribution_params).mean().item()
                max_zero_update_kl = max(max_zero_update_kl, kl)
        self.assertEqual(sorted(torch.cat(seen_first_epoch).tolist()), list(range(num_envs)))
        self.assertLess(max_zero_update_kl, 1e-6)

        # 完整执行一次含空间记忆、阶段头、平滑正则的更新
        losses = alg.update()
        self.assertTrue(all(np.isfinite(v) for v in losses.values()))

    def test_ar1_gsde_contact_gate_hysteresis_and_preload_protection(self):
        from insertion.model import AR1ContactGate

        gate = AR1ContactGate(24.0 / 26.0)
        # env 0: 自由空间开局（0.10 静态零偏）；env 1: 真机首帧力矩预载；
        # env 2: 仿真 hard_start（首帧 0.10 > exit_force，第 1 帧刷出预载 0.55，后续卸载至 0.0 不得因残留 tare 死锁）
        obs0 = torch.zeros(3, 13)
        obs0[0, 7] = 0.10
        obs0[1, 10] = 0.40  # 纯力矩预载 > 0.30
        obs0[2, 7] = 0.10
        # 初始化窗口前 2 帧严格 ρ=0
        torch.testing.assert_close(gate.step(obs0), torch.zeros(3, 1))
        obs1 = obs0.clone()
        obs1[2, 7] = 0.55  # 仿真第 1 帧传感器刷出真实 hard_start 接触力
        torch.testing.assert_close(gate.step(obs1), torch.zeros(3, 1))
        # 第 2 帧：env 0 确认自由空间进入 max_rho；env 1/2 均停留在精调态 ρ=0 且预载未被当作零偏
        rho2 = gate.step(obs1)
        self.assertAlmostEqual(float(rho2[0, 0]), 24.0 / 26.0, places=5)
        self.assertAlmostEqual(float(rho2[1, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(rho2[2, 0]), 0.0, places=5)
        assert gate.tare_valid is not None
        self.assertEqual(gate.tare_valid.tolist(), [True, False, False])

        # env 0 触板（ΔF = 0.25 > 0.14）：enter_rate=1.0 首帧立即归零
        obs_contact = obs1.clone()
        obs_contact[0, 7] = 0.35
        self.assertAlmostEqual(float(gate.step(obs_contact)[0, 0]), 0.0, places=5)
        # 滞回带（ΔF = 0.11 ∈ [0.09, 0.14]）：维持接触态 ρ=0
        obs_hyst = obs1.clone()
        obs_hyst[0, 7] = 0.21
        self.assertAlmostEqual(float(gate.step(obs_hyst)[0, 0]), 0.0, places=5)

        # 卸载确认：env 0 (tare_valid=True) 需连续 3 帧低残差退出；env 1/2 (失效 tare) 跳变帧后连续 3 帧稳态重采 tare
        obs_free = torch.zeros(3, 13)
        obs_free[0, 7] = 0.10
        obs_free[1, 7] = 0.18  # 非零静态零偏 > exit_force，测试失效 tare 也能正确补采
        obs_free[2, 7] = 0.00  # 相对首帧 0.10 差值 0.10 > exit_force，验证清零失效 tare 后不死锁
        self.assertAlmostEqual(float(gate.step(obs_free)[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(gate.step(obs_free)[0, 0]), 0.0, places=5)
        # 第 3 帧 env 0 确认卸载并开始以 exit_rate=0.125 平滑回退
        rho_exit = gate.step(obs_free)
        self.assertAlmostEqual(float(rho_exit[0, 0]), 0.125 * 24.0 / 26.0, places=5)
        # 第 4 帧 env 1/2 满足 3 帧稳态并补采 tare
        rho_exit = gate.step(obs_free)
        self.assertEqual(gate.tare_valid.tolist(), [True, True, True])
        self.assertAlmostEqual(float(rho_exit[1, 0]), 0.125 * 24.0 / 26.0, places=5)
        self.assertAlmostEqual(float(rho_exit[2, 0]), 0.125 * 24.0 / 26.0, places=5)
        for _ in range(7):
            rho_exit = gate.step(obs_free)
        torch.testing.assert_close(rho_exit, torch.full((3, 1), 24.0 / 26.0), atol=1e-5, rtol=1e-5)

        # 掩码重置只重置 done 环境（回到 init_steps=2 窗口）
        gate.reset(torch.tensor([True, False, False]))
        rho_after_reset = gate.step(obs_free)
        self.assertAlmostEqual(float(rho_after_reset[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(rho_after_reset[1, 0]), 24.0 / 26.0, places=5)

    def test_ar1_gsde_leaf_analytic_gradients_extreme_numerics_and_replay_guard(self):
        import math

        from insertion.model import GSDEDistribution

        torch.manual_seed(23)
        T, B, D, A = 6, 3, 8, 6
        dist = GSDEDistribution(A, init_std=0.3, std_range=(0.02, 1.0), resample_steps=25, temporal_mode="ar1")
        dist.log_std = torch.nn.Parameter(torch.full((D, A), math.log(0.25)))
        # 独立叶子均值与特征，精确核对第 t 步条件对数密度对第 t-1 步均值的解析导数（避免共享网络假阳性）
        mu_leaf = (torch.randn(T, B, A) * 0.5).requires_grad_(True)
        feat_leaf = torch.randn(T, B, D)
        actions = torch.randn(T, B, A) * 0.5
        rho_seq = torch.full((T, B, 1), 24.0 / 26.0)
        rho_seq[0] = 0.0
        start_u = torch.zeros(B, A)
        dones_seq = torch.zeros(T, B, dtype=torch.bool)
        dones_seq[3, 0] = True  # env 0 在 t=3 结束，t=4 为新回合首帧，对 t=3 梯度必须严格为 0

        dist.update_features(mu_leaf, feat_leaf, ar1_replay=(actions, rho_seq, start_u, dones_seq))
        logp = dist.log_prob(actions)
        # 1) 验证正常连续帧 t=2 对 mu[1] 的精确解析梯度：∂log p_2 / ∂μ_1 = -ρ_2 / (σ_1 √(1-ρ_2²)) * ξ_2
        assert dist.base_std is not None
        sig = dist.base_std.detach()
        g_mu_t2 = torch.autograd.grad(logp[2, 1], mu_leaf, retain_graph=True)[0]
        r2 = float(rho_seq[2, 1, 0])
        c2 = math.sqrt(1.0 - r2 * r2)
        v1 = (actions[1, 1] - mu_leaf[1, 1].detach()) / sig[1, 1]
        m2 = mu_leaf[2, 1].detach() + sig[2, 1] * r2 * v1
        xi2 = (actions[2, 1] - m2) / (sig[2, 1] * c2)
        expected_prev = -(r2 / (sig[1, 1] * c2)) * xi2
        torch.testing.assert_close(g_mu_t2[1, 1], expected_prev, atol=1e-4, rtol=1e-4)
        self.assertGreater(float(g_mu_t2[1, 1].abs().max()), 1e-2)
        # 非邻接帧 t=0 梯度必须严格为 0
        torch.testing.assert_close(g_mu_t2[0, 1], torch.zeros(A))

        # 2) 验证跨 done 边界（env 0, t=4）对上回合末帧 t=3 的梯度严格为 0
        g_mu_t4_env0 = torch.autograd.grad(logp[4, 0], mu_leaf, retain_graph=True)[0]
        torch.testing.assert_close(g_mu_t4_env0[3, 0], torch.zeros(A))
        # 同刻未 reset 的 env 1 在 t=4 对 t=3 梯度非零
        g_mu_t4_env1 = torch.autograd.grad(logp[4, 1], mu_leaf, retain_graph=False)[0]
        self.assertGreater(float(g_mu_t4_env1[3, 1].abs().max()), 1e-2)

        # 3) 极端数值稳定性：max_rho=0.98、极端 log_std=-50/+50、大残差下无 NaN/Inf
        dist_ext = GSDEDistribution(A, init_std=0.02, std_range=(0.02, 1.0), temporal_mode="ar1", max_rho=0.98)
        dist_ext.log_std = torch.nn.Parameter(torch.cat((torch.full((D // 2, A), -50.0),
                                                         torch.full((D // 2, A), 50.0)), dim=0))
        mu_ext = torch.zeros(T, B, A, requires_grad=True)
        act_ext = torch.full((T, B, A), 20.0)
        rho_ext = torch.full((T, B, 1), 0.98)
        dist_ext.update_features(mu_ext, feat_leaf, ar1_replay=(act_ext, rho_ext, start_u, dones_seq))
        lp_ext = dist_ext.log_prob(act_ext)
        self.assertTrue(torch.isfinite(lp_ext).all())
        lp_ext.sum().backward()
        self.assertTrue(mu_ext.grad is not None and torch.isfinite(mu_ext.grad).all())
        self.assertTrue(dist_ext.log_std.grad is not None and torch.isfinite(dist_ext.log_std.grad).all())

    def test_ar1_gsde_zero_rho_and_exact_conditional_likelihood_after_param_change(self):
        import math
        from torch.distributions import Normal
        from rsl_rl.storage import RolloutStorage

        from insertion.model import (
            AR1_REPLAY,
            DEFAULT_ACTION_BOUND,
            GSDE_DISTRIBUTION,
            INSERTION_OBS_ENCODING,
            GSDEDistribution,
            SkipRNNModel,
        )
        from insertion.ppo import SmoothPPO

        torch.set_num_threads(1)
        torch.manual_seed(19)
        num_envs, steps, mini_batches = 16, 20, 2
        obs_groups = {"actor": ["actor"], "critic": ["critic"]}
        sample = TensorDict({
            "actor": torch.zeros(num_envs, 13),
            "critic": torch.zeros(num_envs, 16),
            "free_air": torch.ones(num_envs, 1),
            "noise_scale": torch.ones(num_envs, 1),
            "phase": torch.zeros(num_envs, 1, dtype=torch.long),
            "wrench_scale": torch.ones(num_envs, 6),
        }, [num_envs])

        # 1) 验证 max_rho=0 与逐帧独立 gSDE=1 分布逐位一致
        actor_iid = SkipRNNModel(
            sample, obs_groups, "actor", 6,
            hidden_dims=(32, 16), activation="elu", obs_normalization=False,
            rnn_type="gru", rnn_hidden_dim=16, rnn_num_layers=1,
            obs_encoding=INSERTION_OBS_ENCODING, action_bound=DEFAULT_ACTION_BOUND,
            distribution_cfg={"class_name": GSDE_DISTRIBUTION, "init_std": 0.3,
                              "std_range": (0.02, 1.0), "resample_steps": 1},
        )
        actor_z = SkipRNNModel(
            sample, obs_groups, "actor", 6,
            hidden_dims=(32, 16), activation="elu", obs_normalization=False,
            rnn_type="gru", rnn_hidden_dim=16, rnn_num_layers=1,
            obs_encoding=INSERTION_OBS_ENCODING, action_bound=DEFAULT_ACTION_BOUND,
            distribution_cfg={"class_name": GSDE_DISTRIBUTION, "init_std": 0.3,
                              "std_range": (0.02, 1.0), "resample_steps": 25,
                              "temporal_mode": "ar1", "max_rho": 0.0},
        )
        actor_z.load_state_dict(actor_iid.state_dict(), strict=True)
        probe = TensorDict({"actor": torch.randn(num_envs, 13) * 0.02}, [num_envs])
        with torch.no_grad():
            actor_iid(probe, stochastic_output=True)
            actor_z(probe, stochastic_output=True)
            torch.testing.assert_close(actor_z.output_mean, actor_iid.output_mean)
            torch.testing.assert_close(actor_z.output_std, actor_iid.output_std)

        # 2) 构建完整 AR(1) 接触门控 SmoothPPO，第 1 轮真实执行 alg.update() 后再采第 2 轮（检验真实跨更新边界）
        actor = SkipRNNModel(
            sample, obs_groups, "actor", 6,
            hidden_dims=(32, 16), activation="elu", obs_normalization=False,
            rnn_type="gru", rnn_hidden_dim=16, rnn_num_layers=1,
            obs_encoding=INSERTION_OBS_ENCODING, action_bound=DEFAULT_ACTION_BOUND,
            distribution_cfg={"class_name": GSDE_DISTRIBUTION, "init_std": 0.3,
                              "std_range": (0.02, 1.0), "resample_steps": 25,
                              "temporal_mode": "ar1", "gate_mode": "contact"},
        )
        critic = SkipRNNModel(
            sample, obs_groups, "critic", 1,
            hidden_dims=(32, 16), activation="elu", obs_normalization=True,
            rnn_type="gru", rnn_hidden_dim=16, rnn_num_layers=2,
        )
        storage = RolloutStorage("rl", num_envs, steps, sample, [6])
        alg = SmoothPPO(
            actor, critic, storage, num_learning_epochs=2, num_mini_batches=mini_batches,
            learning_rate=1e-4, schedule="adaptive", desired_kl=0.008,
            smooth_coef=0.0125, phase_coef=0.1, target_std=0.2, std_lr_scale=0.8, device="cpu",
        )
        for roll in range(2):
            with torch.inference_mode():
                for t in range(steps):
                    obs = sample.clone()
                    obs["actor"] = torch.randn(num_envs, 13) * 0.02
                    # 第 1 轮后半程保持自由空间以便第 2 轮起点带有非零 prev_u 与非零 rho[0]；第 2 轮后半程触板
                    in_cnt = (roll == 1 and t >= steps // 2)
                    if in_cnt:
                        obs["actor"][:, 7] += 0.5
                    obs["critic"] = torch.randn(num_envs, 16)
                    obs["free_air"] = torch.full((num_envs, 1), 0.0 if in_cnt else 1.0)
                    obs["phase"] = torch.randint(0, 4, (num_envs, 1))
                    alg.act(obs)
                    dones = torch.zeros(num_envs, dtype=torch.uint8)
                    if roll == 1 and t in (4, 5, steps - 1):
                        dones[0::3] = 1
                    alg.process_env_step(obs, torch.randn(num_envs), dones, {})
                alg.compute_returns(sample)
            if roll == 0:
                losses0 = alg.update()
                self.assertTrue(all(np.isfinite(v) for v in losses0.values()))

        assert alg.ar1_start_u is not None and alg.ar1_rho is not None
        self.assertGreater(float(alg.ar1_start_u.abs().max()), 1e-3)
        self.assertGreater(float(alg.ar1_rho[0].max()), 0.8)  # 跨更新边界首帧 rho 非零
        self.assertAlmostEqual(float(alg.ar1_rho.min()), 0.0, places=6)

        # 3) 缺失 AR1_REPLAY 时带 masks 的随机前向必须显式报错，禁止静默退化为 IID
        _, bad_batch = next(alg._recurrent_mini_batches())
        assert bad_batch.observations is not None
        with self.assertRaisesRegex(ValueError, "AR1_REPLAY"):
            alg.actor(bad_batch.observations, masks=bad_batch.masks,
                      hidden_state=bad_batch.hidden_states[0], stochastic_output=True)

        # 4) 零更新时所有有效帧 ratio == 1、KL == 0
        with torch.no_grad():
            for idx, (envs, batch) in enumerate(alg._recurrent_mini_batches()):
                if idx >= mini_batches:
                    break
                assert batch.observations is not None and batch.actions is not None
                assert batch.old_actions_log_prob is not None and batch.old_distribution_params is not None
                rho_mb = alg.ar1_rho[:, envs]
                batch.observations.set_non_tensor(
                    AR1_REPLAY, (batch.actions, rho_mb, alg.ar1_start_u[envs], alg.storage.dones[:, envs, 0].bool()))
                alg.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0],
                          stochastic_output=True)
                logp = alg.actor.get_output_log_prob(batch.actions)
                ratio = torch.exp(logp - batch.old_actions_log_prob.squeeze(-1))
                kl = alg.actor.get_kl_divergence(batch.old_distribution_params, alg.actor.output_distribution_params)
                torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(kl, torch.zeros_like(kl), atol=1e-6, rtol=1e-6)
                dist = actor.distribution
                assert isinstance(dist, GSDEDistribution) and dist.base_std is not None
                expected_base_h = (0.5 * math.log(2.0 * math.pi * math.e) + dist.base_std.log()).sum(-1)
                torch.testing.assert_close(dist.base_entropy, expected_base_h, atol=1e-6, rtol=1e-6)

        # 5) 修改策略参数 θ' != θ_old 后，与逐帧手算精确条件联合对数密度逐位对齐（随后恢复权重做正常更新）
        saved_actor_sd = {k: v.clone() for k, v in actor.state_dict().items()}
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(torch.randn_like(p) * 0.03)
        envs, batch = next(alg._recurrent_mini_batches())
        assert batch.observations is not None and batch.actions is not None
        rho_mb = alg.ar1_rho[:, envs]
        dones_mb = alg.storage.dones[:, envs, 0].bool()
        start_u_mb = alg.ar1_start_u[envs]
        batch.observations.set_non_tensor(AR1_REPLAY, (batch.actions, rho_mb, start_u_mb, dones_mb))
        alg.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
        replayed_logp = alg.actor.get_output_log_prob(batch.actions)
        dist = actor.distribution
        assert isinstance(dist, GSDEDistribution) and dist.base_mean is not None and dist.base_std is not None
        mu_new = dist.base_mean.detach()
        sig_new = dist.base_std.detach()
        manual_logp = torch.zeros_like(replayed_logp)
        for t in range(steps):
            if t == 0:
                v_prev = start_u_mb
                r_t = rho_mb[t]
            else:
                v_prev = (batch.actions[t - 1] - mu_new[t - 1]) / sig_new[t - 1]
                r_t = torch.where(dones_mb[t - 1].unsqueeze(-1), torch.zeros_like(rho_mb[t]), rho_mb[t])
            m_t = mu_new[t] + sig_new[t] * (r_t * v_prev)
            s_t = sig_new[t] * torch.sqrt((1.0 - r_t.square()).clamp_min(1e-6))
            manual_logp[t] = Normal(m_t, s_t).log_prob(batch.actions[t]).sum(-1)
        torch.testing.assert_close(replayed_logp.detach(), manual_logp, atol=1e-5, rtol=1e-5)
        actor.load_state_dict(saved_actor_sd, strict=True)

        # 6) 完整执行第 2 轮 SmoothPPO.update()，核验全部跨卡归约口径诊断项并确认确定性 JIT 等价
        losses = alg.update()
        for key in ("ar1_rho", "ar1_rho_air", "ar1_rho_contact", "ar1_fine_frac",
                    "base_std_geo", "base_std", "cond_entropy", "kl_search", "kl_fine", "kl_boundary", "update_frac"):
            self.assertIn(key, losses)
            self.assertTrue(np.isfinite(losses[key]))
        self.assertGreater(losses["ar1_rho_air"], losses["ar1_rho_contact"])
        self.assertGreater(losses["base_std_geo"], 0.02)
        jit_actor = torch.jit.script(actor.as_jit()).eval()
        with torch.inference_mode():
            actor.reset()
            out_pt = actor(probe[:1], stochastic_output=False)
            out_jit = jit_actor(probe["actor"][:1])
            torch.testing.assert_close(out_jit, out_pt, atol=1e-5, rtol=1e-5)

        # 7) 默认配置为 ar1，已有目录续训时显式传冲突的 gSDE 参数（含 --flag=val 与 gate_mode）必须拒绝
        from search_prior.train_search import main as search_main
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "run_conflict"
            with patch("sys.argv", ["train_search.py", "--gpus", "2", "--envs-per-shape", "32",
                                    "--mini-batches", "16", "--prepare-only", "--output", str(out_dir)]):
                search_main()
            saved_dist = json.loads((out_dir / "config.json").read_text())["runner"]["actor"]["distribution_cfg"]
            self.assertEqual(saved_dist["temporal_mode"], "ar1")
            self.assertEqual(saved_dist["gate_mode"], "contact")
            with (patch("sys.argv", ["train_search.py", "--prepare-only", "--output", str(out_dir),
                                     "--gsde-temporal-mode=block"]),
                  self.assertRaisesRegex(ValueError, "temporal_mode")):
                search_main()
            with (patch("sys.argv", ["train_search.py", "--prepare-only", "--output", str(out_dir),
                                     "--gsde-gate-mode", "fixed"]),
                  self.assertRaisesRegex(ValueError, "gate_mode")):
                search_main()
        # 校验 gate_* kwargs 透传及 block 模式下拒绝未知参数
        custom_dist = GSDEDistribution(6, temporal_mode="ar1", gate_enter_force=0.20, gate_exit_force=0.10)
        assert custom_dist.gate is not None
        self.assertAlmostEqual(custom_dist.gate.enter_force, 0.20)
        with self.assertRaises(TypeError):
            GSDEDistribution(6, temporal_mode="block", gate_enter_force=0.20)

        # 8) 第 0 epoch (updates < num_mini_batches) 低 KL 禁止虚抬 LR；满 1 epoch 后才允许提速；高/非有限 KL 降速
        self.assertAlmostEqual(losses["update_frac"], 1.0)
        alg.learning_rate = 1e-3
        alg.actor_max_lr = 1.2e-3
        alg.adapt_learning_rate(torch.tensor(1e-12), updates=0)
        self.assertAlmostEqual(alg.learning_rate, 1e-3)
        alg.adapt_learning_rate(torch.tensor(1e-4), updates=mini_batches - 1)
        self.assertAlmostEqual(alg.learning_rate, 1e-3)
        alg.adapt_learning_rate(torch.tensor(1e-4), updates=mini_batches)
        self.assertAlmostEqual(alg.learning_rate, 1.2e-3)
        alg.adapt_learning_rate(torch.tensor(float("nan")), updates=mini_batches)
        self.assertAlmostEqual(alg.learning_rate, 1.2e-3 / 1.5)


if __name__ == "__main__":
    unittest.main()
