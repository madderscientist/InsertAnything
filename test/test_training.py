"""策略导出、检查点恢复、多卡分布式训练与可视化场景测试"""

from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict, replace
import io
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.models import RNNModel

from export_policy import OfflinePolicy, export_onnx
from evaluate import evaluate_condition, load_checkpoint
from real2sim.evaluate_real2sim import REAL_PROFILE, evaluate_real, summarize as summarize_real
from insertion import ALL_SHAPES, InsertionCfg, InsertionEnv, SuccessNoiseCurriculum, runner_config
from insertion.curriculum import ADRCurriculum, adaptive_environment_counts
from insertion.distributed import run_distributed, validate_layout
from train import (ContinuousRunner, GroupedLogger, LiveInsertionEnv, TrainingStopped,
                   adapt_training_layout, archive_checkpoint, atomic_json, contract,
                   environment_config, health_state, load_recovery_checkpoint, main,
                   prepare_runner_config, resize_training, restore_environment_progress, resume_training,
                   validate_training_layout)
from viser_view import SnapshotScene, live_config, vector_arrow, visible_wrench_vector


class FakeScene:
    def add_line_segments(self, name, points, colors, **kwargs):
        return SimpleNamespace(name=name, points=points, colors=colors)

    def add_mesh_simple(self, name, vertices, faces, **kwargs):
        del kwargs
        return SimpleNamespace(name=name, vertices=vertices, faces=faces, remove=lambda: None)

    def add_frame(self, name, **kwargs):
        del kwargs
        return SimpleNamespace(name=name, remove=lambda: None)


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
        self.assertAlmostEqual(np.linalg.norm(
            visible_wrench_vector(np.array([1000., 0., 0.]), 5.)), 6.)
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

    def test_viser_scene_helpers(self):
        server = SimpleNamespace(scene=FakeScene(), atomic=nullcontext)
        cfg = InsertionCfg(force_bias=0.5, moment_bias=0.01,
                           shape_env_counts=(15, 17, 16, 16, 16))
        for shape in ALL_SHAPES:
            scene = SnapshotScene(server, shape, cfg)
            grasp = np.array([0.00125, -0.002, 0.0005])
            plant = {"qpos": [0.001, -0.002, 0.06, 1., 0., 0., 0.],
                     "grasp_offset": grasp.tolist(), "goal": [0., 0., -0.015],
                     "wrench": [3., -4., 0., 0., 0., 0.2]}
            scene.update(plant)
            np.testing.assert_allclose(scene.tip.position,
                                       np.array(plant["qpos"][:3]) + scene.nominal_tip + grasp)
            np.testing.assert_allclose(scene.wrench_frame.position,
                                       np.array(plant["qpos"][:3])+scene.nominal_tip+[0.03, 0., 0.02])
            np.testing.assert_allclose(scene.wrench_vectors[0].points[0, 1], [0.018, -0.024, 0.])
            np.testing.assert_allclose(scene.wrench_vectors[1].points[0, 1],
                                       [0., 0., 0.06])
            scene.remove()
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

    def test_grouped_step_reduction_has_one_rollout_scale_and_zero_suffix_gradient(self):
        from insertion.ppo import step_mean

        first = torch.ones(3, requires_grad=True)
        second = torch.tensor([-2., 999., 999.], requires_grad=True)
        divisor = torch.tensor(2.)  # 4 active steps over 2 minibatches
        first_loss = step_mean(first, torch.tensor([True, True, True]), divisor)
        second_loss = step_mean(second, torch.tensor([True, False, False]), divisor)
        loss = (first_loss + second_loss) / 2
        torch.testing.assert_close(loss, torch.tensor(0.25))
        loss.backward()
        torch.testing.assert_close(first.grad, torch.full((3,), 0.25))
        torch.testing.assert_close(second.grad, torch.tensor([0.25, 0., 0.]))

    def test_group_advantage_with_one_complete_group(self):
        from insertion.ppo import SmoothPPO

        policy = SimpleNamespace(
            group_size=2, is_multi_gpu=False, episode_return=torch.tensor([0.75, 0., 0.75, 0.]),
            episode_complete=torch.tensor([True, True, False, True]),
            step_open=torch.tensor([[True, True, True, True], [True, False, False, False]]),
            storage=SimpleNamespace(advantages=torch.zeros(2, 4, 1)),
        )
        SmoothPPO.compute_returns(policy, None)
        torch.testing.assert_close(policy.storage.advantages.squeeze(-1), torch.tensor([[1., -1., 0., 0.],
                                                                                        [1., 0., 0., 0.]]))
        self.assertEqual(policy.group_stats["group_step_fraction"], 3 / 8)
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
            env = LiveInsertionEnv.__new__(LiveInsertionEnv)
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
        steps = SuccessNoiseCurriculum(shapes, cfg.active_clearance_levels, noise_levels=0)
        for curriculum, expected in ((adr, (adr.clearance_for("hexagon"), 0.5, 0.5)),
                                     (steps, (steps.clearance, steps.difficulty, 0.9)),
                                     (None, (cfg.clearance, 0.5, 0.9))):
            with self.subTest(curriculum=type(curriculum).__name__), tempfile.TemporaryDirectory() as directory:
                runner = ContinuousRunner.__new__(ContinuousRunner)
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
            self.assertEqual(target.name, "checkpoint_00000500.pt")
            self.assertEqual(torch.load(target, weights_only=True)["iter"], 500)
            torch.save({"iter": 1000}, source)
            archive_checkpoint(output, 500)
            self.assertEqual(torch.load(target, weights_only=True)["iter"], 500)
            newer = archive_checkpoint(output, 1000)
            self.assertEqual(torch.load(newer, weights_only=True)["iter"], 1000)
            self.assertFalse(list((output / "checkpoints").glob("*.tmp")))

    def test_training_termination_counts_ignore_unfinished_and_partition_failures(self):
        env = LiveInsertionEnv.__new__(LiveInsertionEnv)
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

    def test_finite_and_continuous_share_environment_config(self):
        argv = ["train.py", "--initial-xy", "0.01", "--initial-z-min", "0.001",
                "--initial-tilt-deg", "20", "--initial-yaw-deg", "20",
                "--force-bias", "0.5", "--moment-bias", "0.01",
                "--success-noise-curriculum", "--steps", "16"]
        configs = []
        for entry, extra in (("supervise", []), ("run_finite", ["--iterations", "1"])):
            with (patch("sys.argv", argv + extra),
                  patch(f"train.{entry}", side_effect=lambda args:
                        configs.append(environment_config(args)))):
                main()
        self.assertEqual(configs[0], configs[1])
        cfg = configs[0]
        self.assertEqual(cfg.initial_xy, 0.01)
        self.assertEqual(cfg.workspace_xy_radius_m, .035)
        self.assertTrue(cfg.position_observation_delay)
        self.assertTrue(cfg.inserted_load_cost)
        self.assertEqual(cfg.initial_z_min, 0.001)
        self.assertAlmostEqual(cfg.initial_tilt, np.deg2rad(20))
        self.assertEqual(cfg.initial_tilt, cfg.initial_yaw)
        self.assertEqual((cfg.force_bias, cfg.moment_bias), (0.5, 0.01))
        self.assertEqual(cfg.wrench_bias_distribution, "uniform_magnitude")
        noise = contract(cfg)["training_noise"]
        self.assertEqual(noise["force_bias_max_magnitude_n"], 0.5)
        self.assertEqual(noise["moment_bias_max_magnitude_nm"], 0.01)
        self.assertNotIn("force_bias_half_range_n", noise)
        legacy_noise = contract(replace(cfg, wrench_bias_distribution="per_axis"))["training_noise"]
        self.assertEqual(legacy_noise["force_bias_half_range_n"], 0.5)
        self.assertEqual((cfg.noise_zero_steps, cfg.noise_full_steps), (1600, 12800))
        self.assertTrue(cfg.noise_curriculum)
        self.assertEqual(cfg.noise_curriculum_mode, "success")

    def test_evaluation_per_env_quota_eliminates_survival_bias_and_aligns_real_profile(self):
        # 4 个并行环境中 2 个每次 1 步快速成功，2 个每次 20 步超时；按完成顺序会虚高至 ~95%，固定配额必为 50%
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
        with patch("evaluate.InsertionEnv", BiasedDurationEnv):
            rows = evaluate_condition(DummyActor(), cfg, "cpu", trials_per_shape=12)
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(r["success"] for r in rows), 6)

        with patch("real2sim.evaluate_real2sim.InsertionEnv", BiasedDurationEnv):
            real_rows = evaluate_real(DummyActor(), cfg, "cpu", trials_per_shape=12)
        self.assertEqual(len(real_rows), 12)
        summary = summarize_real(real_rows)
        self.assertAlmostEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["overload_trials"], 6)
        self.assertAlmostEqual(summary["max_force_n"], 35.0)
        self.assertAlmostEqual(summary["max_moment_nm"], 2.5)
        # REAL_PROFILE 对齐主要噪声与边界参数（不强制覆写 terminate_on_overload），不同源配置套用后同分布
        self.assertNotIn("terminate_on_overload", REAL_PROFILE)
        old_cfg = replace(InsertionCfg(force_bias=0.0, initial_tilt=0.05), **REAL_PROFILE)
        new_cfg = replace(InsertionCfg(force_bias=2.0, initial_tilt=0.3), **REAL_PROFILE)
        self.assertEqual(old_cfg, new_cfg)

    def test_rough_stage_ppo_preserves_smooth_ppo_invariants_and_contract_hidden_state(self):
        from rsl_rl.storage import RolloutStorage
        from insertion.ppo import SmoothPPO
        from train_rough_surface import RoughStagePPO

        self.assertTrue(issubclass(RoughStagePPO, SmoothPPO))
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        obs = TensorDict({"actor": torch.randn(4, 13), "critic": torch.randn(4, 15)}, [4])
        groups = {"actor": ["actor"], "critic": ["critic"]}
        actor = RNNModel(obs, groups, "actor", 6, hidden_dims=(16,), rnn_type="gru",
                         rnn_hidden_dim=16, rnn_num_layers=1, obs_normalization=True,
                         distribution_cfg={"class_name": "HeteroscedasticGaussianDistribution", "init_std": 0.4})
        critic = RNNModel(obs, groups, "critic", 1, hidden_dims=(16,), rnn_type="gru",
                          rnn_hidden_dim=16, rnn_num_layers=1, obs_normalization=True)
        storage = RolloutStorage("rl", 4, 4, obs, [6])
        alg = RoughStagePPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2, smooth_coef=0.0)
        fake_env = SimpleNamespace(current_wedge_gate=lambda: torch.zeros(4))
        alg.attach_rough_escape(fake_env, escape_loss_coef=0.1, lift_target=5.5, lift_scale=10.0)
        count_before = int(actor.obs_normalizer.count.item())
        with torch.inference_mode():
            for _ in range(4):
                alg.act(obs)
                alg.process_env_step(obs, torch.zeros(4), torch.zeros(4, dtype=torch.long), {})
            # 采样期间观测归一化必须冻结
            self.assertEqual(int(actor.obs_normalizer.count.item()), count_before)
            alg.compute_returns(obs)
        alg.update()
        # 更新结束后合并整批观测归一化
        self.assertEqual(int(actor.obs_normalizer.count.item()), count_before + 16)
        custom_runner = runner_config(128)
        custom_runner["actor"].update(rnn_num_layers=1, rnn_hidden_dim=256)
        self.assertEqual(contract(InsertionCfg(), custom_runner)["hidden_state"], [1, "batch", 256])
        self.assertEqual(contract(InsertionCfg())["hidden_state"], [1, "batch", 128])

    def test_run_finite_sets_curriculum_rollout_steps_and_saves_progress(self):
        from train import run_finite
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "finite"
            captured = {}
            fake_env = SimpleNamespace(
                curriculum_rollout_steps=256, policy_steps=32, total_transitions=640,
                noise_curriculum=SuccessNoiseCurriculum(("square",), (0.002, 0.0001), 0),
                advance_noise_curriculum=Mock(return_value={}),
            )
            fake_runner = SimpleNamespace(
                learn=Mock(),
                save=lambda path, infos=None: captured.update(path=path, infos=infos),
            )
            argv = ["train.py", "--output", str(out), "--envs-per-shape", "4", "--steps", "16",
                    "--iterations", "2", "--shapes", "square"]
            with (patch("sys.argv", argv),
                  patch("train.InsertionEnv", return_value=fake_env),
                  patch("train.make_runner", return_value=fake_runner),
                  patch("train.run_finite", wraps=run_finite)):
                main()
            self.assertEqual(fake_env.curriculum_rollout_steps, 16)
            fake_env.advance_noise_curriculum.assert_called_once()
            self.assertEqual(captured["infos"]["progress"], {"policy_steps": 32, "transitions": 640})
            self.assertIn("noise_curriculum_state", captured["infos"])

    def test_sampler_handoff_cooldown_smoothing_and_curriculum_change(self):
        cfg = InsertionCfg(envs_per_shape=512, noise_curriculum=True,
                           noise_curriculum_mode="success", adaptive_sampling=True)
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
            with (patch("train.registered_worker_pid", return_value=123),
                  patch("train.os.kill") as kill):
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
        env = SimpleNamespace(noise_curriculum=curriculum, curriculum_pending=[], groups=[])
        history = curriculum.state_dict()
        saved = {"infos": {"progress": {"policy_steps": 128}, "environment": asdict(cfg),
                           "noise_curriculum_state": history}}
        restore_environment_progress(env, cfg, saved, 0)
        self.assertEqual(curriculum.state_dict(), history)
        with self.assertLogs(level="WARNING"):
            restore_environment_progress(env, replace(cfg, episode_seconds=cfg.episode_seconds / 2), saved, 1)
        self.assertEqual(curriculum.phi, history["phi"])
        self.assertFalse(curriculum.windows[shape])
        self.assertEqual(curriculum.boundary[shape], [[0, 0], [0, 0]])
        self.assertFalse(curriculum.update({shape: [False, False]}, {shape: ([False], [False])}))
        self.assertEqual(curriculum.boundary[shape], [[0, 1], [0, 1]])

    def test_changed_sensor_bias_retains_level_but_invalidates_old_windows(self):
        cfg = InsertionCfg(noise_curriculum=True, noise_curriculum_mode="success",
                           force_bias=0.5, moment_bias=0.01)
        curriculum = SuccessNoiseCurriculum(cfg.shapes)
        old = {"level": 4, "windows": {s: [True] * 999 for s in cfg.shapes}}
        env = SimpleNamespace(noise_curriculum=curriculum, curriculum_pending=[1], groups=[])
        saved = {"infos": {"progress": {"policy_steps": 20},
                          "environment": {**asdict(cfg), "force_bias": 0., "moment_bias": 0.},
                          "noise_curriculum_state": old}}
        del saved["infos"]["environment"]["force_bias"]
        del saved["infos"]["environment"]["moment_bias"]
        with self.assertLogs(level="WARNING"):
            restore_environment_progress(env, cfg, saved, 0)
        self.assertEqual(curriculum.level, 4)
        self.assertTrue(all(not w for w in curriculum.windows.values()))
        self.assertEqual(env.curriculum_pending, [])
        saved["infos"]["environment"] = asdict(cfg)
        restore_environment_progress(env, cfg, saved, 1)
        self.assertTrue(all(len(w) == 999 for w in curriculum.windows.values()))
        for key, value in (("initial_xy", 0.01), ("initial_tilt", 0.35),
                           ("initial_yaw", 0.35), ("initial_z_min", 0.001),
                           ("initial_z_max", 0.025), ("initial_plane_margin", 0.001),
                           ("moment_noise", 0.001),
                           ("stiction_force", 0.0), ("stiction_moment", 0.0),
                           ("wall_friction_force", 0.0), ("action_cost_cap", 1.0),
                           ("xy_outer_cost_weight", 0.0), ("z_outer_cost_weight", 0.0),
                           ("load_cost_cap", 1.0), ("terminate_on_overload", True),
                           ("success_hold_steps", 6),
                           ("position_observation_delay", False), ("inserted_load_cost", False),
                           ("inserted_load_depth_m", .006),
                           ("workspace_xy_radius_m", .04), ("plate_outer_radius_m", 0.),
                           ("wrench_bias_distribution", "per_axis"),
                           ("wrench_hysteresis_fraction", 0.),
                           ("success_opening_required", False),
                           ("target_lowpass", True), ("stiction_force_z", 3.0)):
            changed = InsertionCfg.from_checkpoint({**asdict(cfg), key: value})
            with self.assertLogs(level="WARNING"):
                restore_environment_progress(env, changed, saved, 2)
            self.assertEqual(curriculum.level, 4)
            self.assertTrue(all(not w for w in curriculum.windows.values()))
        del saved["infos"]["environment"]["initial_z_min"]
        restore_environment_progress(env, cfg, saved, 3)
        self.assertTrue(all(len(w) == 999 for w in curriculum.windows.values()))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_biased_nonuniform_ppo_checkpoint_resume(self):
        torch.set_num_threads(1)
        cfg = InsertionCfg(envs_per_shape=4, shape_env_counts=(6, 4, 4, 4, 2),
                           episode_seconds=0.08, force_bias=0.5, moment_bias=0.01,
                           clearance_curriculum=True, noise_curriculum=True,
                           noise_curriculum_mode="success", adaptive_sampling=True,
                           physics_cuda_graph=True, observation_cuda_graph=True)
        config = runner_config(4)
        config["save_interval"] = 1
        config["algorithm"].update(class_name="insertion.ppo:SmoothPPO", smooth_coef=0.05)
        metadata = {"environment": asdict(cfg), "runner": config, "contract": contract(cfg)}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            atomic_json(output / "config.json", metadata)
            runner = ContinuousRunner(InsertionEnv(cfg, "cuda:0"), config, output, metadata)
            runner.env.noise_curriculum.level = 14
            runner.learn(1)
            saved = torch.load(output / "checkpoint.pt", weights_only=True, map_location="cpu")
            self.assertTrue(saved["optimizer_state_dict"]["state"])
            resumed = ContinuousRunner(InsertionEnv(cfg, "cuda:0"), config, output, metadata)
            resume_training(resumed, cfg, 1)
            self.assertEqual(resumed.env.noise_curriculum.level, 14)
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
        from search_prior.train_search import main as search_main
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            args = ["train_search.py", "--gpus", "2", "--mini-batches", "16",
                    "--prepare-only", "--output", str(output), "--envs-per-shape"]
            with (patch("sys.argv", args + ["8"]),
                  self.assertRaisesRegex(ValueError, "24 environments per PPO rank.*num_mini_batches=16")):
                search_main()
            self.assertFalse(output.exists())
            with patch("sys.argv", args + ["16"]):
                search_main()
            config = (output / "config.json").read_bytes()
            with (patch("torch.cuda.device_count", return_value=2), patch("train.registered_worker_pid") as pid,
                  self.assertRaisesRegex(ValueError, "24 environments per PPO rank.*num_mini_batches=16")):
                resize_training(output, 8)
            pid.assert_not_called()
            self.assertEqual(config, (output / "config.json").read_bytes())

    def test_update_cache_released_once_per_simulation_device(self):
        runner = ContinuousRunner.__new__(ContinuousRunner)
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
        env = SimpleNamespace(device="cpu", groups=[], noise_curriculum=None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner = SimpleNamespace(env=env, output=output, alg=Mock(), current_learning_iteration=0)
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
        cfg = InsertionCfg(envs_per_shape=8, episode_seconds=0.08,
                           clearance_curriculum=True, noise_curriculum=True,
                           noise_curriculum_mode="success",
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


if __name__ == "__main__":
    unittest.main()
