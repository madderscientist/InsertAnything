"""Local spatial writes, height targets and recurrent PPO replay on CPU."""

import copy
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from typing import Any
import unittest

import mujoco
import mujoco_warp as mjwarp
import numpy as np
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
import torch
import warp as wp

from export_policy import export_onnx
from insertion.policy import load_checkpoint
from insertion.env import PlantGroup
from insertion.geometry import build_model, geometry
from insertion.model import GSDE_DISTRIBUTION, SKIP_RNN_MODEL, SkipRNNModel
from insertion.ppo import SmoothPPO
from insertion.spatial_memory import HEIGHT_TARGET, REPLAY, SpatialMemory, SurfaceHeights, local_patch
from insertion.spatial_memory.memory import BLOCK, CELL_M, CELLS, CHANNELS, COARSE, GRID


class SpatialMemoryTests(unittest.TestCase):
    def test_local_writes_outside_grid_masked_supervision_and_partial_reset(self):
        torch.manual_seed(10)
        m = SpatialMemory(5)
        xy = torch.tensor([[0.0002, -0.0011], [0.0238, 0.0238], [0.06, 0.]])
        latent = torch.randn(3, 5)
        cells, _, valid = local_patch(xy)
        m(latent, xy)
        touched = torch.zeros(3, GRID**2, dtype=torch.bool)
        touched.scatter_(1, cells, valid)
        assert m.grid is not None and m.coarse is not None
        self.assertEqual(m.grid.shape, (3, CHANNELS, GRID, GRID))
        self.assertTrue(torch.equal(m.flat_grid.ne(0).any(-1), touched))
        self.assertEqual(touched.sum(1).tolist(), [9, 4, 0])
        predicted, marked = m.decoded_surface(0)
        self.assertTrue(torch.equal(marked.flatten(), touched[0]))
        self.assertFalse(predicted[~marked].any())
        m(latent.unsqueeze(0), xy.unsqueeze(0), (torch.zeros_like(m.flat_grid), torch.zeros_like(m.coarse),
                                                  torch.zeros(1, 3, dtype=torch.bool)))
        target = torch.zeros(1, 3, CELLS)
        target[0, ~valid] = 100
        torch.testing.assert_close(m.height_loss(target)[0], m.height_loss(torch.zeros_like(target))[0])
        original = m.grid.clone()
        m.reset(torch.tensor([False, True, False]))
        torch.testing.assert_close(m.grid[0], original[0])
        self.assertFalse(m.grid[1:].any())
        self.assertFalse(m.coarse[1:].any())

    def test_sparse_replay_matches_dense_recurrence_and_gradients(self):
        torch.manual_seed(17)
        steps, n = 11, 3
        m = SpatialMemory(4)
        ref = copy.deepcopy(m)
        latent = torch.randn(steps, n, 4, requires_grad=True)
        other = latent.detach().clone().requires_grad_()
        xy = torch.randn(steps, n, 2) * 0.001
        xy[4, :, 0] = 0.07
        xy[:, 1, 0] += 0.023
        dones = torch.zeros(steps, n, dtype=torch.bool)
        dones[[1, 4, 5], 0] = True
        dones[6, 2] = True
        grid = torch.randn(n, GRID**2, CHANNELS) * 0.1

        def pooled(h):
            return h.reshape(n, COARSE, BLOCK, COARSE, BLOCK, CHANNELS).sum((2, 4)).reshape(n, COARSE**2, CHANNELS)

        features = m(latent, xy, (grid, pooled(grid), dones))
        grad = torch.randn_like(features)
        (grad * features).sum().backward()
        reference = []
        for step in range(steps):
            if step:
                grid = grid * (~dones[step - 1])[:, None, None]
            cell, offset, valid = local_patch(xy[step])
            evidence = ref.evidence(other[step])[:, None] + ref.offset(offset.clamp(-3, 3))
            gate, candidate = ref.write(torch.nn.functional.elu(evidence)).chunk(2, -1)
            index = cell[..., None].expand(-1, -1, CHANNELS)
            old = grid.gather(1, index)
            written = torch.ones_like(gate[..., :1])
            gate = torch.cat((gate.sigmoid(), written), -1)
            candidate = torch.cat((candidate.tanh(), written), -1)
            new = old + gate * valid[..., None] * (candidate - old)
            grid = grid.scatter(1, index, new)
            read = torch.cat(((new * valid[..., None]).flatten(1), (pooled(grid) / BLOCK).flatten(1),
                              (xy[step] / 0.024).clamp(-2, 2)), -1)
            reference.append(ref.read(read))
        reference = torch.stack(reference)
        (grad * reference).sum().backward()
        torch.testing.assert_close(features, reference, rtol=2e-5, atol=3e-6)
        torch.testing.assert_close(latent.grad, other.grad, rtol=2e-5, atol=3e-6)
        torch.testing.assert_close(m.write.weight.grad, ref.write.weight.grad, rtol=2e-5, atol=3e-6)

    def test_cell_heights_match_mujoco_and_exclude_tool(self):
        for shape in ("triangle", "pentagon", "hexagon", "l", "rectangle", "dual"):
            with self.subTest(shape=shape), wp.ScopedDevice("cpu"):
                geom = geometry(shape, 0.0002, 1., None, 0.06, False, 0.022, True)
                model = build_model(geom)
                # Lower the surrounding board by 1.5 mm and put one rim box at the mouth.
                tool = model.body("tool").id
                rim = model.geom("rim_0").id
                for i in range(model.ngeom):
                    if model.geom_bodyid[i] == model.body("hole").id and not model.geom(i).name.startswith("rim_"):
                        model.geom_pos[i, 2] -= 0.0015
                model.geom_pos[rim] = (0.012, 0, -0.00075)
                model.geom_size[rim] = (0.001, 0.003, 0.00075)
                model.geom_quat[rim] = (1, 0, 0, 0)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                coords = torch.tensor([[-18., -6.35, -3., 0., 3., 6.35, 10., 12., 18.]]) * 0.001
                xy = torch.stack((coords, torch.zeros_like(coords)), dim=-1)
                surface = SurfaceHeights(model, tool, "cpu")
                result = surface.sample(mjwarp.put_model(model), mjwarp.put_data(model, data, nworld=1),
                                        xy, torch.tensor([[-0.0015]]), 0.022)
                expected = []
                axis = np.linspace(-CELL_M / 2, CELL_M / 2, 5)
                for point in xy[0].numpy():
                    top = -0.022
                    for dx in axis:
                        for dy in axis:
                            hit = mujoco.mj_ray(model, data, np.array([point[0] + dx, point[1] + dy, 0.08]),
                                                np.array([0., 0., -1.]), None, True, tool, np.zeros(1, dtype=np.int32))
                            if hit >= 0:
                                top = max(top, 0.08 - hit + 0.0015)
                    expected.append(top)
                torch.testing.assert_close(result[0], torch.tensor(expected).float(), rtol=0., atol=2e-6)
                self.assertAlmostEqual(result[0, 0].item(), 0., places=5)
                self.assertAlmostEqual(result[0, 7].item(), 0.0015, places=5)
                if shape == "dual":
                    for slot in (1, 3, 5):
                        self.assertAlmostEqual(result[0, slot].item(), -0.022, places=5)

    def test_subcell_rim_hole_edge_and_tilted_tile(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <worldbody>
                <geom name="rim" type="box" pos="0.00030 0.0002 0.00075" size="0.00001 0.00003 0.00075"/>
                <geom name="plate" type="box" pos="0.0052 0 -0.0005" size="0.001 0.001 0.0005"/>
                <geom name="tile" type="box" pos="0 0.005 0" euler="0 30 0" size="0.003 0.001 0.0005"/>
                <body name="tool" pos="0 0 0.01"><freejoint/><geom type="sphere" size="0.002"/></body>
              </worldbody>
            </mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        tool = model.body("tool").id
        # Neither the center ray nor any corner ray hits the narrow rim.
        half = CELL_M / 2
        for dx, dy in ((0, 0), (-half, -half), (-half, half), (half, -half), (half, half)):
            hit = mujoco.mj_ray(model, data, np.array([dx, dy, 0.08]), np.array([0., 0., -1.]),
                                None, True, tool, np.zeros(1, dtype=np.int32))
            self.assertLess(hit, 0.)
        with wp.ScopedDevice("cpu"):
            surface = SurfaceHeights(model, tool, "cpu")
            xy = torch.tensor([[[0., 0.], [0.004, 0.], [0.002, 0.], [0., 0.005]]])
            result = surface.sample(mjwarp.put_model(model), mjwarp.put_data(model, data, nworld=1),
                                    xy, torch.zeros(1, 1), 0.025)
        tilted_top = 0.0005 / np.cos(np.pi / 6) + half * np.tan(np.pi / 6)
        torch.testing.assert_close(result, torch.tensor([[0.0015, 0., -0.025, tilted_top]]).float(),
                                   rtol=0., atol=1e-8)

    def test_training_label_projects_observed_cells_into_the_true_hole_frame(self):
        with wp.ScopedDevice("cpu"):
            g: Any = PlantGroup.__new__(PlantGroup)
            g.n, g.device = 2, "cpu"
            g.geometry = geometry("rectangle", 0.0002, 1., None, 0.06, False, 0.025, True)
            model = build_model(g.geometry)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            g.sim = SimpleNamespace(wp_model=mjwarp.put_model(model), wp_data=mjwarp.put_data(model, data, nworld=2))
            g.body_id = model.body("tool").id
            g.surface_heights = SurfaceHeights(model, g.body_id, "cpu")
            g.warp_on_current_stream = nullcontext
            g.rim_height = torch.zeros(2)
            g.nominal_offset = g.offset = g.calibration = torch.zeros(2, 3)
            g.bias = torch.tensor([[0., 0., 0.], [0.018, 0., 0.]])
            g.state = lambda: (torch.zeros(2, 3), torch.tensor([[1., 0., 0., 0.]]).expand(2, 4), None, None)
            # Same public tip location in each map. In the second world the true hole is 18 mm to the left.
            result = g.spatial_height_target(torch.zeros(2, 13))
            torch.testing.assert_close(result[0], torch.full((CELLS,), -0.025))
            torch.testing.assert_close(result[1], torch.zeros(CELLS), rtol=0., atol=2e-6)

    def test_ppo_replay_update_checkpoint_and_label_free_inference(self):
        torch.manual_seed(31)
        n, steps = 4, 6
        groups = {"actor": ["actor"], "critic": ["critic"]}
        actor_cfg: dict[str, Any] = dict(rnn_type="gru", rnn_hidden_dim=16, rnn_num_layers=1, hidden_dims=(16,),
                                         spatial_memory=True, distribution_cfg={"class_name": GSDE_DISTRIBUTION})

        def observations():
            public = torch.randn(n, 13)
            public[:, :2] *= 0.002
            return TensorDict({"actor": public, "critic": torch.randn(n, 19), "free_air": torch.ones(n, 1),
                               "noise_scale": torch.ones(n, 1), "phase": torch.zeros(n, 1, dtype=torch.long),
                               HEIGHT_TARGET: -torch.rand(n, CELLS) * 0.022}, [n])

        obs = observations()
        actor = SkipRNNModel(obs, groups, "actor", 6, **copy.deepcopy(actor_cfg))
        critic = SkipRNNModel(obs, groups, "critic", 1, hidden_dims=(16,), rnn_hidden_dim=12)
        storage = RolloutStorage("rl", n, steps, obs, [6])
        ppo = SmoothPPO(actor, critic, storage, num_learning_epochs=2, num_mini_batches=2, phase_coef=0.1,
                        smooth_coef=0.01, height_coef=0.5)
        for _ in range(2):
            with torch.inference_mode():
                for step in range(steps):
                    ppo.act(obs)
                    obs = observations()
                    ppo.process_env_step(obs, torch.randn(n), torch.tensor([step == 2, False, step == 4, False]), {})
                ppo.compute_returns(obs)
            # Same rollout observations and policy must reproduce each stored action likelihood.
            assert ppo.spatial_start is not None and actor.spatial is not None
            for k, batch in enumerate(storage.recurrent_mini_batch_generator(2, 1)):
                assert batch.observations is not None and batch.actions is not None and batch.old_actions_log_prob is not None
                envs = slice(k * 2, (k + 1) * 2)
                grid, coarse = ppo.spatial_start
                batch.observations.set_non_tensor(REPLAY, (grid[envs], coarse[envs], storage.dones[:, envs, 0].bool()))
                actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
                torch.testing.assert_close(actor.get_output_log_prob(batch.actions), batch.old_actions_log_prob[..., 0],
                                           rtol=1e-5, atol=1e-5)
            before = [p.detach().clone() for p in (actor.spatial.write.weight, actor.spatial.height.weight)]
            metrics = ppo.update()
            self.assertTrue(0 < metrics["height_mae_mm"] < 100)
            self.assertTrue(all(not torch.equal(p, q) for p, q in zip(before, (actor.spatial.write.weight,
                                                                                actor.spatial.height.weight))))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.pt"
            saved = ppo.save()
            saved["infos"] = {"contract": {"version": 1}, "runner": {"actor": {**actor_cfg, "class_name": SKIP_RNN_MODEL}}}
            torch.save(saved, ckpt)
            _, restored = load_checkpoint(ckpt, "cpu")
            only_public = obs.select("actor")
            actor.reset()
            with torch.inference_mode():
                for _ in range(3):
                    torch.testing.assert_close(actor(obs), restored(only_public))
                restored.reset()
                self.assertIsNone(getattr(restored, "spatial").grid)

    def test_onnx_and_jit_export_drop_height_head(self):
        torch.manual_seed(7)
        obs = TensorDict({"actor": torch.zeros(1, 13)}, [1])
        actor_cfg = {
            "hidden_dims": (16,), "rnn_hidden_dim": 12, "rnn_type": "mingru",
            "memory_dims": 13, "spatial_memory": True,
        }
        actor = SkipRNNModel(obs, {"actor": ["actor"]}, "actor", 6, **actor_cfg).eval()
        # Verify JIT export drops height head and matches PyTorch across steps & reset.
        jit_model = torch.jit.script(actor.as_jit().eval())
        self.assertFalse(any("height" in name for name, _ in jit_model.named_parameters()))
        actor.reset()
        jit_model.reset()
        with torch.inference_mode():
            for step in range(12):
                x = torch.randn(1, 13)
                x[:, :2] = torch.tensor([[0.03, -0.028]]) if step == 5 else x[:, :2] * 0.006
                torch.testing.assert_close(actor(TensorDict({"actor": x}, [1])), jit_model(x), rtol=1e-5, atol=1e-5)
                if step == 6:
                    actor.reset()
                    jit_model.reset()

        if not (importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime")):
            return
        import onnx

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.pt"
            out = Path(tmp) / "onnx_out"
            torch.save({
                "iter": 42,
                "actor_state_dict": actor.state_dict(),
                "infos": {
                    "contract": {"version": 1, "actor_dimension": 13},
                    "environment": {"name": "unit_test"},
                    "runner": {"actor": {**actor_cfg, "class_name": SKIP_RNN_MODEL}},
                },
            }, ckpt)
            report = export_onnx(ckpt, out, samples=100)
            self.assertLess(report["action_max_absolute_error"], 1e-5)
            self.assertLess(report["hidden_max_absolute_error"], 1e-5)
            self.assertLess(report["grid_max_absolute_error"], 1e-5)

            onnx_model = onnx.load(str(out / "actor.onnx"))
            initializers = [init.name for init in onnx_model.graph.initializer]
            self.assertFalse(any("height" in name for name in initializers))
            self.assertEqual([i.name for i in onnx_model.graph.input], ["obs", "h_in", "grid_in"])
            self.assertEqual([o.name for o in onnx_model.graph.output], ["actions", "h_out", "grid_out"])

            contract = json.loads((out / "contract.json").read_text())
            self.assertTrue(contract["onnx"]["height_head_pruned"])
            self.assertFalse(contract["spatial_memory"]["height_head_exported"])
            self.assertEqual(contract["onnx"]["inputs"]["grid_in"], [1, 48, 48, 8])
            self.assertEqual(contract["onnx"]["outputs"]["grid_out"], [1, 48, 48, 8])

    def test_normalized_detached_spatial_memory_export_and_decoupled_ppo_controls(self):
        torch.manual_seed(41)
        steps, n = 10, 3
        m = SpatialMemory(4, normalize_read=True, detach_coarse=True)
        ref = copy.deepcopy(m)
        latent = torch.randn(steps, n, 4, requires_grad=True)
        other = latent.detach().clone().requires_grad_()
        xy = torch.randn(steps, n, 2) * 0.001
        dones = torch.zeros(steps, n, dtype=torch.bool)
        dones[4, 1] = True
        grid = torch.randn(n, GRID**2, CHANNELS) * 0.1

        def pooled(h):
            return h.reshape(n, COARSE, BLOCK, COARSE, BLOCK, CHANNELS).sum((2, 4)).reshape(n, COARSE**2, CHANNELS)

        features = m(latent, xy, (grid, pooled(grid), dones))
        grad = torch.randn_like(features)
        (grad * features).sum().backward()

        reference = []
        g = grid.clone()
        for step in range(steps):
            if step:
                g = g * (~dones[step - 1])[:, None, None]
            cell, offset, valid = local_patch(xy[step])
            evidence = ref.evidence(other[step])[:, None] + ref.offset(offset.clamp(-3, 3))
            gate, candidate = ref.write(torch.nn.functional.elu(evidence)).chunk(2, -1)
            index = cell[..., None].expand(-1, -1, CHANNELS)
            old = g.gather(1, index)
            written = torch.ones_like(gate[..., :1])
            gate = torch.cat((gate.sigmoid(), written), -1)
            candidate = torch.cat((candidate.tanh(), written), -1)
            new = old + gate * valid[..., None] * (candidate - old)
            g = g.scatter(1, index, new)
            # detach_coarse=True 仅在粗网格路径截断梯度，局部 3×3 路径保留精确梯度
            read = torch.cat(((new * valid[..., None]).flatten(1),
                              (pooled(g).detach() / (BLOCK * BLOCK)).flatten(1),
                              (xy[step] / 0.024).clamp(-2, 2)), -1)
            reference.append(ref.read(read))
        reference = torch.stack(reference)
        (grad * reference).sum().backward()
        torch.testing.assert_close(features, reference, rtol=2e-5, atol=3e-6)
        torch.testing.assert_close(latent.grad, other.grad, rtol=2e-5, atol=3e-6)
        torch.testing.assert_close(m.write.weight.grad, ref.write.weight.grad, rtol=2e-5, atol=3e-6)

        # 验证 normalize_read=True 的 JIT / ONNX 导出逐位等价
        obs1 = TensorDict({"actor": torch.zeros(1, 13)}, [1])
        actor_cfg = {
            "hidden_dims": (16,), "rnn_hidden_dim": 12, "rnn_type": "mingru",
            "memory_dims": 13, "spatial_memory": True,
            "spatial_normalize": True, "spatial_detach_coarse": True,
            "distribution_cfg": {"class_name": GSDE_DISTRIBUTION, "temporal_mode": "ar1", "gate_mode": "contact"},
        }
        actor = SkipRNNModel(obs1, {"actor": ["actor"]}, "actor", 6, **copy.deepcopy(actor_cfg)).eval()
        jit_model = torch.jit.script(actor.as_jit().eval())
        actor.reset()
        jit_model.reset()
        with torch.inference_mode():
            for step in range(8):
                x = torch.randn(1, 13) * 0.005
                torch.testing.assert_close(actor(TensorDict({"actor": x}, [1])), jit_model(x), rtol=1e-5, atol=1e-5)
                if step == 3:
                    actor.reset()
                    jit_model.reset()
        if importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"):
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "checkpoint.pt"
                out = Path(tmp) / "onnx_norm"
                torch.save({
                    "iter": 9, "actor_state_dict": actor.state_dict(),
                    "infos": {
                        "contract": {"version": 1, "actor_dimension": 13},
                        "environment": {"name": "unit_test"},
                        "runner": {"actor": {**actor_cfg, "class_name": SKIP_RNN_MODEL}},
                    },
                }, ckpt)
                report = export_onnx(ckpt, out, samples=100)
                self.assertLess(report["action_max_absolute_error"], 1e-5)
                self.assertLess(report["grid_max_absolute_error"], 1e-5)

        # 验证 SmoothPPO 下 spatial_lr_scale、独立梯度限幅、及跨参数分组 save/load 动量逐张量对齐
        n_env, rollout_steps = 4, 6
        groups = {"actor": ["actor"], "critic": ["critic"]}
        def make_obs():
            p = torch.randn(n_env, 13) * 0.003
            return TensorDict({"actor": p, "critic": torch.randn(n_env, 19), "free_air": torch.ones(n_env, 1),
                               "noise_scale": torch.ones(n_env, 1), "phase": torch.zeros(n_env, 1, dtype=torch.long),
                               HEIGHT_TARGET: -torch.rand(n_env, CELLS) * 0.02}, [n_env])
        sample = make_obs()
        actor_tr = SkipRNNModel(sample, groups, "actor", 6, **copy.deepcopy(actor_cfg))
        critic_tr = SkipRNNModel(sample, groups, "critic", 1, hidden_dims=(16,), rnn_hidden_dim=12)
        storage = RolloutStorage("rl", n_env, rollout_steps, sample, [6])
        ppo = SmoothPPO(actor_tr, critic_tr, storage, num_learning_epochs=2, num_mini_batches=2,
                        learning_rate=1e-4, phase_coef=0.1, smooth_coef=0.01, height_coef=0.15,
                        target_std=0.2, std_lr_scale=0.8, spatial_lr_scale=0.25, spatial_max_grad_norm=0.5)
        self.assertEqual([round(g["lr"] / 1e-4, 4) for g in ppo.optimizer.param_groups[:4]], [1.0, 0.8, 0.25, 1.0])
        with torch.inference_mode():
            for _ in range(rollout_steps):
                ppo.act(sample)
                sample = make_obs()
                ppo.process_env_step(sample, torch.randn(n_env), torch.zeros(n_env, dtype=torch.uint8), {})
            ppo.compute_returns(sample)
        metrics = ppo.update()
        self.assertIn("actor_grad_norm", metrics)
        self.assertIn("spatial_grad_norm", metrics)
        self.assertGreater(metrics["actor_grad_norm"], 0.0)
        self.assertGreater(metrics["spatial_grad_norm"], 0.0)

        # 验证分模块裁剪隔离：spatial 梯度极大时完全不挤压主干梯度
        for p in ppo.actor_main_params:
            p.grad = torch.full_like(p, 1e-4)
        for p in ppo.spatial_params:
            p.grad = torch.full_like(p, 10.0)
        main_before = [p.grad.clone() for p in ppo.actor_main_params if p.grad is not None]
        torch.nn.utils.clip_grad_norm_(ppo.actor_main_params, ppo.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(ppo.spatial_params, ppo.spatial_max_grad_norm)
        for p, before in zip(ppo.actor_main_params, main_before, strict=True):
            assert p.grad is not None
            torch.testing.assert_close(p.grad, before)
        spatial_after_norm = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(p.grad) for p in ppo.spatial_params if p.grad is not None]))
        self.assertAlmostEqual(float(spatial_after_norm), 0.5, places=5)

        # 3 组 -> 1 组 -> 2 组 (spatial only) 跨分组加载，校验 Adam exp_avg 按原参数逐张量一致
        saved3 = ppo.save()
        orig_exp_avg = {}
        for p in actor_tr.parameters():
            orig_exp_avg[id(p)] = ppo.optimizer.state[p]["exp_avg"].clone()
        for scales in ((1.0, 1.0), (1.0, 0.25), (0.8, 0.25)):
            a2 = SkipRNNModel(sample, groups, "actor", 6, **copy.deepcopy(actor_cfg))
            c2 = SkipRNNModel(sample, groups, "critic", 1, hidden_dims=(16,), rnn_hidden_dim=12)
            p2 = SmoothPPO(a2, c2, RolloutStorage("rl", n_env, rollout_steps, sample, [6]),
                           learning_rate=1e-4, phase_coef=0.1, height_coef=0.15,
                           target_std=0.2, std_lr_scale=scales[0], spatial_lr_scale=scales[1])
            p2.load(copy.deepcopy(saved3), None, True)
            for p_orig, p_new in zip(actor_tr.parameters(), a2.parameters(), strict=True):
                torch.testing.assert_close(p2.optimizer.state[p_new]["exp_avg"], orig_exp_avg[id(p_orig)])

        # P1-1: detach_memory=True 严格切断空间写入与 height_loss 对上游 RNN latent 的反向传播
        m_iso = SpatialMemory(4, normalize_read=True, detach_coarse=True, detach_memory=True)
        lat_iso = torch.randn(steps, n, 4, requires_grad=True)
        feat_iso = m_iso(lat_iso, xy, (grid, pooled(grid), dones))
        h_iso, _ = m_iso.height_loss(torch.zeros(steps, n, CELLS))
        (feat_iso.sum() + h_iso).backward()
        self.assertIsNone(lat_iso.grad)
        assert m_iso.evidence.weight.grad is not None and m_iso.write.weight.grad is not None
        self.assertGreater(float(m_iso.evidence.weight.grad.abs().max()), 1e-6)
        self.assertGreater(float(m_iso.write.weight.grad.abs().max()), 1e-6)

        # P1-3 & P1-4: load_cfg={"optimizer": False} 跳过优化器重排，且越界 LR 自动钳位到 [actor_min_lr, actor_max_lr]
        a3 = SkipRNNModel(sample, groups, "actor", 6, **copy.deepcopy(actor_cfg))
        c3 = SkipRNNModel(sample, groups, "critic", 1, hidden_dims=(16,), rnn_hidden_dim=12)
        p3 = SmoothPPO(a3, c3, RolloutStorage("rl", n_env, rollout_steps, sample, [6]),
                       learning_rate=1e-4, actor_min_lr=1e-5, actor_max_lr=1e-3,
                       phase_coef=0.1, height_coef=0.0, target_std=0.2, std_lr_scale=0.8, spatial_lr_scale=0.25)
        bad_opt_ckpt = copy.deepcopy(saved3)
        bad_opt_ckpt["optimizer_state_dict"]["param_groups"] = [{"params": [0], "lr": 1e-4}]
        p3.load(bad_opt_ckpt, {"actor": True, "critic": True, "optimizer": False}, True)
        self.assertEqual(len(p3.optimizer.state), 0)
        # 省略 optimizer 键同样跳过优化器加载与重排
        p3.load(bad_opt_ckpt, {"actor": True, "critic": True}, True)
        self.assertEqual(len(p3.optimizer.state), 0)

        oob_ckpt = copy.deepcopy(saved3)
        oob_ckpt["optimizer_state_dict"]["param_groups"][0]["lr"] = 2e-6
        p3.load(oob_ckpt, None, True)
        self.assertAlmostEqual(p3.learning_rate, 1e-5)
        self.assertAlmostEqual(p3.optimizer.param_groups[0]["lr"], 1e-5)
        self.assertAlmostEqual(p3.optimizer.param_groups[2]["lr"], 2.5e-6)

        # P1-5 & P2-2: height_coef=0 时 height.weight.grad 保持 None，即便已有非零 Adam 动量也严格不漂移；
        # 且无 HEIGHT_TARGET 时不返回虚假的 height=0 / height_mae_mm=0 指标；reset() 清除缓存
        assert a3.spatial is not None
        h_before = a3.spatial.height.weight.detach().clone()
        self.assertIn(a3.spatial.height.weight, p3.optimizer.state)
        with torch.inference_mode():
            for _ in range(rollout_steps):
                p3.act(sample)
                sample = make_obs()
                p3.process_env_step(sample, torch.randn(n_env), torch.zeros(n_env, dtype=torch.uint8), {})
            p3.compute_returns(sample)
        p3.update()
        self.assertIsNone(a3.spatial.height.weight.grad)
        torch.testing.assert_close(a3.spatial.height.weight, h_before)
        a3.spatial.reset()
        self.assertIsNone(a3.spatial.patch_prediction)
        self.assertIsNone(a3.spatial.patch_valid)

        no_label_obs = sample.exclude(HEIGHT_TARGET)
        a4 = SkipRNNModel(no_label_obs, groups, "actor", 6, **copy.deepcopy(actor_cfg))
        c4 = SkipRNNModel(no_label_obs, groups, "critic", 1, hidden_dims=(16,), rnn_hidden_dim=12)
        p4 = SmoothPPO(a4, c4, RolloutStorage("rl", n_env, rollout_steps, no_label_obs, [6]),
                       num_learning_epochs=1, num_mini_batches=2, height_coef=0.0, phase_coef=0.0)
        with torch.inference_mode():
            for _ in range(rollout_steps):
                p4.act(no_label_obs)
                p4.process_env_step(no_label_obs, torch.randn(n_env), torch.zeros(n_env, dtype=torch.uint8), {})
            p4.compute_returns(no_label_obs)
        m4 = p4.update()
        self.assertNotIn("height", m4)
        self.assertNotIn("height_mae_mm", m4)

        # Round-2 P1-1: 多卡稀疏计数 (world_size=4, global N=1) 不得对 divisor 二次截断
        m_sp = SpatialMemory(4, normalize_read=True, detach_coarse=True, detach_memory=True)
        m_sp.patch_prediction = torch.tensor([[1.0, 0.0]], requires_grad=True)
        m_sp.patch_valid = torch.tensor([[True, False]])
        # divisor = global_N / W = 1 / 4 = 0.25，经 4 卡平均梯度后有效系数须为 (1/0.25)/4 == 1.0
        loss_sp, mae_sp = m_sp.height_loss(torch.zeros(1, 2), None, torch.tensor(0.25))
        loss_sp.backward()
        assert m_sp.patch_prediction.grad is not None
        # Smooth L1 beta=0.1 在 error=1.0 处导数为 1.0，未截断时本卡梯度 4.0，4 卡平均后严格为 1.0
        self.assertAlmostEqual(float(m_sp.patch_prediction.grad[0, 0]) / 4.0, 1.0, places=5)
        self.assertAlmostEqual(float(mae_sp) / 4.0, 10.0, places=4)

        # Round-2 P1-2: 真正走 SmoothPPO.update() 的多卡 gpu_totals 归约路径（模拟 rank0 + rank1 聚合）
        from unittest.mock import patch
        p4.learning_rate = 1e-5
        p4.apply_adaptive_rate()
        p4.is_multi_gpu = True
        p4.gpu_world_size = 2
        p4.gpu_global_rank = 0
        reduced_totals = []
        reduced_ar1 = []
        def fake_all_reduce(tensor, op=None):
            del op
            if tensor.ndim == 1 and tensor.dtype == torch.float64 and tensor.numel() == 10:
                # gpu_totals (8 基础 + actor_grad_norm + spatial_grad_norm): 模拟 rank1 = 3*rank0 -> 均值 2*rank0
                reduced_totals.append(tensor.clone())
                tensor.mul_(4.0)
            elif tensor.ndim == 1 and tensor.dtype == torch.float64 and tensor.numel() == 17:
                reduced_ar1.append(tensor.clone())
                tensor.mul_(2.0)
            elif tensor.ndim == 0 and tensor.dtype != torch.int32:
                tensor.mul_(2.0)
        def fake_broadcast(tensor, src=0):
            del tensor, src
        with torch.inference_mode():
            for _ in range(rollout_steps):
                p4.act(no_label_obs)
                p4.process_env_step(no_label_obs, torch.randn(n_env), torch.zeros(n_env, dtype=torch.uint8), {})
            p4.compute_returns(no_label_obs)
        with (patch.object(p4, "reduce_parameters"),
              patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
              patch("torch.distributed.broadcast", side_effect=fake_broadcast)):
            m4_ddp = p4.update()
        self.assertEqual(len(reduced_totals), 1)
        self.assertEqual(len(reduced_ar1), 1)
        self.assertAlmostEqual(m4_ddp["update_frac"], 1.0)
        self.assertGreater(m4_ddp["value"], 0.0)
        # 未归约时 value = reduced_totals[0][0] / 2；经 all_reduce(*4)/2 归约后严格为 2 倍（即 reduced_totals[0][0]）
        self.assertAlmostEqual(m4_ddp["value"], float(reduced_totals[0][0]), places=5)
        p4.is_multi_gpu = False
        p4.gpu_world_size = 1

        # Round-2 P1-4: steps=1 循环更新显式报错
        st1 = RolloutStorage("rl", n_env, 1, no_label_obs, [6])
        p_step1 = SmoothPPO(a4, c4, st1, num_learning_epochs=1, num_mini_batches=2, height_coef=0.0)
        with self.assertRaisesRegex(ValueError, "num_steps_per_env >= 2"):
            next(p_step1._recurrent_mini_batches())

        # P1-2 & Round-2 P1-3: 已有目录续训传入冲突参数必须抛 ValueError，CLI 缩写必须被 allow_abbrev=False 拒绝
        from search_prior.train_search import main as search_main
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "spatial_conflict"
            with patch("sys.argv", ["train_search.py", "--gpus", "2", "--envs-per-shape", "32",
                                    "--mini-batches", "16", "--spatial-memory", "--height-coef", "0.15",
                                    "--prepare-only", "--output", str(out_dir)]):
                search_main()
            for bad_args, regex in (
                (["--spatial-lr-scale", "0.5"], "spatial_lr_scale"),
                (["--spatial-max-grad-norm=1.0"], "spatial_max_grad_norm"),
                (["--height-coef", "0.5"], "height_coef"),
                (["--actor-max-lr", "0.01"], "actor_max_lr"),
            ):
                with (patch("sys.argv", ["train_search.py", "--prepare-only", "--output", str(out_dir), *bad_args]),
                      self.assertRaisesRegex(ValueError, regex)):
                    search_main()
            # 传入与生效默认值一致的 --gsde-max-rho 不应误报冲突
            with patch("sys.argv", ["train_search.py", "--prepare-only", "--output", str(out_dir),
                                    "--gsde-max-rho", str(24.0 / 26.0)]):
                search_main()
            # CLI 缩写禁止绕过冲突校验（argparse allow_abbrev=False 抛出 SystemExit）
            with (patch("sys.argv", ["train_search.py", "--prepare-only", "--output", str(out_dir), "--spatial-lr=0.5"]),
                  self.assertRaises(SystemExit)):
                search_main()

    def test_v21_masked_mean_global_credit_memory_grad_scale_and_export(self):
        from unittest.mock import patch
        from search_prior.train_search import main as search_main

        torch.manual_seed(73)
        # 1) 验证 _pool_coarse(masked_mean) 的前向满幅度与反向恒等 1/64 导数（消除 n=1 处 64x 放大）
        m = SpatialMemory(6, normalize_read=True, coarse_pooling="masked_mean",
                          coarse_grad_scale=1.0, memory_grad_scale=0.1)
        s_leaf = torch.zeros(1, COARSE**2, CHANNELS, requires_grad=True)
        with torch.no_grad():
            # 块 0: n=1; 块 1: n=9; 块 2: n=0 (空块)
            s_leaf[0, 0, :7] = 0.5
            s_leaf[0, 0, 7] = 1.0
            s_leaf[0, 1, :7] = 4.5
            s_leaf[0, 1, 7] = 9.0
        pooled_feat = m._pool_coarse(s_leaf, training_replay=True)
        # 前向：块 0 和块 1 内容均值均为 0.5（满幅度，不随 n 衰减）；覆盖通道分别为 1/64 与 9/64；空块全 0
        torch.testing.assert_close(pooled_feat[0, 0, :7], torch.full((7,), 0.5))
        torch.testing.assert_close(pooled_feat[0, 1, :7], torch.full((7,), 0.5))
        torch.testing.assert_close(pooled_feat[0, 2], torch.zeros(CHANNELS))
        self.assertAlmostEqual(float(pooled_feat[0, 0, 7]), 1.0 / 64.0, places=6)
        self.assertAlmostEqual(float(pooled_feat[0, 1, 7]), 9.0 / 64.0, places=6)
        # 反向：对 S_{b,0:7} 的导数在 n=1 与 n=9 处严格同为 1/64，空块 n=0 处严格为 0
        pooled_feat.sum().backward()
        assert s_leaf.grad is not None
        torch.testing.assert_close(s_leaf.grad[0, 0, :7], torch.full((7,), 1.0 / 64.0))
        torch.testing.assert_close(s_leaf.grad[0, 1, :7], torch.full((7,), 1.0 / 64.0))
        torch.testing.assert_close(s_leaf.grad[0, 2, :7], torch.zeros(7))

        # 2) 验证离开 A 区走到远处 B 区后，末步全局读出能把真实非零端到端梯度传回第 0 步 A 区写入
        steps, n = 8, 2
        m_full = SpatialMemory(6, normalize_read=True, coarse_pooling="masked_mean",
                               coarse_grad_scale=1.0, memory_grad_scale=1.0)
        m_scaled = copy.deepcopy(m_full)
        m_scaled.memory_grad_scale = 0.1
        lat_full = torch.randn(steps, n, 6, requires_grad=True)
        lat_scaled = lat_full.detach().clone().requires_grad_(True)
        xy = torch.zeros(steps, n, 2)
        xy[0] = torch.tensor([[-0.015, -0.015], [-0.015, -0.015]])  # t=0 在左下 A 区写入
        xy[1:] = torch.tensor([[0.015, 0.015], [0.015, 0.015]])     # t>=1 移到右上 B 区（与 A 区零局部重叠）
        dones = torch.zeros(steps, n, dtype=torch.bool)
        g0 = torch.zeros(n, GRID**2, CHANNELS)
        c0 = torch.zeros(n, COARSE**2, CHANNELS)
        out_full = m_full(lat_full, xy, (g0, c0, dones))
        out_scaled = m_scaled(lat_scaled, xy, (g0, c0, dones))
        # 前向逐位一致
        torch.testing.assert_close(out_scaled, out_full)
        # 仅对末步 B 区读出反传：t=0 的 A 区 latent 必须收到来自全局粗块的非零梯度，且 m_scaled 精确为 0.1x
        probe_grad = torch.randn_like(out_full[-1])
        (out_full[-1] * probe_grad).sum().backward()
        (out_scaled[-1] * probe_grad).sum().backward()
        assert lat_full.grad is not None and lat_scaled.grad is not None
        self.assertGreater(float(lat_full.grad[0].abs().max()), 1e-5)
        torch.testing.assert_close(lat_scaled.grad, 0.1 * lat_full.grad, atol=1e-6, rtol=1e-5)
        assert m_full.evidence.weight.grad is not None and m_scaled.evidence.weight.grad is not None
        torch.testing.assert_close(m_scaled.evidence.weight.grad, m_full.evidence.weight.grad, atol=1e-6, rtol=1e-5)

        # 3) 验证 v2.1 masked_mean 的 JIT 与 ONNX 导出数值等价
        obs1 = TensorDict({"actor": torch.zeros(1, 13)}, [1])
        actor_cfg = {
            "hidden_dims": (16,), "rnn_hidden_dim": 12, "rnn_type": "mingru",
            "memory_dims": 13, "spatial_memory": True, "spatial_normalize": True,
            "spatial_coarse_pooling": "masked_mean",
            "spatial_coarse_grad_scale": 1.0, "spatial_memory_grad_scale": 0.1,
            "distribution_cfg": {"class_name": GSDE_DISTRIBUTION, "temporal_mode": "ar1", "gate_mode": "contact"},
        }
        actor = SkipRNNModel(obs1, {"actor": ["actor"]}, "actor", 6, **copy.deepcopy(actor_cfg)).eval()
        jit_model = torch.jit.script(actor.as_jit().eval())
        actor.reset()
        jit_model.reset()
        with torch.inference_mode():
            for step in range(14):
                x = torch.randn(1, 13) * 0.006
                torch.testing.assert_close(actor(TensorDict({"actor": x}, [1])), jit_model(x), rtol=1e-5, atol=1e-5)
                if step == 6:
                    actor.reset()
                    jit_model.reset()
        if importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"):
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "checkpoint.pt"
                out = Path(tmp) / "onnx_v21"
                torch.save({
                    "iter": 11, "actor_state_dict": actor.state_dict(),
                    "infos": {
                        "contract": {"version": 1, "actor_dimension": 13},
                        "environment": {"name": "unit_test"},
                        "runner": {"actor": {**actor_cfg, "class_name": SKIP_RNN_MODEL}},
                    },
                }, ckpt)
                report = export_onnx(ckpt, out, samples=100)
                self.assertLess(report["action_max_absolute_error"], 1e-5)
                self.assertLess(report["grid_max_absolute_error"], 1e-5)

        # 4) 验证 train_search 默认生成 v2.1 配置且续训校验拦截冲突的 pooling / grad_scale
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "v21_cfg"
            with patch("sys.argv", ["train_search.py", "--gpus", "2", "--envs-per-shape", "32",
                                    "--mini-batches", "16", "--spatial-memory", "--height-coef", "0.15",
                                    "--prepare-only", "--output", str(out_dir)]):
                search_main()
            saved_actor = json.loads((out_dir / "config.json").read_text())["runner"]["actor"]
            self.assertEqual(saved_actor["spatial_coarse_pooling"], "masked_mean")
            self.assertAlmostEqual(saved_actor["spatial_coarse_grad_scale"], 1.0)
            self.assertAlmostEqual(saved_actor["spatial_memory_grad_scale"], 0.1)
            for bad_args, regex in (
                (["--spatial-coarse-pooling", "sum"], "spatial_coarse_pooling"),
                (["--spatial-coarse-grad-scale", "0.0"], "spatial_coarse_grad_scale"),
                (["--spatial-memory-grad-scale", "0.25"], "spatial_memory_grad_scale"),
            ):
                with (patch("sys.argv", ["train_search.py", "--prepare-only", "--output", str(out_dir), *bad_args]),
                      self.assertRaisesRegex(ValueError, regex)):
                    search_main()
