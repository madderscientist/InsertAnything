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
