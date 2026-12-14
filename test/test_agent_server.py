"""外部 Agent 的观测、动作重复与终止帧。"""

import base64
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import torch
import viser
from PIL import Image

from agent_test.server import (
    AgentHTTPServer,
    AgentSession,
    agent_config,
    handler_for,
    parse_actions,
)
from agent_test.viewer import AgentViewer
from agent_test.wrist import WristCamera
from insertion.env import InsertionEnv
from insertion.transforms import quat_inv, rotate, tip_pose


class AgentServerTests(unittest.TestCase):
    def check_actor(self, frame: dict, policy: torch.Tensor, wrench_scale: torch.Tensor):
        self.assertEqual(frame["frame"], "tcp")
        fields = (("position_error_m", "xyz"), ("orientation_error_quat", "wxyz"),
                  ("force_n", "xyz"), ("moment_nm", "xyz"))
        for key, axes in fields:
            self.assertEqual(set(frame[key]), set(axes))
        actor = torch.tensor([frame[key][axis] for key, axes in fields for axis in axes], device=policy.device)
        # 换轴与还原物理单位后仍应保留同种子策略的传感误差和位置延迟。
        delta = rotate(quat_inv(actor[3:7]), actor[:3])
        torch.testing.assert_close(torch.cat((delta, actor[3:7])), policy[0, :7], atol=1e-6, rtol=0.)
        torch.testing.assert_close(actor[7:], policy[0, 7:] * wrench_scale[0])

    def check_calibration(self, frame: dict, camera: WristCamera):
        params = frame["camera"]
        g = camera.group
        pos, q, _, _ = g.state()
        tcp = tip_pose(pos, q, g.nominal_offset + g.calibration)
        world_from_tcp = np.eye(4)
        world_from_tcp[:3, :3] = camera.data.body("tool").xmat.reshape(3, 3)
        world_from_tcp[:3, 3] = tcp[0].cpu().numpy()
        pose = world_from_tcp @ np.array(params["T_tcp_from_camera"])
        left, right = camera.renderer.scene.camera
        np.testing.assert_allclose(pose[:3, 3], (left.pos + right.pos) / 2, atol=1e-6)
        np.testing.assert_allclose(pose[:3, 2], left.forward, atol=1e-6)
        np.testing.assert_allclose(pose[:3, 1], -left.up, atol=1e-6)
        # 视锥顶边中点投到第一行像素的上边界。
        pixel = np.array(params["K"]) @ [0., -left.frustum_top, left.frustum_near]
        np.testing.assert_allclose(pixel[:2] / pixel[2], [319.5, -0.5], atol=1e-4)

    def test_bad_actions_are_not_coerced(self):
        for data in (b'{"action":[1]}', b'{"action":[true,0,0,0,0,0]}',
                     b'{"action":[NaN,0,0,0,0,0]}', b'{"action":[1e100,0,0,0,0,0]}',
                     b'{"actions":[]}', b'{"actions":[[0,0,0,0,0,0],[1]]}',
                     b'{"action":[0,0,0,0,0,0],"actions":[[0,0,0,0,0,0]]}'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_actions(data)

    def test_queued_steps_keep_batches_together_and_stop_at_terminal(self):
        session = Mock(spec=AgentSession, reason=None)
        started, resume = Event(), Event()
        executed = []

        def step(action):
            executed.append(action[0])
            if action[0] == 1:
                started.set()
                self.assertTrue(resume.wait(5))
            if action[0] == 4:
                session.reason = "success"
            session.frame = {"x": action[0], "done": session.reason is not None}

        session.step.side_effect = step
        with ThreadPoolExecutor(max_workers=1) as worker, AgentHTTPServer(
                ("127.0.0.1", 0), handler_for(session, worker)) as server:
            def post(body):
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                self.addCleanup(client.close)
                client.request("POST", "/step", json.dumps(body))
                server.handle_request()
                return client

            def receive(client, status=200):
                response = client.getresponse()
                self.assertEqual(response.status, status)
                return json.load(response)

            actions = [[i, 0, 0, 0, 0, 0] for i in range(1, 6)]
            first = post({"actions": actions[:2]})
            try:
                self.assertTrue(started.wait(5))
                second = post({"action": actions[2]})
                self.assertEqual(executed, [1])
            finally:
                resume.set()
            self.assertEqual(receive(second), {"x": 3, "done": False})
            self.assertEqual(receive(first)["frames"], [{"x": 1, "done": False}, {"x": 2, "done": False}])
            self.assertEqual(receive(post({"actions": actions[3:]}))["frames"], [{"x": 4, "done": True}])
            receive(post({"action": actions[4]}), 409)
            self.assertEqual(executed, [1, 2, 3, 4])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_no_camera_keeps_noisy_policy_inputs(self):
        cfg = agent_config("six_spring", "dual", 42)
        ref = InsertionEnv(cfg, "cuda:0")
        session = AgentSession(InsertionEnv(cfg, "cuda:0").groups[0], None, 50)
        session.step([0.] * 6)
        ref.get_observations()
        obs, _, _, _ = ref.step(torch.zeros(1, 6, device=ref.device))
        self.check_actor(session.frame, obs["actor"], obs["wrench_scale"])
        self.assertIsNone(session.frame["camera"])
        self.assertNotIn("rgb_png_base64", session.frame)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_manual_replay_records_intermediate_steps_until_terminal(self):
        cfg = agent_config("six_spring", "dual", 42, episode_seconds=0.12)
        group = InsertionEnv(cfg, "cuda:0").groups[0]
        web = viser.ViserServer(host="127.0.0.1", port=0)
        self.addCleanup(web.stop)
        with tempfile.TemporaryDirectory(dir=".") as directory:
            viewer = AgentViewer(web, group, 10, Path(directory))
            session = AgentSession(group, None, 10, viewer)
            recorder = viewer.recording
            session.step([0.] * 6)
            session.reset()
            self.assertFalse(list(Path(directory).iterdir()))
            recorder.start()
            session.reset()
            with patch.object(recorder, "advance", wraps=recorder.advance) as advance:
                session.step([0.] * 6)
                self.assertEqual(advance.call_count, 5)
                session.step([0.] * 6)
                self.assertEqual(advance.call_count, 6)
            self.assertEqual(session.reason, "timeout")
            self.assertFalse(recorder.enabled)
            self.assertEqual(list(Path(directory).glob("*.html")), [recorder.latest])
            session.reset()
            recorder.start()
            recorder.close()
            self.assertEqual(list(Path(directory).iterdir()), [recorder.latest])

    @unittest.skipUnless(torch.cuda.is_available() and (os.getenv("MUJOCO_GL") or os.getenv("DISPLAY")),
                         "requires CUDA and MuJoCo rendering (set MUJOCO_GL=egl)")
    @torch.inference_mode()
    def test_policy_equivalence_and_terminal_frame(self):
        action = [2., -1., -2., 0., 1., 0.]
        for actuator, hz in (("six_spring", 10), ("piper_x", 50)):
            with self.subTest(actuator=actuator):
                cfg = agent_config(actuator, "dual", 42, episode_seconds=0.12)
                ref = InsertionEnv(cfg, "cuda:0")
                group = InsertionEnv(cfg, "cuda:0").groups[0]
                camera = WristCamera(group)
                with camera.renderer:
                    session = AgentSession(group, camera, hz)
                    initial = session.frame
                    self.assertEqual(set(initial), {"position_error_m", "orientation_error_quat", "force_n", "moment_nm",
                                                    "frame", "decision_hz", "episode_seconds",
                                                    "camera", "rgb_png_base64", "sim_time_s", "done", "reason"})
                    obs = ref.get_observations()
                    self.check_actor(initial, obs["actor"], obs["wrench_scale"])
                    self.check_calibration(initial, camera)
                    image = Image.open(BytesIO(base64.b64decode(initial["rgb_png_base64"])))
                    self.assertEqual((image.mode, image.size), ("RGB", (640, 480)))
                    np.testing.assert_array_equal(np.asarray(image), camera.renderer.render())
                    np.testing.assert_allclose(camera.data.geom_xpos[camera.geom_ids],
                                               group.sim.data.geom_xpos[0].cpu().numpy(), atol=2e-6)

                    command = torch.tensor(action, device=group.device).reshape(2, 3)
                    for _ in range(5):
                        q = ref.groups[0].state()[1].expand(2, 4)
                        obs, _, _, _ = ref.step(rotate(q, command).reshape(1, 6))
                    for _ in range(hz // 10):
                        session.step(action)
                    self.assertEqual(session.frame["sim_time_s"], 0.1)
                    self.assertFalse(session.frame["done"])
                    self.assertNotEqual(initial["rgb_png_base64"], session.frame["rgb_png_base64"])
                    self.check_actor(session.frame, obs["actor"], obs["wrench_scale"])
                    self.check_calibration(session.frame, camera)
                    np.testing.assert_allclose(camera.data.body("tool").xpos, group.state()[0][0].cpu(), atol=1e-6)

                    session.step(action)
                    self.assertEqual(session.frame["sim_time_s"], initial["episode_seconds"])
                    self.assertEqual(session.frame["sim_time_s"], 0.12)
                    self.assertEqual(session.frame["reason"], "timeout")
                    with self.assertRaises(RuntimeError):
                        session.step(action)
                    session.reset()
                    self.assertEqual(session.frame["sim_time_s"], 0.)
                    self.assertFalse(session.frame["done"])
                    self.check_calibration(session.frame, camera)
                    np.testing.assert_allclose(camera.data.geom_xpos[camera.geom_ids],
                                               group.sim.data.geom_xpos[0].cpu().numpy(), atol=2e-6)
