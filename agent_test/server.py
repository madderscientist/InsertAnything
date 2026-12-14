"""供外部 Agent 使用的单回合插孔仿真 HTTP 服务。只在收到动作时推进仿真。"""

import argparse
import base64
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import viser

from actuators import ACTUATORS
from insertion.config import InsertionCfg
from insertion.env import InsertionEnv, PlantGroup
from insertion.evaluation import REASONS
from insertion.transforms import rotate
from search_prior.train_search import SEARCH_SHAPES, search_config

from .viewer import AgentViewer
from .wrist import WristCamera, encode_png

POLICY_HZ = round(1 / (InsertionCfg.physics_dt * InsertionCfg.decimation))
AGENT_RATES = tuple(hz for hz in range(1, POLICY_HZ + 1) if POLICY_HZ % hz == 0)
DEFAULT_EPISODE_SECONDS = 16.0
MAX_REQUEST_BYTES = 64 * 1024


def agent_config(actuator: str, shape: str, seed: int,
                 episode_seconds: float = DEFAULT_EPISODE_SECONDS) -> InsertionCfg:
    cfg = search_config(argparse.Namespace(
        actuator=actuator, pure_piper_plant=True, envs_per_shape=1,
        rim_probability=0., episode_seconds=episode_seconds))
    return replace(cfg, shapes=(shape,), seed=seed, training=False, adaptive_sampling=False,
                   hard_state_reset_probability=0., clearance_curriculum=False,
                   noise_curriculum=False, noise_curriculum_mode="steps")


class AgentSession:
    def __init__(self, group: PlantGroup, camera: WristCamera | None, hz: int,
                 viewer: AgentViewer | None = None):
        if hz not in AGENT_RATES:
            raise ValueError(f"hz must be one of {AGENT_RATES}")
        self.group, self.camera, self.viewer = group, camera, viewer
        self.hz = hz
        self.repeat = POLICY_HZ // hz
        self.start_episode()

    def start_episode(self) -> None:
        self.reason: str | None = None
        self.capture(self.group.observations()[0], new_episode=True)

    def reset(self) -> dict:
        self.group.reset(self.group.everyone)
        self.start_episode()
        return self.frame

    def capture(self, actor: torch.Tensor | None = None, *, new_episode: bool = False) -> None:
        seconds = int(self.group.length[0]) / POLICY_HZ
        rgb = self.camera.render(new_episode=new_episode) if self.camera is not None else None
        if self.viewer is not None:
            self.viewer.update(seconds, self.reason, new_episode, rgb)
        if actor is None:
            return  # 中间录像帧不编码 HTTP 响应，也不覆盖上次决策帧。

        # 相对四元数已经是 TCP ← 孔系，力旋量也已在标定尖端系。位置只用可观测姿态换轴。
        position, orientation, force, moment = actor.split((3, 4, 3, 3), dim=-1)
        local_error = rotate(orientation, position)
        # 只撤销归一化，保留策略传感器的滤波、偏置、死区和本次采样噪声。
        cfg = self.group.cfg
        if cfg.wrench_reference_force_min_n is not None:
            reference = self.group.reference_force[:, None]
            force = force * reference
            moment = moment * (reference * (cfg.max_moment / cfg.max_force))
        values = torch.cat((local_error, orientation, force, moment), dim=-1)[0].tolist()
        self.frame = {
            "position_error_m": dict(zip("xyz", values[:3], strict=True)),
            "orientation_error_quat": dict(zip("wxyz", values[3:7], strict=True)),
            "force_n": dict(zip("xyz", values[7:10], strict=True)),
            "moment_nm": dict(zip("xyz", values[10:], strict=True)),
            "frame": "tcp",
            "decision_hz": self.hz,
            "episode_seconds": cfg.episode_seconds,
            "camera": self.camera.parameters if self.camera is not None else None,
            "sim_time_s": seconds,
            "done": self.reason is not None, "reason": self.reason,
        }
        self.png = encode_png(rgb) if rgb is not None else None
        if self.png is not None:
            self.frame["rgb_png_base64"] = base64.b64encode(self.png).decode("ascii")

    def step(self, action: list[float]) -> None:
        if self.reason is not None:
            raise RuntimeError("episode finished; POST /reset first")
        command = torch.tensor(action, device=self.group.device, dtype=torch.float32).reshape(2, 3)
        # 不用向量环境的自动重置：Agent 应看到终止步而非下一回合的首帧。
        for index in range(1, self.repeat + 1):
            # 每步用当前 TCP 姿态同时换轴平移和旋转向量。
            q = self.group.state()[1]
            _, done, info = self.group.step(rotate(q, command).reshape(1, 6))
            # 每个策略步都更新延迟观测历史和传感器随机序列。
            actor, _ = self.group.observations()
            if bool(done[0]):
                self.reason = REASONS[int(info["reason"][0])]
            if self.reason is not None or index == self.repeat:
                self.capture(actor)
                return
            if self.viewer is not None and self.viewer.recording.enabled:
                self.capture()


def parse_actions(data: bytes) -> tuple[list[list[float]], bool]:
    body = json.loads(data)
    if not isinstance(body, dict) or ("action" in body) == ("actions" in body):
        raise ValueError("expected exactly one of 'action' or 'actions'")
    batch = "actions" in body
    actions = body["actions"] if batch else [body["action"]]
    if not isinstance(actions, list) or not actions:
        raise ValueError("expected a non-empty list in 'actions'")
    limit = torch.finfo(torch.float32).max
    for i, action in enumerate(actions):
        if (not isinstance(action, list) or len(action) != 6
                or not all(type(x) in (int, float) and abs(x) <= limit for x in action)):
            field = f"actions[{i}]" if batch else "action"
            raise ValueError(f"expected six finite float32 numbers in '{field}'")
    return actions, batch


class AgentHTTPServer(ThreadingHTTPServer):
    request_queue_size = socket.SOMAXCONN
    daemon_threads = False


def handler_for(session: AgentSession, worker: ThreadPoolExecutor) -> type[BaseHTTPRequestHandler]:
    def run_steps(actions: list[list[float]], batch: bool) -> tuple[int, dict]:
        if session.reason is not None:
            return 409, {"error": "episode finished; POST /reset first"}
        frames = []
        try:
            for action in actions:
                session.step(action)
                frames.append(session.frame)
                if session.reason is not None:
                    break
        except FloatingPointError as exc:
            if session.viewer is not None:
                session.viewer.recording.close()
            session.reason = "simulation_failure"
            session.frame = {"done": True, "reason": session.reason, "error": str(exc)}
            return 500, {**session.frame, "frames": frames} if batch else session.frame
        return 200, {"frames": frames} if batch else frames[0]

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def send_body(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, body: dict) -> None:
            self.send_body(status, "application/json", json.dumps(body, allow_nan=False).encode())

        def do_GET(self) -> None:
            if self.path not in ("/observe", "/rgb.png"):
                self.send_json(404, {"error": "expected /observe or /rgb.png"})
                return
            frame, png = worker.submit(lambda: (session.frame, session.png)).result()
            if self.path == "/observe":
                self.send_json(200, frame)
            elif png is None:
                self.send_json(404, {"error": "wrist camera disabled"})
            elif frame["reason"] == "simulation_failure":
                self.send_json(500, frame)
            else:
                self.send_body(200, "image/png", png)

        def do_POST(self) -> None:
            if self.path == "/reset":
                self.send_json(200, worker.submit(session.reset).result())
            elif self.path == "/step":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= MAX_REQUEST_BYTES:
                        raise ValueError(f"expected a JSON body of 1 to {MAX_REQUEST_BYTES} bytes")
                    actions, batch = parse_actions(self.rfile.read(size))
                except (ValueError, RecursionError) as exc:
                    self.send_json(400, {"error": str(exc)})
                    return
                self.send_json(*worker.submit(run_steps, actions, batch).result())
            else:
                self.send_json(404, {"error": "expected /step or /reset"})

    return Handler


def open_session(args: argparse.Namespace, stack: ExitStack) -> AgentSession:
    torch.set_num_threads(1)
    cfg = agent_config(args.actuator, args.shape, args.seed, args.episode_seconds)
    group = InsertionEnv(cfg, args.device).groups[0]
    stack.enter_context(torch.inference_mode())
    camera = WristCamera(group) if args.camera else None
    if camera is not None:
        stack.enter_context(camera.renderer)
    viewer = None
    if args.viser:
        web = viser.ViserServer(host="127.0.0.1", port=args.viser_port, label="Agent insertion")
        stack.callback(web.stop)
        viewer = AgentViewer(web, group, args.hz, args.record_dir)
        stack.callback(viewer.recording.close)
        print(f"Viser: http://127.0.0.1:{web.get_port()}", flush=True)
    return AgentSession(group, camera, args.hz, viewer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actuator", choices=ACTUATORS, default="six_spring")
    parser.add_argument("--hz", type=int, choices=AGENT_RATES, default=10)
    parser.add_argument("--episode-seconds", type=float, default=DEFAULT_EPISODE_SECONDS)
    parser.add_argument("--shape", choices=SEARCH_SHAPES, default="dual")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--camera", action=argparse.BooleanOptionalAction, default=True,
                        help="send wrist RGB and calibration to the agent")
    parser.add_argument("--viser", action=argparse.BooleanOptionalAction, default=True,
                        help="serve a separate read-only 3D viewer")
    parser.add_argument("--viser-port", type=int, default=8081)
    parser.add_argument("--record-dir", type=Path, default=Path("runs/agent_recordings"),
                        help="output directory for manually started Viser recordings")
    args = parser.parse_args()
    if args.viser and args.port == args.viser_port:
        parser.error("--port and --viser-port must differ")
    # HTTP 并行收发，整段动作只入队一次；仿真和 EGL 上下文始终由同一线程管理。
    with ThreadPoolExecutor(max_workers=1) as worker:
        stack = ExitStack()
        try:
            session = worker.submit(open_session, args, stack).result()
            with AgentHTTPServer(("127.0.0.1", args.port), handler_for(session, worker)) as server:
                print(f"http://127.0.0.1:{server.server_port} | {args.actuator} {args.shape} {args.hz} Hz", flush=True)
                server.serve_forever()
        finally:
            worker.submit(stack.close).result()


if __name__ == "__main__":
    main()
