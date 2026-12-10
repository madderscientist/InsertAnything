"""实时交互仿真骨架：viser 服务、运行控制与按策略步节拍推进的主循环；任务只提供新回合、单步与状态刷新"""

import argparse
import threading
import time
from collections.abc import Callable

import torch
import viser

Vec3 = tuple[float, float, float]


class LiveSession:
    """运行控制放在 controls 文件夹（任务可用 with session.controls 追加控件），状态文本写 status.content"""

    def __init__(self, args: argparse.Namespace, label: str, camera: tuple[Vec3, Vec3], step_seconds: float = 0.02):
        self.server = viser.ViserServer(host=args.host, port=args.port, label=label)
        self.frames, self.step_seconds = args.frames, step_seconds
        position, look_at = camera

        @self.server.on_client_connect
        def configure_camera(client: viser.ClientHandle) -> None:
            client.camera.position = position
            client.camera.look_at = look_at
            client.camera.up_direction = (0., 0., 1.)

        gui = self.server.gui
        self.status = gui.add_markdown("正在构建 GPU 仿真环境...")
        with gui.add_folder("0. 运行控制", expand_by_default=True) as self.controls:
            run = gui.add_button("▶ 开始 / 继续", color="green")
            pause = gui.add_button("⏸ 暂停")
            step = gui.add_button("⏭ 单步（暂停时）")
            new = gui.add_button("🔄 新回合（按下方设置重新采样）")
            self.speed = gui.add_slider("播放速度倍率", min=0.05, max=2.0, step=0.05, initial_value=1.0)
            self.auto = gui.add_checkbox("回合结束后自动开新回合", initial_value=False)
        self.lock = threading.Lock()
        # 限定帧数即无头运行，无人点播放
        self.state = {"mode": "running" if args.frames else "paused", "new": False, "step": False}
        self.reason = ""
        new.on_click(lambda _: self.request("new"))
        step.on_click(lambda _: self.request("step"))

        @run.on_click
        def _(_) -> None:
            with self.lock:
                if self.state["mode"] == "finished":
                    self.state["new"] = True
                self.state["mode"] = "running"

        @pause.on_click
        def _(_) -> None:
            with self.lock:
                if self.state["mode"] == "running":
                    self.state["mode"] = "paused"

    def request(self, key: str) -> None:
        with self.lock:
            self.state[key] = True

    def headline(self) -> str:
        mode = self.state["mode"]
        return {"running": "**运行中**", "paused": "**已暂停**"}.get(mode, f"回合结束：**{self.reason}**")

    def run(self, new_episode: Callable[[], None], step: Callable[[], str | None],
            render: Callable[[], None]) -> None:
        """step 推进一个策略步，回合结束时返回原因；render 刷新状态文本（每 3 步、暂停单步或事件时）"""
        frames = 0
        next_step = time.monotonic()
        finished_at = 0.
        try:
            with torch.inference_mode():
                new_episode()
                render()
                while not self.frames or frames < self.frames:
                    with self.lock:
                        request = dict(self.state)
                        self.state["step"] = self.state["new"] = False
                    auto = request["mode"] == "finished" and self.auto.value and time.monotonic() - finished_at > 1.
                    if request["new"] or auto:
                        new_episode()
                        with self.lock:
                            if self.state["mode"] == "finished":
                                self.state["mode"] = "running" if auto else "paused"
                        render()
                        next_step = time.monotonic()
                        continue
                    now = time.monotonic()
                    if not ((request["mode"] == "running" and now >= next_step)
                            or (request["mode"] == "paused" and request["step"])):
                        time.sleep(0.002)
                        continue
                    next_step = max(next_step + self.step_seconds / self.speed.value, now - 0.1)
                    frames += 1
                    reason = step()
                    if reason is not None:
                        self.reason = reason
                        with self.lock:
                            self.state["mode"] = "finished"
                        finished_at = time.monotonic()
                        render()
                    elif frames % 3 == 0 or request["mode"] == "paused":
                        render()
        finally:
            self.server.stop()
