"""将 Viser 场景按仿真时钟录成可离线播放的交互式 HTML。"""

import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import viser
from viser.infra import StateSerializer
from viser.transforms import SO3


class Recording:
    def __init__(self, server: viser.ViserServer, directory: Path, name: str, period: float):
        self.server, self.directory, self.name, self.period = server, directory, name, period
        self.lock = threading.Lock()
        self.enabled = False
        self.serializer: StateSerializer | None = None
        self.screen: viser.ImageHandle | None = None
        self.latest: Path | None = None
        with server.gui.add_folder("录像"):
            self.start_button = server.gui.add_button("开始录像", color="red")
            self.stop_button = server.gui.add_button("停止并保存", disabled=True)
            self.download = server.gui.add_button("下载上次回放", disabled=True)
            self.status = server.gui.add_markdown("按仿真时间录制，跳过推理等待")

        self.start_button.on_click(lambda _: self.start())
        self.stop_button.on_click(lambda _: self.close())

        @self.download.on_click
        def _download(event: viser.GuiEvent) -> None:
            path = self.latest
            if event.client is not None and path is not None:
                event.client.send_file_download(path.name, path.read_bytes(), save_immediately=True)

    def start(self) -> None:
        with self.lock:
            self.enabled = True
            self.start_button.disabled = True
            self.stop_button.disabled = False
            self.status.content = "已开启，等待下一步动作"

    def _add_screen(self, rgb: np.ndarray) -> viser.ImageHandle:
        # Viser 离线文件不包含 GUI，改把夹爪画面放在初始视角左侧的场景平面上。
        camera = self.server.initial_camera
        assert camera.look_at is not None and camera.position is not None and camera.up is not None
        center = camera.look_at
        normal = camera.position - center
        normal /= np.linalg.norm(normal)
        right = np.cross(camera.up, normal)
        right /= np.linalg.norm(right)
        up = np.cross(normal, right)
        rotation = SO3.from_matrix(np.column_stack((right, -up, -normal)))
        return self.server.scene.add_image(
            "/wrist_rgb", rgb, render_width=0.096, render_height=0.072, format="png",
            position=center - 0.108 * right + 0.035 * up, wxyz=rotation.wxyz,
            cast_shadow=False, receive_shadow=False)

    def advance(self, previous: np.ndarray | None, rgb: np.ndarray | None) -> None:
        # 首次动作前才快照，因此点开始后可以先 POST /reset，不会录进上一回合。
        if self.serializer is None:
            if previous is not None:
                self.screen = self._add_screen(previous)
            self.serializer = self.server.get_scene_serializer()
            self.status.content = f"录制中 · {1 / self.period:.0f} FPS"
        self.serializer.insert_sleep(self.period)
        if self.screen is not None and rgb is not None:
            self.screen.image = rgb

    def finish(self) -> None:
        self.enabled = False
        self.start_button.disabled = False
        self.stop_button.disabled = True
        if self.serializer is None:
            self.status.content = "没有录到动作，未保存"
            return
        serializer, self.serializer = self.serializer, None
        # 给末帧保留一个完整显示周期，避免循环播放直接跳回首帧。
        serializer.insert_sleep(self.period)
        self.status.content = "正在生成回放…"
        path = self.directory / f"{self.name}_{datetime.now(tz=UTC):%Y%m%d_%H%M%S_%fZ}.html"
        try:
            html = serializer.as_html()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(html, encoding="utf-8")
        except OSError as exc:
            self.status.content = f"回放保存失败：{exc}"
            print(self.status.content, flush=True)
            return
        finally:
            if self.screen is not None:
                self.screen.remove()
                self.screen = None
        self.latest = path
        self.download.disabled = False
        self.status.content = f"已保存 `{path.name}`"
        print(f"Viser replay: {path}", flush=True)

    def close(self) -> None:
        with self.lock:
            if self.enabled:
                self.finish()
