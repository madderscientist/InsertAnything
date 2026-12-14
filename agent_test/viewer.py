"""独立于 Agent 观测的 Viser 旁观和录像。"""

from pathlib import Path

import numpy as np
import viser

from actuators.piper_x.view import ActuatorView as PiperView
from insertion.env import PlantGroup
from insertion.transforms import tip_pose
from visualization.scene import EnvScene

from .recording import Recording


class AgentViewer:
    def __init__(self, server: viser.ViserServer, group: PlantGroup, hz: int, record_dir: Path):
        self.server, self.group = server, group
        self.scene = EnvScene(server, group)
        self.arm = PiperView(server, "") if group.cfg.actuator == "piper_x" else None
        self.title = f"{group.cfg.actuator} · {group.shape} · {hz} Hz"
        self.status = server.gui.add_markdown(self.title)
        self.image: viser.GuiImageHandle | None = None
        server.initial_camera.position = (0.11, -0.15, 0.095)
        server.initial_camera.look_at = (0., 0., 0.01)
        server.initial_camera.up = (0., 0., 1.)
        server.initial_camera.near = 0.001
        period = group.cfg.physics_dt * group.cfg.decimation
        self.recording = Recording(server, record_dir, f"{group.cfg.actuator}_{group.shape}", period)

    def update(self, seconds: float, reason: str | None, new_episode: bool, rgb: np.ndarray | None) -> None:
        with self.recording.lock:
            if new_episode and self.recording.serializer is not None:
                self.recording.finish()
            if not new_episode and self.recording.enabled:
                self.recording.advance(self.image.image if self.image is not None else None, rgb)
            self._show(seconds, reason, new_episode, rgb)
            if reason is not None and self.recording.enabled:
                self.recording.finish()

    def _show(self, seconds: float, reason: str | None, new_episode: bool, rgb: np.ndarray | None) -> None:
        g = self.group
        pos, q, _, _ = g.state()
        tcp = tip_pose(pos, q, g.nominal_offset + g.calibration)
        frame = {
            "tip": tcp[0].cpu().numpy(), "q": q[0].cpu().numpy(),
            "wrench": g.wrench[0].cpu().numpy(),
            "xpos": g.sim.data.geom_xpos[0].cpu().numpy(),
            "xmat": g.sim.data.geom_xmat[0].cpu().numpy(),
        }
        if new_episode:
            self.scene.rebuild(frame)
        else:
            self.scene.update(frame)
        if self.arm is not None:
            self.arm.update(g)
        self.status.content = f"**{self.title}**  \n{seconds:.2f} s · {reason or '等待 Agent 动作'}"
        if rgb is not None:
            if self.image is None:
                self.image = self.server.gui.add_image(rgb, label="夹爪相机", format="png")
            else:
                self.image.image = rgb
