"""六弹簧浮体在实时可视化中的部分：动力学覆盖面板（新回合生效）与回合参数摘要"""

from typing import Any

import torch
import viser


class ActuatorView:
    camera = ((0.05, -0.07, 0.06), (0., 0., -0.003))

    def __init__(self, server: viser.ViserServer, title: str):
        with server.gui.add_folder(title, expand_by_default=False):
            self.k = server.gui.add_slider("平移刚度倍率", min=0.25, max=4., step=0.05, initial_value=1.)
            self.stiction = server.gui.add_slider("静摩擦死区倍率", min=0., max=2., step=0.05, initial_value=1.)

    def apply(self, g: Any, ids: torch.Tensor) -> None:
        g.k[ids, :3] *= self.k.value
        inertia6 = torch.cat((g.apparent_mass[ids].expand(-1, 3), g.inertia[ids]), -1)
        g.d[ids] = 2 * torch.sqrt(g.k[ids] * inertia6) * g.damping_ratio[ids]
        g.stiction[ids] *= self.stiction.value

    def update(self, g: Any) -> None:
        del g

    @staticmethod
    def info(g: Any) -> str:
        k = g.k[0].tolist()
        return f"K `[{k[0]:.0f}, {k[1]:.0f}, {k[2]:.0f}] N/m` | 静摩擦 `{float(g.stiction[0, 2]):.2f} N`"
