"""跟随策略的实时交互可视化：GPU 单环境逐步仿真，显示参考轨迹与预瞄、尖端轨迹、跟踪误差与执行器参数，
可在世界模型策略、前馈（目标取下一步参考）与零动作之间切换对比

用法（仓库根目录，浏览器打开 http://<host>:8080）:
    python -m follow_wm.view runs/follow_wm/blind_s1/model_5000.pt --device cuda:0
"""

import argparse
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from actuators import actuator_view
from follow.env import FollowEnv
from follow.evaluate_follow import feedforward
from follow.trajectory import TrajectoryCfg
from insertion.config import InsertionCfg
from insertion.transforms import tip_pose
from simulation import SIMULATION_FAILURE
from visualization.live import LiveSession
from visualization.scene import EnvScene

from .train_wm import load_policy

# 下拉选项 → 会话统计中的简称
POLICIES = {"世界模型": "WM", "前馈（目标取下一步参考）": "前馈", "零动作": "零动作"}
REASONS = {3: "偏离超限", 4: "轨迹结束", SIMULATION_FAILURE: "仿真失效"}
# 尖端轨迹保留最近 5 s
TRAIL_STEPS = 250


def segments(points: np.ndarray) -> np.ndarray:
    """折线顶点 (N, 3) → viser 线段 (N-1, 2, 3)；不足两点时给一个退化线段"""
    if len(points) < 2:
        return np.zeros((1, 2, 3), dtype=np.float32)
    return np.stack((points[:-1], points[1:]), 1).astype(np.float32)


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    device = args.device
    checkpoint, actor = load_policy(args.checkpoint, device)
    cfg = replace(InsertionCfg.from_checkpoint(checkpoint["environment"]), training=False,
                  envs_per_shape=1, seed=args.seed)
    env = FollowEnv(cfg, TrajectoryCfg(**checkpoint["trajectory"]), device)
    g, dt = env.group, env.group.trajectory.dt
    flags = checkpoint["args"]
    label = (f"`{args.checkpoint.parent.name}/{args.checkpoint.name}` 迭代 `{checkpoint['iteration']}` "
             f"{'RNN' if flags.get('recurrent') == 'True' else 'MLP'}·{'盲' if flags.get('blind') == 'True' else '特权'}")

    session = LiveSession(args, "Live follow", camera=((0.20, -0.24, 0.20), (0., 0., 0.08)))
    server, gui = session.server, session.server.gui
    with session.controls:
        gui_policy = gui.add_dropdown("策略（实时切换）", options=tuple(POLICIES), initial_value="世界模型")
    with gui.add_folder("1. 回合（新回合生效）", expand_by_default=True):
        gui_difficulty = gui.add_slider("执行器随机化难度", min=0., max=1., step=0.05, initial_value=1.)
        gui_noise = gui.add_slider("观测噪声倍率", min=0., max=1.5, step=0.05, initial_value=round(g.noise_scale, 2))
    view = actuator_view(cfg.actuator)(server, "2. 执行器动力学（新回合生效，倍率作用于采样值）")
    scene = EnvScene(server, g)
    reference_path = server.scene.add_line_segments("/follow/reference", segments(np.zeros((0, 3))), (40, 190, 110),
                                                    thickness=2., thickness_units="screen")
    trail = server.scene.add_line_segments("/follow/trail", segments(np.zeros((0, 3))), (255, 140, 0),
                                           thickness=3., thickness_units="screen")
    target = server.scene.add_frame("/follow/reference_pose", axes_length=0.012, axes_radius=0.0004)
    preview = server.scene.add_point_cloud("/follow/preview", np.zeros((1, 3)), (40, 190, 110),
                                           point_size=0.002, point_shape="circle")

    ids = torch.arange(1, device=device)
    live: dict[str, Any] = {}
    # 本次会话各策略：回合数、失败数、回合平均位置误差之和 (mm)、回合平均姿态误差之和 (°)
    tally = {name: [0, 0, 0., 0.] for name in POLICIES}

    def grab() -> dict:
        pos, q, _, _ = g.state()
        to_np = lambda t: t.detach().cpu().numpy().astype(np.float64)
        # 尖端取控制器认为的尖端（名义偏置加标定），即奖励与误差所对的点
        return {"xpos": to_np(g.sim.data.geom_xpos[0]), "xmat": to_np(g.sim.data.geom_xmat[0]),
                "tip": to_np(tip_pose(pos, q, g.nominal_offset + g.calibration)[0]), "q": to_np(q[0]),
                "wrench": to_np(g.wrench[0])}

    def draw(frame: dict) -> None:
        p, q = g.reference_window()
        with server.atomic():
            target.position, target.wxyz = p[0, 1].cpu().numpy(), q[0, 1].cpu().numpy()
            preview.points = p[0, 2:].cpu().numpy()
            live["trail"] = [*live["trail"][-TRAIL_STEPS:], frame["tip"]]
            trail.points = segments(np.asarray(live["trail"]))
        scene.update(frame)
        view.update(g)

    def new_episode() -> None:
        g.difficulty, g.noise_scale = gui_difficulty.value, gui_noise.value
        with g.warp_on_current_stream():
            g.reset_state(ids)
            view.apply(g, ids)
            g.finish_reset()
        frame = grab()
        live.update(obs=g.observations()[0], hidden=None, frame=frame, trail=[], action=[0.] * 6,
                    error=(0., 0., False), sums=np.zeros(6), policy=gui_policy.value,
                    info=f"难度 `{g.difficulty:.2f}` | 噪声倍率 `{g.noise_scale:.2f}` | {view.info(g)}")
        reference_path.points = segments(g.reference_p[0, :g.episode_steps + 1].cpu().numpy())
        scene.rebuild(frame)
        draw(frame)

    def step() -> str | None:
        obs, policy = live["obs"], gui_policy.value
        if POLICIES[policy] == "WM":
            action, live["hidden"] = actor(obs, live["hidden"])
        elif POLICIES[policy] == "前馈":
            action = feedforward(obs, cfg)
        else:
            action = torch.zeros(1, 6, device=device)
        _, done, info = g.step(action)
        live["obs"] = g.observations()[0]
        live["action"] = action[0].tolist()
        live["policy"] = policy
        position, rotation = float(info["position_error_m"][0]) * 1000, math.degrees(float(info["rotation_error_rad"][0]))
        moving = bool(info["moving"][0])
        live["error"] = (position, rotation, moving)
        # 全程、运动段、静止段的步数与误差和
        live["sums"] += (1, position, rotation, moving, position * moving, position * (not moving))
        live["frame"] = grab()
        draw(live["frame"])
        if not bool(done[0]):
            return None
        record, sums = tally[policy], live["sums"]
        code = int(info["reason"][0])
        record[0] += 1
        record[1] += code != 4
        record[2] += sums[1] / sums[0]
        record[3] += sums[2] / sums[0]
        return REASONS.get(code, str(code))

    def render() -> None:
        frame, sums, a = live["frame"], live["sums"], live["action"]
        position, rotation, moving = live["error"]
        n, n_moving = max(sums[0], 1), max(sums[3], 1)
        n_still = max(sums[0] - sums[3], 1)
        f = frame["wrench"]
        dp = np.asarray(a[:3]) * cfg.translation_limit * 1000
        dr = np.degrees(np.asarray(a[3:]) * cfg.rotation_limit)
        results = " | ".join(f"{POLICIES[name]} {r[0]}/{r[1]}/{r[2] / r[0]:.2f}/{r[3] / r[0]:.2f}"
                             for name, r in tally.items() if r[0]) or "无"
        session.status.content = (
            f"{session.headline()} | {label} | 当前策略 `{live['policy']}`  \n"
            f"{live['info']}  \n"
            f"步数 `{int(sums[0])}` (`{sums[0] * dt:.2f} s` / `{g.episode_steps * dt:.0f} s`) | "
            f"参考 `{'运动' if moving else '静止'}`  \n"
            f"当前误差 位置 `{position:.2f} mm` 姿态 `{rotation:.2f}°` | 本回合平均 位置 `{sums[1] / n:.2f} mm` "
            f"姿态 `{sums[2] / n:.2f}°`（运动段 `{sums[4] / n_moving:.2f}` / 静止段 `{sums[5] / n_still:.2f}` mm）  \n"
            f"力 `[{f[0]:+6.2f}, {f[1]:+6.2f}, {f[2]:+6.2f}]` N | "
            f"动作 dp `[{dp[0]:+5.2f}, {dp[1]:+5.2f}, {dp[2]:+5.2f}]` mm "
            f"dr `[{dr[0]:+5.2f}, {dr[1]:+5.2f}, {dr[2]:+5.2f}]`°  \n"
            f"本次会话（回合/失败/平均位置 mm/平均姿态 °）: {results}"
        )

    session.run(new_episode, step, render)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="follow_wm 检查点 model_<迭代>.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--frames", type=int, default=0, help="0 runs until interrupted")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.frames < 0 or not 1 <= args.port <= 65535:
        parser.error("frames must be nonnegative and port must be valid")
    run(args)


if __name__ == "__main__":
    main()
