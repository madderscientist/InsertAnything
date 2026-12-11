"""交互模式二：GPU 训练环境逐步仿真（形状随机化、凸台与整臂执行器运行）

执行器相关的覆盖面板、回合摘要与场景叠加（如 PiPER-X 整臂网格）在 actuators/<name>/view.py。
"""

import argparse
import math
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from insertion.config import InsertionCfg
from insertion.transforms import rotvec_quat, tip_pose

from .live import LiveSession
from .panels import spatial_height_html
from .scene import EnvScene


def live_config(environment: dict, shape: str) -> InsertionCfg:
    # 保留训练态采样，由调用方按检查点课程等级设置难度、间隙与噪声
    cfg = InsertionCfg.from_checkpoint(environment)
    return replace(cfg, shapes=(shape,), shape_env_counts=(), adaptive_sampling=False,
                   envs_per_shape=1, training=True, spatial_memory=False,
                   hard_state_reset_probability=0.)


def run_env_interactive(args: argparse.Namespace) -> None:
    """GPU 单环境逐步实时仿真：物理、观测与训练完全一致，回合参数可在 GUI 中覆盖"""
    from actuators import actuator_view
    from insertion.env import InsertionEnv
    from insertion.evaluation import REASONS
    from insertion.policy import load_checkpoint
    from insertion.shapes.base import ScaledPolygonShape

    torch.set_num_threads(1)
    device = args.device
    ckpt_path = args.run_dir / "checkpoint.pt"

    def load_policy():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        metadata, actor = load_checkpoint(ckpt_path, device)
        return int(saved["iter"]), metadata, actor

    ckpt_iter, metadata, actor = load_policy()
    base = InsertionCfg.from_checkpoint(metadata["environment"])
    curriculum_state = metadata.get("noise_curriculum_state")
    probe = live_config(metadata["environment"], base.shapes[0])
    view_class = actuator_view(base.actuator)
    session = LiveSession(args, "Live GPU insertion", view_class.camera)
    server = session.server
    env_cache: dict[str, Any] = {"env": None, "key": None, "scene": None}

    def build_env(shape: str, terminate: bool):
        key = (shape, terminate)
        if env_cache["key"] != key:
            if env_cache["scene"] is not None:
                env_cache["scene"].remove()
            cfg = replace(live_config(metadata["environment"], shape),
                          terminate_on_overload=terminate, enable_timeout=False)
            env = InsertionEnv(cfg, device)
            if env.noise_curriculum is not None and curriculum_state is not None:
                env.noise_curriculum.load_levels(curriculum_state)
            env_cache.update(env=env, key=key, scene=EnvScene(server, env.groups[0]))
        return env_cache["env"], env_cache["scene"]

    map_panel = server.gui.add_html("") if base.spatial_memory else None

    def map_image(env):
        return spatial_height_html(actor.spatial, env.groups[0].geometry.depth)

    # 课程默认值取检查点当前等级
    probe_env, _ = build_env(args.shape if args.shape in base.shapes else
                             ("dual" if "dual" in base.shapes else base.shapes[0]), False)
    curriculum = probe_env.noise_curriculum
    default_clearance = (curriculum.clearance_for(probe_env.groups[0].shape) if curriculum is not None
                         else base.clearance)*1000
    default_difficulty = curriculum.scale_for(probe_env.groups[0].shape) if curriculum is not None else 1.
    curriculum_noise = None if curriculum is None else curriculum.scale_for(probe_env.groups[0].shape)
    default_noise = probe_env.groups[0].noise_scale if curriculum_noise is None else curriculum_noise
    mm = lambda value: round(value*1000/base.scale, 2)

    with session.controls:
        gui_stochastic = server.gui.add_checkbox("按策略 std 随机采样动作", initial_value=False)
        btn_reload = server.gui.add_button("重载最新 checkpoint")
    with server.gui.add_folder("1. 课程与终止（新回合生效）", expand_by_default=True):
        gui_shape = server.gui.add_dropdown("形状", options=base.shapes,
                                            initial_value=env_cache["key"][0])
        gui_clearance = server.gui.add_slider("间隙 (mm)", min=0.05, max=2.0, step=0.05,
                                              initial_value=round(default_clearance, 2))
        gui_difficulty = server.gui.add_slider("难度", min=0., max=1., step=0.05,
                                               initial_value=round(default_difficulty, 2))
        gui_noise = server.gui.add_slider("噪声倍率（实时）", min=0., max=1.5, step=0.05,
                                          initial_value=round(default_noise, 2))
        gui_overload = server.gui.add_checkbox("超限立即终止（评估口径，训练不终止）", initial_value=False)
    with server.gui.add_folder("2. 凸台、形状参数与孔壁摩擦（新回合生效）", expand_by_default=True):
        gui_rim = server.gui.add_dropdown("凸台", options=("随机", "无凸台", "有凸台"), initial_value="随机")
        gui_rim_h = server.gui.add_slider("凸台高度 (mm)", min=mm(probe.rim_height_min_m),
                                          max=mm(probe.rim_height_max_m), step=0.1,
                                          initial_value=mm(probe.rim_height_max_m))
        gui_rim_w = server.gui.add_slider("凸台宽度 (mm)", min=mm(probe.rim_width_min_m),
                                          max=mm(probe.rim_width_max_m), step=0.1,
                                          initial_value=mm(probe.rim_width_min_m))
        gui_shape_random = server.gui.add_checkbox("形状参数随机", initial_value=True)
        gui_params = [server.gui.add_slider(label, min=0.8, max=1.2, step=0.01, initial_value=1.0)
                      for label in ("参数0倍率（dual 插脚厚）", "参数1倍率（dual 插脚宽）",
                                    "参数2倍率（dual 槽距 p）")]
        gui_wall = server.gui.add_slider("孔壁摩擦倍率", min=0., max=2., step=0.05, initial_value=1.)
    with server.gui.add_folder("3. 初始位姿（新回合生效）", expand_by_default=True):
        gui_pose_random = server.gui.add_checkbox("初始位姿随机", initial_value=True)
        xy_max = mm(probe.initial_xy)
        gui_x = server.gui.add_slider("初始 X (mm)", min=-xy_max, max=xy_max, step=0.25, initial_value=0.)
        gui_y = server.gui.add_slider("初始 Y (mm)", min=-xy_max, max=xy_max, step=0.25, initial_value=0.)
        gui_z = server.gui.add_slider("初始尖端高度 (mm)", min=mm(probe.initial_z_min),
                                      max=mm(probe.initial_z_max), step=0.5,
                                      initial_value=min(15., mm(probe.initial_z_max)))
        gui_rx = server.gui.add_slider("初始 Rx (deg)", min=-8., max=8., step=0.5, initial_value=0.)
        gui_ry = server.gui.add_slider("初始 Ry (deg)", min=-8., max=8., step=0.5, initial_value=0.)
        gui_rz = server.gui.add_slider("初始偏航 Rz (deg)", min=-15., max=15., step=0.5, initial_value=0.)
    view = view_class(server, "4. 执行器动力学（新回合生效，倍率作用于采样值）")
    reload_requested = [False]

    @btn_reload.on_click
    def _on_reload(_) -> None:
        reload_requested[0] = True
        session.request("new")

    ids = torch.arange(1, device=device)

    def override_episode(g: Any) -> None:
        cfg, scale = g.cfg, g.cfg.scale
        definition = g.geometry.definition
        changed = False
        if not gui_shape_random.value and not isinstance(definition, ScaledPolygonShape):
            nominal = torch.tensor(definition.nominal_params(g.geometry), device=device)
            factor = torch.tensor([s.value for s in gui_params[:len(nominal)]], device=device)
            g.shape_params[0, :len(nominal)] = nominal*factor
            changed = True
        if gui_rim.value != "随机" and g.rim_geom_ids:
            g.rim_height[0] = gui_rim_h.value/1000*scale if gui_rim.value == "有凸台" else 0.
            g.rim_width[0] = gui_rim_w.value/1000*scale
            changed = True
        if changed:
            g.apply_shape(ids)
            g.apply_geom_pos(ids, g.offset[ids]-g.nominal_offset[ids])
        if not gui_pose_random.value:
            rv = torch.tensor([[gui_rx.value, gui_ry.value, gui_rz.value]], device=device)*math.pi/180
            q = rotvec_quat(rv)
            tip = torch.tensor([[gui_x.value, gui_y.value, gui_z.value]], device=device)/1000*scale
            tip[:, 2] = tip[:, 2].clamp_min(0.0005*scale - g.minimum_peg_height_offset(q, ids))
            # 与 reset_state 的初始放置一致：位姿、目标、执行器状态与延迟位置观测同步改写
            g.tip_ema[ids] = tip
            nominal_tip = g.place_tool(ids, tip, q)
            if cfg.position_observation_delay:
                g.reset_position_observation(ids, nominal_tip)
        g.wall_friction[ids] *= gui_wall.value
        view.apply(g, ids)

    def grab(g: Any) -> dict:
        pos, q, _, _ = g.state()
        tilt, yaw = g.alignment(q)
        to_np = lambda t: t.detach().cpu().numpy().astype(np.float64)
        return {
            "xpos": to_np(g.sim.data.geom_xpos[0]), "xmat": to_np(g.sim.data.geom_xmat[0]),
            "tip": to_np(tip_pose(pos, q, g.offset)[0]), "q": to_np(q[0]),
            "goal": to_np(g.goal[0]), "prior": np.r_[to_np(g.bias[0, :2]), 0.],
            "wrench": to_np(g.wrench[0]),
            "peak_force": float(g.peak_force[0]), "peak_moment": float(g.peak_moment[0]),
            "tilt": math.degrees(float(tilt[0])), "yaw": math.degrees(float(yaw[0])),
            "length": int(g.length[0]), "hold": int(g.hold[0]),
        }

    episode: dict[str, Any] = {}
    tally: dict[str, list[int]] = {}

    def episode_info(g: Any) -> str:
        params = (g.shape_params[0]*1000).tolist()
        bias = (g.bias[0, :2]*1000).tolist()
        return (f"形状参数 `{', '.join(f'{p:.2f}' for p in params)}` mm | "
                f"凸台 `h={float(g.rim_height[0])*1000:.2f} w={float(g.rim_width[0])*1000:.2f}` mm  \n"
                f"目标偏差 `[{bias[0]:+.2f}, {bias[1]:+.2f}]` mm | "
                f"间隙 `{float(g.shape_params[0, 3])*1000:.2f}` mm | 难度 `{g.difficulty:.2f}` | "
                f"孔壁摩擦 `{float(g.wall_friction[0]):.2f} N`  \n"
                f"{view.info(g)}")

    live: dict[str, Any] = {}

    def render() -> None:
        frame = live["frame"]
        a = episode.get("action", [0.]*6)
        f = frame["wrench"]
        tip_rel = (frame["tip"]-frame["goal"])*1000
        results = " | ".join(f"{s} {v[0]}/{v[1]}" for s, v in tally.items()) or "无"
        session.status.content = (
            f"{session.headline()} | 迭代 `{ckpt_iter}` | 检查点难度 `{default_difficulty:.2f}` | "
            f"终止口径 `{'超限终止' if env_cache['key'][1] else '训练（超限不终止）'}`  \n"
            f"{episode.get('info', '')}  \n"
            f"步数 `{frame['length']}` (`{frame['length']*0.02:.2f} s`) | 保持 `{frame['hold']}`  \n"
            f"尖端相对真孔 `[{tip_rel[0]:+6.2f}, {tip_rel[1]:+6.2f}, {tip_rel[2]:+6.2f}]` mm | "
            f"倾角 `{frame['tilt']:.2f}°` 偏航 `{frame['yaw']:+.2f}°`  \n"
            f"力 `[{f[0]:+6.2f}, {f[1]:+6.2f}, {f[2]:+6.2f}]` N (|F| `{np.linalg.norm(f[:3]):.2f}`) | "
            f"本回合峰值 `{max(frame['peak_force'], episode.get('peak', 0.)):.1f} N`  \n"
            f"动作 dp `[{a[0]:+6.2f}, {a[1]:+6.2f}, {a[2]:+6.2f}]` mm | "
            f"dr `[{a[3]:+5.2f}, {a[4]:+5.2f}, {a[5]:+5.2f}]`  \n"
            f"本次会话结果（成功/回合）: {results}"
        )

        if map_panel is not None:
            map_panel.content = map_image(live["env"])

    def new_episode() -> None:
        nonlocal ckpt_iter, metadata, actor
        if reload_requested[0]:
            reload_requested[0] = False
            ckpt_iter, metadata, actor = load_policy()
        env, scene = build_env(gui_shape.value, gui_overload.value)
        g = env.groups[0]
        g.difficulty = gui_difficulty.value
        g.noise_scale = gui_noise.value
        g.set_clearance(gui_clearance.value/1000*g.cfg.scale)
        with g.warp_on_current_stream():
            g.reset_state(ids)
            override_episode(g)
            g.finish_reset()
        actor.reset()
        frame = grab(g)
        assert scene is not None
        scene.rebuild(frame)
        view.update(g)
        episode.clear()
        episode.update(info=episode_info(g), peak=0.)
        live.update(env=env, scene=scene, obs=env.get_observations(), frame=frame)

    def step() -> str | None:
        env = live["env"]
        g = env.groups[0]
        sampled = actor(live["obs"], stochastic_output=True)
        assert actor.distribution is not None
        action = sampled if gui_stochastic.value else actor.distribution.mean.clone()
        episode["action"] = action[0].tolist()
        live["obs"], _, dones, info = env.step(action)
        actor.reset(dones)
        # 课程标量在步内会被环境改回检查点值，按 GUI 恢复
        g.difficulty, g.noise_scale = gui_difficulty.value, gui_noise.value
        if bool(dones[0]):
            # 结束步已自动重置，画面停在结束前一步
            terminal = info["terminal"]
            code = int(terminal["reason"][0])
            episode["peak"] = float(terminal["peak_force"][0])
            record = tally.setdefault(gui_shape.value, [0, 0])
            record[0] += code == 1
            record[1] += 1
            return REASONS.get(code, str(code))
        frame = live["frame"] = grab(g)
        episode["peak"] = max(episode["peak"], frame["peak_force"])
        live["scene"].update(frame)
        view.update(g)
        return None

    session.run(new_episode, step, render)
