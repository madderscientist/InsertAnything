"""SuperMimic 式跟随的可微世界模型：MLP 预测名义尖端状态的残差更新，按恒速外推积分

状态（世界系、平移不变）：尖端位置 p、姿态 q、尖端速度 v、角速度 ω、腕部力旋量读数 w、目标队列（最近 3 个）、
当前物理目标与粘滑相位。动作入队、按动作延迟取物理目标与六弹簧上游枢轴都是确定性的，网络只学一个策略步的物理：
v' = v + Δv，ω' = ω + Δω，p' = p + h(v + v')/2 + c_p，q' = Exp(h(ω + ω')/2 + c_θ)·q，w' = w + Δw，零输出即恒速外推。
上下文为执行器特征与反馈/目标延迟（特权真值）。
"""

import contextlib
import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn

from follow.env import MEMORY_DIMS
from insertion.config import InsertionCfg
from insertion.model import CHRONO_MAX_STEPS, MinGRU
from insertion.transforms import (
    canonical_quat,
    quat_inv,
    quat_mul,
    quat_rotvec,
    rotate,
    rotvec_quat,
)

DT = 0.02
STATE_KEYS = ("p", "q", "v", "w", "wrench", "queue_p", "queue_q", "goal_p", "goal_q", "phase")
CONTEXT_KEYS = ("features", "delay", "pivot", "slip_omega", "base_p", "base_q")
NEXT_KEYS = ("p", "q", "v", "w", "wrench")
# 六弹簧默认输入维：姿态 4 + 速度 6 + 新/旧物理目标相对量 12 + 力旋量 6 + 粘滑相位 2 + 执行器特征 52 与两种延迟
INPUT_DIM = 4 + 6 + 12 + 6 + 2 + 54
# Δv、Δω、c_p、c_θ、Δw
OUTPUT_DIM = 18
# 多步误差：位置、转角、v、ω、力旋量
ERROR_DIM = 18
# 跟随观测中上一步动作与参考步进所在列（位姿误差 7、力旋量 6 之后，都在记忆段内）
PREVIOUS_ACTION = slice(13, 19)
REFERENCE_STEP = slice(19, 25)


def dropped_inputs(action_observation: bool, step_observation: bool) -> tuple[slice, ...]:
    return tuple(part for part, keep in ((PREVIOUS_ACTION, action_observation), (REFERENCE_STEP, step_observation))
                 if not keep)


def actor_inputs(obs: torch.Tensor, dropped: tuple[slice, ...]) -> torch.Tensor:
    if not dropped:
        return obs
    parts, start = [], 0
    for part in dropped:
        parts.append(obs[..., start:part.start])
        start = part.stop
    return torch.cat((*parts, obs[..., start:]), -1)


def dropped_width(dropped: tuple[slice, ...]) -> int:
    return sum(part.stop - part.start for part in dropped)


def read_state(group) -> tuple[dict, dict]:
    """从跟随组（六弹簧或 PiPER-X）读出世界模型状态与上下文（复制，不随仿真推进改变）"""
    pos, q, v, w = group.state()
    r = rotate(q, group.nominal_offset + group.calibration)
    has_slip = hasattr(group, "slip_omega")
    phase = group.slip_omega * group.clock + group.slip_phase if has_slip else torch.zeros(group.n, device=group.device)
    state = {"p": pos + r, "q": q, "v": v + torch.linalg.cross(w, r), "w": w.clone(), "wrench": group.wrench.clone(),
             "queue_p": group.targets_p.transpose(0, 1).clone(), "queue_q": group.targets_q.transpose(0, 1).clone(),
             "goal_p": group.physics_p_goal.clone(), "goal_q": group.physics_q_goal.clone(), "phase": phase}
    context = {"features": torch.cat((group.plant_features(), group.impedance_delay[:, None] / 10,
                                      group.target_delay[:, None] / 10), -1),
               "delay": group.delay.clone(),
               "pivot": group.pivot.clone() if hasattr(group, "pivot") else torch.zeros(group.n, 3, device=group.device),
               "slip_omega": group.slip_omega.clone() if has_slip else torch.zeros(group.n, device=group.device),
               "base_p": group.base_p.float().clone() if hasattr(group, "base_p") else torch.zeros(group.n, 3, device=group.device),
               "base_q": group.base_q.float().clone() if hasattr(group, "base_q") else group.identity.clone()}
    return state, context


def relative(p: torch.Tensor, q: torch.Tensor, target_p: torch.Tensor, target_q: torch.Tensor) -> torch.Tensor:
    """世界系下从当前位姿到目标的平移与转动向量"""
    return torch.cat((target_p - p, quat_rotvec(quat_mul(target_q, quat_inv(q)))), -1)


def push_action(state: dict, context: dict, action_world: torch.Tensor,
                cfg: InsertionCfg) -> tuple[torch.Tensor, ...]:
    """与 SimulationGroup.prepare_actions 相同：新目标入队，按动作延迟取本步物理目标"""
    rotation = action_world[:, 3:] * cfg.rotation_limit
    p_target = (state["p"] + action_world[:, :3] * cfg.translation_limit
                + torch.linalg.cross(rotate(state["q"], context["pivot"]), rotation))
    q_target = canonical_quat(quat_mul(rotvec_quat(rotation), state["q"]))
    queue_p = torch.cat((p_target[:, None], state["queue_p"][:, :2]), 1)
    queue_q = torch.cat((q_target[:, None], state["queue_q"][:, :2]), 1)
    index = context["delay"][:, None, None]
    goal_p = queue_p.gather(1, index.expand(-1, 1, 3)).squeeze(1)
    goal_q = queue_q.gather(1, index.expand(-1, 1, 4)).squeeze(1)
    return queue_p, queue_q, goal_p, goal_q


def residual_labels(state: dict, following: dict) -> torch.Tensor:
    """一步转移对应的网络输出真值（物理单位）"""
    v, w = following["v"], following["w"]
    position = following["p"] - state["p"] - DT * (state["v"] + v) / 2
    rotation = quat_rotvec(quat_mul(following["q"], quat_inv(state["q"]))) - DT * (state["w"] + w) / 2
    return torch.cat((v - state["v"], w - state["w"], position, rotation, following["wrench"] - state["wrench"]), -1)


def state_error(predicted: dict, actual: dict) -> torch.Tensor:
    return torch.cat((predicted["p"] - actual["p"], quat_rotvec(quat_mul(actual["q"], quat_inv(predicted["q"]))),
                      predicted["v"] - actual["v"], predicted["w"] - actual["w"],
                      predicted["wrench"] - actual["wrench"]), -1)


def mlp(sizes: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class Normalizer(nn.Module):
    """滑动均值方差归一化，统计只在显式 update 时改变；经其传梯度的输入不可截断（截断处梯度为 0）"""

    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    def __init__(self, dim: int, momentum: float = 0.01, clip: float | None = 10.0):
        super().__init__()
        self.momentum, self.clip = momentum, clip
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        mean, var = x.mean(0), x.var(0, unbiased=False)
        rate = 1.0 if self.count == 0 else self.momentum
        delta = mean - self.mean
        self.mean += rate * delta
        self.var += rate * (var - self.var + (1 - rate) * delta.square())
        self.count += 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / (self.var + 1e-8).sqrt()
        return x if self.clip is None else x.clamp(-self.clip, self.clip)


class WorldModel(nn.Module):
    output_scale: torch.Tensor
    error_scale: torch.Tensor

    def __init__(self, hidden: int = 512, layers: int = 3, input_dim: int = INPUT_DIM, base_pose: bool = False):
        super().__init__()
        self.base_pose = base_pose
        # 控制所需的大目标偏差（如超过 10σ≈4° 的倾角修正）必须仍有梯度
        self.input_norm = Normalizer(input_dim, clip=None)
        self.register_buffer("output_scale", torch.ones(OUTPUT_DIM))
        self.register_buffer("error_scale", torch.ones(ERROR_DIM))
        self.net = mlp((input_dim, *[hidden] * layers, OUTPUT_DIM))
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    @torch.no_grad()
    def calibrate(self, states: dict, followings: dict, contexts: dict | None = None) -> None:
        """按首批数据定输出与多步误差的尺度（之后固定）"""
        labels = residual_labels(states, followings)
        if self.base_pose and contexts is not None:
            inv_b = quat_inv(contexts["base_q"])
            parts = labels.split((3, 3, 3, 3, 6), -1)
            labels = torch.cat((*(rotate(inv_b, t) for t in parts[:4]), parts[4]), -1)
        self.output_scale.copy_(labels.std(0).clamp_min(1e-9))
        steps = state_error(followings, states)
        groups = steps.split((3, 3, 3, 3, 6), -1)
        self.error_scale.copy_(torch.cat([g.std(0).mean().expand(g.shape[-1]) for g in groups]).clamp_min(1e-9))

    def model_input(self, state: dict, context: dict, goal_p: torch.Tensor, goal_q: torch.Tensor) -> torch.Tensor:
        p, q = state["p"], state["q"]
        if self.base_pose:
            # 机械臂动力学依赖基座系中的末端位姿（决定关节构型与雅可比）：全部输入旋至基座系实现 SE(3) 等变，
            # 并带上 3 步目标队列辅助推断导纳外环内部状态
            inv_b = quat_inv(context["base_q"])

            def rel_b(tp: torch.Tensor, tq: torch.Tensor) -> torch.Tensor:
                d = relative(p, q, tp, tq)
                return torch.cat((rotate(inv_b, d[:, :3]), rotate(inv_b, d[:, 3:])), -1)

            return torch.cat((rotate(inv_b, p - context["base_p"]), canonical_quat(quat_mul(inv_b, q)),
                              rotate(inv_b, state["v"]), rotate(inv_b, state["w"]),
                              rel_b(goal_p, goal_q), rel_b(state["goal_p"], state["goal_q"]),
                              rel_b(state["queue_p"][:, 2], state["queue_q"][:, 2]),
                              state["wrench"], context["features"]), -1)
        return torch.cat((q, state["v"], state["w"], relative(p, q, goal_p, goal_q),
                          relative(p, q, state["goal_p"], state["goal_q"]), state["wrench"],
                          torch.sin(state["phase"])[:, None], torch.cos(state["phase"])[:, None],
                          context["features"]), -1)

    def step(self, state: dict, context: dict, action_world: torch.Tensor, cfg: InsertionCfg,
             update_norm: bool = False) -> dict:
        queue_p, queue_q, goal_p, goal_q = push_action(state, context, action_world, cfg)
        x = self.model_input(state, context, goal_p, goal_q)
        if update_norm:
            self.input_norm.update(x)
        out = self.net(self.input_norm(x)) * self.output_scale
        dv, dw, cp, ct, dwrench = out.split((3, 3, 3, 3, 6), -1)
        if self.base_pose:
            bq = context["base_q"]
            dv, dw, cp, ct = (rotate(bq, t) for t in (dv, dw, cp, ct))
        v, w = state["v"] + dv, state["w"] + dw
        return {"p": state["p"] + DT * (state["v"] + v) / 2 + cp,
                "q": canonical_quat(quat_mul(rotvec_quat(DT * (state["w"] + w) / 2 + ct), state["q"])),
                "v": v, "w": w, "wrench": state["wrench"] + dwrench,
                "queue_p": queue_p, "queue_q": queue_q, "goal_p": goal_p, "goal_q": goal_q,
                "phase": state["phase"] + context["slip_omega"] * DT}

    def rollout_loss(self, window: dict, cfg: InsertionCfg, outlier: float = 8.0) -> tuple[torch.Tensor, list[float]]:
        """自回归多步损失：从真实起点用真实动作滚动，逐步对比真实后继（误差按一步变化量归一，Huber 截断离群）"""
        state = {key: window[f"x.{key}"][:, 0] for key in STATE_KEYS}
        losses = []
        for k in range(window["a"].shape[1]):
            context = {key: window[f"c.{key}"][:, k] for key in CONTEXT_KEYS}
            state = self.step(state, context, window["a"][:, k], cfg, update_norm=k == 0)
            error = state_error(state, {key: window[f"y.{key}"][:, k] for key in NEXT_KEYS}) / self.error_scale
            losses.append(F.huber_loss(error, torch.zeros_like(error), delta=outlier))
        loss = torch.stack(losses).mean()
        return loss, [float(value.detach()) for value in losses]


class Actor(nn.Module):
    def __init__(self, obs_dim: int, hidden: tuple[int, ...] = (512, 256, 128), action_observation: bool = True,
                 step_observation: bool = True, norm_clip: float | None = 10.0,
                 pos_asinh_m: float | None = None):
        super().__init__()
        self.dropped = dropped_inputs(action_observation, step_observation)
        self.pos_asinh_m = pos_asinh_m
        obs_dim -= dropped_width(self.dropped)
        self.norm = Normalizer(obs_dim, clip=norm_clip)
        self.net = mlp((obs_dim, *hidden, 6))
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        last.weight.data.mul_(0.01)
        nn.init.zeros_(last.bias)

    def inputs(self, obs: torch.Tensor) -> torch.Tensor:
        x = actor_inputs(obs, self.dropped)
        if self.pos_asinh_m is not None:
            pos = self.pos_asinh_m * torch.asinh(x[..., :3] / self.pos_asinh_m)
            x = torch.cat((pos, x[..., 3:]), -1)
        return x

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None) -> tuple[torch.Tensor, None]:
        return self.net(self.norm(self.inputs(obs))), None


class RecurrentActor(nn.Module):
    """与插入/PPO 跟随的 SkipRNNModel 同构：归一化观测前 memory_dims 维进 minGRU，记忆与当前观测拼接进 MLP"""

    def __init__(self, obs_dim: int, hidden: int = 256, memory_dims: int = MEMORY_DIMS,
                 action_observation: bool = True, step_observation: bool = True,
                 norm_clip: float | None = 10.0, pos_asinh_m: float | None = None):
        super().__init__()
        self.dropped = dropped_inputs(action_observation, step_observation)
        self.pos_asinh_m = pos_asinh_m
        removed = dropped_width(self.dropped)
        obs_dim, memory_dims = obs_dim - removed, memory_dims - removed
        self.memory_dims = memory_dims
        self.norm = Normalizer(obs_dim, clip=norm_clip)
        self.rnn = MinGRU(memory_dims, hidden, 1, CHRONO_MAX_STEPS)
        self.net = mlp((hidden + obs_dim, hidden, hidden // 2, 6))
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        last.weight.data.mul_(0.01)
        nn.init.zeros_(last.bias)

    def inputs(self, obs: torch.Tensor) -> torch.Tensor:
        x = actor_inputs(obs, self.dropped)
        if self.pos_asinh_m is not None:
            pos = self.pos_asinh_m * torch.asinh(x[..., :3] / self.pos_asinh_m)
            x = torch.cat((pos, x[..., 3:]), -1)
        return x

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.norm(self.inputs(obs))
        memory, next_hidden = self.rnn(x[None, :, :self.memory_dims], hidden)
        return self.net(torch.cat((memory[0], x), -1)), next_hidden


class Critic(nn.Module):
    def __init__(self, dim: int, hidden: tuple[int, ...] = (512, 256)):
        super().__init__()
        # 不截断时分布外状态使价值自举发散（实测升到 1e6）
        self.norm = Normalizer(dim)
        self.net = mlp((dim, *hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x)).squeeze(-1)


@contextlib.contextmanager
def frozen(*modules: nn.Module):
    """暂停参数梯度，但保留对输入的梯度通路"""
    flags = [[p.requires_grad for p in m.parameters()] for m in modules]
    for m in modules:
        m.requires_grad_(False)
    try:
        yield
    finally:
        for m, saved in zip(modules, flags):
            for p, flag in zip(m.parameters(), saved):
                p.requires_grad_(flag)


def soft_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """处处可微的范数"""
    return (x.square().sum(-1) + eps * eps).sqrt()


def cosine_lr(base: float, iteration: int, total: int, floor: float = 0.05) -> float:
    progress = min(iteration / max(total, 1), 1.0)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))
