"""SuperMimic 式跟随训练：仿真按当前策略在线采数进回放，世界模型拟合多步转移，策略只经世界模型的短程想象做
BPTT（梯度不经仿真器），critic 在想象轨迹上以 GAE 目标回归并给想象末端价值

环境、观测与动作与 follow/ 的 PPO 跟随完全相同（特权 actor），可直接用同一评估对比。
用法（仓库根目录）:
    python -m follow_wm.train_wm --output runs/follow_wm/priv_s1
    python -m follow_wm.train_wm --evaluate runs/follow_wm/priv_s1/model_3000.pt
"""

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from actuators import ACTUATORS
from follow.env import TRACKING_POSITION_M, TRACKING_ROTATION_RAD, FollowEnv
from follow.evaluate_follow import feedforward, rollout
from follow.train_follow import follow_config, follow_trajectory
from follow.trajectory import TrajectoryCfg
from insertion.config import InsertionCfg
from insertion.transforms import quat_inv, quat_mul, quat_rotvec, rotate, rotvec_quat
from simulation.group import wrench_deadzone

from .world_model import (
    CONTEXT_KEYS,
    NEXT_KEYS,
    STATE_KEYS,
    Actor,
    Critic,
    RecurrentActor,
    WorldModel,
    cosine_lr,
    frozen,
    read_state,
    soft_norm,
)

log = logging.getLogger(__name__)


class Replay:
    """[步, 环境] 环形缓冲；窗口不跨越重置（done 只允许落在最后一步），也不含仿真失效的转移"""

    def __init__(self, capacity: int):
        self.capacity, self.ptr, self.size = capacity, 0, 0
        self.data: dict[str, torch.Tensor] = {}

    def add(self, items: dict[str, torch.Tensor]) -> None:
        for key, value in items.items():
            if key not in self.data:
                self.data[key] = torch.zeros((self.capacity, *value.shape), dtype=value.dtype, device=value.device)
            self.data[key][self.ptr] = value
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def windows(self, batch: int, length: int) -> dict[str, torch.Tensor]:
        done = self.data["done"]
        n, device = done.shape[1], done.device
        start = torch.randint(0, self.size - length + 1, (2 * batch,), device=device)
        env = torch.randint(0, n, (2 * batch,), device=device)
        steps = (self.ptr - self.size + start[:, None] + torch.arange(length, device=device)) % self.capacity
        keep = ~done[steps[:, :-1], env[:, None]].any(1) & ~self.data["bad"][steps, env[:, None]].any(1)
        steps, env = steps[keep][:batch], env[keep][:batch]
        return {key: value[steps, env[:, None]] for key, value in self.data.items()}


def gae_targets(rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    advantage = torch.zeros_like(values[0])
    targets = []
    for k in reversed(range(rewards.shape[0])):
        advantage = rewards[k] + gamma * values[k + 1] - values[k] + gamma * lam * advantage
        targets.append(advantage + values[k])
    return torch.stack(targets[::-1])


class Trainer:
    def __init__(self, args: argparse.Namespace, device: str):
        self.args, self.device = args, device
        self.base_pose = args.actuator == "piper_x"
        env_args = argparse.Namespace(actuator=args.actuator, domain=args.domain, blind=args.blind, envs=args.envs,
                                      episode_seconds=args.episode_seconds, seed=args.seed)
        graphs = device.startswith("cuda")
        self.cfg = replace(follow_config(env_args, 0), physics_cuda_graph=graphs, observation_cuda_graph=graphs)
        if args.rotation_noise_deg is not None:
            self.cfg = replace(self.cfg, rotation_noise=math.radians(args.rotation_noise_deg))
        traj = follow_trajectory(args.actuator)
        if args.initial_gap_m > 0 or args.static_target_prob > 0:
            fail_p = (max(traj.failure_position_m, args.initial_gap_m + 0.05)
                      if args.failure_position_m is None else args.failure_position_m)
            fail_r = (math.radians(max(math.degrees(traj.failure_rotation_rad), args.initial_gap_rot_deg + 25.0))
                      if args.failure_rotation_deg is None else math.radians(args.failure_rotation_deg))
            traj = replace(
                traj,
                initial_gap_prob=args.initial_gap_prob,
                initial_gap_max_m=args.initial_gap_m,
                initial_gap_rot_rad=math.radians(args.initial_gap_rot_deg),
                static_target_prob=args.static_target_prob,
                failure_position_m=fail_p,
                failure_rotation_rad=fail_r,
            )
        self.trajectory = traj
        self.env = FollowEnv(self.cfg, self.trajectory, device)
        self.group = self.env.group
        self.policy_steps = 0
        self.set_difficulty()
        self.obs = self.group.observations()[0]
        sample_state, sample_ctx = read_state(self.group)
        feat_dim = sample_ctx["features"].shape[-1]
        wm_input_dim = (37 if self.base_pose else 30) + feat_dim
        self.model = WorldModel(args.wm_hidden, input_dim=wm_input_dim, base_pose=self.base_pose).to(device)
        norm_clip = None if args.actor_norm_clip <= 0 else args.actor_norm_clip
        self.actor = (RecurrentActor if args.recurrent else Actor)(
            self.obs.shape[-1], action_observation=args.action_observation,
            step_observation=args.step_observation, norm_clip=norm_clip,
            pos_asinh_m=args.pos_asinh_m).to(device)
        self.hidden: torch.Tensor | None = None
        p_win, q_win = self.group.reference_window()
        critic_dim = self.critic_features(sample_state, sample_ctx, p_win, q_win, self.group.last_action).shape[-1]
        self.critic = Critic(critic_dim).to(device)
        self.model_opt = torch.optim.Adam(self.model.parameters(), lr=args.wm_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr, betas=(0.9, 0.95))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr)
        self.replay = Replay(args.replay_steps)
        force, moment = self.cfg.force_noise, self.cfg.moment_noise
        self.wrench_noise = torch.tensor([force] * 3 + [moment] * 3, device=device)

    def set_difficulty(self) -> None:
        steps = self.args.curriculum_steps
        progress = 1.0 if steps <= 0 else min(1.0, self.policy_steps / steps)
        self.group.difficulty = math.floor(20 * progress) / 20

    def window(self, length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        group = self.group
        index = (length[:, None] + group.reference_offsets).clamp(0, group.reference_p.shape[1] - 1)
        return (group.reference_p.gather(1, index[..., None].expand(-1, -1, 3)),
                group.reference_q.gather(1, index[..., None].expand(-1, -1, 4)))

    # ---- 仿真采数 ----
    @torch.no_grad()
    def collect(self, steps: int, noise: float, behavior: str = "policy") -> dict[str, float]:
        group, cfg = self.group, self.cfg
        sums: dict[str, float] = defaultdict(float)
        for _ in range(steps):
            state, context = read_state(group)
            hidden = None
            if behavior == "policy":
                self.actor.norm.update(self.actor.inputs(self.obs))
                mean, hidden = self.actor(self.obs, self.hidden)
            else:
                mean = feedforward(self.obs, cfg).clamp(-20.0, 20.0)
            action = mean + noise * torch.randn_like(mean)
            frame = group.reference_window()[1][:, 1]
            world = torch.cat((rotate(frame, action[:, :3]), rotate(frame, action[:, 3:])), -1)
            _, done, info = group.step(action)
            if hidden is not None:
                self.hidden = hidden.masked_fill(done[None, :, None], 0)
            following, _ = read_state(group)
            self.replay.add({**{f"x.{key}": state[key] for key in STATE_KEYS},
                             **{f"c.{key}": context[key] for key in CONTEXT_KEYS}, "a": world,
                             **{f"y.{key}": following[key] for key in NEXT_KEYS},
                             "done": done, "bad": info["simulation_failure"]})
            moving = info["moving"].float()
            gap = info["gap"].float()
            position, rotation = info["position_error_m"] * 1000, torch.rad2deg(info["rotation_error_rad"])
            for name, weight in (("moving", moving), ("still", 1 - moving)):
                total = weight.sum().clamp_min(1)
                sums[f"{name}_position_mm"] += float((position * weight).sum() / total) / steps
                sums[f"{name}_rotation_deg"] += float((rotation * weight).sum() / total) / steps
            if self.trajectory.initial_gap_prob > 0:
                normal = 1 - gap
                for name, weight in (("gap", gap), ("normal_moving", normal * moving),
                                     ("normal_still", normal * (1 - moving))):
                    total = weight.sum().clamp_min(1)
                    sums[f"{name}_position_mm"] += float((position * weight).sum() / total) / steps
                    sums[f"{name}_rotation_deg"] += float((rotation * weight).sum() / total) / steps
            sums["position_mm"] += float(position.mean()) / steps
            sums["failures_per_1000"] += float((info["reason"] == 3).float().mean()) * 1000 / steps
            group.reset_masked(done)
            self.policy_steps += 1
            self.set_difficulty()
            self.obs = group.observations()[0]
        return dict(sums)

    # ---- 世界模型 ----
    def train_model(self, updates: int) -> dict[str, float]:
        args, logs = self.args, defaultdict(float)
        for _ in range(updates):
            window = self.replay.windows(args.wm_batch, args.wm_horizon)
            loss, per_step = self.model.rollout_loss(window, self.cfg)
            self.model_opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), args.wm_clip)
            if torch.isfinite(norm):
                self.model_opt.step()
            logs["wm/loss"] += float(loss) / updates
            logs["wm/first_step"] += per_step[0] / updates
            logs["wm/last_step"] += per_step[-1] / updates
            logs["wm/grad_norm"] += float(norm) / updates
        return dict(logs)

    @torch.no_grad()
    def calibrate_model(self) -> None:
        window = self.replay.windows(self.args.wm_batch * 4, 1)
        state = {key: window[f"x.{key}"][:, 0] for key in STATE_KEYS}
        following = {key: window[f"y.{key}"][:, 0] for key in NEXT_KEYS}
        context = {key: window[f"c.{key}"][:, 0] for key in CONTEXT_KEYS}
        self.model.calibrate(state, following, context)

    # ---- 想象与策略 ----
    def critic_features(self, state: dict, context: dict, p_win: torch.Tensor, q_win: torch.Tensor,
                        last_action: torch.Tensor) -> torch.Tensor:
        ref_p, ref_q = p_win[:, 1], q_win[:, 1]
        frame = quat_inv(ref_q)

        def towards(target_p: torch.Tensor, target_q: torch.Tensor) -> torch.Tensor:
            rotation = quat_rotvec(quat_mul(target_q, quat_inv(state["q"])))
            return torch.cat((rotate(frame, target_p - state["p"]), rotate(frame, rotation)), -1)

        queue = [towards(state["queue_p"][:, i], state["queue_q"][:, i]) for i in range(3)]
        extra = (rotate(quat_inv(context["base_q"]), state["p"] - context["base_p"]),) if self.base_pose else ()
        return torch.cat((self.group.pose_error(state["p"], state["q"], ref_p, ref_q), state["wrench"], last_action,
                          self.group.reference_features(p_win, q_win), rotate(frame, state["v"]),
                          rotate(frame, state["w"]), *queue, towards(state["goal_p"], state["goal_q"]),
                          torch.sin(state["phase"])[:, None], torch.cos(state["phase"])[:, None],
                          *extra, context["features"]), -1)

    def reward(self, state: dict, ref_p: torch.Tensor, ref_q: torch.Tensor, action: torch.Tensor,
               previous: torch.Tensor) -> torch.Tensor:
        """与 follow 环境同义的每秒奖励率（不含偏离终止罚），用处处可微的范数"""
        cfg = self.cfg
        pos_m = soft_norm(ref_p - state["p"], 1e-5)
        rot_rad = soft_norm(quat_rotvec(quat_mul(quat_inv(state["q"]), ref_q)), 1e-4)
        cap = cfg.action_cost_cap
        change = soft_norm(cap * torch.tanh(action / cap) - cap * torch.tanh(previous / cap), 0.1)
        position, rotation = pos_m / (TRACKING_POSITION_M * cfg.scale), rot_rad / TRACKING_ROTATION_RAD
        # 指数核对误差是凸的，大间距(>3 cm)梯度消失；叠加温和线性远场引导保证 10 cm 仍有稳定梯度
        return (torch.exp(-position) + self.args.rotation_weight * torch.exp(-rotation)
                - self.args.far_pos_slope * pos_m - self.args.far_rot_slope * rot_rad
                - self.args.quadratic_weight * (position**2 + rotation**2)
                - float(cfg.free_air_action_change_cost_per_second or 0.0) * change)

    def imagine(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """从当前仿真状态出发经世界模型想象 H 步；观测与 follow 环境同构（位置噪声与延迟、姿态与力噪声）"""
        args, cfg, group = self.args, self.cfg, self.group
        state, context = read_state(group)
        length = group.length.clone()
        windows = [self.window(length + k) for k in range(args.horizon + 1)]
        history = group.position_history.clone()
        delay = group.position_delay_frames[:, None, None].expand(-1, 1, 3)
        scale = group.episode_noise_scale[:, None]
        features, bias = group.plant_features(), group.wrench_bias.clone()
        deadzone = group.sensor_deadzone.clone()
        last_action = group.last_action.clone()
        hidden = self.hidden
        rewards, inputs = [], []
        for k in range(args.horizon):
            p_win, q_win = windows[k]
            ref_p, ref_q = p_win[:, 1], q_win[:, 1]
            inputs.append(self.critic_features(state, context, p_win, q_win, last_action).detach())
            measured = state["p"] + torch.randn_like(state["p"]) * cfg.position_noise * scale
            if cfg.position_observation_delay:
                if k > 0:
                    history = torch.stack((measured, history[:, 0]), 1)
                measured = history.gather(1, delay).squeeze(1)
            measured_q = quat_mul(rotvec_quat(torch.randn_like(state["p"]) * cfg.rotation_noise * scale),
                                  quat_mul(group.rotation_bias_q, state["q"]))
            wrench = state["wrench"] + bias + torch.randn_like(bias) * self.wrench_noise * scale
            if cfg.force_deadzone > 0 or cfg.moment_deadzone > 0:
                wrench = wrench_deadzone(wrench, deadzone)
            obs = torch.cat((group.pose_error(measured, measured_q, ref_p, ref_q), wrench, last_action,
                             group.reference_features(p_win, q_win), *(() if args.blind else (features,))), -1)
            mean, hidden = self.actor(obs, hidden)
            action = mean + args.imagine_noise * torch.randn_like(mean)
            world = torch.cat((rotate(ref_q, action[:, :3]), rotate(ref_q, action[:, 3:])), -1)
            state = self.model.step(state, context, world, cfg)
            rewards.append(self.reward(state, windows[k + 1][0][:, 1], windows[k + 1][1][:, 1], action, last_action))
            last_action = action
        inputs.append(self.critic_features(state, context, *windows[-1], last_action))
        return torch.stack(rewards), inputs

    def update_policy(self, iteration: int) -> dict[str, float]:
        args = self.args
        for group in self.actor_opt.param_groups:
            group["lr"] = cosine_lr(args.actor_lr, iteration, args.iterations)
        with frozen(self.model, self.critic):
            rewards, inputs = self.imagine()
            discount = args.gamma ** torch.arange(args.horizon, device=self.device, dtype=rewards.dtype)
            terminal = self.critic(inputs[-1])
            returns = (discount[:, None] * rewards).sum(0) + args.value_weight * args.gamma ** args.horizon * terminal
            loss = -returns.mean() / args.horizon
        self.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), args.actor_clip)
        if torch.isfinite(norm):
            self.actor_opt.step()
        # critic：想象轨迹上的 GAE(λ) 目标，输入与奖励都已截断梯度
        features = torch.stack([x.detach() for x in inputs])
        rewards = rewards.detach()
        self.critic.norm.update(features)
        with torch.no_grad():
            targets = gae_targets(rewards, self.critic(features), args.gamma, args.lam)
            # 想象轨迹（第 1..H 步）相对参考的位置/转角误差，前 7 维即干净位姿误差
            pose = features[1:, :, :7]
            imagined_position_mm = float(pose[..., :3].norm(dim=-1).mean()) * 1000
            imagined_rotation_deg = math.degrees(float(
                2 * torch.atan2(pose[..., 4:].norm(dim=-1), pose[..., 3].abs()).mean()))
        features, targets = features[:-1].flatten(0, 1), targets.flatten()
        critic_loss = torch.zeros((), device=self.device)
        for _ in range(args.critic_epochs):
            for batch in torch.randperm(len(targets), device=self.device).chunk(args.critic_batches):
                critic_loss = F.smooth_l1_loss(self.critic(features[batch]), targets[batch])
                self.critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.critic_opt.step()
        return {"actor/imagined_reward": float(rewards.mean()), "actor/return": float(returns.mean()),
                "actor/imagined_position_mm": imagined_position_mm,
                "actor/imagined_rotation_deg": imagined_rotation_deg,
                "actor/grad_norm": float(norm), "actor/lr": self.actor_opt.param_groups[0]["lr"],
                "critic/loss": float(critic_loss), "critic/value": float(targets.mean())}

    def save(self, path: Path, iteration: int) -> None:
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "model": self.model.state_dict(), "obs_dim": self.obs.shape[-1], "iteration": iteration,
                    "environment": asdict(self.cfg), "trajectory": asdict(self.trajectory),
                    "args": {key: str(value) for key, value in vars(self.args).items()}}, path)

    def train(self) -> None:
        args = self.args
        output: Path = args.output
        metrics = (output / "metrics.jsonl").open("a")
        start = time.time()
        first = 1
        if args.init is None:
            log.info("warm-up: %d feedforward steps with noise %.2f", args.warmup_steps, args.warmup_noise)
            self.collect(args.warmup_steps, args.warmup_noise, behavior="feedforward")
            self.calibrate_model()
        elif args.init_actor_only:
            # 跨物理域热启动：只加载 actor 权重与统计，世界模型在新域上按“半前馈+半策略”重标定并从零预训，
            # 避免旧检查点中零方差列（如新增的延迟、静摩擦）导致世界模型输入归一化爆炸
            checkpoint = torch.load(args.init, map_location=self.device, weights_only=False)
            self.actor.load_state_dict(checkpoint["actor"])
            half = max(1, args.warmup_steps // 2)
            log.info("actor-only init from %s; warm-up: %d feedforward + %d policy steps",
                     args.init, half, args.warmup_steps - half)
            self.collect(half, args.warmup_noise, behavior="feedforward")
            self.collect(args.warmup_steps - half, args.noise, behavior="policy")
            self.calibrate_model()
        else:
            # 热启动：沿用检查点的模型尺度，用当前策略填回放
            checkpoint = torch.load(args.init, map_location=self.device, weights_only=False)
            for name in ("model", "actor", "critic"):
                getattr(self, name).load_state_dict(checkpoint[name])
            if args.resume:
                first = checkpoint["iteration"] + 1
            log.info("initialized from %s (next iteration %d); warm-up: %d policy steps",
                     args.init, first, args.warmup_steps)
            self.collect(args.warmup_steps, args.noise)
        for i in range(0, args.wm_pretrain, 100):
            logs = self.train_model(min(100, args.wm_pretrain - i))
            log.info("wm pretrain %d: %s", i + 100, {k: round(v, 4) for k, v in logs.items()})
        for iteration in range(first, args.iterations + 1):
            record: dict[str, float] = {"iteration": iteration, "policy_steps": self.policy_steps,
                                        "difficulty": self.group.difficulty}
            record.update({f"collect/{k}": v for k, v in self.collect(args.collect_steps, args.noise).items()})
            record.update(self.train_model(args.wm_updates))
            record.update(self.update_policy(iteration))
            if iteration % args.eval_interval == 0 or iteration == args.iterations:
                record.update({f"eval/{k}": v for k, v in self.collect(args.eval_steps, 0.0).items()})
            record["time_s"] = time.time() - start
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            if iteration % args.log_interval == 0:
                log.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in record.items()))
            if iteration % args.save_interval == 0 or iteration == args.iterations:
                self.save(output / f"model_{iteration}.pt", iteration)


def load_policy(path: Path, device: str) -> tuple[dict, Actor | RecurrentActor]:
    """检查点与按其训练参数重建的 actor（eval 模式，forward(obs, hidden) -> (action, hidden)）"""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved_args = checkpoint["args"]
    recurrent = saved_args.get("recurrent") == "True"
    flags = {name: saved_args.get(name) != "False" for name in ("action_observation", "step_observation")}
    clip_raw = saved_args.get("actor_norm_clip", "10.0")
    norm_clip = None if clip_raw in ("None", "0", "0.0") or float(clip_raw) <= 0 else float(clip_raw)
    asinh_raw = saved_args.get("pos_asinh_m", "None")
    pos_asinh_m = None if asinh_raw == "None" else float(asinh_raw)
    actor = (RecurrentActor if recurrent else Actor)(
        checkpoint["obs_dim"], **flags, norm_clip=norm_clip, pos_asinh_m=pos_asinh_m).to(device)
    actor.load_state_dict(checkpoint["actor"])
    return checkpoint, actor.eval()


def evaluate(path: Path, envs: int, steps: int, device: str) -> None:
    checkpoint, actor = load_policy(path, device)
    cfg = replace(InsertionCfg.from_checkpoint(checkpoint["environment"]), training=False,
                  envs_per_shape=envs, seed=12345)
    trajectory = TrajectoryCfg(**checkpoint["trajectory"])
    memory: list[torch.Tensor | None] = [None]

    def policy(obs) -> torch.Tensor:
        action, memory[0] = actor(obs["actor"], memory[0])
        return action

    def reset(dones: torch.Tensor) -> None:
        if memory[0] is not None:
            memory[0] = memory[0].masked_fill(dones.bool()[None, :, None], 0)

    results = {}
    for name, act, on_done in (("feedforward", lambda obs: feedforward(obs["actor"], cfg), None),
                               ("world_model", policy, reset)):
        env = FollowEnv(cfg, trajectory, device)
        results[name] = rollout(env, act, steps, on_done)
        del env
    print(f"checkpoint {path}")
    for key in results["world_model"]:
        print(f"{key:42s} feedforward {results['feedforward'][key]:8.3f}   world model {results['world_model'][key]:8.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--evaluate", type=Path, default=None, help="checkpoint to evaluate against feedforward")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--curriculum-steps", type=int, default=0,
                        help="policy steps over which plant randomization widens (0: full from the start)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--actuator", choices=ACTUATORS, default="six_spring")
    parser.add_argument("--domain", choices=("real2sim", "main", "pure_piper", "pure_piper_sim2real"),
                        default="real2sim",
                        help="six-spring plant: real2sim hard, main-early, pure_piper, or pure_piper_sim2real")
    parser.add_argument("--initial-gap-m", type=float, default=0.0,
                        help="maximum random initial position gap from reference at reset (m)")
    parser.add_argument("--initial-gap-prob", type=float, default=0.0,
                        help="probability of spawning an episode with a random initial gap")
    parser.add_argument("--initial-gap-rot-deg", type=float, default=0.0,
                        help="maximum random initial rotation gap from reference (deg)")
    parser.add_argument("--static-target-prob", type=float, default=0.0,
                        help="probability of a static single-point target episode (preview=0)")
    parser.add_argument("--failure-position-m", type=float, default=None,
                        help="override position deviation failure threshold (m)")
    parser.add_argument("--failure-rotation-deg", type=float, default=None,
                        help="override rotation deviation failure threshold (deg)")
    parser.add_argument("--pos-asinh-m", type=float, default=None,
                        help="smooth asinh compression scale on actor position error (m); None disables")
    parser.add_argument("--actor-norm-clip", type=float, default=10.0,
                        help="actor input normalizer clip (<=0 disables clipping)")
    parser.add_argument("--far-pos-slope", type=float, default=0.0,
                        help="linear far-field position error slope in imagined reward (1/m)")
    parser.add_argument("--far-rot-slope", type=float, default=0.0,
                        help="linear far-field rotation error slope in imagined reward (1/rad)")
    parser.add_argument("--collect-steps", type=int, default=8, help="simulator steps per iteration")
    parser.add_argument("--noise", type=float, default=0.3, help="collection action noise (action units)")
    parser.add_argument("--warmup-steps", type=int, default=64)
    parser.add_argument("--warmup-noise", type=float, default=1.0)
    parser.add_argument("--replay-steps", type=int, default=256)
    parser.add_argument("--wm-hidden", type=int, default=512)
    parser.add_argument("--wm-lr", type=float, default=3e-4)
    parser.add_argument("--wm-batch", type=int, default=4096)
    parser.add_argument("--wm-horizon", type=int, default=8)
    parser.add_argument("--wm-updates", type=int, default=4)
    parser.add_argument("--wm-pretrain", type=int, default=500)
    parser.add_argument("--wm-clip", type=float, default=10.0)
    parser.add_argument("--horizon", type=int, default=32, help="imagination steps")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--imagine-noise", type=float, default=0.1)
    parser.add_argument("--value-weight", type=float, default=1.0, help="weight of the critic bootstrap at H")
    parser.add_argument("--rotation-weight", type=float, default=1.0,
                        help="weight of the rotation tracking term in the imagined reward")
    parser.add_argument("--quadratic-weight", type=float, default=0.0,
                        help="weight of the squared normalized position/rotation error penalty in the imagined reward")
    parser.add_argument("--init", type=Path, default=None, help="checkpoint to start from (model, actor, critic)")
    parser.add_argument("--init-actor-only", action="store_true",
                        help="load only actor weights from --init; re-calibrate and train a fresh world model")
    parser.add_argument("--resume", action="store_true",
                        help="continue the iteration count and actor LR schedule of the --init checkpoint "
                             "(optimizer state and replay are not restored)")
    parser.add_argument("--blind", action="store_true",
                        help="actor without plant features (world model and critic stay privileged)")
    parser.add_argument("--recurrent", action=argparse.BooleanOptionalAction, default=True,
                        help="actor with the insertion minGRU memory + skip connection (--no-recurrent: MLP)")
    parser.add_argument("--action-observation", action=argparse.BooleanOptionalAction, default=True,
                        help="include the previous action in the actor input (the critic always sees it)")
    parser.add_argument("--step-observation", action=argparse.BooleanOptionalAction, default=True,
                        help="include the reference step T_ref(t-1)^-1 T_ref(t) in the actor input (preview stays)")
    parser.add_argument("--rotation-noise-deg", type=float, default=None,
                        help="override the per-step orientation measurement noise (default 1.5 deg)")
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--actor-clip", type=float, default=1.0)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--critic-epochs", type=int, default=4)
    parser.add_argument("--critic-batches", type=int, default=4)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--eval-envs", type=int, default=2048)
    parser.add_argument("--eval-rollout-steps", type=int, default=1000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.evaluate is not None:
        evaluate(args.evaluate, args.eval_envs, args.eval_rollout_steps, args.device)
        return
    if args.output is None:
        parser.error("--output is required for training")
    if args.resume and args.init is None:
        parser.error("--resume requires --init")
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    trainer = Trainer(args, args.device)
    (args.output / "config.json").write_text(json.dumps({
        "environment": asdict(trainer.cfg), "trajectory": asdict(trainer.trajectory),
        "args": {key: str(value) for key, value in vars(args).items()}}, indent=2, default=str))
    trainer.train()


if __name__ == "__main__":
    main()
