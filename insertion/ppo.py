"""循环 PPO + 空中力旋量观测平滑正则：抑制策略对悬空时自身惯性/振动力波动的反应"""

import copy
import math
from typing import Literal

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.utils import unpad_trajectories

from .env import CURRICULUM_TRUNCATION
from .search_map import ERASE_MAX, MAP_BATCH, MAP_KEYS, MAP_NLL, MapHead, erase_nll
from .spatial_memory import HEIGHT_TARGET, REPLAY

WRENCH_SLICE = slice(7, 13)
SMOOTH_PPO = "insertion.ppo:SmoothPPO"
DEFAULT_ACTOR_MIN_LR = 1e-5
PHASES = 4
GROUP_STEP_MASK = "_group_step_mask"


def step_mean(values: torch.Tensor, mask: torch.Tensor | None, divisor: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    return torch.where(mask, values.reshape_as(mask), 0.).sum() / divisor

# TF32 下 rollout 逐步推理与更新时整段推理的误差经 GRU 累积，旧策略概率失真
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


class SmoothPPO(PPO):
    def __init__(self, actor, critic, *args, smooth_coef: float = 0.0, smooth_force_std: float = 0.5,
                 smooth_moment_std: float = 0.05, phase_coef: float = 0.0, phase_learning_rate: float = 1e-3,
                 map_coef: float = 0.0, map_learning_rate: float = 1e-3, height_coef: float = 0.0,
                 stiffness_coef: float = 0.0, stiffness_learning_rate: float = 1e-3, reference_coef: float = 0.0,
                 actor_min_lr: float = DEFAULT_ACTOR_MIN_LR, critic_learning_rate: float | Literal["actor"] = "actor",
                 **kwargs) -> None:
        if not 0 < actor_min_lr <= 1e-2:
            raise ValueError("actor_min_lr must be in (0, 1e-2]")
        follows_actor = critic_learning_rate == "actor"
        if not follows_actor and (not isinstance(critic_learning_rate, (int, float))
                                  or not 0 < critic_learning_rate < math.inf):
            raise ValueError("critic_learning_rate must be positive and finite or 'actor'")
        if phase_coef > 0:
            # 线性读出 actor 记忆输出；挂在 critic 上：随 critic 保存与多卡同步，且不进入导出的 actor
            critic.phase_head = nn.Linear(actor.rnn.rnn.hidden_size, PHASES)
        if map_coef > 0:
            critic.map_head = MapHead(actor.latent_dim)
        if stiffness_coef > 0:
            critic.stiffness_head = nn.Linear(actor.rnn.rnn.hidden_size, 6)
        super().__init__(actor, critic, *args, **kwargs)
        if self.rnd or self.symmetry:
            raise ValueError("SmoothPPO does not support RND or symmetry extensions")
        # 冻结的参考策略：须在注册记忆钩子前复制，权重在 load 时取自检查点
        self.reference_coef = reference_coef
        self.reference = copy.deepcopy(self._raw_actor).requires_grad_(False) if reference_coef > 0 else None
        # 由 runner 按环境的成组重置设置；>0 时以组内回合回报的相对值作优势，不用 critic
        self.group_size = 0
        self.group_stats: dict[str, float] = {}
        self.smooth_coef = smooth_coef
        self.actor_min_lr = actor_min_lr
        critic_lr = self.learning_rate if follows_actor else critic_learning_rate
        self.smooth_std = torch.tensor([smooth_force_std]*3 + [smooth_moment_std]*3, device=self.device)
        self.phase_coef = phase_coef
        self.map_coef = map_coef
        self.stiffness_coef = stiffness_coef
        if not math.isfinite(height_coef) or height_coef < 0:
            raise ValueError("height_coef must be finite and nonnegative")
        self.height_coef = height_coef
        self.spatial_start = None
        self.search_map = None
        self.memory: torch.Tensor | None = None
        phase_params = list(self.critic.phase_head.parameters()) if phase_coef > 0 else []
        map_params = list(self.critic.map_head.parameters()) if map_coef > 0 else []
        stiffness_params = list(self.critic.stiffness_head.parameters()) if stiffness_coef > 0 else []
        aux_params = set(phase_params + map_params + stiffness_params)
        groups = [{"params": list(self.actor.parameters())},
                  {"params": [p for p in self.critic.parameters() if p not in aux_params], "lr": critic_lr}]
        if phase_params:
            groups.append({"params": phase_params, "lr": phase_learning_rate})
        if map_params:
            groups.append({"params": map_params, "lr": map_learning_rate})
        if stiffness_params:
            groups.append({"params": stiffness_params, "lr": stiffness_learning_rate})
        if aux_params:
            self.actor.rnn.register_forward_hook(self.store_memory)
        self.optimizer = type(self.optimizer)(groups, lr=self.learning_rate)
        self.num_adaptive_groups = 2 if follows_actor else 1
        self.fixed_rates = [g["lr"] for g in self.optimizer.param_groups[self.num_adaptive_groups:]]

    def apply_adaptive_rate(self) -> None:
        for group in self.optimizer.param_groups[:self.num_adaptive_groups]:
            group["lr"] = self.learning_rate

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        saved = loaded_dict.get("optimizer_state_dict")
        groups = self.optimizer.param_groups
        if saved and len(saved["param_groups"]) != len(groups):
            # 旧检查点参数编号同为 actor 在前、critic 在后，仅分组不同，按当前分组重新切分
            ids = [i for group in saved["param_groups"] for i in group["params"]]
            if len(ids) != sum(len(group["params"]) for group in groups):
                raise ValueError("checkpoint optimizer parameter count does not match the model")
            regrouped, start = [], 0
            for group in groups:
                regrouped.append({**saved["param_groups"][0], "params": ids[start:start + len(group["params"])]})
                start += len(group["params"])
            loaded_dict = {**loaded_dict, "optimizer_state_dict": {**saved, "param_groups": regrouped}}
        loaded = super().load(loaded_dict, load_cfg, strict)
        if self.reference is not None:
            # 从普通检查点进入本阶段时以当前 actor 为参考，之后随检查点保存不再漂移
            self.reference.load_state_dict(loaded_dict.get("reference_state_dict", loaded_dict["actor_state_dict"]))
        self.apply_adaptive_rate()
        for group, rate in zip(self.optimizer.param_groups[self.num_adaptive_groups:], self.fixed_rates, strict=True):
            group["lr"] = rate
        return loaded

    def save(self) -> dict:
        saved = super().save()
        if self.reference is not None:
            saved["reference_state_dict"] = self.reference.state_dict()
        return saved

    def store_memory(self, module, inputs, output) -> None:
        del module, inputs
        self.memory = output

    def phase_loss(self, batch, mask=None, divisor=None) -> tuple[torch.Tensor, torch.Tensor]:
        labels = unpad_trajectories(batch.observations["phase"], batch.masks).flatten()
        logits = self._raw_critic.phase_head(self.memory).flatten(0, -2)
        accuracy = step_mean((logits.argmax(-1) == labels).float(), mask, divisor)
        return step_mean(nn.functional.cross_entropy(logits, labels, reduction="none"), mask, divisor), accuracy

    def stiffness_loss(self, batch, mask=None, contact_divisor=None) -> tuple[torch.Tensor, torch.Tensor]:
        # 悬空时刚度不可辨识，只在接触步监督；返回 MSE 与其占标签方差的比例（1 为只会猜均值）
        target = unpad_trajectories(batch.observations["stiffness"], batch.masks)
        weight = 1 - unpad_trajectories(batch.observations["free_air"], batch.masks)
        if mask is not None:
            weight = weight * mask.unsqueeze(-1)
        count = weight.sum().clamp_min(1.) * target.shape[-1]
        squared = ((self._raw_critic.stiffness_head(self.memory) - target).square() * weight).sum()
        mse = squared / (count if mask is None else contact_divisor * target.shape[-1])
        mean = (target * weight).sum((0, 1)) / weight.sum().clamp_min(1.)
        variance = ((target - mean).square() * weight).sum() / count
        return mse, (squared.detach() / count) / variance.clamp_min(1e-6)

    def act(self, obs):
        spatial = getattr(self._raw_actor, "spatial", None)
        if spatial is not None and self.storage.step == 0:
            spatial.initialize(obs["actor"])
            # rollout 在 inference_mode 中，重放的 activation checkpoint 需要普通张量。
            with torch.inference_mode(False):
                self.spatial_start = (spatial.flat_grid.clone(), spatial.coarse.clone())
        actions = super().act(obs)
        if self.map_coef > 0 and self.search_map is not None:
            logits = self._raw_critic.map_head(self.memory.squeeze(0), obs[MAP_NLL])
            self.search_map.pending = ERASE_MAX * torch.sigmoid(logits)
        return actions

    def map_loss(self, batch, mask=None, divisor=None) -> tuple[torch.Tensor, torch.Tensor]:
        # 一步擦除后真实孔位格的 NLL，当前图状态来自 rollout 不回传；最优解为真实后验
        nll = batch.observations.get_non_tensor(MAP_BATCH)[MAP_NLL]
        after, before = erase_nll(self._raw_critic.map_head(self.memory, nll), nll)
        return step_mean(after, mask, divisor), step_mean(before - after, mask, divisor)

    def process_env_step(self, obs, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        # 采样期间冻结归一化，否则存储的旧策略与更新时重算的不一致；整批在 update 末尾合并
        del obs
        if self.group_size:
            self.track_episodes(rewards, dones, extras)
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if not self.group_size and "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1)
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def track_episodes(self, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        # 环境在每轮采样起点成组重置，只统计每个环境的首个回合；其后自动重开的回合不成组，优势置零
        step = self.storage.step
        if step == 0:
            steps, envs = self.storage.num_transitions_per_env, rewards.shape[0]
            self.step_open = torch.zeros(steps, envs, dtype=torch.bool, device=self.device)
            self.episode_open = torch.ones(envs, dtype=torch.bool, device=self.device)
            self.episode_return = torch.zeros(envs, device=self.device)
            self.episode_complete = torch.zeros(envs, dtype=torch.bool, device=self.device)
        open_ = self.episode_open
        self.step_open[step] = open_
        self.episode_return += rewards * open_
        natural = extras["terminal"]["reason"] != CURRICULUM_TRUNCATION
        self.episode_complete |= dones & open_ & natural
        self.episode_open = open_ & ~dones

    def compute_returns(self, obs) -> None:
        if not self.group_size:
            super().compute_returns(obs)
            return
        returns = self.episode_return.view(-1, self.group_size)
        # 组内任一回合未自然结束（课程截断）则整组作废
        usable = self.episode_complete.view(-1, self.group_size).all(1, keepdim=True)
        relative = (returns - returns.mean(1, keepdim=True)) * usable
        spread = relative.abs().amax(1) > 1e-6
        valid_episode = usable.expand_as(returns)
        stats = torch.stack((relative.double().square().sum(), valid_episode.sum(),
                             (returns.double() * valid_episode).sum(), spread.sum(), usable.sum(),
                             relative.new_tensor(usable.numel()), (self.step_open & valid_episode.flatten()).sum(),
                             relative.new_tensor(self.step_open.numel())))
        if self.is_multi_gpu:
            torch.distributed.all_reduce(stats)
        squared, episodes, total_return, signaled, groups, total_groups, steps, total_steps = stats
        # 组内中心化后均值为零，跨卡合并有效回合的平方和与样本数。
        scale = (squared / episodes.clamp_min(1)).sqrt().clamp_min(1e-3).to(relative.dtype)
        self.step_open &= valid_episode.flatten()
        self.storage.advantages.copy_((self.step_open * (relative.flatten() / scale)).unsqueeze(-1))
        self.group_stats = {"group_return": float(total_return / episodes.clamp_min(1)),
                            "group_signal": float(signaled / total_groups), "group_usable": float(groups / total_groups),
                            "group_step_fraction": float(steps / total_steps)}

    def smooth_loss(self, batch, clean_mean: torch.Tensor, mask=None, air_divisor=None) -> torch.Tensor:
        # 仅在悬空步扰动力旋量观测，并只在悬空输出步惩罚动作均值变化；接触时对力的响应不受约束
        obs = batch.observations
        free = obs["free_air"]
        actor_obs = obs["actor"].clone()
        # 与环境振动和传感噪声同步启用，噪声关闭阶段悬空力旋量没有需要忽略的干扰
        actor_obs[..., WRENCH_SLICE] += (torch.randn_like(actor_obs[..., WRENCH_SLICE]) * self.smooth_std
                                         * free * obs["noise_scale"])
        perturbed = obs.clone(False)
        perturbed["actor"] = actor_obs
        mean = self.actor(perturbed, masks=batch.masks, hidden_state=batch.hidden_states[0])
        weight = unpad_trajectories(free, batch.masks)
        if mask is not None:
            weight = weight * mask.unsqueeze(-1)
        divisor = weight.sum().clamp_min(1.) if mask is None else air_divisor
        return ((mean - clean_mean).square().sum(-1, keepdim=True) * weight).sum() / divisor

    def update(self) -> dict[str, float]:
        totals = {"value": 0., "surrogate": 0., "entropy": 0., "smooth": 0., "kl": 0.,
                  "phase": 0., "phase_accuracy": 0., "map": 0., "map_gain": 0.,
                  "stiffness": 0., "stiffness_residual": 0., "reference_kl": 0.}
        recurrent = self.actor.is_recurrent or self.critic.is_recurrent
        generator = (self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
                     if recurrent
                     else self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs))
        # 地图观测占存储大头，整体按轨迹填充会按回合数成倍复制；循环小批次按环境顺序切分，直接取环境切片
        maps = {key: self.storage.observations.pop(key) for key in MAP_KEYS
                if key in self.storage.observations.keys()}
        size = self.storage.num_envs // self.num_mini_batches
        active_steps = self.step_open.clone() if self.group_size else None
        divisor = air_divisor = contact_divisor = None
        if active_steps is not None:
            total = active_steps.sum(dtype=torch.float32)
            air = (active_steps * self.storage.observations["free_air"].squeeze(-1)).sum() if (
                self.smooth_coef > 0 or self.stiffness_coef > 0) else total.new_zeros(())
            counts = torch.stack((total, air, total - air))
            if self.is_multi_gpu:
                torch.distributed.all_reduce(counts)
                counts /= self.gpu_world_size
            # 整轮共用分母，使活跃步数较少的小批次不会自动提高每步权重。
            counts /= self.num_mini_batches
            divisor, air_divisor, contact_divisor = torch.where(counts > 0, counts, 1.)
            if not recurrent:
                self.storage.observations[GROUP_STEP_MASK] = active_steps.unsqueeze(-1)
        if self.spatial_start is not None:
            totals.update(height=0., height_mae_mm=0.)
        updates = 0
        for index, batch in enumerate(generator):
            envs = slice(index % self.num_mini_batches * size, (index % self.num_mini_batches + 1) * size)
            mask = None
            if active_steps is not None:
                mask = active_steps[:, envs] if recurrent else batch.observations.pop(GROUP_STEP_MASK).squeeze(-1)
                count = mask.sum(dtype=torch.float32)
                if self.is_multi_gpu:
                    torch.distributed.all_reduce(count)
                    # 梯度随后按 rank 取平均，故本地分母使用全局有效步数除以卡数。
                    count /= self.gpu_world_size
                if not bool(count > 0):
                    continue

            if self.spatial_start is not None:
                grid, coarse = self.spatial_start
                batch.observations.set_non_tensor(REPLAY, (grid[envs], coarse[envs], self.storage.dones[:, envs, 0].bool()))
            if maps:
                batch.observations.set_non_tensor(MAP_BATCH, {key: value[:, envs] for key, value in maps.items()})
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
            self.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0],
                       stochastic_output=True)
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            distribution_params = self.actor.output_distribution_params
            entropy = self.actor.output_entropy
            clean_mean = self.actor.output_mean

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    # 学习率调度看本批真实 KL 均值，与整轮损失的固定尺度独立。
                    kl_mean = step_mean(self.actor.get_kl_divergence(batch.old_distribution_params,
                                                                    distribution_params), mask,
                                        None if mask is None else count)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    totals["kl"] += kl_mean.item()
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(self.actor_min_lr, self.learning_rate / 1.5)
                        elif 0.0 < kl_mean < self.desired_kl / 2.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    self.apply_adaptive_rate()

            log_ratio = actions_log_prob - batch.old_actions_log_prob.squeeze(-1)
            ratio = torch.exp(log_ratio if mask is None else torch.where(mask, log_ratio, 0.))
            advantages = batch.advantages.squeeze(-1)
            surrogate_loss = step_mean(torch.max(
                -advantages * ratio,
                -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)), mask, divisor)
            value_loss = torch.zeros((), device=self.device)
            if not self.group_size:
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_loss = torch.max((values - batch.returns).pow(2),
                                           (value_clipped - batch.returns).pow(2)).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()
            mean_entropy = step_mean(entropy, mask, divisor)
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * mean_entropy
            reference_kl = torch.zeros((), device=self.device)
            if self.reference is not None:
                with torch.no_grad():
                    hidden = batch.hidden_states[0]
                    if self.group_size and hidden is not None:
                        # 每条成组回放从真实 reset 开始，参考策略用自己的零初始状态。
                        hidden = (tuple(torch.zeros_like(state) for state in hidden) if isinstance(hidden, tuple)
                                  else torch.zeros_like(hidden))
                    self.reference(batch.observations, masks=batch.masks, hidden_state=hidden,
                                   stochastic_output=True)
                ref_params = self.reference.output_distribution_params
                old_params, new_params = ((distribution_params, ref_params) if self.group_size
                                          else (ref_params, distribution_params))
                reference_kl = step_mean(self.actor.get_kl_divergence(old_params, new_params), mask, divisor)
                loss = loss + self.reference_coef * reference_kl
            # 须在平滑正则再次前向覆盖 memory 之前计算
            phase = phase_accuracy = torch.zeros((), device=self.device)
            if self.phase_coef > 0:
                phase, phase_accuracy = self.phase_loss(batch, mask, divisor)
                loss = loss + self.phase_coef * phase
            map_nll = map_gain = torch.zeros((), device=self.device)
            if self.map_coef > 0:
                map_nll, map_gain = self.map_loss(batch, mask, divisor)
                loss = loss + self.map_coef * map_nll
            stiffness = stiffness_residual = torch.zeros((), device=self.device)
            if self.stiffness_coef > 0:
                stiffness, stiffness_residual = self.stiffness_loss(batch, mask, contact_divisor)
                loss = loss + self.stiffness_coef * stiffness
            if self.spatial_start is not None:
                target = unpad_trajectories(batch.observations[HEIGHT_TARGET], batch.masks)
                height_loss, height_error = self._raw_actor.spatial.height_loss(target, mask, divisor)
                loss = loss + self.height_coef * height_loss
                totals["height"] += height_loss.detach().item()
                totals["height_mae_mm"] += height_error.item()
            smooth = torch.zeros((), device=self.device)
            if self.smooth_coef > 0:
                smooth = self.smooth_loss(batch, clean_mean, mask, air_divisor)
                loss = loss + self.smooth_coef * smooth

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            updates += 1

            totals["value"] += value_loss.item()
            totals["surrogate"] += surrogate_loss.item()
            totals["entropy"] += mean_entropy.item()
            totals["smooth"] += smooth.item()
            totals["phase"] += phase.item()
            totals["phase_accuracy"] += phase_accuracy.item()
            totals["map"] += map_nll.item()
            totals["map_gain"] += map_gain.item()
            totals["stiffness"] += stiffness.item()
            totals["stiffness_residual"] += stiffness_residual.item()
            totals["reference_kl"] += reference_kl.item()
        self.spatial_start = None
        if self.group_size and not recurrent:
            self.storage.observations.pop(GROUP_STEP_MASK)
        self.storage.observations.update(maps)
        if not self.group_size:
            observations = self.storage.observations.flatten(0, 1)
            self.actor.update_normalization(observations)
            self.critic.update_normalization(observations)
        # 成组阶段沿用检查点归一化，策略变化由同一套输入变换下的 likelihood 和 KL 衡量。
        if self.is_multi_gpu and self.group_size:
            values = torch.tensor(list(totals.values()), device=self.device)
            torch.distributed.all_reduce(values)
            totals = dict(zip(totals, (values / self.gpu_world_size).tolist(), strict=True))
        self.storage.clear()
        batch_slots = self.num_learning_epochs * self.num_mini_batches
        return {**{key: value / max(1, updates if key == "kl" else batch_slots)
                   for key, value in totals.items()}, **self.group_stats}
