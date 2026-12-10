"""循环 PPO + 空中力旋量观测平滑正则、阶段/刚度/高度辅助头，支持子类经钩子扩展算法"""

import math
from typing import Literal

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.utils import unpad_trajectories

from ..spatial_memory import HEIGHT_TARGET, REPLAY

WRENCH_SLICE = slice(7, 13)
SMOOTH_PPO = "insertion.ppo:SmoothPPO"
DEFAULT_ACTOR_MIN_LR = 1e-5
PHASES = 4


class SmoothPPO(PPO):
    def __init__(self, actor, critic, *args, smooth_coef: float = 0.0, smooth_force_std: float = 0.5,
                 smooth_moment_std: float = 0.05, phase_coef: float = 0.0, phase_learning_rate: float = 1e-3,
                 height_coef: float = 0.0, stiffness_coef: float = 0.0, stiffness_learning_rate: float = 1e-3,
                 actor_min_lr: float = DEFAULT_ACTOR_MIN_LR, critic_learning_rate: float | Literal["actor"] = "actor",
                 **kwargs) -> None:
        # 兼容旧检查点 runner 配置中的已退役参数（仅零值时忽略）
        for legacy in ("map_coef", "map_learning_rate", "reference_coef"):
            kwargs.pop(legacy, None)
        # TF32 下 rollout 逐步推理与更新时整段推理的误差经 GRU 累积，旧策略概率失真
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if not 0 < actor_min_lr <= 1e-2:
            raise ValueError("actor_min_lr must be in (0, 1e-2]")
        follows_actor = critic_learning_rate == "actor"
        if not follows_actor and (not isinstance(critic_learning_rate, (int, float))
                                  or not 0 < critic_learning_rate < math.inf):
            raise ValueError("critic_learning_rate must be positive and finite or 'actor'")
        if phase_coef > 0:
            # 线性读出 actor 记忆输出；挂在 critic 上：随 critic 保存与多卡同步，且不进入导出的 actor
            critic.phase_head = nn.Linear(actor.rnn.rnn.hidden_size, PHASES)
        if stiffness_coef > 0:
            critic.stiffness_head = nn.Linear(actor.rnn.rnn.hidden_size, 6)
        super().__init__(actor, critic, *args, **kwargs)
        if self.rnd or self.symmetry:
            raise ValueError("SmoothPPO does not support RND or symmetry extensions")
        if not math.isfinite(height_coef) or height_coef < 0:
            raise ValueError("height_coef must be finite and nonnegative")
        self.smooth_coef = smooth_coef
        self.actor_min_lr = actor_min_lr
        self.smooth_std = torch.tensor([smooth_force_std] * 3 + [smooth_moment_std] * 3, device=self.device)
        self.phase_coef = phase_coef
        self.stiffness_coef = stiffness_coef
        self.height_coef = height_coef
        self.spatial_start = None
        self.memory: torch.Tensor | None = None

        critic_lr = self.learning_rate if follows_actor else critic_learning_rate
        phase_params = list(self.critic.phase_head.parameters()) if phase_coef > 0 else []
        stiffness_params = list(self.critic.stiffness_head.parameters()) if stiffness_coef > 0 else []
        aux_params = set(phase_params + stiffness_params)
        groups = [{"params": list(self.actor.parameters())},
                  {"params": [p for p in self.critic.parameters() if p not in aux_params], "lr": critic_lr}]
        if phase_params:
            groups.append({"params": phase_params, "lr": phase_learning_rate})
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
            ids = [i for group in saved["param_groups"] for i in group["params"]]
            if len(ids) != sum(len(group["params"]) for group in groups):
                raise ValueError("checkpoint optimizer parameter count does not match the model")
            regrouped, start = [], 0
            for group in groups:
                regrouped.append({**saved["param_groups"][0], "params": ids[start:start + len(group["params"])]})
                start += len(group["params"])
            loaded_dict = {**loaded_dict, "optimizer_state_dict": {**saved, "param_groups": regrouped}}
        loaded = super().load(loaded_dict, load_cfg, strict)
        self.apply_adaptive_rate()
        for group, rate in zip(self.optimizer.param_groups[self.num_adaptive_groups:], self.fixed_rates, strict=True):
            group["lr"] = rate
        return loaded

    def store_memory(self, module, inputs, output) -> None:
        del module, inputs
        self.memory = output

    def phase_loss(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        labels = unpad_trajectories(batch.observations["phase"], batch.masks).flatten()
        logits = self._raw_critic.phase_head(self.memory).flatten(0, -2)
        return nn.functional.cross_entropy(logits, labels), (logits.argmax(-1) == labels).float().mean()

    def stiffness_loss(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        target = unpad_trajectories(batch.observations["stiffness"], batch.masks)
        weight = 1 - unpad_trajectories(batch.observations["free_air"], batch.masks)
        count = weight.sum().clamp_min(1.) * target.shape[-1]
        squared = ((self._raw_critic.stiffness_head(self.memory) - target).square() * weight).sum()
        mse = squared / count
        mean = (target * weight).sum((0, 1)) / weight.sum().clamp_min(1.)
        variance = ((target - mean).square() * weight).sum() / count
        return mse, (squared.detach() / count) / variance.clamp_min(1e-6)

    def act(self, obs):
        spatial = getattr(self._raw_actor, "spatial", None)
        if spatial is not None and self.storage.step == 0:
            spatial.initialize(obs["actor"])
            with torch.inference_mode(False):
                self.spatial_start = (spatial.flat_grid.clone(), spatial.coarse.clone())
        return super().act(obs)

    def process_env_step(self, obs, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        del obs
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1)
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def smooth_loss(self, batch, clean_mean: torch.Tensor) -> torch.Tensor:
        obs = batch.observations
        free = obs["free_air"]
        actor_obs = obs["actor"].clone()
        actor_obs[..., WRENCH_SLICE] += (torch.randn_like(actor_obs[..., WRENCH_SLICE]) * self.smooth_std
                                         * free * obs["noise_scale"])
        perturbed = obs.clone(False)
        perturbed["actor"] = actor_obs
        mean = self.actor(perturbed, masks=batch.masks, hidden_state=batch.hidden_states[0])
        weight = unpad_trajectories(free, batch.masks)
        return ((mean - clean_mean).square().sum(-1, keepdim=True) * weight).sum() / weight.sum().clamp_min(1.)

    def update(self) -> dict[str, float]:
        totals = {"value": 0., "surrogate": 0., "entropy": 0., "smooth": 0., "kl": 0.,
                  "phase": 0., "phase_accuracy": 0., "stiffness": 0., "stiffness_residual": 0.}
        recurrent = self.actor.is_recurrent or self.critic.is_recurrent
        generator = (self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
                     if recurrent
                     else self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs))
        size = self.storage.num_envs // self.num_mini_batches
        if self.spatial_start is not None:
            totals.update(height=0., height_mae_mm=0.)
        updates = 0
        for index, batch in enumerate(generator):
            envs = slice(index % self.num_mini_batches * size, (index % self.num_mini_batches + 1) * size)
            if self.spatial_start is not None:
                grid, coarse = self.spatial_start
                batch.observations.set_non_tensor(REPLAY, (grid[envs], coarse[envs], self.storage.dones[:, envs, 0].bool()))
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
                    kl_mean = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params).mean()
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    totals["kl"] += kl_mean.item()
                    stop = self.adapt_learning_rate(kl_mean, updates)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    self.apply_adaptive_rate()
                    if stop:
                        break

            ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze(-1))
            advantages = batch.advantages.squeeze(-1)
            surrogate_loss = torch.max(
                -advantages * ratio,
                -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)).mean()
            value_loss = self.value_loss(batch)
            mean_entropy = entropy.mean()
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * mean_entropy
            # 须在平滑正则再次前向覆盖 memory 之前计算
            phase = phase_accuracy = torch.zeros((), device=self.device)
            if self.phase_coef > 0:
                phase, phase_accuracy = self.phase_loss(batch)
                loss = loss + self.phase_coef * phase
            stiffness = stiffness_residual = torch.zeros((), device=self.device)
            if self.stiffness_coef > 0:
                stiffness, stiffness_residual = self.stiffness_loss(batch)
                loss = loss + self.stiffness_coef * stiffness
            if self.spatial_start is not None:
                target = unpad_trajectories(batch.observations[HEIGHT_TARGET], batch.masks)
                height_loss, height_error = self._raw_actor.spatial.height_loss(target, None, None)
                loss = loss + self.height_coef * height_loss
                totals["height"] += height_loss.detach().item()
                totals["height_mae_mm"] += height_error.item()
            for name, extra in self.extra_losses(batch, distribution_params, envs).items():
                loss = loss + extra
                totals[name] = totals.get(name, 0.) + extra.item()
            smooth = torch.zeros((), device=self.device)
            if self.smooth_coef > 0:
                smooth = self.smooth_loss(batch, clean_mean)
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
            totals["stiffness"] += stiffness.item()
            totals["stiffness_residual"] += stiffness_residual.item()
        self.spatial_start = None
        totals = self.finish_update(totals)
        self.storage.clear()
        batch_slots = self.num_learning_epochs * self.num_mini_batches
        return {key: value / max(1, updates if key == "kl" else batch_slots) for key, value in totals.items()}

    def adapt_learning_rate(self, kl_mean: torch.Tensor, updates: int) -> bool:
        """按本批跨卡平均 KL 调整学习率（由 rank 0 广播）；返回 True 则提前结束本轮更新"""
        del updates
        if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
                self.learning_rate = max(self.actor_min_lr, self.learning_rate / 1.5)
            elif 0.0 < kl_mean < self.desired_kl / 2.0:
                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        return False

    def extra_losses(self, batch, distribution_params, envs: slice) -> dict[str, torch.Tensor]:
        """子类附加的已加权损失，按名称计入总损失与日志；envs 为本小批次的环境切片"""
        del batch, distribution_params, envs
        return {}

    def value_loss(self, batch) -> torch.Tensor:
        values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
        if self.use_clipped_value_loss:
            value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
            return torch.max((values - batch.returns).pow(2), (value_clipped - batch.returns).pow(2)).mean()
        return (batch.returns - values).pow(2).mean()

    def finish_update(self, totals: dict[str, float]) -> dict[str, float]:
        observations = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(observations)
        self.critic.update_normalization(observations)
        return totals
