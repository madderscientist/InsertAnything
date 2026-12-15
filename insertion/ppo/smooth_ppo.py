"""循环 PPO + 空中力旋量观测平滑正则、阶段/刚度/高度辅助头，支持子类经钩子扩展算法"""

import logging
import math
from typing import Any, Literal

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import split_and_pad_trajectories, unpad_trajectories

from ..model import AR1_REPLAY, HALF_LOG_2PI_E
from ..spatial_memory import HEIGHT_TARGET, REPLAY

WRENCH_SLICE = slice(7, 13)
SMOOTH_PPO = "insertion.ppo:SmoothPPO"
DEFAULT_ACTOR_MIN_LR = 1e-5
PHASES = 4


def _flatten_hidden_states(saved, last_was_done: torch.Tensor) -> list[torch.Tensor] | None:
    if saved is None:
        return None
    return [state.permute(2, 0, 1, 3)[last_was_done].transpose(1, 0).contiguous() for state in saved]


def _select_hidden_states(
    flattened: list[torch.Tensor] | None, traj_idx: torch.Tensor,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    if flattened is None:
        return None
    selected = [state[:, traj_idx, :] for state in flattened]
    return selected[0] if len(selected) == 1 else (selected[0], selected[1])


class SmoothPPO(PPO):
    def __init__(self, actor, critic, *args, smooth_coef: float = 0.0, smooth_force_std: float = 0.5,
                 smooth_moment_std: float = 0.05, phase_coef: float = 0.0, phase_learning_rate: float = 1e-3,
                 height_coef: float = 0.0, stiffness_coef: float = 0.0, stiffness_learning_rate: float = 1e-3,
                 actor_min_lr: float = DEFAULT_ACTOR_MIN_LR, actor_max_lr: float = 1e-2,
                 critic_learning_rate: float | Literal["actor"] = "actor",
                 target_std: float | None = None, entropy_dual_lr: float = 1e-4, entropy_dual_rho: float = 0.01,
                 entropy_alpha_max: float = 0.05, std_lr_scale: float = 1.0,
                 spatial_lr_scale: float = 1.0, spatial_max_grad_norm: float | None = None,
                 **kwargs) -> None:
        # 兼容旧检查点 runner 配置中的已退役参数（仅零值时忽略）
        for legacy in ("map_coef", "map_learning_rate", "reference_coef"):
            kwargs.pop(legacy, None)
        # TF32 下 rollout 逐步推理与更新时整段推理的误差经 GRU 累积，旧策略概率失真
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if not 0 < actor_min_lr <= actor_max_lr <= 1e-1:
            raise ValueError("actor_min_lr and actor_max_lr must satisfy 0 < min <= max <= 1e-1")
        if not math.isfinite(std_lr_scale) or not 0 < std_lr_scale <= 1.0:
            raise ValueError("std_lr_scale must be finite and in (0, 1]")
        if not math.isfinite(spatial_lr_scale) or not 0 < spatial_lr_scale <= 1.0:
            raise ValueError("spatial_lr_scale must be finite and in (0, 1]")
        if spatial_max_grad_norm is not None and (not math.isfinite(spatial_max_grad_norm) or spatial_max_grad_norm <= 0):
            raise ValueError("spatial_max_grad_norm must be None or finite and positive")
        if not (math.isfinite(entropy_dual_lr) and entropy_dual_lr >= 0
                and math.isfinite(entropy_dual_rho) and entropy_dual_rho >= 0
                and math.isfinite(entropy_alpha_max) and entropy_alpha_max >= 0):
            raise ValueError("entropy dual parameters must be finite and nonnegative")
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
        self.actor_min_lr = float(actor_min_lr)
        self.actor_max_lr = float(actor_max_lr)
        self.smooth_std = torch.tensor([smooth_force_std] * 3 + [smooth_moment_std] * 3, device=self.device)
        self.phase_coef = phase_coef
        self.stiffness_coef = stiffness_coef
        self.height_coef = height_coef
        self.spatial_start = None
        self._spatial_buf: tuple[torch.Tensor, torch.Tensor] | None = None
        self.ar1_start_u: torch.Tensor | None = None
        self.ar1_rho: torch.Tensor | None = None
        self.memory: torch.Tensor | None = None
        self.entropy_dual_lr = float(entropy_dual_lr)
        self.entropy_dual_rho = float(entropy_dual_rho)
        self.entropy_alpha_max = float(entropy_alpha_max)
        self.entropy_alpha = 0.0
        self.target_entropy: float | None = None
        self.set_target_std(target_std)

        critic_lr = self.learning_rate if follows_actor else critic_learning_rate
        actor_params = list(self.actor.parameters())
        dist = getattr(self._raw_actor, "distribution", None)
        dist_params = list(dist.parameters()) if dist is not None else []
        dist_set = set(dist_params)
        spatial_mod = getattr(self._raw_actor, "spatial", None)
        spatial_params = list(spatial_mod.parameters()) if spatial_mod is not None else []
        spatial_set = set(spatial_params)
        self.spatial_params = tuple(spatial_params)
        self.actor_main_params = tuple(p for p in actor_params if p not in spatial_set)
        self.spatial_max_grad_norm = (float(self.max_grad_norm) if spatial_max_grad_norm is None
                                      else float(spatial_max_grad_norm))
        self.dist_param_indices = tuple(i for i, p in enumerate(actor_params) if p in dist_set)
        self.spatial_param_indices = tuple(i for i, p in enumerate(actor_params) if p in spatial_set)
        split_std = std_lr_scale < 1.0 and bool(self.dist_param_indices)
        split_spatial = spatial_lr_scale < 1.0 and bool(self.spatial_param_indices)
        self.std_param_indices = self.dist_param_indices if split_std else ()
        self.num_actor_params = len(actor_params)

        phase_head = getattr(self.critic, "phase_head", None)
        stiffness_head = getattr(self.critic, "stiffness_head", None)
        phase_params = list(phase_head.parameters()) if phase_coef > 0 and phase_head is not None else []
        stiffness_params = list(stiffness_head.parameters()) if stiffness_coef > 0 and stiffness_head is not None else []
        aux_params = set(phase_params + stiffness_params)
        # param_groups[0] 保持为全速 actor 主体，确保 rsl_rl.PPO.load 读回主学习率
        excluded = (set(self.dist_param_indices) if split_std else set()) | (
            set(self.spatial_param_indices) if split_spatial else set())
        body_indices = [i for i in range(self.num_actor_params) if i not in excluded]
        groups: list[dict[str, Any]] = [{"params": [actor_params[i] for i in body_indices]}]
        adaptive_scales = [1.0]
        actor_order = list(body_indices)
        if split_std:
            groups.append({"params": dist_params, "lr": self.learning_rate * std_lr_scale})
            adaptive_scales.append(std_lr_scale)
            actor_order.extend(self.dist_param_indices)
        if split_spatial:
            groups.append({"params": spatial_params, "lr": self.learning_rate * spatial_lr_scale})
            adaptive_scales.append(spatial_lr_scale)
            actor_order.extend(self.spatial_param_indices)
        self.actor_param_order = tuple(actor_order)
        groups.append({"params": [p for p in self.critic.parameters() if p not in aux_params], "lr": critic_lr})
        if follows_actor:
            adaptive_scales.append(1.0)
        if phase_params:
            groups.append({"params": phase_params, "lr": phase_learning_rate})
        if stiffness_params:
            groups.append({"params": stiffness_params, "lr": stiffness_learning_rate})
        if aux_params:
            getattr(self.actor, "rnn").register_forward_hook(self.store_memory)
        self.optimizer = type(self.optimizer)(groups, lr=self.learning_rate)
        self.adaptive_scales = tuple(adaptive_scales)
        self.num_adaptive_groups = len(self.adaptive_scales)
        self.fixed_rates = [g["lr"] for g in self.optimizer.param_groups[self.num_adaptive_groups:]]
        if self.schedule == "adaptive":
            self.learning_rate = min(self.actor_max_lr, max(self.actor_min_lr, float(self.learning_rate)))
            self.apply_adaptive_rate()
        self._ar1_mode = getattr(dist, "temporal_mode", "block") == "ar1"
        if dist is not None and hasattr(dist, "temporal_mode"):
            gate = getattr(dist, "gate", None)
            logging.info(
                "gSDE distribution active: temporal_mode=%s, resample_steps=%s, max_rho=%.4f, gate_mode=%s",
                dist.temporal_mode, getattr(dist, "resample_steps", None),
                float(getattr(dist, "max_rho", 0.0)), getattr(gate, "gate_mode", "none"),
            )
        if spatial_mod is not None:
            logging.info(
                "SpatialMemory active: normalize_read=%s, coarse_pooling=%s, coarse_scale=%.1f, "
                "coarse_grad_scale=%.3f, memory_grad_scale=%.3f, spatial_lr_scale=%.3f, spatial_max_grad_norm=%.3f",
                getattr(spatial_mod, "normalize_read", False),
                getattr(spatial_mod, "coarse_pooling", "sum"),
                float(getattr(spatial_mod, "coarse_scale", 0.0)),
                float(getattr(spatial_mod, "coarse_grad_scale", 0.0)),
                float(getattr(spatial_mod, "memory_grad_scale", 0.0)),
                spatial_lr_scale, self.spatial_max_grad_norm,
            )

    def set_target_std(self, target_std: float | None) -> None:
        if target_std is None:
            self.target_entropy = None
            return
        if not math.isfinite(target_std) or target_std <= 0:
            raise ValueError("target_std must be None or finite and positive")
        dist = self._raw_actor.distribution
        assert dist is not None
        self.target_entropy = dist.output_dim * (HALF_LOG_2PI_E + math.log(target_std))

    def apply_adaptive_rate(self) -> None:
        for group, scale in zip(self.optimizer.param_groups[:self.num_adaptive_groups],
                                self.adaptive_scales, strict=True):
            group["lr"] = self.learning_rate * scale

    def save(self) -> dict:
        saved = super().save()
        if self.target_entropy is not None:
            saved["entropy_alpha"] = self.entropy_alpha
        if self.actor_param_order != tuple(range(self.num_actor_params)):
            saved["actor_param_order"] = list(self.actor_param_order)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_optimizer = (load_cfg is None) or bool(load_cfg.get("optimizer", False))
        saved = loaded_dict.get("optimizer_state_dict") if load_optimizer else None
        groups = self.optimizer.param_groups
        if saved:
            saved_sizes = [len(group["params"]) for group in saved["param_groups"]]
            cur_sizes = [len(group["params"]) for group in groups]
            saved_order = loaded_dict.get("actor_param_order")
            need_regroup = (
                saved_sizes != cur_sizes
                or (saved_order is not None and tuple(saved_order) != self.actor_param_order)
            )
            if need_regroup:
                ids = [i for group in saved["param_groups"] for i in group["params"]]
                if len(ids) != sum(cur_sizes):
                    raise ValueError("checkpoint optimizer parameter count does not match the model")
                if saved_order is None:
                    # 历史检查点最多仅拆分过 distribution.log_std 参数组
                    saved_std_split = (
                        bool(self.dist_param_indices)
                        and len(saved["param_groups"][0]["params"]) == self.num_actor_params - len(self.dist_param_indices)
                    )
                    if saved_std_split:
                        dist_set = set(self.dist_param_indices)
                        saved_order = ([i for i in range(self.num_actor_params) if i not in dist_set]
                                       + list(self.dist_param_indices))
                    else:
                        saved_order = list(range(self.num_actor_params))
                if (len(saved_order) != self.num_actor_params
                        or set(saved_order) != set(range(self.num_actor_params))):
                    raise ValueError("invalid checkpoint actor_param_order")
                id_by_orig = dict(zip(saved_order, ids[:self.num_actor_params], strict=True))
                ids = [id_by_orig[orig] for orig in self.actor_param_order] + ids[self.num_actor_params:]
                regrouped, start = [], 0
                for group in groups:
                    regrouped.append({**saved["param_groups"][0], "params": ids[start:start + len(group["params"])]})
                    start += len(group["params"])
                loaded_dict = {**loaded_dict, "optimizer_state_dict": {**saved, "param_groups": regrouped}}
        loaded = super().load(loaded_dict, load_cfg, strict)
        if load_optimizer and self.target_entropy is not None and "entropy_alpha" in loaded_dict:
            self.entropy_alpha = min(self.entropy_alpha_max, max(0.0, float(loaded_dict["entropy_alpha"])))
        if self.schedule == "adaptive":
            self.learning_rate = min(self.actor_max_lr, max(self.actor_min_lr, float(self.learning_rate)))
        self.apply_adaptive_rate()
        for group, rate in zip(self.optimizer.param_groups[self.num_adaptive_groups:], self.fixed_rates, strict=True):
            group["lr"] = rate
        return loaded

    def _global_mean_divisor(self, local_count: torch.Tensor) -> torch.Tensor:
        if not self.is_multi_gpu:
            return local_count.clamp_min(1.)
        total = local_count.detach().to(torch.float32).clone()
        torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
        return total.clamp_min(1.) / self.gpu_world_size

    def store_memory(self, module, inputs, output) -> None:
        del module, inputs
        self.memory = output

    def phase_loss(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        labels = unpad_trajectories(batch.observations["phase"], batch.masks).flatten()
        logits = getattr(self._raw_critic, "phase_head")(self.memory).flatten(0, -2)
        return nn.functional.cross_entropy(logits, labels), (logits.argmax(-1) == labels).float().mean()

    def stiffness_loss(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        target: torch.Tensor = unpad_trajectories(batch.observations["stiffness"], batch.masks)
        free_air: torch.Tensor = unpad_trajectories(batch.observations["free_air"], batch.masks)
        weight: torch.Tensor = torch.ones_like(free_air) - free_air
        local_steps = weight.sum()
        dim = target.shape[-1]
        denom = self._global_mean_divisor(local_steps) * dim
        squared = ((getattr(self._raw_critic, "stiffness_head")(self.memory) - target).square() * weight).sum()
        mse = squared / denom
        with torch.no_grad():
            t_sum = torch.sum(target * weight, dim=(0, 1))
            t_sq_sum = torch.sum(target.square() * weight, dim=(0, 1))
            stats = torch.cat((local_steps.reshape(1), squared.detach().reshape(1), t_sum, t_sq_sum)).to(torch.float64)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
            g_steps = stats[0].clamp_min(1.0)
            g_sq = stats[1]
            g_mean = stats[2:2 + dim] / g_steps
            g_var = ((stats[2 + dim:] / g_steps) - g_mean.square()).mean().clamp_min(1e-6)
            residual = ((g_sq / (g_steps * dim)) / g_var).to(mse.dtype)
        return mse, residual

    def act(self, obs):
        spatial = getattr(self._raw_actor, "spatial", None)
        if spatial is not None and self.storage.step == 0:
            spatial.initialize(obs["actor"])
            assert spatial.coarse is not None
            flat = spatial.flat_grid
            with torch.inference_mode(False):
                if (self._spatial_buf is None
                        or self._spatial_buf[0].shape != flat.shape
                        or self._spatial_buf[0].device != flat.device
                        or self._spatial_buf[0].dtype != flat.dtype):
                    self._spatial_buf = (flat.clone(), spatial.coarse.clone())
                else:
                    self._spatial_buf[0].copy_(flat)
                    self._spatial_buf[1].copy_(spatial.coarse)
                self.spatial_start = self._spatial_buf
        dist = getattr(self._raw_actor, "distribution", None)
        if self._ar1_mode and self.storage.step == 0:
            assert dist is not None
            n = obs["actor"].shape[0]
            obs_device = obs["actor"].device
            with torch.inference_mode(False):
                self.ar1_start_u = (dist.prev_u.clone()
                                    if dist.prev_u is not None and dist.prev_u.shape == (n, dist.output_dim)
                                    else torch.zeros((n, dist.output_dim), dtype=obs["actor"].dtype, device=obs_device))
                steps = self.storage.num_transitions_per_env
                if self.ar1_rho is None or self.ar1_rho.shape[:2] != (steps, n) or self.ar1_rho.device != obs_device:
                    self.ar1_rho = torch.zeros(steps, n, 1, dtype=obs["actor"].dtype, device=obs_device)
        actions = super().act(obs)
        if self._ar1_mode:
            assert dist is not None and self.ar1_rho is not None and dist.last_rho is not None
            self.ar1_rho[self.storage.step].copy_(dist.last_rho)
        return actions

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
        # 开启 F_ref 归一化时，同步按 (F_ref, M_ref) 缩放微扰标准差；RNN 补零步 wrench_scale=0 须置零防 inf*0=NaN
        if "wrench_scale" in obs:
            scale = obs["wrench_scale"]
            std = torch.where(scale > 0, self.smooth_std / scale.clamp_min(1e-6), torch.zeros_like(scale))
        else:
            std = self.smooth_std
        actor_obs[..., WRENCH_SLICE] += (torch.randn_like(actor_obs[..., WRENCH_SLICE]) * std
                                         * free * obs["noise_scale"])
        perturbed = obs.clone(False)
        perturbed["actor"] = actor_obs
        mean = self.actor(perturbed, masks=batch.masks, hidden_state=batch.hidden_states[0])
        weight = unpad_trajectories(free, batch.masks)
        return ((mean - clean_mean).square().sum(-1, keepdim=True) * weight).sum() / self._global_mean_divisor(weight.sum())

    def _recurrent_mini_batches(self):
        # 整轮只切分填充一次，每个 epoch 对环境维随机打乱（成组算法按整组打乱保持组内基线对消），避免按形状顺序连续更新
        storage = self.storage
        if storage.num_transitions_per_env < 2:
            raise ValueError("recurrent PPO requires num_steps_per_env >= 2")
        assert storage.distribution_params is not None
        size = storage.num_envs // self.num_mini_batches
        padded_obs, masks = split_and_pad_trajectories(storage.observations, storage.dones)
        dones = storage.dones.squeeze(-1)
        last_was_done = torch.zeros_like(dones, dtype=torch.bool)
        last_was_done[1:] = dones[:-1].bool()
        last_was_done[0] = True
        last_was_done = last_was_done.permute(1, 0)
        hidden_a = _flatten_hidden_states(storage.saved_hidden_state_a, last_was_done)
        hidden_c = _flatten_hidden_states(storage.saved_hidden_state_c, last_was_done)
        counts = last_was_done.sum(dim=1)
        offsets = counts.cumsum(0) - counts
        total_traj = int(masks.shape[1])
        traj_arange = torch.arange(total_traj, device=self.device)
        group_size = int(getattr(self, "group_size", 0))
        block = (group_size if (group_size > 1 and size % group_size == 0 and storage.num_envs % group_size == 0)
                 else 1)
        block_arange = torch.arange(block, device=self.device) if block > 1 else None
        for _ in range(self.num_learning_epochs):
            if block_arange is not None:
                group_perm = torch.randperm(storage.num_envs // block, device=self.device)
                perm = (group_perm.unsqueeze(1) * block + block_arange).reshape(-1)
            else:
                perm = torch.randperm(storage.num_envs, device=self.device)
            perm_counts = counts[perm]
            perm_cum = perm_counts.cumsum(0)
            traj_perm = traj_arange - torch.repeat_interleave(
                perm_cum - perm_counts - offsets[perm], perm_counts, output_size=total_traj)
            bounds = [0] + perm_cum[size - 1 :: size].tolist()
            for i in range(self.num_mini_batches):
                envs = perm[i * size:(i + 1) * size]
                trajs = traj_perm[bounds[i]:bounds[i + 1]]
                yield envs, RolloutStorage.Batch(
                    observations=padded_obs[:, trajs],
                    actions=storage.actions[:, envs],
                    values=storage.values[:, envs],
                    advantages=storage.advantages[:, envs],
                    returns=storage.returns[:, envs],
                    old_actions_log_prob=storage.actions_log_prob[:, envs],
                    old_distribution_params=tuple(p[:, envs] for p in storage.distribution_params),
                    hidden_states=(_select_hidden_states(hidden_a, trajs), _select_hidden_states(hidden_c, trajs)),
                    masks=masks[:, trajs],
                )

    def update(self) -> dict[str, float]:
        totals: dict[str, float] = {"kl": 0.}
        gpu_totals: dict[str, torch.Tensor] = {
            k: torch.zeros((), dtype=torch.float64, device=self.device)
            for k in ("value", "surrogate", "entropy", "smooth",
                      "phase", "phase_accuracy", "stiffness", "stiffness_residual")
        }
        recurrent = self.actor.is_recurrent or self.critic.is_recurrent
        size = self.storage.num_envs // self.num_mini_batches
        if recurrent:
            batches = self._recurrent_mini_batches()
        else:
            batches = (
                (slice(index % self.num_mini_batches * size, (index % self.num_mini_batches + 1) * size), batch)
                for index, batch in enumerate(
                    self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs))
            )
        if self.ar1_start_u is not None and not recurrent:
            raise ValueError("AR(1) gSDE requires recurrent trajectory batches")
        if self.spatial_params and self.spatial_start is None:
            raise ValueError("SpatialMemory update requires spatial_start captured in act()")
        if self.spatial_start is not None and (self.height_coef > 0 or HEIGHT_TARGET in self.storage.observations):
            gpu_totals["height"] = torch.zeros((), dtype=torch.float64, device=self.device)
            gpu_totals["height_mae_mm"] = torch.zeros((), dtype=torch.float64, device=self.device)
        if self.spatial_params:
            gpu_totals["actor_grad_norm"] = torch.zeros((), dtype=torch.float64, device=self.device)
            gpu_totals["spatial_grad_norm"] = torch.zeros((), dtype=torch.float64, device=self.device)
        ar1_accum: torch.Tensor | None = None
        if self.ar1_start_u is not None:
            # 整轮跨卡无偏累加 [kl_f_sum, kl_f_cnt, kl_s_sum, kl_s_cnt, rho_sum, step_cnt, fine_cnt,
            #   rho_cnt_sum, phys_cnt_cnt, rho_air_sum, phys_air_cnt, log_bstd_sum, bstd_sum, cent_sum, dim_cnt,
            #   kl_bnd_sum, kl_bnd_cnt]
            ar1_accum = torch.zeros(17, dtype=torch.float64, device=self.device)
        if self.target_entropy is not None:
            totals["entropy_alpha"] = 0.
        dist = getattr(self._raw_actor, "distribution", None)
        updates = 0
        kl_steps = 0
        for envs, batch in batches:
            assert (batch.observations is not None and batch.advantages is not None
                    and batch.actions is not None and batch.old_actions_log_prob is not None
                    and batch.old_distribution_params is not None)
            if self.spatial_start is not None:
                grid, coarse = self.spatial_start
                batch.observations.set_non_tensor(REPLAY, (grid[envs], coarse[envs], self.storage.dones[:, envs, 0].bool()))
            rho_mb = None
            if self.ar1_start_u is not None:
                assert self.ar1_rho is not None
                rho_mb = self.ar1_rho[:, envs]
                batch.observations.set_non_tensor(
                    AR1_REPLAY, (batch.actions, rho_mb, self.ar1_start_u[envs], self.storage.dones[:, envs, 0].bool()))
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
            self.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0],
                       stochastic_output=True)
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            distribution_params = self.actor.output_distribution_params
            # smooth_loss 与 target_std 均须作用于确定性基础分布 (μ, σ)，不可混入条件均值 m 或创新尺度 √(1-ρ²)σ
            base_mean = getattr(dist, "base_mean", None)
            clean_mean = self.actor.output_mean if base_mean is None else base_mean
            entropy = dist.base_entropy if dist is not None and hasattr(dist, "base_entropy") else self.actor.output_entropy
            cond_entropy = self.actor.output_entropy

            kl_step: torch.Tensor | None = None
            kl_stop = False
            if self.desired_kl is not None:
                with torch.inference_mode():
                    kl_step = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = kl_step.mean()
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    kl_val = kl_mean.item()
                    kl_bad = not math.isfinite(kl_val) or kl_val > self.desired_kl * 5.0
                    if math.isfinite(kl_val):
                        totals["kl"] += kl_val
                        kl_steps += 1
                    if self.schedule == "adaptive":
                        stop = self.adapt_learning_rate(kl_mean, updates)
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()
                        self.apply_adaptive_rate()
                        kl_stop = stop or kl_bad
                    else:
                        kl_stop = kl_bad

            if ar1_accum is not None and rho_mb is not None:
                self._accumulate_ar1_metrics(ar1_accum, kl_step, rho_mb, batch, dist, distribution_params, cond_entropy)

            if kl_stop:
                # 跨卡一致拦截异常高/非有限 KL 批次，跳过反传避免污染策略参数
                break

            log_ratio = (actions_log_prob - batch.old_actions_log_prob.squeeze(-1)).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            advantages = batch.advantages.squeeze(-1)
            surrogate_loss = torch.max(
                -advantages * ratio,
                -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)).mean()
            value_loss = self.value_loss(batch)
            mean_entropy = entropy.mean()
            entropy_coef = self.entropy_coef
            next_entropy_alpha = self.entropy_alpha
            if self.target_entropy is not None:
                # 增广拉格朗日对偶目标熵：E[H(π)] >= H_target，先计算候选 α，待梯度检查通过后再提交
                with torch.inference_mode():
                    global_entropy = mean_entropy.detach().clone()
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(global_entropy, op=torch.distributed.ReduceOp.SUM)
                        global_entropy /= self.gpu_world_size
                    deficit = self.target_entropy - float(global_entropy)
                    next_entropy_alpha = min(self.entropy_alpha_max,
                                             max(0.0, self.entropy_alpha + self.entropy_dual_lr * deficit))
                entropy_coef = min(self.entropy_alpha_max,
                                   next_entropy_alpha + self.entropy_dual_rho * max(0.0, deficit))
            loss = surrogate_loss + self.value_loss_coef * value_loss - entropy_coef * mean_entropy
            # 须在平滑正则再次前向覆盖 memory 之前计算
            zero = torch.zeros((), device=self.device)
            phase = phase_accuracy = zero
            if self.phase_coef > 0:
                phase, phase_accuracy = self.phase_loss(batch)
                loss = loss + self.phase_coef * phase
            stiffness = stiffness_residual = zero
            if self.stiffness_coef > 0:
                stiffness, stiffness_residual = self.stiffness_loss(batch)
                loss = loss + self.stiffness_coef * stiffness
            height_vals: tuple[torch.Tensor, torch.Tensor] | None = None
            if self.spatial_start is not None:
                spatial = getattr(self._raw_actor, "spatial")
                if self.height_coef > 0:
                    assert batch.masks is not None and spatial.patch_valid is not None
                    target = unpad_trajectories(batch.observations[HEIGHT_TARGET], batch.masks)
                    h_div = self._global_mean_divisor(spatial.patch_valid.sum())
                    height_loss, height_error = spatial.height_loss(target, None, h_div)
                    loss = loss + self.height_coef * height_loss
                    height_vals = (height_loss.detach(), height_error.detach())
                elif HEIGHT_TARGET in batch.observations:
                    # height_coef == 0 时严格断开计算图，避免 Adam 零梯度动量漂移；仅无梯度监控
                    assert batch.masks is not None and spatial.patch_valid is not None
                    with torch.inference_mode():
                        target = unpad_trajectories(batch.observations[HEIGHT_TARGET], batch.masks)
                        h_div = self._global_mean_divisor(spatial.patch_valid.sum())
                        height_loss, height_error = spatial.height_loss(target, None, h_div)
                        height_vals = (height_loss, height_error)
            extra_vals: dict[str, torch.Tensor] = {}
            for name, extra in self.extra_losses(batch, distribution_params, envs).items():
                loss = loss + extra
                extra_vals[name] = extra.detach()
            smooth = zero
            if self.smooth_coef > 0:
                smooth = self.smooth_loss(batch, clean_mean)
                loss = loss + self.smooth_coef * smooth

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            if self.spatial_params:
                # 空间记忆与主干分模块限幅，彻底防止 spatial 梯度挤压 rnn/mlp/std
                actor_norm = nn.utils.clip_grad_norm_(self.actor_main_params, self.max_grad_norm)
                spatial_norm: torch.Tensor | None = nn.utils.clip_grad_norm_(
                    self.spatial_params, self.spatial_max_grad_norm)
                critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                grad_bad = (~(torch.isfinite(actor_norm) & torch.isfinite(spatial_norm)
                              & torch.isfinite(critic_norm))).to(torch.int32)
            else:
                actor_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                spatial_norm = None
                critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                grad_bad = (~(torch.isfinite(actor_norm) & torch.isfinite(critic_norm))).to(torch.int32)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(grad_bad, op=torch.distributed.ReduceOp.MAX)
            if grad_bad.item():
                self.optimizer.zero_grad()
                logging.warning("Skipping optimizer step due to non-finite gradient norm.")
                continue
            self.optimizer.step()
            updates += 1
            if self.target_entropy is not None:
                self.entropy_alpha = next_entropy_alpha
                totals["entropy_alpha"] += entropy_coef
            with torch.no_grad():
                gpu_totals["value"].add_(value_loss.detach())
                gpu_totals["surrogate"].add_(surrogate_loss.detach())
                gpu_totals["entropy"].add_(mean_entropy.detach())
                gpu_totals["smooth"].add_(smooth.detach())
                gpu_totals["phase"].add_(phase.detach())
                gpu_totals["phase_accuracy"].add_(phase_accuracy.detach())
                gpu_totals["stiffness"].add_(stiffness.detach())
                gpu_totals["stiffness_residual"].add_(stiffness_residual.detach())
                if spatial_norm is not None:
                    gpu_totals["actor_grad_norm"].add_(actor_norm.detach())
                    gpu_totals["spatial_grad_norm"].add_(spatial_norm.detach())
                if height_vals is not None:
                    gpu_totals["height"].add_(height_vals[0])
                    gpu_totals["height_mae_mm"].add_(height_vals[1])
                for name, val in extra_vals.items():
                    if name not in gpu_totals:
                        gpu_totals[name] = torch.zeros((), dtype=torch.float64, device=self.device)
                    gpu_totals[name].add_(val)
        self.spatial_start = None
        self.ar1_start_u = None
        if gpu_totals:
            keys = list(gpu_totals)
            stacked = torch.stack([gpu_totals[k] for k in keys])
            if self.is_multi_gpu:
                torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM)
                stacked /= self.gpu_world_size
            for key, val in zip(keys, stacked.cpu().tolist(), strict=True):
                totals[key] = float(val)
        totals = self.finish_update(totals)
        self.storage.clear()
        batch_slots = self.num_learning_epochs * self.num_mini_batches
        result = {key: value / max(1, kl_steps if key == "kl" else updates) for key, value in totals.items()}
        result["update_frac"] = updates / max(1, batch_slots)
        if ar1_accum is not None:
            result.update(self._finalize_ar1_metrics(ar1_accum))
        return result

    @torch.inference_mode()
    def _accumulate_ar1_metrics(self, accum: torch.Tensor, kl_step: torch.Tensor | None,
                                rho_mb: torch.Tensor, batch, dist, distribution_params,
                                cond_entropy: torch.Tensor) -> None:
        assert batch.masks is not None
        if kl_step is None:
            kl_step = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
        rho_2d = rho_mb.squeeze(-1)
        fine = rho_2d <= 0.1 * max(float(getattr(dist, "max_rho", 0.0)), 1e-6)
        free_air = unpad_trajectories(batch.observations["free_air"], batch.masks).squeeze(-1) > 0.5
        phys_cnt = ~free_air
        finite_kl = torch.isfinite(kl_step)
        fine_kl, search_kl = fine & finite_kl, (~fine) & finite_kl
        bnd_kl = (rho_2d[0] > 0.0) & finite_kl[0]
        base_std = getattr(dist, "base_std", None)
        zero = torch.zeros((), dtype=torch.float64, device=accum.device)
        log_bstd_sum = base_std.clamp_min(1e-8).log().sum(dtype=torch.float64) if base_std is not None else zero
        bstd_sum = base_std.sum(dtype=torch.float64) if base_std is not None else zero
        dim_cnt = torch.tensor(float(base_std.numel()) if base_std is not None else 0.0,
                               dtype=torch.float64, device=accum.device)
        accum.add_(torch.stack((
            torch.where(fine_kl, kl_step, 0.0).sum(dtype=torch.float64),
            fine_kl.sum(dtype=torch.float64),
            torch.where(search_kl, kl_step, 0.0).sum(dtype=torch.float64),
            search_kl.sum(dtype=torch.float64),
            rho_2d.sum(dtype=torch.float64),
            torch.tensor(float(rho_2d.numel()), dtype=torch.float64, device=accum.device),
            fine.sum(dtype=torch.float64),
            (rho_2d * phys_cnt).sum(dtype=torch.float64),
            phys_cnt.sum(dtype=torch.float64),
            (rho_2d * free_air).sum(dtype=torch.float64),
            free_air.sum(dtype=torch.float64),
            log_bstd_sum,
            bstd_sum,
            cond_entropy.sum(dtype=torch.float64),
            dim_cnt,
            torch.where(bnd_kl, kl_step[0], 0.0).sum(dtype=torch.float64),
            bnd_kl.sum(dtype=torch.float64),
        )))

    def _finalize_ar1_metrics(self, accum: torch.Tensor) -> dict[str, float]:
        if self.is_multi_gpu:
            torch.distributed.all_reduce(accum, op=torch.distributed.ReduceOp.SUM)
        a = accum.cpu().tolist()
        return {
            "kl_fine": a[0] / max(1.0, a[1]),
            "kl_search": a[2] / max(1.0, a[3]),
            "kl_boundary": a[15] / max(1.0, a[16]),
            "ar1_rho": a[4] / max(1.0, a[5]),
            "ar1_fine_frac": a[6] / max(1.0, a[5]),
            "ar1_rho_contact": a[7] / max(1.0, a[8]),
            "ar1_rho_air": a[9] / max(1.0, a[10]),
            "base_std_geo": math.exp(a[11] / max(1.0, a[14])) if a[14] > 0 else 0.0,
            "base_std": a[12] / max(1.0, a[14]),
            "cond_entropy": a[13] / max(1.0, a[5]),
        }

    def adapt_learning_rate(self, kl_mean: torch.Tensor, updates: int) -> bool:
        """按本批跨卡平均 KL 调整学习率（由 rank 0 广播）；返回 True 则提前结束本轮更新"""
        if self.gpu_global_rank == 0:
            kl_val = float(kl_mean.item())
            min_updates_to_increase = self.num_mini_batches if self.num_learning_epochs > 1 else 1
            if not math.isfinite(kl_val) or kl_val > self.desired_kl * 2.0:
                self.learning_rate = max(self.actor_min_lr, self.learning_rate / 1.5)
            elif updates >= min_updates_to_increase and 0.0 < kl_val < self.desired_kl / 2.0:
                # 第 0 epoch 参数距 θ_old 尚近，KL 天然偏小；满一轮后再允许提速，避免前半轮虚抬 LR 触发后半轮早停
                self.learning_rate = min(self.actor_max_lr, self.learning_rate * 1.5)
        return False

    def extra_losses(self, batch, distribution_params, envs: slice | torch.Tensor) -> dict[str, torch.Tensor]:
        """子类附加的已加权损失，按名称计入总损失与日志；envs 为本小批次的环境索引"""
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
