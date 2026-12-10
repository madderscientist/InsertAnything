"""第二阶段 PPO：楔住状态的抬升引导损失（退火）与更紧的 KL/学习率护栏"""

import torch
import torch.nn.functional as F

from insertion.ppo import SmoothPPO

ROUGH_STAGE_PPO = "rough_surface.algorithm:RoughStagePPO"


class RoughStagePPO(SmoothPPO):
    """在 SmoothPPO 更新循环上附加楔住抬升引导损失，并把学习率限制在 [min_lr, max_lr]

    attach_rough_escape 之前与 SmoothPPO 行为一致。
    """

    rough_env = None

    def attach_rough_escape(self, env, *, escape_loss_coef: float, lift_target: float, lift_scale: float,
                            min_lr: float = 1.5e-5, max_lr: float = 5.0e-5,
                            escape_half_life: float = 600.0) -> None:
        self.rough_env = env
        self.escape_loss_coef = float(escape_loss_coef)
        self.escape_half_life = max(1.0, float(escape_half_life))
        self.lift_target = float(lift_target)
        self.lift_scale = float(lift_scale)
        self.min_lr = float(min_lr)
        self.max_lr = float(max_lr)
        self.update_count = 0
        self.active_coef = 0.0
        self.learning_rate = min(self.max_lr, max(self.min_lr, float(self.learning_rate)))
        self.apply_adaptive_rate()
        self.wedge_gates = torch.zeros(
            self.storage.num_transitions_per_env, self.storage.num_envs, device=self.device)

    def act(self, obs):
        if self.rough_env is not None and self.storage.step < self.wedge_gates.shape[0]:
            self.wedge_gates[self.storage.step].copy_(self.rough_env.current_wedge_gate())
        return super().act(obs)

    def update(self) -> dict[str, float]:
        if self.rough_env is not None:
            # 引导权重按半衰期退火到 8% 的下限
            self.active_coef = self.escape_loss_coef * (
                0.08 + 0.92 * (0.5 ** (self.update_count / self.escape_half_life)))
            self.update_count += 1
        return super().update()

    def adapt_learning_rate(self, kl_mean: torch.Tensor, updates: int) -> bool:
        if self.rough_env is None:
            return super().adapt_learning_rate(kl_mean, updates)
        if kl_mean > self.desired_kl * 3.5 and updates > 0:
            self.learning_rate = max(self.min_lr, self.learning_rate / 1.5)
            return True
        if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
                self.learning_rate = max(self.min_lr, self.learning_rate / 1.5)
            elif 0.0 < kl_mean < self.desired_kl / 2.0:
                self.learning_rate = min(self.max_lr, self.learning_rate * 1.3)
        return False

    def extra_losses(self, batch, distribution_params, envs: slice) -> dict[str, torch.Tensor]:
        if self.rough_env is None:
            return {}
        if self.active_coef <= 0:
            return {"wedge_escape": torch.zeros((), device=self.device)}
        # 楔住步上动作均值的 Z 抬升不足量，以 Huber 损失把均值拉向抬升目标
        deficit_z = (self.lift_target - distribution_params[0][..., 2]).clamp_min(0.0) / self.lift_scale
        huber = F.smooth_l1_loss(deficit_z, torch.zeros_like(deficit_z), reduction="none", beta=0.15)
        return {"wedge_escape": self.active_coef * (self.wedge_gates[:, envs] * huber).mean()}
