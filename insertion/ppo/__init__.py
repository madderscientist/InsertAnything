"""循环 PPO：critic + GAE 优势，悬空力旋量平滑正则与记忆读出辅助头"""

from .smooth_ppo import DEFAULT_ACTOR_MIN_LR, SMOOTH_PPO, SmoothPPO

__all__ = ["DEFAULT_ACTOR_MIN_LR", "SMOOTH_PPO", "SmoothPPO"]
