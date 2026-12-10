"""从检查点恢复训练：模型、优化器、课程进度与环境随机数"""

from dataclasses import fields
import logging

import torch

from ..config import InsertionCfg
from ..env import InsertionEnv
from .checkpoint import load_recovery_checkpoint
from .runner import ContinuousRunner

# 只改变并行布局、随机种子或课程控制方式的字段；其余任何环境字段变化都使旧回合统计失效
LAYOUT_FIELDS = frozenset((
    "envs_per_shape", "shape_env_counts", "adaptive_sampling", "seed", "training",
    "physics_cuda_graph", "observation_cuda_graph",
    "noise_curriculum", "noise_curriculum_mode", "noise_zero_steps", "noise_full_steps",
    "curriculum_steps", "clearance_curriculum",
))


def resume_training(runner: ContinuousRunner, cfg: InsertionCfg, attempt: int,
                    rank: int = 0, world_size: int = 1) -> None:
    if (runner.output / "checkpoint.pt").exists() or (runner.output / "previous.pt").exists():
        saved = load_recovery_checkpoint(runner.output, str(runner.env.device))
        runner.alg.load(saved, None, True)
        runner.current_learning_iteration = saved["iter"]+1
        restore_environment_progress(runner.env, cfg, saved, attempt, rank, world_size)
        logging.info("Resumed iteration %d, policy steps %d; episodes and GRU state reset.",
                     runner.current_learning_iteration, runner.env.policy_steps)


def restore_environment_progress(env: InsertionEnv, cfg: InsertionCfg, saved: dict,
                                 attempt: int, rank: int = 0, world_size: int = 1) -> None:
    env.policy_steps = saved["infos"]["progress"]["policy_steps"]
    source_cfg = saved["infos"]["environment"]
    env.total_transitions = saved["infos"]["progress"].get(
        "transitions", env.policy_steps*source_cfg["envs_per_shape"]*len(source_cfg["shapes"]))
    if env.noise_curriculum is not None:
        source_mode = source_cfg.get("noise_curriculum_mode", "steps")
        if source_mode == "adr" and "noise_curriculum_state" in saved["infos"]:
            env.noise_curriculum.load_state_dict(saved["infos"]["noise_curriculum_state"])
            previous_cfg = InsertionCfg.from_checkpoint(source_cfg)
            if any(getattr(previous_cfg, field.name) != getattr(cfg, field.name)
                   for field in fields(InsertionCfg) if field.name not in LAYOUT_FIELDS):
                env.noise_curriculum.clear_history()
                logging.warning("Environment contract changed. Retaining curriculum difficulty and clearing episode statistics.")
        else:
            logging.info("Starting ADR curriculum from level 0 for updated curriculum config.")
        env.curriculum_pending.clear()
        env.curriculum_cohort = None
        env.curriculum_cohort_seen = None
        env.curriculum_cohort_armed = None
    for index, group in enumerate(env.groups):
        if env.noise_curriculum is not None:
            env.apply_curriculum(group)
        else:
            group.difficulty = min(1., env.policy_steps / cfg.curriculum_steps)
            group.noise_scale = cfg.noise_scale(env.policy_steps)
        if cfg.pose_curriculum_steps is not None and hasattr(group, "pose_difficulty_t"):
            group.pose_difficulty_t.fill_(min(1., env.policy_steps / cfg.pose_curriculum_steps) if cfg.training else 1.)
        seed = cfg.seed + (index * world_size + rank) * 10007 + env.policy_steps + attempt
        group.generator.manual_seed(seed)
        group.reset(torch.arange(group.n, device=group.device))
