"""跟随从零训练：六弹簧 real2sim 困难配置，特权 actor，单卡或 torchrun 多卡

用法（仓库根目录）:
    python -m follow.train_follow --output runs/follow/privileged
    torchrun --nproc_per_node 2 -m follow.train_follow --output runs/follow/privileged
"""

import argparse
import json
import logging
import os
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from rsl_rl.runners import OnPolicyRunner

from actuators import ACTUATORS
from insertion.config import (
    MAIN_EARLY_PLANT,
    PPO_DISCOUNT,
    PURE_PIPER_PLANT,
    InsertionCfg,
    runner_config,
)
from insertion.model import GSDE_DISTRIBUTION, SKIP_RNN_MODEL
from insertion.ppo import DEFAULT_ACTOR_MIN_LR
from insertion.training.layout import prepare_runner_config
from insertion.training.runner import configure_runner_logging
from search_prior.train_search import PIPER_DOMAIN, SHARED_DELAY_AND_INNER, SIX_SPRING_STICTION

from .env import FAILURE_PENALTY, MEMORY_DIMS, FollowEnv, follow_contract
from .trajectory import TrajectoryCfg


def follow_trajectory(actuator: str) -> TrajectoryCfg:
    """六弹簧用自由空间 6D 轨迹；PiPER-X 由安全关节箱内的关节角变化经正运动学生成末端轨迹"""
    return TrajectoryCfg(joint_space=True) if actuator == "piper_x" else TrajectoryCfg(z_min_m=0.05, z_max_m=0.13)


def follow_config(args: argparse.Namespace, rank: int) -> InsertionCfg:
    # 孔位估计偏差与孔相关的接触项在跟随中不存在
    domain = {
        "initial_z_max": 0.055, "workspace_z_max_m": 0.070,
        "action_change_cost_per_second": 0.2, "free_air_action_change_cost_per_second": 0.6,
        "action_cost_cap": 12.0, "stiction_moment": 0.03, "stiction_moment_xy": 0.20,
        "damping_ratio_min": 0.45, "damping_ratio_max": 1.1, "plate_friction_min": 0.15,
        "down_mass_min_kg": 0.5, "down_mass_max_kg": 1.0,
        "sensor_tip_min_m": 0.15, "sensor_tip_max_m": 0.25,
        "gain_rotation_rad": 0.1, "impedance_rate_hz": 200.0,
        "impedance_delay_ms": (0, 10), "target_delay_ms": (0, 15),
        "position_bias": 0.0, "rotation_bias": 0.0, "wall_friction_force": 0.0,
        "hard_state_reset_probability": 0.0,
    }
    mode = getattr(args, "domain", "real2sim")
    if args.actuator == "piper_x":
        domain.update(PIPER_DOMAIN, piper_controller="admittance",
                      moment_noise=0.001, grasp_position_error=0.00125)
    elif mode == "pure_piper":
        domain.update(PURE_PIPER_PLANT, moment_noise=0.001, grasp_position_error=0.00125)
    elif mode == "pure_piper_sim2real":
        domain.update(PURE_PIPER_PLANT, **SHARED_DELAY_AND_INNER, **SIX_SPRING_STICTION,
                      force_deadzone=0.5, moment_deadzone=0.03, wrench_hysteresis_fraction=0.02,
                      force_bias=0.5, moment_bias=0.05,
                      moment_noise=0.001, grasp_position_error=0.00125)
    elif mode == "main":
        domain.update(MAIN_EARLY_PLANT)
    return replace(
        InsertionCfg(), **domain, actuator=args.actuator, privileged_actor=not args.blind,
        physics_cuda_graph=True, observation_cuda_graph=True,
        shapes=("square",), shape_env_counts=(), envs_per_shape=args.envs, episode_seconds=args.episode_seconds,
        seed=args.seed + rank * 1000003)


def follow_runner(args: argparse.Namespace) -> dict:
    runner = runner_config(args.steps)
    runner["save_interval"] = args.save_interval
    for name in ("actor", "critic"):
        runner[name].update(class_name=SKIP_RNN_MODEL, rnn_hidden_dim=args.rnn_hidden,
                            hidden_dims=(args.rnn_hidden, args.rnn_hidden // 2))
    runner["actor"]["memory_dims"] = MEMORY_DIMS
    distribution = runner["actor"]["distribution_cfg"]
    runner["actor"]["distribution_cfg"] = {
        "class_name": GSDE_DISTRIBUTION, "init_std": distribution["init_std"],
        "std_range": distribution["std_range"], "resample_steps": 25}
    runner["algorithm"].update(num_mini_batches=args.mini_batches, smooth_coef=0.0,
                               actor_min_lr=DEFAULT_ACTOR_MIN_LR, gamma=args.gamma)
    return runner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=8192, help="environments per GPU")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=128, help="rollout steps per environment")
    parser.add_argument("--mini-batches", type=int, default=8)
    parser.add_argument("--rnn-hidden", type=int, default=256)
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--curriculum-steps", type=int, default=64000,
                        help="policy steps over which the plant randomization widens from nominal to full")
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--actuator", choices=ACTUATORS, default="six_spring")
    parser.add_argument("--domain", choices=("real2sim", "main", "pure_piper", "pure_piper_sim2real"),
                        default="real2sim",
                        help="six-spring plant: real2sim hard, main-early, pure_piper, or pure_piper_sim2real")
    parser.add_argument("--blind", action="store_true", help="actor without plant features")
    parser.add_argument("--gamma", type=float, default=PPO_DISCOUNT)
    parser.add_argument("--failure-penalty", type=float, default=FAILURE_PENALTY)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rank = int(os.getenv("LOCAL_RANK", "0"))
    device = f"cuda:{rank}"
    torch.cuda.set_device(device)
    cfg = follow_config(args, rank)
    torch.manual_seed(cfg.seed)
    trajectory = follow_trajectory(args.actuator)
    runner_cfg = follow_runner(args)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "config.json").write_text(json.dumps({
            "environment": asdict(cfg), "trajectory": asdict(trajectory), "runner": runner_cfg,
            "follow": {**follow_contract(), "failure_penalty": args.failure_penalty},
            "curriculum_steps": args.curriculum_steps,
            "world_size": int(os.getenv("WORLD_SIZE", "1"))}, indent=2, default=str))
    env = FollowEnv(cfg, trajectory, device, args.curriculum_steps)
    env.group.failure_penalty = args.failure_penalty
    runner = OnPolicyRunner(env, prepare_runner_config(runner_cfg),
                            log_dir=str(args.output) if rank == 0 else None, device=device)
    configure_runner_logging(runner)
    runner.learn(args.iterations)


if __name__ == "__main__":
    main()
