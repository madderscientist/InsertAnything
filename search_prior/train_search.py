"""随机形状插孔策略从零训练：双卡分布式 PPO，初始化与任务同 main，只换成随机尺寸的插头与插孔

用法（仓库根目录）:
    python -m search_prior.train_search --output runs/search/baseline
"""

import argparse
from dataclasses import asdict, replace
import logging
import math
import os
from pathlib import Path

# 更新批次大小随轨迹长度变化，默认分配器碎片化导致频繁 OOM 重试；须在 CUDA 初始化前设置，worker 子进程继承
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from insertion import InsertionCfg
from insertion.config import runner_config
from insertion.model import GSDE_DISTRIBUTION, SKIP_RNN_MODEL
from insertion.ppo import DEFAULT_ACTOR_MIN_LR
from train import atomic_json, contract, supervise, validate_ppo_batch_layout

SEARCH_SHAPES = ("triangle", "pentagon", "hexagon", "l", "rectangle", "dual")
# main 早期（1644dab）的对象与初始化域；其后新增的对象非理想性全部关闭
MAIN_EARLY_DOMAIN = dict(
    train_stiffness=(300., 2500., 4., 12.),
    mass_min_kg=0.7, mass_max_kg=1.5, damping_ratio_min=0.8, damping_ratio_max=1.3,
    down_mass_min_kg=0.2, down_mass_max_kg=0.4, plate_friction_min=0.25, plate_friction_max=0.6,
    sensor_tip_min_m=None, target_lowpass=False, rotation_pivot_max_m=0.0, stick_slip_max_pp_m=0.0,
    step_bias_rate_per_second=0.0, vibration_force_min_n=0.0, vibration_force_max_n=0.0,
    stiction_force=0.0, stiction_moment=0.0, stiction_force_z=None, stiction_moment_xy=None,
    stiction_reference_stiffness=None, wall_friction_force=0.0, hard_state_reset_probability=0.0,
    initial_z_max=0.01, workspace_z_max_m=0.03,
    initial_tilt=math.radians(3), initial_yaw=math.radians(15),
    moment_noise=0.001, grasp_position_error=0.00125, rotation_bias=0.0,
)


def parse_critic_lr(value: str) -> float | str:
    return value if value == "actor" else float(value)


def search_config(args: argparse.Namespace) -> InsertionCfg:
    return replace(
        InsertionCfg(), **MAIN_EARLY_DOMAIN,
        # 奖励沿用 search-8s-load，只对齐对象域
        action_change_cost_per_second=0.2, free_air_action_change_cost_per_second=0.6,
        # 停滞惩罚只在板面受阻时触发，空中漂移可规避，从零训练会退化为远离板面游荡
        stagnation_cost_per_second=0.0,
        # 线性变化成本压不住悬空大幅跳变，低阻尼下激起持续振荡
        free_air_action_change_squared=True,
        # 旧权重下确定性策略 90% 回合超 30 N/2 Nm，首次接触力中位 33 N
        force_cost_per_second=4.0, moment_cost_per_second=4.0, load_rate_cost_per_second=1.0,
        clearance_curriculum=True, noise_curriculum=True, noise_curriculum_mode="adr",
        physics_cuda_graph=True, observation_cuda_graph=True,
        shapes=SEARCH_SHAPES, shape_randomization=True, rim_probability=args.rim_probability,
        episode_seconds=args.episode_seconds,
        envs_per_shape=args.envs_per_shape, shape_env_counts=(), adaptive_sampling=True,
        spatial_memory=getattr(args, "spatial_memory", False),
        action_observation=getattr(args, "action_observation", False),
        search_map=args.search_map, search_coverage_reward=args.coverage_reward if args.search_map else 0.,
        # 上限约为噪声满量程名义先验的 2 倍，噪声课程放开前就见过各种先验宽度
        search_map_sigma_min_m=0.0005 if args.search_map else 0.,
        search_map_sigma_max_m=0.003 if args.search_map else 0.)


def search_runner(args: argparse.Namespace) -> dict:
    runner = runner_config(args.steps)
    runner["save_interval"] = 1
    # 部分可观测下 critic 也需记忆：只看当前特权状态的 MLP critic 训练均崩塌
    for name in ("actor", "critic"):
        runner[name].update(class_name=SKIP_RNN_MODEL, rnn_hidden_dim=args.rnn_hidden,
                            hidden_dims=(args.rnn_hidden, args.rnn_hidden // 2))
        if args.rnn_layers is not None:
            runner[name]["rnn_num_layers"] = args.rnn_layers
    if getattr(args, "critic_rnn_layers", None) is not None:
        runner["critic"]["rnn_num_layers"] = args.critic_rnn_layers
    runner["actor"]["search_map"] = args.search_map
    if getattr(args, "spatial_memory", False):
        runner["actor"]["spatial_memory"] = True
        runner["algorithm"]["height_coef"] = args.height_coef
    distribution = runner["actor"]["distribution_cfg"]
    runner["actor"]["distribution_cfg"] = {
        "class_name": GSDE_DISTRIBUTION, "init_std": distribution["init_std"],
        "std_range": distribution["std_range"], "resample_steps": args.gsde_resample_steps}
    # 每卡环境数 × 序列长度 × 256 维记忆的更新显存较大，需更小的 minibatch
    runner["algorithm"].update(num_mini_batches=args.mini_batches,
                               phase_coef=args.phase_coef, phase_learning_rate=args.phase_lr,
                               map_coef=args.map_coef if args.search_map else 0., map_learning_rate=args.map_lr,
                               stiffness_coef=getattr(args, "stiffness_coef", 0.))
    runner["algorithm"].update(actor_min_lr=getattr(args, "actor_min_lr", DEFAULT_ACTOR_MIN_LR),
                               critic_learning_rate=getattr(args, "critic_lr", "actor"))
    return runner


def prepare(args: argparse.Namespace) -> None:
    devices = [f"cuda:{i}" for i in range(args.gpus)]
    cfg = search_config(args)
    runner = search_runner(args)
    metadata = {
        "environment": asdict(cfg), "runner": runner, "contract": contract(cfg, runner),
        "simulation_devices": devices,
        "collection_backend": "distributed" if len(devices) > 1 else "serial",
    }
    validate_ppo_batch_layout(metadata, distributed=len(devices) > 1)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "config.json", metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("runs/search/baseline"))
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--envs-per-shape", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=128,
                        help="rollout steps per environment; also the truncated BPTT horizon")
    parser.add_argument("--mini-batches", type=int, default=16)
    parser.add_argument("--rnn-hidden", type=int, default=256)
    parser.add_argument("--rnn-layers", type=int, help="override both minGRU depths (defaults: actor 1, critic 2)")
    parser.add_argument("--critic-rnn-layers", type=int, help="override the critic minGRU depth independently")
    parser.add_argument("--actor-min-lr", type=float, default=DEFAULT_ACTOR_MIN_LR,
                        help="lower bound for the actor KL learning-rate schedule")
    parser.add_argument("--critic-lr", type=parse_critic_lr, default="actor", metavar="RATE|actor",
                        help="follow the actor KL schedule (default), or specify a fixed critic learning rate")
    parser.add_argument("--gsde-resample-steps", type=int, default=25,
                        help="gSDE exploration matrix resample period in policy steps")
    parser.add_argument("--phase-coef", type=float, default=0.1,
                        help="phase cross-entropy weight on the actor memory (default: 0.1, use 0 to disable)")
    parser.add_argument("--phase-lr", type=float, default=1e-3,
                        help="fixed Adam learning rate of the phase head, independent of the KL schedule")
    parser.add_argument("--action-observation", action="store_true",
                        help="append the previous executed action to the actor observation")
    parser.add_argument("--stiffness-coef", type=float, default=0.0,
                        help="contact-step log-stiffness regression weight on the actor memory (0 disables)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--spatial-memory", action="store_true",
                      help="learn a locally updated latent grid with a surface-height decoder")
    parser.add_argument("--height-coef", type=float, default=0.5, help="local surface-height auxiliary loss weight")
    mode.add_argument("--search-map", action="store_true",
                        help="add the prior-initialized, erase-only hole probability map to the observations")
    parser.add_argument("--map-coef", type=float, default=0.5,
                        help="one-step NLL weight for the map erase head")
    parser.add_argument("--map-lr", type=float, default=1e-3,
                        help="fixed Adam learning rate of the erase head, independent of the KL schedule")
    parser.add_argument("--coverage-reward", type=float, default=5.0,
                        help="with --search-map, potential-shaping weight on the prior mass removed by the learned erasure")
    parser.add_argument("--rim-probability", type=float, default=0.0,
                        help="per-episode probability of a raised rim around the opening")
    parser.add_argument("--episode-seconds", type=float, default=InsertionCfg.episode_seconds)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not (args.output / "config.json").exists():
        prepare(args)
    if not args.prepare_only:
        supervise(argparse.Namespace(output=args.output, resume=True, device="cuda:0",
                                     check_seconds=300., stall_seconds=900., stop_grace_seconds=180.))


if __name__ == "__main__":
    main()
