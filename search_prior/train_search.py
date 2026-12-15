"""随机形状插孔策略从零训练：双卡分布式 PPO，初始化与任务同 main，只换成随机尺寸的插头与插孔

用法（仓库根目录）:
    python -m search_prior.train_search --output runs/search/baseline
"""

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

# 更新批次大小随轨迹长度变化，默认分配器碎片化导致频繁 OOM 重试；须在 CUDA 初始化前设置，worker 子进程继承
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from actuators import ACTUATORS
from insertion.config import (
    MAIN_EARLY_PLANT,
    PIPER_CONTROLLERS,
    PURE_PIPER_PLANT,
    InsertionCfg,
    runner_config,
)
from insertion.contract import contract
from insertion.model import (
    DEFAULT_ACTION_BOUND,
    GSDE_DISTRIBUTION,
    INSERTION_OBS_ENCODING,
    SKIP_RNN_MODEL,
)
from insertion.ppo import DEFAULT_ACTOR_MIN_LR
from insertion.training import atomic_json, supervise, validate_ppo_batch_layout

SEARCH_SHAPES = ("triangle", "hexagon", "l", "rectangle", "dual")
# 三路训练共享对象域（本地 baseline 六弹簧、云端空间记忆六弹簧、远程 PiPER-X 共用）：
# 1) 10 N 孔壁摩擦 + 参考力 F_ref ∈ [max(F_wall, 3), 15] N 全幅归一化与联动奖励；
# 2) 力传感器 3D 软死区 0.5 N / 0.03 N·m + 2% 滞回 + 腕部传感器系球面 1.5 N / 0.20 N·m 零偏 + 0.75 N / 0.10 N·m 姿态相关重力补偿残差；
# 3) 真机级闭环延迟（反馈 10–22 ms，目标 0–15 ms）与导纳内环刚度随机化（600–1000 N/m, 15–30 N·m/rad）；
# 4) 宽初态覆盖（z 50/50 混合 [1,10]/[10,45] mm，倾角每轴 ±25° 角落最大 35.4°，偏航 ±25°，逃逸 45°），按形状独立 ADR 难度同步推进；
# 5) 板面上方 0–10 mm 免深度罚（允许卡阻/假槽抬起重插），高于 10 mm 强单边拉回防飞天；0.6 s 稳态保持（30 步）、8 s 回合与 15% 困难状态重置。
SHARED_DELAY_AND_INNER = dict(
    impedance_delay_ms=(10, 22), target_delay_ms=(0, 15),
    piper_admittance_inner_stiffness=(600.0, 1000.0, 15.0, 30.0),
)
MAIN_EARLY_DOMAIN = dict(
    **MAIN_EARLY_PLANT, plate_friction_min=0.25, plate_friction_max=0.6,
    wall_friction_force=10.0,
    wrench_reference_force_min_n=3.0, wrench_reference_force_max_n=15.0,
    force_deadzone=0.5, moment_deadzone=0.03, wrench_hysteresis_fraction=0.02,
    force_bias=1.5, moment_bias=0.20, wrench_bias_distribution="uniform_magnitude",
    gravity_residual_force_n=0.75, gravity_residual_moment_nm=0.10,
    hard_state_reset_probability=0.15, success_hold_steps=30,
    initial_z_min=0.001, initial_z_max=0.045, initial_z_near_max_m=0.010,
    initial_plane_margin=0.001, workspace_z_max_m=0.070,
    initial_tilt=math.radians(25), initial_yaw=math.radians(25),
    escape_tilt_deg=45.0,
    surface_z_free_m=0.010,
    orientation_free_air_weight=0.15, orientation_far_weight=0.5, z_outer_cost_weight=0.4,
    position_bias=0.002, moment_noise=0.001, grasp_position_error=0.00125,
    rotation_bias=math.radians(1.0),
)
# 执行器独立项：六弹簧末端静摩擦死区 vs PiPER-X 关节库仑静摩擦（对齐 arm_4 实测残余）
SIX_SPRING_STICTION = dict(stiction_force=1.8, stiction_moment_xy=0.12, stiction_moment=0.08)
PIPER_DOMAIN = {
    "impedance_rate_hz": 200.0, **SHARED_DELAY_AND_INNER,
    "piper_joint_friction_nm": (0.45, 0.45, 0.78, 0.10, 0.10, 0.06),
}
# 执行参数对齐真机估计、不随机：延迟取真机实测值，尖端偏置、插头与观测噪声仍随机
PIPER_FIXED_EXECUTION = {"piper_fixed_execution": True, "impedance_delay_ms": (18, 18), "target_delay_ms": (10, 10)}


def parse_critic_lr(value: str) -> float | str:
    return value if value == "actor" else float(value)


def search_config(args: argparse.Namespace) -> InsertionCfg:
    actuator = getattr(args, "actuator", "six_spring")
    override = {}
    if actuator == "piper_x":
        override = {**PIPER_DOMAIN, **(PIPER_FIXED_EXECUTION if getattr(args, "piper_fixed_execution", False) else {}),
                    "piper_controller": getattr(args, "piper_controller", "admittance")}
    elif getattr(args, "pure_piper_plant", False):
        override = {**PURE_PIPER_PLANT, **SHARED_DELAY_AND_INNER, **SIX_SPRING_STICTION}
    else:
        override = SIX_SPRING_STICTION
    return replace(
        InsertionCfg(), **{**MAIN_EARLY_DOMAIN, **override}, actuator=actuator,
        # 奖励权重沿用验证过的 search-8s-load，另加防入孔硬拧、防向上暴抬与卡阻停滞惩罚（不限制向下压入 -dp_z）
        action_change_cost_per_second=0.2, free_air_action_change_cost_per_second=0.6,
        inserted_action_cost_per_second=0.4, excess_action_cost_per_second=0.5,
        # 停滞惩罚：0.7 s 滑窗净推进 < 2.5 mm/s 时连续扣分（已到目标深度保持期免罚），配合 10 mm 自由抬升区迫使卡死状态抬起重插
        stagnation_cost_per_second=2.5,
        stagnation_speed_threshold_mps=0.0025,
        stagnation_window_seconds=0.7,
        # 线性变化成本压不住悬空大幅跳变，低阻尼下激起持续振荡
        free_air_action_change_squared=True,
        # 持续力/力矩随 F_ref 缩放（4.0 / 4.0）；去掉 load_rate_penalty 避免压制贴板摸索（重砸由 30 N 过载罚兜底）
        force_cost_per_second=4.0, moment_cost_per_second=4.0, load_rate_cost_per_second=0.0,
        clearance_curriculum=True, noise_curriculum=True, noise_curriculum_mode="adr",
        physics_cuda_graph=True, observation_cuda_graph=True,
        shapes=SEARCH_SHAPES, shape_randomization=True, rim_probability=args.rim_probability,
        episode_seconds=args.episode_seconds,
        envs_per_shape=args.envs_per_shape, shape_env_counts=(), adaptive_sampling=True,
        spatial_memory=getattr(args, "spatial_memory", False),
        action_observation=getattr(args, "action_observation", False))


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
    if getattr(args, "spatial_memory", False):
        runner["actor"].update(
            spatial_memory=True,
            spatial_normalize=True,
            spatial_coarse_pooling=getattr(args, "spatial_coarse_pooling", "masked_mean"),
            spatial_coarse_grad_scale=getattr(args, "spatial_coarse_grad_scale", 1.0),
            spatial_memory_grad_scale=getattr(args, "spatial_memory_grad_scale", 0.1),
        )
        runner["algorithm"].update(
            height_coef=args.height_coef,
            spatial_lr_scale=getattr(args, "spatial_lr_scale", 0.25),
            spatial_max_grad_norm=getattr(args, "spatial_max_grad_norm", 0.5),
        )
    if not getattr(args, "legacy_encoding", False):
        encoding = [list(g) for g in INSERTION_OBS_ENCODING]
        if getattr(args, "action_observation", False):
            encoding.append(["vec", 13, 19, 10.0, 60.0])
        runner["actor"].update(obs_normalization=False, obs_encoding=encoding,
                               action_bound=list(DEFAULT_ACTION_BOUND))
    distribution = runner["actor"]["distribution_cfg"]
    dist_cfg: dict = {
        "class_name": GSDE_DISTRIBUTION, "init_std": distribution["init_std"],
        "std_range": distribution["std_range"], "resample_steps": args.gsde_resample_steps}
    temporal_mode = getattr(args, "gsde_temporal_mode", "ar1")
    if temporal_mode != "block":
        dist_cfg["temporal_mode"] = temporal_mode
        dist_cfg["gate_mode"] = getattr(args, "gsde_gate_mode", "contact")
        if getattr(args, "gsde_max_rho", None) is not None:
            dist_cfg["max_rho"] = args.gsde_max_rho
    runner["actor"]["distribution_cfg"] = dist_cfg
    actor_max_lr = getattr(args, "actor_max_lr", None)
    if actor_max_lr is None:
        actor_max_lr = 1e-3 if getattr(args, "spatial_memory", False) else 1e-2
    runner["algorithm"].update(num_mini_batches=args.mini_batches,
                               phase_coef=args.phase_coef, phase_learning_rate=args.phase_lr,
                               stiffness_coef=getattr(args, "stiffness_coef", 0.),
                               actor_min_lr=getattr(args, "actor_min_lr", DEFAULT_ACTOR_MIN_LR),
                               actor_max_lr=actor_max_lr,
                               critic_learning_rate=getattr(args, "critic_lr", "actor"),
                               target_std=getattr(args, "target_std", None) or None,
                               std_lr_scale=getattr(args, "std_lr_scale", 1.0))
    return runner


def prepare(args: argparse.Namespace) -> None:
    if args.steps < 2:
        raise ValueError("recurrent PPO requires --steps >= 2")
    for name in ("spatial_coarse_grad_scale", "spatial_memory_grad_scale"):
        val = getattr(args, name, None)
        if val is not None and not (math.isfinite(val) and 0.0 <= val <= 1.0):
            raise ValueError(f"--{name.replace('_', '-')} must be finite and in [0, 1]")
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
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
    parser.add_argument("--actor-max-lr", type=float,
                        help="upper bound for the actor KL learning-rate schedule (default: 1e-3 spatial, 1e-2 pure GRU)")
    parser.add_argument("--critic-lr", type=parse_critic_lr, default="actor", metavar="RATE|actor",
                        help="follow the actor KL schedule (default), or specify a fixed critic learning rate")
    parser.add_argument("--target-std", type=float, default=0.20,
                        help="augmented-Lagrangian target geometric-mean action std floor (0 disables)")
    parser.add_argument("--std-lr-scale", type=float, default=0.8,
                        help="learning-rate scale for distribution.log_std relative to actor body (default: 0.8)")
    parser.add_argument("--gsde-resample-steps", type=int, default=25,
                        help="gSDE exploration matrix resample period in policy steps")
    parser.add_argument("--gsde-temporal-mode", choices=("block", "ar1"), default="ar1",
                        help="gSDE temporal correlation mode: causal contact-gated AR(1) (default) or legacy periodic block")
    parser.add_argument("--gsde-max-rho", type=float,
                        help="override max AR(1) correlation rho in [0, 0.98] when --gsde-temporal-mode=ar1")
    parser.add_argument("--gsde-gate-mode", choices=("contact", "fixed"), default="contact",
                        help="AR(1) correlation gate: causal force/moment contact hysteresis or constant max_rho")
    parser.add_argument("--legacy-encoding", action="store_true",
                        help="use legacy EmpiricalNormalization without radial input/action bounds")
    parser.add_argument("--phase-coef", type=float, default=0.1,
                        help="phase cross-entropy weight on the actor memory (default: 0.1, use 0 to disable)")
    parser.add_argument("--phase-lr", type=float, default=1e-3,
                        help="fixed Adam learning rate of the phase head, independent of the KL schedule")
    parser.add_argument("--action-observation", action="store_true",
                        help="append the previous executed action to the actor observation")
    parser.add_argument("--stiffness-coef", type=float, default=0.0,
                        help="contact-step log-stiffness regression weight on the actor memory (0 disables)")
    parser.add_argument("--spatial-memory", action="store_true",
                        help="learn a locally updated latent grid with a surface-height decoder")
    parser.add_argument("--height-coef", type=float, default=0.5, help="local surface-height auxiliary loss weight")
    parser.add_argument("--spatial-coarse-pooling", choices=("sum", "masked_mean"), default="masked_mean",
                        help="coarse 6x6 pooling mode: written-cell masked mean + coverage (default) or legacy sum/scale")
    parser.add_argument("--spatial-coarse-grad-scale", type=float, default=1.0,
                        help="backward gradient scale on coarse readout to spatial write in [0, 1] (default: 1.0)")
    parser.add_argument("--spatial-memory-grad-scale", type=float, default=0.1,
                        help="backward gradient scale from spatial write into actor minGRU in [0, 1] (default: 0.1)")
    parser.add_argument("--spatial-lr-scale", type=float, default=0.25,
                        help="learning-rate scale for actor.spatial relative to actor body (default: 0.25)")
    parser.add_argument("--spatial-max-grad-norm", type=float, default=0.5,
                        help="independent gradient-norm clip for actor.spatial (default: 0.5)")
    parser.add_argument("--rim-probability", type=float, default=0.5,
                        help="per-episode probability of a raised rim around the opening (default: 0.5)")
    parser.add_argument("--episode-seconds", type=float, default=InsertionCfg.episode_seconds)
    parser.add_argument("--actuator", choices=ACTUATORS, default="six_spring")
    parser.add_argument("--piper-controller", choices=PIPER_CONTROLLERS, default="admittance",
                        help="PiPER-X 200 Hz control law: decoupled inner loop + force admittance (default), "
                             "or decoupled inner loop only")
    parser.add_argument("--pure-piper-plant", action="store_true",
                        help="six_spring with tip COM and PiPER admittance mass/inertia/stiffness/delay ranges")
    parser.add_argument("--piper-fixed-execution", action="store_true",
                        help="PiPER-X arm parameters and control delays at real-robot estimates (no randomization)")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config_path = args.output / "config.json"
    if not config_path.exists():
        prepare(args)
    else:
        existing_meta = json.loads(config_path.read_text())
        existing_env = existing_meta.get("environment", {})
        existing_runner = existing_meta.get("runner", {})
        existing_actor = existing_runner.get("actor", {})
        existing_dist = existing_actor.get("distribution_cfg", {})
        existing_alg = existing_runner.get("algorithm", {})
        existing_mode = existing_dist.get("temporal_mode", "block")
        existing_resamp = int(existing_dist.get("resample_steps", 25))
        default_rho = (existing_resamp - 1.0) / (existing_resamp + 1.0) if existing_resamp > 1 else 0.0
        raw_rho = existing_dist.get("max_rho")
        existing_max_rho = 0.0 if existing_mode == "block" else (default_rho if raw_rho is None else float(raw_rho))
        existing_spatial_clip = existing_alg.get("spatial_max_grad_norm")
        if existing_spatial_clip is None:
            existing_spatial_clip = existing_alg.get("max_grad_norm", 1.0)
        raw_cgs = existing_actor.get("spatial_coarse_grad_scale")
        existing_cgs = (0.0 if existing_actor.get("spatial_detach_coarse", False) else 1.0) if raw_cgs is None else float(raw_cgs)
        raw_mgs = existing_actor.get("spatial_memory_grad_scale")
        existing_mgs = (0.0 if existing_actor.get("spatial_detach_memory", False) else 1.0) if raw_mgs is None else float(raw_mgs)
        argv = sys.argv[1:]
        checks = (
            ("--gsde-temporal-mode", "temporal_mode", args.gsde_temporal_mode, existing_mode),
            ("--gsde-gate-mode", "gate_mode", args.gsde_gate_mode, existing_dist.get("gate_mode", "contact")),
            ("--gsde-max-rho", "max_rho", args.gsde_max_rho, existing_max_rho),
            ("--gsde-resample-steps", "resample_steps", args.gsde_resample_steps, existing_resamp),
            ("--spatial-memory", "spatial_memory", args.spatial_memory, bool(existing_env.get("spatial_memory", False))),
            ("--height-coef", "height_coef", args.height_coef, existing_alg.get("height_coef", 0.0)),
            ("--spatial-coarse-pooling", "spatial_coarse_pooling", args.spatial_coarse_pooling,
             existing_actor.get("spatial_coarse_pooling", "sum")),
            ("--spatial-coarse-grad-scale", "spatial_coarse_grad_scale", args.spatial_coarse_grad_scale, existing_cgs),
            ("--spatial-memory-grad-scale", "spatial_memory_grad_scale", args.spatial_memory_grad_scale, existing_mgs),
            ("--spatial-lr-scale", "spatial_lr_scale", args.spatial_lr_scale, existing_alg.get("spatial_lr_scale", 1.0)),
            ("--spatial-max-grad-norm", "spatial_max_grad_norm", args.spatial_max_grad_norm, existing_spatial_clip),
            ("--actor-min-lr", "actor_min_lr", args.actor_min_lr, existing_alg.get("actor_min_lr", DEFAULT_ACTOR_MIN_LR)),
            ("--actor-max-lr", "actor_max_lr", args.actor_max_lr, existing_alg.get("actor_max_lr", 1e-2)),
        )
        for flag, key, value, existing in checks:
            if any(a == flag or a.startswith(flag + "=") for a in argv):
                mismatch = (
                    not math.isclose(value, existing, rel_tol=1e-9, abs_tol=1e-12)
                    if isinstance(value, (int, float)) and isinstance(existing, (int, float))
                    and not isinstance(value, bool) and not isinstance(existing, bool)
                    else value != existing
                )
                if mismatch:
                    raise ValueError(
                        f"Existing {config_path} uses {key}={existing!r}, conflicting with "
                        f"{flag}={value!r}; use a new --output directory to switch training settings")
    if not args.prepare_only:
        supervise(args.output, "cuda:0")


if __name__ == "__main__":
    main()
