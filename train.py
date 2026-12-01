"""统一训练入口：支持有限轮次训练、带守护进程的持续训练以及多卡分布式训练"""

import argparse
import copy
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
import json
import logging
import math
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys
import time

import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_callable
from rsl_rl.utils.logger import Logger

from insertion import InsertionCfg, InsertionEnv, TRAIN_SHAPES, runner_config
from insertion.config import REAL2SIM_FIELDS
from insertion.curriculum import adaptive_environment_counts
from insertion.env import CURRICULUM_TRUNCATION, capture_graph


def prepare_runner_config(config: dict) -> dict:
    config = copy.deepcopy(config)
    # mjlab 共享模型配置带有 CNN 字段，RNNModel 初始化前需移除
    for key in ("actor", "critic"):
        config[key].pop("cnn_cfg", None)
    return config


def validate_ppo_batch_layout(metadata: dict, *, distributed: bool, recurrent_batches: bool | None = None) -> None:
    cfg = InsertionCfg.from_checkpoint(metadata["environment"])
    devices = len(metadata.get("simulation_devices", ["cuda:0"]))
    if not devices or any(n % devices for n in cfg.environment_counts):
        raise ValueError("each shape must have a whole number of environments per simulation device")
    if distributed and cfg.envs_per_shape % devices:
        raise ValueError("envs_per_shape must be divisible by the number of distributed PPO ranks")
    config = metadata["runner"]
    batches = config["algorithm"].get("num_mini_batches", 4)
    if type(batches) is not int or batches < 1:
        raise ValueError(f"num_mini_batches must be a positive integer, got {batches!r}")
    per_rank = sum(cfg.environment_counts) // (devices if distributed else 1)
    unit = "environments"
    if recurrent_batches is None:
        recurrent_batches = any(resolve_callable(config[model]["class_name"]).is_recurrent
                                for model in ("actor", "critic"))
    if not recurrent_batches:
        per_rank *= config["num_steps_per_env"]
        unit = "transitions"
    if per_rank % batches:
        raise ValueError(f"{per_rank} {unit} per PPO rank must be divisible by num_mini_batches={batches}")


def validate_training_layout(metadata: dict, device: str) -> None:
    backend = metadata.get("collection_backend", "serial")
    if backend == "distributed":
        from insertion.distributed import validate_layout
        validate_layout(metadata, device)
    elif backend == "serial":
        validate_ppo_batch_layout(metadata, distributed=False)
    else:
        raise ValueError("unknown collection backend")


class GroupedLogger(Logger):
    def log(self, *args, curriculum_logs: dict | None = None, **kwargs) -> None:
        if self.writer is None:
            return
        if curriculum_logs:
            self.ep_extras.append(curriculum_logs)
        labels = {
            f"{key}:" if "/" in key else f"Mean episode {key}:"
            for extras in self.ep_extras for key in extras}
        # Keep upstream metric aggregation intact; only reorder its rendered metric rows.
        output = io.StringIO()
        with redirect_stdout(output):
            super().log(*args, **kwargs)
        lines = output.getvalue().splitlines(keepends=True)
        positions = [i for i, line in enumerate(lines)
                     if line.strip().split(":", 1)[0] + ":" in labels]
        ordered = sorted((lines[i] for i in positions),
                         key=lambda line: line.strip().split(":", 1)[0])
        for index, line in zip(positions, ordered, strict=True):
            lines[index] = line
        print("".join(lines), end="")


def configure_runner_logging(runner: OnPolicyRunner) -> None:
    runner.logger = GroupedLogger(
        log_dir=runner.logger.log_dir, cfg=runner.cfg, env_cfg=runner.env.cfg,
        num_envs=runner.env.num_envs, is_distributed=runner.is_distributed,
        gpu_world_size=runner.gpu_world_size, gpu_global_rank=runner.gpu_global_rank,
        device=runner.device)


def make_runner(env: InsertionEnv, config: dict, log_dir: str | None = None) -> OnPolicyRunner:
    runner = OnPolicyRunner(env, prepare_runner_config(config), log_dir=log_dir, device=str(env.device))
    configure_runner_logging(runner)
    return runner


def environment_config(args: argparse.Namespace) -> InsertionCfg:
    return InsertionCfg(
        shapes=tuple(args.shapes), envs_per_shape=args.envs_per_shape,
        seed=args.seed, episode_seconds=args.episode_seconds,
        enable_timeout=args.enable_timeout,
        rough_surface=args.rough_surface,
        rough_max_amplitude_m=args.rough_max_amplitude,
        rough_wavelength_min_m=args.rough_wavelength_min,
        rough_wavelength_max_m=args.rough_wavelength_max,
        clearance_curriculum=args.clearance_curriculum,
        noise_curriculum=args.noise_curriculum or args.success_noise_curriculum,
        noise_curriculum_mode="success" if args.success_noise_curriculum else "steps",
        physics_cuda_graph=args.physics_cuda_graph,
        observation_cuda_graph=args.observation_cuda_graph,
        position_observation_delay=args.position_observation_delay,
        inserted_load_cost=args.inserted_load_cost,
        moment_noise=args.moment_noise,
        force_bias=args.force_bias, moment_bias=args.moment_bias,
        wrench_bias_distribution=args.wrench_bias_distribution,
        wrench_hysteresis_fraction=args.wrench_hysteresis_fraction,
        stiction_force=args.stiction_force,
        stiction_moment=args.stiction_moment,
        wall_friction_force=args.wall_friction_force,
        grasp_position_error=args.grasp_position_error,
        grasp_z_error=args.grasp_z_error,
        tip_calibration_error=args.tip_calibration_error,
        rotation_bias=math.radians(args.rotation_bias_deg),
        hole_depth_m=args.hole_depth,
        align_goal_z_to_observation=args.align_goal_z_to_observation,
        stagnation_cost_per_second=args.stagnation_cost_per_second,
        xy_outer_cost_weight=args.xy_outer_cost_weight,
        action_cost_cap=args.action_cost_cap,
        adaptive_sampling=args.adaptive_sampling, initial_xy=args.initial_xy,
        workspace_xy_radius_m=args.workspace_xy_radius_m,
        plate_outer_radius_m=args.plate_outer_radius_m,
        success_opening_required=args.success_opening_required,
        initial_z_min=args.initial_z_min, initial_z_max=args.initial_z_max,
        initial_plane_margin=args.initial_plane_margin,
        initial_tilt=math.radians(args.initial_tilt_deg),
        initial_yaw=math.radians(args.initial_yaw_deg),
        noise_zero_steps=100*args.steps, noise_full_steps=800*args.steps,
        target_depth_min_m=args.target_depth_min,
        target_depth_max_fraction=args.target_depth_max_fraction,
    )


def contract(cfg: InsertionCfg, runner: dict | None = None) -> dict:
    lowpass_required = cfg.target_lowpass and cfg.target_lowpass_off_probability < 1
    actor_cfg = (runner or runner_config())["actor"]
    hidden_state = [actor_cfg.get("rnn_num_layers", 1), "batch", actor_cfg.get("rnn_hidden_dim", 128)]
    if cfg.wrench_bias_distribution == "uniform_magnitude":
        bias_contract = {
            "force_bias_max_magnitude_n": cfg.force_bias,
            "moment_bias_max_magnitude_nm": cfg.moment_bias,
            "wrench_bias_sampling": (
                "independent force/moment vectors: uniform magnitude [0,A], isotropic direction "
                "at reset; noise_scale applied; fixed per episode; actor only"),
        }
    else:
        bias_contract = {
            "force_bias_half_range_n": cfg.force_bias,
            "moment_bias_half_range_nm": cfg.moment_bias,
            "wrench_bias_sampling": "independent uniform per axis at reset, fixed per episode; actor only",
        }
    return {
        "version": 1, "actor_dimension": 19 if cfg.action_observation else 13, "action_dimension": 6,
        "policy_period_seconds": 0.02, "quaternion_order": "wxyz",
        "physics_cuda_graph": cfg.physics_cuda_graph,
        "observation_cuda_graph": cfg.observation_cuda_graph,
        "position_observation_delay": {
            "enabled": cfg.position_observation_delay,
            "frames": [0, 1] if cfg.position_observation_delay else [0],
            "sampling": "independent uniform per episode; fixed until reset",
            "channels": "actor dx/dy/dz only; historical full noisy error in fixed hole axes",
            "reset": "replicate initial noisy position error; no history across episodes",
            "clock": "policy-step length only; reads and graph capture do not advance history",
            "quaternion_and_wrench": "current",
            "critic": "clean and current",
        },
        "position_error": (
            "historical target minus estimated tip, in fixed hole axes; see position_observation_delay"
            if cfg.position_observation_delay else "target minus current, in fixed hole axes"),
        "relative_orientation": "inverse(current) * target; canonical unit quaternion",
        "wrench": "gravity-compensated downstream load, in nominal tool axes about nominal tip",
        "inertia_compensated": False,
        "rotation_center": "nominal tool tip",
        "action": "H-frame translation and rotation-vector increment relative to actual tip",
        "translation_limit_m": cfg.translation_limit,
        "rotation_component_limit_rad": cfg.rotation_limit,
        "target_composition": "p_target=p_current+dp; q_target=Exp(dr)*q_current",
        "target_lowpass": {
            "enabled": lowpass_required,
            "deployment_required": lowpass_required,
            "requirement": (
                "deployment MUST pass every policy target through this identical low-pass before the "
                "impedance controller; omitting or retuning it is outside the training distribution"
                if lowpass_required else "none; targets go directly to the impedance controller"),
            "training_off_probability": cfg.target_lowpass_off_probability,
            "training_off_model": (
                "per episode: translation follows a second-order response with wn=min(sqrt(k/m_apparent), 100) "
                "and the impedance damping ratio; rotation steps directly"),
            "form": "critically damped second order per component: a = wn^2*(target-x) - 2*wn*v",
            "translation_natural_frequency_rad_s": cfg.target_lowpass_translation_rad_s,
            "rotation_natural_frequency_rad_s": cfg.target_lowpass_rotation_rad_s,
            "rotation_error": "rotation vector of target * inverse(filtered), H frame, left-multiplied update",
            "input": "latest 50 Hz target held between policy ticks",
            "reset": "filtered pose = measured nominal-tip pose, zero velocity, at each policy start",
            "simulation_integration": "1 kHz semi-implicit Euler",
        },
        "nominal_body_to_tip_m": [0, 0, -0.05 * cfg.scale],
        "nominal_body_to_sensor_m": [0, 0, 0.03 * cfg.scale],
        "filter_seconds": cfg.filter_seconds,
        "training_noise": {
            "curriculum": {
                "enabled": cfg.noise_curriculum,
                "mode": cfg.noise_curriculum_mode,
                "zero_policy_steps": cfg.noise_zero_steps,
                "full_policy_steps": cfg.noise_full_steps,
                "ramp_initial_scale": 0.2,
                "evaluation_scale": 1.0,
                "fixed_errors_sampling": "scale at episode reset, then fixed for the episode",
                "success_window_episodes_per_shape": 1000,
                "success_threshold_per_shape": 0.8,
                "success_scale_increment": 0.1,
                "success_initial_scale": 0.0,
                "success_statistics": "recent completed episodes at current level; all shapes must pass",
                "clearance_curriculum": cfg.clearance_curriculum,
                "clearance_levels_m": list(cfg.active_clearance_levels),
            },
            "position_std_m": cfg.position_noise,
            "rotation_vector_component_std_rad": cfg.rotation_noise,
            "force_std_n": cfg.force_noise,
            "moment_std_nm": cfg.moment_noise,
            "wrench_hysteresis_fraction_of_range": cfg.wrench_hysteresis_fraction,
            "wrench_hysteresis_loop_span_n": cfg.max_force*cfg.wrench_hysteresis_fraction,
            "wrench_hysteresis_loop_span_nm": cfg.max_moment*cfg.wrench_hysteresis_fraction,
            **bias_contract,
            "wrench_bias_distribution": cfg.wrench_bias_distribution,
            "pose_sampling": (
                "position Gaussian sampled at each policy frame, retained with historical error; "
                "rotation Gaussian per observation, current tip orientation"
                if cfg.position_observation_delay else
                "independent Gaussian per observation; current tip pose only"),
            "wrench_sampling": "independent Gaussian per observation after tip transform/filter",
            "grasp_distribution": cfg.grasp_error_distribution,
            "grasp_component_scale_m": cfg.grasp_position_error,
            "grasp_z_component_scale_m": (
                cfg.grasp_position_error if cfg.grasp_z_error is None else cfg.grasp_z_error),
            "grasp_scale_semantics": "std" if cfg.grasp_error_distribution == "gaussian" else "half range",
            "grasp_sampling": "per episode",
            "tip_calibration_half_range_m": cfg.tip_calibration_error,
            "rotation_bias_half_range_rad": cfg.rotation_bias,
            "align_goal_z_to_observation": cfg.align_goal_z_to_observation,
        },
        "force_limit_n": cfg.max_force,
        "moment_limit_nm": cfg.max_moment,
        "workspace_xy_m": cfg.workspace_xy_radius_m,
        "workspace_xy_geometry": "radial_disk",
        "plate_outer_radius_m": cfg.plate_outer_radius_m,
        "plate_coverage": "minimum outer inradius; zero retains legacy footprint",
        "workspace_z_low_m": -cfg.hole_depth_m * cfg.scale,
        "workspace_z_high_m": cfg.workspace_z_max_m * cfg.scale,
        "max_tilt_rad": 0.6108652381980153,
        "hidden_state": hidden_state,
        "training_shapes": list(cfg.shapes),
        "initial_tip_position": {
            "xy_half_range_m": cfg.initial_xy,
            "z_bounds_m": [cfg.initial_z_min, cfg.initial_z_max],
            "whole_peg_plane_margin_m": cfg.initial_plane_margin,
            "xy_curriculum_scaled": True,
        },
        "initial_rotation_vector_half_ranges_rad": [
            cfg.initial_tilt, cfg.initial_tilt, cfg.initial_yaw],
        "shape_environment_counts": list(cfg.environment_counts),
        "adaptive_sampling": cfg.adaptive_sampling,
        "target_depth_bounds_m": list(cfg.target_depth_bounds_m),
        "target_depth_sampling": "uniform per episode" if cfg.fixed_target_depth_m is None else "fixed",
        "depth_success": "reach or exceed target, with existing 0.2 mm tolerance",
        "success_opening_required": cfg.success_opening_required,
        "success_opening": "true physical bottom-center XY inside hole outline, inclusive boundary; circle analytic",
        "success_hold_steps": cfg.success_hold_steps,
        "success_safety_priority": True,
        "xy_cost_radius_fraction": cfg.xy_cost_radius_fraction,
        "xy_outer_cost_weight": cfg.xy_outer_cost_weight,
        "z_outer_cost_weight": cfg.z_outer_cost_weight,
        "inserted_load_cost": {
            "enabled": cfg.inserted_load_cost,
            "activation": f"true physical tip center z < {-cfg.inserted_load_depth_m:g} m; not lowest point",
            "depth_m": cfg.inserted_load_depth_m,
            "force": "filtered nominal-tool force rotated into hole axes, Fx/Fy norm / max_force",
            "moment": "all three filtered nominal-tip moments, norm / max_moment",
            "dead_zones": False,
            "cost": "existing coefficients times squared clamped [0,1] normalized loads",
            "before_insertion": "existing full force/moment norms with configured dead zones",
            "safety": ("terminate_on_overload uses full raw force/moment substep peaks; "
                       "non-terminating step overload penalty/hold-reset applies the same inserted z_weight to hole Fz"),
        },
        "reward_adaptations": (
            "negative dt-scaled running costs; decoupled XY/Z distance; "
            "continuous yaw cost; depth-blended tilt; terminal completion bonus"
        ),
        "timeout_bootstrap": False,
        "impedance_walk": {
            "fraction": cfg.impedance_walk_fraction,
            "rate_per_second": cfg.impedance_walk_rate_per_second,
            "target_interval_seconds": cfg.impedance_walk_interval_seconds,
            "time_constant_seconds": cfg.impedance_walk_time_constant_seconds,
            "nominal_disabled": True,
        },
        "actuator_stiction_deadband": {
            "force_max_n": cfg.stiction_force,
            "force_z_max_n": cfg.stiction_force if cfg.stiction_force_z is None else cfg.stiction_force_z,
            "moment_max_nm": cfg.stiction_moment,
            "moment_xy_max_nm": (
                cfg.stiction_moment if cfg.stiction_moment_xy is None else cfg.stiction_moment_xy),
            "sampling": "independent uniform [0, max] per axis in the gain frame, per episode",
            "reference_stiffness_n_per_m": cfg.stiction_reference_stiffness,
            "stiffness_scaling": "translational deadband times min(1, k / reference_stiffness); none if null",
            "difficulty_scaled": True,
            "nominal_disabled": True,
        },
        "plant_randomization": {
            "equivalent_mass_kg": [cfg.mass_min_kg, cfg.mass_max_kg],
            "mass_sampling": (
                "apparent impedance mass, log-uniform per episode; MuJoCo body stays 0.7-1.5 kg and "
                "receives (body - apparent) * low-pass target acceleration feedforward; damping uses body mass "
                "and acts on velocity relative to the low-pass target"
                if cfg.target_lowpass else "legacy: apparent mass equals MuJoCo body mass 0.7-1.5 kg"),
            "damping_ratio": [cfg.damping_ratio_min, cfg.damping_ratio_max],
            "downstream_sensor_mass_kg": [cfg.down_mass_min_kg, cfg.down_mass_max_kg],
            "downstream_inertial_load": (
                "minus rigid-body inertial wrench of the downstream part (mass at offset COM, rod inertia), "
                "measured at the wrist sensor, in actor wrench"),
            "sensor_to_tip_m": (None if cfg.sensor_tip_min_m is None
                                else [cfg.sensor_tip_min_m, cfg.sensor_tip_max_m]),
            "downstream_com_below_sensor_fraction": [cfg.com_fraction_min, cfg.com_fraction_max],
            "downstream_com_lateral_m": cfg.com_lateral_m,
            "plate_friction": [cfg.plate_friction_min, cfg.plate_friction_max],
            "action_delay_policy_frames": [0, 1, 2],
            "rotation_pivot_max_m": cfg.rotation_pivot_max_m,
            "rotation_pivot_coupling": "tip target += cross(pivot_offset, dr); isotropic pivot direction",
            "stick_slip_peak_to_peak_max_m": cfg.stick_slip_max_pp_m,
            "stick_slip_frequency_hz": [cfg.stick_slip_min_hz, cfg.stick_slip_max_hz],
            "stick_slip": "sinusoidal horizontal impedance-target offset, always active, per episode",
            "step_wrench_bias": {
                "rate_per_second": cfg.step_bias_rate_per_second,
                "force_magnitude_n": [cfg.step_force_bias_min_n, cfg.step_force_bias_max_n],
                "moment_magnitude_nm": [cfg.step_moment_bias_min_nm, cfg.step_moment_bias_max_nm],
                "sampling": "at most one isotropic step per episode, persists until reset; actor only",
            },
        },
        "action_change_cost_per_second": cfg.action_change_cost_per_second,
        "hard_state_reset": {
            "probability": cfg.hard_state_reset_probability,
            "training_only": True,
            "buffer": ("per-shape ring of 4096 true-tip poses sampled from in-contact states at plate/mouth "
                       "(tip_z > -1 mm) after >=2.0 s of an episode; 8 random environments probed per policy step"),
            "restore": ("true tip pose and orientation only; fresh episode randomization, zero velocity, "
                        "zero GRU state; lifted above new rough terrain unless inside the hole opening"),
        },
        "free_air_action_change_cost_per_second": cfg.free_air_action_change_cost_per_second,
        "free_air_action_change_squared": cfg.free_air_action_change_squared,
        "action_change_contact": "privileged true constraint force > 0.05 N within the 20 ms step",
        "motion_vibration_wrench": {
            "force_std_n": [cfg.vibration_force_min_n, cfg.vibration_force_max_n],
            "frequency_hz": [cfg.vibration_min_hz, cfg.vibration_max_hz],
            "damping_ratio": [0.1, 0.3],
            "moment_arm_m": cfg.vibration_moment_arm_m,
            "motion_scaling": ("min(1, (|v_cmd| + arm*|omega_cmd|) / speed_ref) from low-pass target velocity "
                               "(actual tip velocity without low-pass); zero while in true contact"),
            "speed_ref_mps": cfg.vibration_speed_ref_mps,
            "sampling": "independent AR(2) resonator per axis at 50 Hz, per-episode frequency/amplitude; actor only",
        },
        "hole_wall_axial_friction": {
            "force_max_n": cfg.wall_friction_force,
            "activation": "true tip inside hole opening radius, linear ramp from z=-0.5mm to -4.5mm",
            "difficulty_scaled": True,
            "nominal_disabled": True,
        },
        "action_cost_cap": cfg.action_cost_cap,
        "load_cost_cap": cfg.load_cost_cap,
        "stagnation_cost_per_second": cfg.stagnation_cost_per_second,
        "workspace_z_max_m": cfg.workspace_z_max_m,
        "rough_low_spawn_prob": cfg.rough_low_spawn_prob,
        "stagnation_speed_threshold_mps": cfg.stagnation_speed_threshold_mps,
        "stagnation_window_seconds": cfg.stagnation_window_seconds,
        "surface_z_free_m": cfg.surface_z_free_m,
        "terminate_on_overload": cfg.terminate_on_overload,
        "overload_penalty": cfg.overload_penalty,
        "enable_timeout": cfg.enable_timeout,
        "rough_surface": {
            "enabled": cfg.rough_surface,
            "min_amplitude_m": cfg.rough_min_amplitude_m,
            "max_amplitude_m": cfg.rough_max_amplitude_m,
            "wavelength_bounds_m": [cfg.rough_wavelength_min_m, cfg.rough_wavelength_max_m],
            "max_slope_deg": cfg.rough_max_slope_deg,
            "flat_probability": cfg.rough_flat_probability,
            "num_waves": cfg.rough_num_waves,
            "step_jitter": cfg.rough_step_jitter,
            "stepped_prob": cfg.rough_stepped_prob,
        },
        "clearance_definition": "opposing-face dimension difference; each wall offset is half",
        "simulation_only": True,
    }


def atomic_json(path: Path, value: dict) -> None:
    # 先写临时文件再原子替换，避免进程中断留下半截 JSON
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def archive_checkpoint(output: Path, iteration: int) -> Path | None:
    if iteration <= 0 or iteration % 500:
        return None
    directory = output / "checkpoints"
    directory.mkdir(exist_ok=True)
    target = directory / f"checkpoint_{iteration:08d}.pt"
    if target.exists():
        logging.info("Retaining existing periodic checkpoint %s.", target)
        return target
    temporary = target.with_suffix(".pt.tmp")
    shutil.copyfile(output / "checkpoint.pt", temporary)
    temporary.replace(target)
    logging.info("Archived periodic checkpoint %s.", target)
    return target


def health_state(exit_code: int | None, now: float, started: float,
                 heartbeat: dict | None, stall_seconds: float) -> str:
    if exit_code is not None:
        return "exited"
    last_progress = started if heartbeat is None else max(started, heartbeat["timestamp"])
    return "stalled" if now - last_progress > stall_seconds else "running"


def load_recovery_checkpoint(output: Path, device: str) -> dict:
    checkpoint = output / "checkpoint.pt"
    previous = output / "previous.pt"
    for candidate in (checkpoint, previous):
        if not candidate.exists():
            continue
        try:
            saved = torch.load(candidate, weights_only=True, map_location=device)
            if not isinstance(saved, dict) or not {
                "actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter", "infos",
            }.issubset(saved):
                raise ValueError("incomplete recovery checkpoint")
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError, IndexError):
            logging.exception("Cannot read recovery checkpoint %s.", candidate)
            continue
        if candidate == previous:
            logging.warning("Recovering from previous.pt.")
            temporary = output / "checkpoint.pt.tmp"
            shutil.copyfile(previous, temporary)
            if checkpoint.exists():
                checkpoint.replace(output / "rejected_checkpoint.pt")
            temporary.replace(checkpoint)
        return saved
    raise RuntimeError("No readable recovery checkpoint; inspect the explicit errors above.")


class TrainingStopped(Exception):
    pass


def publish_scene(env: InsertionEnv, output: Path, metadata: dict, progress: dict) -> None:
    plants = {}
    for group in env.groups:
        if group.shape in plants:
            continue
        plant_entry = {
            "qpos": group.sim.data.qpos[0].cpu().tolist(),
            "grasp_offset": (group.offset[0]-group.nominal_offset[0]).cpu().tolist(),
            "goal": group.goal[0].cpu().tolist(),
            "wrench": group.wrench[0].cpu().tolist(),
            "stiffness": group.k[0].cpu().tolist(),
            "damping": group.d[0].cpu().tolist(),
            "episode_step": int(group.length[0]),
            "clearance": group.clearance,
            "difficulty": group.difficulty,
            "noise_scale": group.noise_scale,
        }
        if group.surf_slice is not None:
            plant_entry["surface_geom_pos"] = group.sim.model.geom_pos[0, group.surf_slice].cpu().tolist()
            plant_entry["surface_geom_quat"] = group.sim.model.geom_quat[0, group.surf_slice].cpu().tolist()
        plants[group.shape] = plant_entry
    atomic_json(output / "scene.json", {
        **progress, "environment": metadata["environment"], "plants": plants,
    })


class LiveInsertionEnv(InsertionEnv):
    def __init__(self, cfg: InsertionCfg, device: str, output: Path, metadata: dict,
                 publish: bool = True):
        simulation_devices = metadata.get("simulation_devices")
        super().__init__(cfg, device, None if simulation_devices is None
                         else tuple(simulation_devices))
        self.output, self.metadata = output, metadata
        self.publish = publish
        self.last_scene_time = 0.
        self.termination_started = time.time()
        self.termination_counts = {
            shape: torch.zeros(7, dtype=torch.int64, device=self.device)
            for shape in cfg.shapes}
        self.overload_stages = {
            shape: torch.zeros(11, dtype=torch.int64, device=self.device)
            for shape in cfg.shapes}
        self.termination_graph = None
        self.termination_inputs = None
        self.capture_termination_stats = cfg.physics_cuda_graph

    def step(self, actions: torch.Tensor):
        result = super().step(actions)
        self.update_termination_stats(result[2], result[3]["terminal"])
        now = time.monotonic()
        if self.publish and now-self.last_scene_time >= 0.5:
            publish_scene(self, self.output, self.metadata, {
                "timestamp": time.time(), "policy_steps": self.policy_steps,
            })
            self.last_scene_time = now
        return result

    def update_termination_stats(self, dones: torch.Tensor, terminal: dict) -> None:
        if not self.capture_termination_stats:
            self.record_terminations(dones, terminal)
            return
        fields = ("reason", "peak_force", "peak_moment", "tip_z_m", "length", "tilt_rad")
        if self.termination_inputs is None:
            self.termination_inputs = (dones.clone(), {key: terminal[key].clone() for key in fields})
            self.record_terminations(*self.termination_inputs)
            with capture_graph(self.device) as graph:
                self.record_terminations(*self.termination_inputs)
            self.termination_graph = graph
            return
        target_dones, target_terminal = self.termination_inputs
        target_dones.copy_(dones)
        for key in fields:
            target_terminal[key].copy_(terminal[key])
        self.termination_graph.replay()

    def record_terminations(self, dones: torch.Tensor, terminal: dict) -> None:
        offset = 0
        for group in self.groups:
            section = slice(offset, offset+group.n)
            reason = terminal["reason"][section]
            ended = dones[section] & (reason != CURRICULUM_TRUNCATION)
            force = terminal["peak_force"][section] > group.cfg.max_force
            moment = terminal["peak_moment"][section] > group.cfg.max_moment
            masks = (ended, ended & (reason == 1),
                     ended & (reason == 2) & force & ~moment,
                     ended & (reason == 2) & moment & ~force,
                     ended & (reason == 2) & force & moment,
                     ended & (reason == 3), ended & (reason == 4))
            self.termination_counts[group.shape].add_(
                torch.stack(masks).sum(dim=1).to(self.device))
            overload = ended & (reason == 2)
            z = terminal["tip_z_m"][section]
            length = terminal["length"][section]
            tilt = terminal["tilt_rad"][section]
            stages = (
                z > 0.001, (z >= -0.001) & (z <= 0.001),
                (z < -0.001) & (z >= -0.005), z < -0.005,
                length <= 5, (length > 5) & (length <= 25),
                (length > 25) & (length <= 100), length > 100,
                tilt < math.radians(5),
                (tilt >= math.radians(5)) & (tilt < math.radians(15)),
                tilt >= math.radians(15))
            self.overload_stages[group.shape].add_(
                (torch.stack(stages) & overload).sum(dim=1).to(self.device))
            offset += group.n

    def termination_report(self) -> dict:
        names = ("episodes", "success", "force_limit_only", "moment_limit_only",
                 "force_and_moment_limit", "workspace_or_tilt", "timeout")
        stage_names = (
            "above_1mm", "mouth_plus_minus_1mm", "inserted_1_to_5mm", "inserted_beyond_5mm",
            "time_le_0.1s", "time_0.1_to_0.5s", "time_0.5_to_2s", "time_gt_2s",
            "tilt_lt_5deg", "tilt_5_to_15deg", "tilt_ge_15deg")
        return {
            "started": self.termination_started, "timestamp": time.time(),
            "scope": "local worker since restart; all completed episodes, not curriculum window",
            "distributed_rank_zero_only": self.curriculum_distributed,
            "overload_stage_definition": "20ms terminal-step end state, before reset; "
                "depth, time and tilt are separate partitions, not first-impact root causes",
            "overload_stages": {
                shape: dict(zip(stage_names, counts.cpu().tolist(), strict=True))
                for shape, counts in self.overload_stages.items()},
            "shapes": {
                shape: dict(zip(names, counts.cpu().tolist(), strict=True))
                for shape, counts in self.termination_counts.items()},
        }


class ContinuousRunner(OnPolicyRunner):
    env: InsertionEnv

    def __init__(self, env: InsertionEnv, config: dict, output: Path, metadata: dict):
        super().__init__(env, prepare_runner_config(config), str(output), str(env.device))
        configure_runner_logging(self)
        self.env = env
        self.alg.search_map = env.search_map
        self.output, self.metadata = output, metadata
        self.env.curriculum_rollout_steps = config["num_steps_per_env"]
        if env.reset_group_size:
            # 每轮采样恰好是一次成组重置到下一次之间的完整回合
            if config["num_steps_per_env"] != env.max_episode_length or self.alg.normalize_advantage_per_mini_batch:
                raise ValueError("group advantages need one full episode per rollout and global normalization")
            self.alg.group_size = env.reset_group_size
        self.stop_requested = False
        self.last_saved = None

    def save(self, path: str, infos: dict | None = None) -> None:
        del path, infos
        self.env.advance_noise_curriculum()
        for model in (self.alg.actor, self.alg.critic):
            for name, parameter in model.named_parameters():
                if not torch.isfinite(parameter).all():
                    raise FloatingPointError(f"nonfinite trained parameter: {name}")
        progress_key = (self.current_learning_iteration, self.env.policy_steps)
        if self.last_saved == progress_key:
            if self.stop_requested:
                raise TrainingStopped()
            return
        saved = self.alg.save()
        saved["iter"] = self.current_learning_iteration
        saved["infos"] = {
            **self.metadata,
            "progress": {"policy_steps": self.env.policy_steps,
                         "transitions": self.env.total_transitions},
        }
        curriculum = self.env.noise_curriculum
        if curriculum is not None:
            saved["infos"]["noise_curriculum_state"] = curriculum.state_dict()
        cfg = InsertionCfg.from_checkpoint(self.metadata["environment"])
        if cfg.adaptive_sampling:
            saved["infos"]["adaptive_sampling_state"] = json.loads(
                (self.output / "config.json").read_text()).get("adaptive_sampling_state")
        temporary = self.output / "checkpoint.pt.tmp"
        checkpoint = self.output / "checkpoint.pt"
        torch.save(saved, temporary)
        if checkpoint.exists():
            previous = self.output / "previous.pt.tmp"
            shutil.copyfile(checkpoint, previous)
            previous.replace(self.output / "previous.pt")
        temporary.replace(checkpoint)
        archive_checkpoint(self.output, self.current_learning_iteration)
        reward = list(self.logger.rewbuffer)
        memory = self.release_update_cache()
        group = self.env.groups[0]
        clearance, difficulty, noise_scale = group.clearance, group.difficulty, group.noise_scale
        if curriculum is not None:
            clearance = max(curriculum.clearance_for(shape) for shape in cfg.shapes)
            difficulty = curriculum.difficulty
            if curriculum.scale_for(group.shape) is not None:
                noise_scale = curriculum.scale
        progress = {
            "timestamp": time.time(),
            "pid": os.getpid(),
            "iteration": self.current_learning_iteration,
            "policy_steps": self.env.policy_steps,
            "transitions": self.env.total_transitions,
            "mean_episode_reward": sum(reward)/len(reward) if reward else None,
            "learning_rate": self.alg.learning_rate,
            "clearance": clearance,
            "difficulty": difficulty,
            "noise_scale": noise_scale,
            "checkpoint": str(checkpoint),
            "cuda_memory": memory,
            "shape_environment_counts": dict(zip(cfg.shapes, cfg.environment_counts, strict=True)),
            "adaptive_sampling": cfg.adaptive_sampling,
        }
        atomic_json(self.output / "heartbeat.json", progress)
        if isinstance(self.env, LiveInsertionEnv):
            atomic_json(self.output / "termination_counts.json", {
                **self.env.termination_report(),
                "iteration": self.current_learning_iteration,
            })
        publish_scene(self.env, self.output, self.metadata, progress)
        self.last_saved = progress_key
        if self.stop_requested:
            raise TrainingStopped()

    def release_update_cache(self) -> dict:
        memory = {}
        for device in dict.fromkeys(group.device for group in self.env.groups):
            with torch.cuda.device(device):
                allocated = torch.cuda.memory_allocated(device)
                reserved = torch.cuda.memory_reserved(device)
                # 循环 PPO 的变长序列工作区不应挤占下一轮仿真的显存。
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info(device)
                memory[device] = {
                    "allocated_bytes": allocated, "reserved_before_bytes": reserved,
                    "reserved_after_bytes": torch.cuda.memory_reserved(device),
                    "free_bytes": free, "total_bytes": total,
                }
        return memory


def worker(output: Path, device: str, attempt: int) -> None:
    metadata = json.loads((output / "config.json").read_text())
    if metadata.get("collection_backend", "serial") == "distributed":
        from insertion.distributed import run_distributed
        run_distributed(output, device, attempt)
        return
    validate_training_layout(metadata, device)
    cfg = InsertionCfg.from_checkpoint(metadata["environment"])
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed + attempt)
    env = LiveInsertionEnv(cfg, device, output, metadata)
    runner = ContinuousRunner(env, metadata["runner"], output, metadata)
    resume_training(runner, cfg, attempt)

    def request_stop(signum, frame):
        del frame
        logging.info("Stop signal %d: saving after the current PPO iteration.", signum)
        runner.stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        while True:
            runner.learn(1000)
            runner.current_learning_iteration += 1
    except TrainingStopped:
        if runner.logger.writer is not None:
            runner.logger.stop_logging_writer()
        logging.info("Worker stopped after a stop request; atomic checkpoint saved. "
                     "Routine checkpoint saves do not stop training.")


def resume_training(runner: ContinuousRunner, cfg: InsertionCfg, attempt: int,
                    rank: int = 0, world_size: int = 1) -> None:
    if (runner.output / "checkpoint.pt").exists() or (runner.output / "previous.pt").exists():
        saved = load_recovery_checkpoint(runner.output, str(runner.env.device))
        restore_training_state(runner, saved)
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
        if source_mode in ("success", "adr") or source_cfg.get("clearance_curriculum", False):
            if ("noise_curriculum_state" in saved["infos"]
                    and source_cfg.get("clearance_curriculum", False) == cfg.clearance_curriculum
                    and (source_mode == "adr") == (cfg.noise_curriculum_mode == "adr")):
                env.noise_curriculum.load_state_dict(saved["infos"]["noise_curriculum_state"])
                previous_cfg = InsertionCfg.from_checkpoint(source_cfg)
                changed_fields = (
                    "success_hold_steps", "success_opening_required",
                    "position_observation_delay", "inserted_load_cost", "inserted_load_depth_m",
                    "workspace_xy_radius_m", "plate_outer_radius_m", "initial_xy",
                    "force_bias", "moment_bias", "wrench_bias_distribution", "wrench_hysteresis_fraction",
                    "moment_noise",
                    "stiction_force", "stiction_moment", "wall_friction_force",
                    "grasp_position_error", "grasp_z_error", "tip_calibration_error",
                    "rotation_bias", "hole_depth_m", "align_goal_z_to_observation",
                    "target_depth_min_m", "target_depth_max_fraction",
                    "stagnation_cost_per_second", "stagnation_window_seconds",
                    "stagnation_speed_threshold_mps", "surface_z_free_m",
                    "xy_cost_radius_fraction", "xy_outer_cost_weight", "z_outer_cost_weight",
                    "load_cost_cap", "terminate_on_overload", "overload_penalty",
                    "enable_timeout", "rough_surface", "rough_max_amplitude_m",
                    "rough_wavelength_min_m", "rough_wavelength_max_m",
                    "action_cost_cap",
                    "initial_z_min", "initial_tilt", "initial_yaw", "initial_plane_margin",
                    "episode_seconds",
                    *REAL2SIM_FIELDS, "mass_max_kg", "damping_ratio_max", "down_mass_min_kg",
                    "plate_friction_max",
                )
                if any(getattr(previous_cfg, key) != getattr(cfg, key) for key in changed_fields):
                    env.noise_curriculum.clear_history()
                    logging.warning("Environment contract changed. Retaining curriculum difficulty and clearing episode statistics.")
            else:
                logging.info("Resetting success curriculum to level 0 for updated curriculum config.")
        else:
            logging.info("Migrating step-based noise curriculum to success-based level 0.")
        env.curriculum_pending.clear()
        env.curriculum_cohort = None
        env.curriculum_cohort_seen = None
        env.curriculum_cohort_armed = None
    for index, group in enumerate(env.groups):
        if env.noise_curriculum is not None:
            env.apply_curriculum(group)
        else:
            group.difficulty = min(1., env.policy_steps/cfg.curriculum_steps)
            group.noise_scale = cfg.noise_scale(env.policy_steps)
        seed = cfg.seed + (index*world_size + rank)*10007 + env.policy_steps + attempt
        group.generator.manual_seed(seed)
        group.walk_generator.manual_seed(seed + 500003)
        if cfg.reset_group_size:
            group.reset_grouped(cfg.reset_group_size)
        else:
            group.reset(torch.arange(group.n, device=group.device))
    env.group_step = 0
    if cfg.search_map:
        env.reset_search_map(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))


def restore_training_state(runner: ContinuousRunner, saved: dict,
                           cfg: InsertionCfg | None = None) -> None:
    del cfg
    runner.alg.load(saved, None, True)


def registered_worker_pid(output: Path) -> int:
    pid = json.loads((output / "processes.json").read_text())["worker_pid"]
    command = Path(f"/proc/{pid}/cmdline")
    if not command.exists():
        raise ProcessLookupError(f"registered worker PID {pid} is no longer running; retry after recovery")
    arguments = command.read_bytes().decode().split("\0")
    if "--worker" not in arguments or str(output) not in arguments:
        raise RuntimeError("registered PID is not this run's training worker; refusing to signal it")
    return pid


def resize_training(output: Path, envs_per_shape: int) -> None:
    output = output.resolve()
    metadata = json.loads((output / "config.json").read_text())
    cfg = replace(InsertionCfg.from_checkpoint(metadata["environment"]),
                  envs_per_shape=envs_per_shape, shape_env_counts=())
    validate_training_layout({**metadata, "environment": asdict(cfg)}, "cuda:0")
    pid = registered_worker_pid(output)
    timestamp = time.time_ns()
    atomic_json(output / f"config_before_resize_{timestamp}.json", metadata)
    atomic_json(output / f"resize_{timestamp}.json", {
        "timestamp": time.time(), "worker_pid": pid,
        "from_envs_per_shape": metadata["environment"]["envs_per_shape"],
        "to_envs_per_shape": envs_per_shape,
        "retained": ["actor", "critic", "normalization", "optimizer", "curriculum"],
    })
    metadata.update(environment=asdict(cfg), contract=contract(cfg, metadata.get("runner")))
    metadata.pop("adaptive_sampling_state", None)
    atomic_json(output / "config.json", metadata)
    logging.warning("Resize prepared; requesting a graceful handoff from worker PID %d.", pid)
    os.kill(pid, signal.SIGTERM)


def adapt_training_layout(output: Path, iteration: int) -> bool:
    metadata = json.loads((output / "config.json").read_text())
    cfg = InsertionCfg.from_checkpoint(metadata["environment"])
    if not cfg.adaptive_sampling:
        return False
    state = metadata.get("adaptive_sampling_state") or {}
    if iteration - state.get("iteration", -30) < 30:
        return False
    saved = load_recovery_checkpoint(output, "cpu")
    curriculum = saved["infos"]["noise_curriculum_state"]
    level = curriculum.get("level")
    windows = curriculum["windows"]
    if state.get("level") != level or any(len(windows[s]) < 1000 for s in cfg.shapes):
        metadata["adaptive_sampling_state"] = {
            **(state if state.get("level") == level else {}),
            "level": level, "iteration": iteration,
        }
        atomic_json(output / "config.json", metadata)
        return False
    failures = [1-sum(windows[s])/len(windows[s]) for s in cfg.shapes]
    previous = state.get("failures", failures)
    smoothed = [0.8*a+0.2*b for a, b in zip(previous, failures, strict=True)]
    unit = len(metadata.get("simulation_devices", ["cuda:0"]))
    counts = adaptive_environment_counts(cfg.environment_counts, smoothed, unit)
    state = {"level": level, "iteration": iteration, "failures": smoothed}
    metadata["adaptive_sampling_state"] = state
    # 重启会丢弃未完成的 ADR 回合队列，小幅调整不值得
    if all(abs(n - old) < 0.1 * old for n, old in zip(counts, cfg.environment_counts, strict=True)):
        atomic_json(output / "config.json", metadata)
        return False
    updated = replace(cfg, shape_env_counts=counts)
    metadata.update(environment=asdict(updated), contract=contract(updated, metadata.get("runner")))
    atomic_json(output / f"sampling_{iteration}.json", {
        **state, "shapes": cfg.shapes, "from": cfg.environment_counts, "to": counts,
    })
    pid = registered_worker_pid(output)
    atomic_json(output / "config.json", metadata)
    logging.warning("Adaptive sampling handoff: %s -> %s; retaining total %d.",
                    cfg.environment_counts, counts, sum(counts))
    os.kill(pid, signal.SIGTERM)
    return True


def stop_worker(process: subprocess.Popen, grace_seconds: float) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            logging.error("Worker PID %d exceeded stop grace; killing this child only.", process.pid)
            process.kill()
            process.wait()


def supervise(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    if args.resume:
        if not (output / "config.json").is_file():
            raise FileNotFoundError("resume requires an existing run config.json")
        metadata = json.loads((output / "config.json").read_text())
    else:
        cfg = environment_config(args)
        config = runner_config(args.steps)
        config["save_interval"] = 1
        metadata = {
            "environment": asdict(cfg), "runner": config, "contract": contract(cfg, config),
            "simulation_devices": args.simulation_devices or [args.device],
            "collection_backend": "distributed" if args.distributed_ppo else "serial",
        }
    validate_training_layout(metadata, args.device)
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output / "config.json", metadata)
    if (output / "STOP").exists():
        raise RuntimeError("STOP exists; remove this run's STOP file before explicitly resuming")
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        del frame
        stopping = True
        logging.info("Supervisor received stop signal %d.", signum)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    start = time.time()
    next_check = start + args.check_seconds
    attempt = 0
    process = None
    with (output / "supervisor.jsonl").open("a", buffering=1) as events:
        def record(kind: str, **details) -> None:
            event = {"timestamp": time.time(), "kind": kind, **details}
            events.write(json.dumps(event, allow_nan=False) + "\n")
            logging.info("%s", event)

        try:
            while not stopping and not (output / "STOP").exists():
                with (output / "training.log").open("a", buffering=1) as log:
                    started = time.time()
                    process = subprocess.Popen([
                        sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
                        "--output", str(output), "--device", args.device,
                        "--attempt", str(attempt),
                    ], stdout=log, stderr=subprocess.STDOUT)
                    atomic_json(output / "processes.json", {
                        "supervisor_pid": os.getpid(), "worker_pid": process.pid,
                        "attempt": attempt, "started": started,
                    })
                    record("started", pid=process.pid, attempt=attempt)
                    handoff = False
                    while not stopping and not (output / "STOP").exists():
                        heartbeat_path = output / "heartbeat.json"
                        heartbeat = (json.loads(heartbeat_path.read_text())
                                     if heartbeat_path.exists() else None)
                        now = time.time()
                        state = health_state(process.poll(), now, started, heartbeat, args.stall_seconds)
                        if now >= next_check:
                            record("scheduled_check", state=state, pid=process.pid,
                                   elapsed_seconds=now-start, heartbeat=heartbeat)
                            next_check += args.check_seconds
                        if state != "running":
                            record("layout_handoff" if handoff else "anomaly",
                                   state=state, exit_code=process.poll(),
                                   pid=process.pid, heartbeat=heartbeat)
                            stop_worker(process, args.stop_grace_seconds)
                            break
                        if (not handoff and heartbeat is not None
                                and heartbeat["timestamp"] >= started):
                            handoff = adapt_training_layout(output, heartbeat["iteration"])
                        time.sleep(3)
                    if stopping or (output / "STOP").exists():
                        stop_worker(process, args.stop_grace_seconds)
                        record("stopped", pid=process.pid, exit_code=process.poll())
                        break
                attempt += 1
                delay = 0 if handoff else 30
                record("restarting", attempt=attempt, delay_seconds=delay,
                       checkpoint_exists=(output / "checkpoint.pt").exists())
                for _ in range(delay):
                    if stopping or (output / "STOP").exists():
                        break
                    time.sleep(1)
        finally:
            if process is not None:
                stop_worker(process, args.stop_grace_seconds)


def run_finite(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = environment_config(args)
    config = runner_config(args.steps)
    metadata = {"environment": asdict(cfg), "runner": config, "contract": contract(cfg, config),
                "simulation_devices": args.simulation_devices or [args.device],
                "collection_backend": "distributed" if args.distributed_ppo else "serial"}
    validate_training_layout(metadata, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "config.json", metadata)
    if args.distributed_ppo:
        from insertion.distributed import run_distributed
        run_distributed(args.output.resolve(), args.device, iterations=args.iterations)
        return
    env = InsertionEnv(cfg, args.device,
                       None if args.simulation_devices is None else tuple(args.simulation_devices))
    env.curriculum_rollout_steps = config["num_steps_per_env"]
    runner = make_runner(env, config, str(args.output))
    runner.learn(args.iterations)
    env.advance_noise_curriculum()
    saved_infos = {
        **metadata,
        "progress": {"policy_steps": env.policy_steps, "transitions": env.total_transitions},
    }
    if env.noise_curriculum is not None:
        saved_infos["noise_curriculum_state"] = env.noise_curriculum.state_dict()
    runner.save(str(args.output / "checkpoint.pt"), infos=saved_infos)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/insertion"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--simulation-devices", nargs="+",
                        help="distribute geometry groups across these devices; PPO uses --device")
    parser.add_argument("--distributed-ppo", action="store_true",
                        help="one local collector/PPO worker per GPU, with synchronized gradients")
    parser.add_argument("--iterations", type=int, default=None,
                        help="run a fixed number of PPO iterations; omit for continuous supervised training")
    parser.add_argument("--envs-per-shape", type=int, default=64)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episode-seconds", type=float, default=8.0)
    parser.add_argument("--enable-timeout", action=argparse.BooleanOptionalAction, default=True,
                        help="terminate episodes at --episode-seconds; disable for infinite-horizon escape")
    parser.add_argument("--rough-surface", action=argparse.BooleanOptionalAction, default=False,
                        help="randomize uneven multi-frequency upper surface outside hole opening")
    parser.add_argument("--rough-max-amplitude", type=float, default=0.0025,
                        help="maximum peak-to-valley uneven surface amplitude in meters")
    parser.add_argument("--rough-wavelength-min", type=float, default=0.008,
                        help="minimum uneven surface spatial wavelength in meters")
    parser.add_argument("--rough-wavelength-max", type=float, default=0.036,
                        help="maximum uneven surface spatial wavelength in meters")
    parser.add_argument("--target-depth-min", type=float, default=0.005, help="metres")
    parser.add_argument("--target-depth-max-fraction", type=float, default=0.9)
    parser.add_argument("--shapes", nargs="+", choices=TRAIN_SHAPES, default=list(TRAIN_SHAPES))
    parser.add_argument("--noise-curriculum", action="store_true")
    parser.add_argument("--success-noise-curriculum", action="store_true")
    parser.add_argument("--force-bias", type=float, default=0.5,
                        help="maximum force bias vector magnitude in N "
                             "(per-axis half range in legacy per_axis mode)")
    parser.add_argument("--initial-xy", type=float, default=0.020,
                        help="initial true tip X/Y uniform half range in meters")
    parser.add_argument("--workspace-xy-radius-m", type=float, default=0.035,
                        help="lateral radial safety boundary in meters; must contain the initial X/Y square")
    parser.add_argument("--plate-outer-radius-m", type=float, default=0.080,
                        help="minimum plate outer inradius in meters; zero retains legacy footprint")
    parser.add_argument("--success-opening-required",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="require true bottom-center XY inside actual hole opening for success")
    parser.add_argument("--initial-z-min", type=float, default=0.004)
    parser.add_argument("--initial-plane-margin", type=float, default=0.,
                        help="minimum whole-peg height above hole plane in meters; zero disables")
    parser.add_argument("--initial-z-max", type=float, default=0.055)
    parser.add_argument("--initial-tilt-deg", type=float, default=8.,
                        help="initial rotation-vector X/Y component half range in degrees")
    parser.add_argument("--initial-yaw-deg", type=float, default=15.,
                        help="initial rotation-vector Z component half range in degrees")
    parser.add_argument("--moment-noise", type=float, default=0.015,
                        help="per-step tip moment Gaussian noise std in Nm")
    parser.add_argument("--moment-bias", type=float, default=0.1,
                        help="maximum moment bias vector magnitude in Nm "
                             "(per-axis half range in legacy per_axis mode)")
    parser.add_argument("--wrench-bias-distribution", choices=("uniform_magnitude", "per_axis"),
                        default="uniform_magnitude",
                        help="uniform vector magnitude and isotropic direction, or legacy independent axes")
    parser.add_argument("--wrench-hysteresis-fraction", type=float, default=0.001,
                        help="force/moment sensor hysteresis loop span as a fraction of configured range")
    parser.add_argument("--stiction-force", type=float, default=0.6,
                        help="maximum per-axis upstream actuator translational stiction deadband in N")
    parser.add_argument("--stiction-moment", type=float, default=0.06,
                        help="maximum per-axis upstream actuator rotational stiction deadband in Nm")
    parser.add_argument("--wall-friction-force", type=float, default=4.0,
                        help="maximum in-hole axial wall rubbing friction resistance in N")
    parser.add_argument("--grasp-position-error", type=float, default=0.0015,
                        help="per-axis Gaussian std (or uniform half range) of lateral XY tip offset in m")
    parser.add_argument("--grasp-z-error", type=float, default=0.005,
                        help="Gaussian std (or uniform half range) of longitudinal Z tip offset in m")
    parser.add_argument("--tip-calibration-error", type=float, default=0.0005,
                        help="per-axis uniform half range of TCP calibration offset in m")
    parser.add_argument("--rotation-bias-deg", type=float, default=1.5,
                        help="per-axis uniform half range of constant orientation bias in degrees")
    parser.add_argument("--hole-depth", type=float, default=0.028,
                        help="physical through-hole depth and lower Z workspace limit in meters")
    parser.add_argument("--align-goal-z-to-observation",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="shift commanded goal Z by upright longitudinal offset (h + Z)")
    parser.add_argument("--stagnation-cost-per-second", type=float, default=2.0,
                        help="running penalty per second when pre-goal smoothed tip speed stagnates")
    parser.add_argument("--xy-outer-cost-weight", type=float, default=0.2,
                        help="convex weight in [0, 1] on bounded smooth outer XY radial slope")
    parser.add_argument("--action-cost-cap", type=float, default=12.0,
                        help="smooth tanh saturation scale for action and action-change costs")
    parser.add_argument("--adaptive-sampling", action="store_true",
                        help="supervised continuous training: gently rebalance shape environments")
    parser.add_argument("--clearance-curriculum",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--physics-cuda-graph", action="store_true")
    parser.add_argument("--observation-cuda-graph", action="store_true")
    parser.add_argument("--position-observation-delay",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="episode-fixed uniform 0/1-policy-frame actor position delay")
    parser.add_argument("--inserted-load-cost",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="below true tip center z=-3mm, penalize hole XY force and all moments without dead zones")
    parser.add_argument("--check-seconds", type=float, default=300)
    parser.add_argument("--stall-seconds", type=float, default=900)
    parser.add_argument("--stop-grace-seconds", type=float, default=180)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resize-envs", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--attempt", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.adaptive_sampling and args.iterations is not None:
        parser.error("--adaptive-sampling requires continuous supervised training")
    if args.steps < 4 or args.envs_per_shape < 1:
        parser.error("rollout steps must be >= 4 and environments positive")
    if args.iterations is not None and args.iterations < 1:
        parser.error("iterations must be positive")
    if any(not math.isfinite(x) or x <= 0 for x in
           (args.check_seconds, args.stall_seconds, args.stop_grace_seconds)):
        parser.error("monitor intervals must be finite and positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.worker:
        worker(args.output, args.device, args.attempt)
    elif args.resize_envs:
        resize_training(args.output, args.envs_per_shape)
    elif args.iterations is not None and not args.resume:
        run_finite(args)
    else:
        supervise(args)


if __name__ == "__main__":
    main()
