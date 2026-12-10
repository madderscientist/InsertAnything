"""部署契约：导出策略所需的观测、动作、执行器与安全限制约定"""

import math

from .config import InsertionCfg, runner_config
from .env import PLANT_FEATURES


def _admittance_fields(cfg: InsertionCfg) -> dict:
    return {
        "admittance_mass_kg": list(cfg.piper_admittance_mass_kg),
        "admittance_inertia_kgm2": list(cfg.piper_admittance_inertia_kgm2),
        "admittance_stiffness": list(cfg.piper_admittance_stiffness),
        "admittance_inner_stiffness": (
            list(cfg.piper_admittance_inner_stiffness)
            if cfg.piper_admittance_inner_stiffness is not None else [800.0, 800.0, 24.0, 24.0]),
    }


def actuator_contract(cfg: InsertionCfg) -> dict:
    if cfg.actuator == "six_spring":
        return {
            "name": "six_spring", "tip_com": cfg.tip_com, "six_admittance": cfg.six_admittance,
            "feedback_delay_ms": list(cfg.impedance_delay_ms), "target_delay_ms": list(cfg.target_delay_ms),
            **(_admittance_fields(cfg) if cfg.six_admittance else {}),
        }
    from actuators.piper_x.piper_x_mujoco.dynamics import CARTESIAN_TIP_KP
    return {
        "name": cfg.actuator, "controller": cfg.piper_controller,
        "tip_stiffness": list(CARTESIAN_TIP_KP), "fixed_execution": cfg.piper_fixed_execution,
        "plug_tip_to_flange_m": list(cfg.piper_tip_offset_m),
        "payload_kg": list(cfg.piper_payload_kg),
        "joint_coulomb_friction_max_nm": list(cfg.piper_joint_friction_nm),
        "feedback_delay_ms": list(cfg.impedance_delay_ms), "target_delay_ms": list(cfg.target_delay_ms),
        **(_admittance_fields(cfg) if cfg.piper_controller == "admittance" else {}),
    }


def contract(cfg: InsertionCfg, runner: dict | None = None) -> dict:
    actor_cfg = (runner or runner_config())["actor"]
    hidden_state = [actor_cfg.get("rnn_num_layers", 1), "batch", actor_cfg.get("rnn_hidden_dim", 128)]
    bias_key = "max_magnitude" if cfg.wrench_bias_distribution == "uniform_magnitude" else "half_range"
    f_min, f_max = cfg.wrench_reference_force_min_n, cfg.wrench_reference_force_max_n
    return {
        "version": 1, "simulation_only": True,
        "action_dimension": 6,
        "actor_dimension": 13 + 6 * cfg.action_observation + (PLANT_FEATURES + cfg.six_admittance) * cfg.privileged_actor,
        "policy_period_seconds": 0.02, "quaternion_order": "wxyz",
        "hidden_state": hidden_state,
        "actuator": actuator_contract(cfg),
        "position_observation_delay": {"enabled": cfg.position_observation_delay,
                                       "frames": [0, 1] if cfg.position_observation_delay else [0]},
        "wrench_normalization": (
            {"enabled": True,
             "reference_force_bounds_n": [f_min, f_max],
             "moment_per_force_m": cfg.max_moment / cfg.max_force,
             "default_reference_force_n": (f_min * f_max) ** 0.5}
            if f_min is not None and f_max is not None else {"enabled": False}),
        "translation_limit_m": cfg.translation_limit,
        "rotation_component_limit_rad": cfg.rotation_limit,
        "filter_seconds": cfg.filter_seconds,
        "force_limit_n": cfg.max_force,
        "moment_limit_nm": cfg.max_moment,
        "workspace_xy_m": cfg.workspace_xy_radius_m,
        "workspace_xy_geometry": "radial_disk",
        "workspace_z_low_m": -cfg.hole_depth_m * cfg.scale,
        "workspace_z_high_m": cfg.workspace_z_max_m * cfg.scale,
        "max_tilt_rad": math.radians(cfg.escape_tilt_deg),
        "obs_encoding": actor_cfg.get("obs_encoding"),
        "action_bound": actor_cfg.get("action_bound"),
        "training_shapes": list(cfg.shapes),
        "shape_environment_counts": list(cfg.environment_counts),
        "adaptive_sampling": cfg.adaptive_sampling,
        "target_depth_bounds_m": list(cfg.target_depth_bounds_m),
        "success_hold_steps": cfg.success_hold_steps,
        "training_noise": {
            "curriculum": {"enabled": cfg.noise_curriculum, "mode": cfg.noise_curriculum_mode,
                           "clearance_levels_m": list(cfg.active_clearance_levels),
                           "pose_curriculum_steps": cfg.pose_curriculum_steps},
            "position_std_m": cfg.position_noise, "rotation_vector_component_std_rad": cfg.rotation_noise,
            "force_std_n": cfg.force_noise, "moment_std_nm": cfg.moment_noise,
            "wrench_hysteresis_fraction_of_range": cfg.wrench_hysteresis_fraction,
            "force_deadzone_max_n": cfg.force_deadzone, "moment_deadzone_max_nm": cfg.moment_deadzone,
            f"force_bias_{bias_key}_n": cfg.force_bias, f"moment_bias_{bias_key}_nm": cfg.moment_bias,
            "wrench_bias_distribution": cfg.wrench_bias_distribution,
            "gravity_residual_mass_fraction": cfg.gravity_residual_mass_fraction,
            "gravity_residual_com_m": cfg.gravity_residual_com_m,
            "grasp_distribution": cfg.grasp_error_distribution,
            "grasp_component_scale_m": cfg.grasp_position_error,
            "tip_calibration_half_range_m": cfg.tip_calibration_error,
            "rotation_bias_half_range_rad": cfg.rotation_bias,
        },
        "rough_surface": {
            "enabled": cfg.rough_surface,
            "min_amplitude_m": cfg.rough_min_amplitude_m, "max_amplitude_m": cfg.rough_max_amplitude_m,
            "wavelength_bounds_m": [cfg.rough_wavelength_min_m, cfg.rough_wavelength_max_m],
            "max_slope_deg": cfg.rough_max_slope_deg, "flat_probability": cfg.rough_flat_probability,
            "num_waves": cfg.rough_num_waves,
        },
    }
