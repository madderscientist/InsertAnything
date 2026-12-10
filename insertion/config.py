"""仿真与训练参数配置，仅用于物理仿真环境"""

import math
from dataclasses import asdict, dataclass, fields

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from actuators import ACTUATORS

from .shapes import ALL_SHAPES, LEGACY_SHAPE_COUNT, TRAIN_SHAPES
from .shapes.circle import validate_circle_sides

HOLE_DEPTH_M = 0.025
PPO_DISCOUNT = 0.9985
CLEARANCE_CURRICULUM_LEVELS = (0.002, 0.001, 0.0005, 0.00025, 0.00015, 0.0001)
PIPER_CONTROLLERS = ("decoupled", "admittance")

# 基础六弹簧执行器：轻刚体、尖端对角阻抗、无内环延迟与静摩擦
MAIN_EARLY_PLANT = {
    "train_stiffness": (300., 2500., 4., 12.), "gain_rotation_rad": 0.5,
    "mass_min_kg": 0.7, "mass_max_kg": 1.5, "damping_ratio_min": 0.8, "damping_ratio_max": 1.3,
    "down_mass_min_kg": 0.2, "down_mass_max_kg": 0.4, "sensor_tip_min_m": None,
    "impedance_rate_hz": None, "impedance_delay_ms": (0, 0), "target_delay_ms": (0, 0),
    "stiction_force": 0.0, "stiction_moment": 0.0, "stiction_force_z": None, "stiction_moment_xy": None,
}
# 纯净解耦导纳六弹簧：质心在名义尖端 + 1 kHz 解耦内环 + 200 Hz 隐式导纳外环，下游质量/力臂对齐真机
PURE_PIPER_PLANT = {
    **MAIN_EARLY_PLANT,
    "tip_com": True, "six_admittance": True,
    "train_stiffness": (325., 1300., 2.4, 9.6),
    "mass_min_kg": 0.7, "mass_max_kg": 1.5,
    "inertia_min_kgm2": 0.003, "inertia_max_kgm2": 0.008,
    "damping_ratio_min": 1.0, "damping_ratio_max": 1.0,
    "down_mass_min_kg": 0.4, "down_mass_max_kg": 1.0,
    "sensor_tip_min_m": 0.15, "sensor_tip_max_m": 0.25,
    "gain_rotation_rad": 0.0,
    "impedance_rate_hz": None, "impedance_delay_ms": (0, 0), "target_delay_ms": (0, 15),
}
TUPLE_FIELDS = (
    "shapes", "clearance_levels", "train_stiffness", "impedance_delay_ms", "target_delay_ms",
    "piper_tip_offset_m", "piper_payload_kg", "piper_payload_top_m", "piper_payload_radius_m",
    "piper_armature_factor_max", "piper_joint_damping_scale", "piper_joint_friction_nm",
    "piper_admittance_mass_kg", "piper_admittance_inertia_kgm2", "piper_admittance_stiffness",
)


def _ok_range(a: float, b: float, positive: bool = True) -> bool:
    return math.isfinite(a) and math.isfinite(b) and (a > 0 if positive else a >= 0) and a <= b


@dataclass
class InsertionCfg:
    # 仿真与并行布局
    shapes: tuple[str, ...] = TRAIN_SHAPES
    envs_per_shape: int = 16
    shape_env_counts: tuple[int, ...] = ()
    adaptive_sampling: bool = False
    seed: int = 42
    physics_dt: float = 0.001
    decimation: int = 20
    physics_cuda_graph: bool = False
    observation_cuda_graph: bool = False
    training: bool = True
    episode_seconds: float = 8.0
    enable_timeout: bool = True

    # 几何、孔深与粗糙面
    scale: float = 1.0
    clearance: float = 0.0001
    circle_sides: int | None = None
    hole_depth_m: float = HOLE_DEPTH_M
    plate_outer_radius_m: float = 0.080
    shape_randomization: bool = False
    rim_probability: float = 0.5
    rim_height_min_m: float = 0.0002
    rim_height_max_m: float = 0.002
    rim_width_min_m: float = 0.0025
    rim_width_max_m: float = 0.0035
    rough_surface: bool = False
    rough_min_amplitude_m: float = 0.0
    rough_max_amplitude_m: float = 0.0025
    rough_wavelength_min_m: float = 0.008
    rough_wavelength_max_m: float = 0.036
    rough_max_slope_deg: float = 18.0
    rough_flat_probability: float = 0.1
    rough_num_waves: int = 4
    rough_step_jitter: float = 0.0
    rough_stepped_prob: float = 0.0
    rough_low_spawn_prob: float = 0.0

    # 任务目标、工作空间与课程
    target_depth_min_m: float = 0.005
    target_depth_max_fraction: float = 0.9
    fixed_target_depth_m: float | None = None
    align_goal_z_to_observation: bool = True
    success_hold_steps: int = 5
    success_opening_required: bool = True
    initial_xy: float = 0.020
    workspace_xy_radius_m: float = 0.035
    workspace_z_max_m: float = 0.070
    initial_z_min: float = 0.004
    initial_z_max: float = 0.055
    initial_z_near_max_m: float | None = None
    initial_plane_margin: float = 0.0
    initial_tilt: float = math.radians(8)
    initial_yaw: float = math.radians(15)
    initial_tilt_sampling: str = "cube"
    escape_tilt_deg: float = 35.0
    clearance_curriculum: bool = False
    clearance_levels: tuple[float, ...] = CLEARANCE_CURRICULUM_LEVELS
    noise_curriculum: bool = False
    noise_curriculum_mode: str = "steps"
    noise_zero_steps: int = 25600
    noise_full_steps: int = 204800
    curriculum_steps: int = 256000
    pose_curriculum_steps: int | None = None
    hard_state_reset_probability: float = 0.25

    # 策略观测、动作限制与传感模型
    translation_limit: float = 0.001
    rotation_limit: float = math.radians(0.5)
    max_force: float = 30.0
    max_moment: float = 2.0
    terminate_on_overload: bool = False
    position_observation_delay: bool = True
    spatial_memory: bool = False
    action_observation: bool = False
    privileged_actor: bool = False
    filter_seconds: float = 0.015
    wrench_hysteresis_fraction: float = 0.001
    force_deadzone: float = 0.0
    moment_deadzone: float = 0.0
    wrench_reference_force_min_n: float | None = None
    wrench_reference_force_max_n: float | None = None
    position_bias: float = 0.0005
    tip_calibration_error: float = 0.0005
    grasp_position_error: float = 0.0015
    grasp_z_error: float | None = None
    grasp_error_distribution: str = "gaussian"
    sensor_rotation_error: float = math.radians(0.5)
    rotation_bias: float = math.radians(1.5)
    position_noise: float = 0.0005
    rotation_noise: float = math.radians(1.5)
    force_noise: float = 0.2
    moment_noise: float = 0.015
    force_bias: float = 0.5
    moment_bias: float = 0.1
    wrench_bias_distribution: str = "uniform_magnitude"
    gravity_residual_mass_fraction: float = 0.0
    gravity_residual_com_m: float = 0.0

    # 执行器（actuators/：six_spring 或 piper_x）与物理随机化
    actuator: str = "six_spring"
    dynamics: str = "train"
    train_stiffness: tuple[float, float, float, float] = (120., 1200., 1.5, 10.)
    gain_rotation_rad: float = 0.5
    impedance_rate_hz: float | None = None
    impedance_delay_ms: tuple[int, int] = (0, 0)
    target_delay_ms: tuple[int, int] = (0, 0)
    stiction_force: float = 0.6
    stiction_moment: float = 0.06
    stiction_force_z: float | None = None
    stiction_moment_xy: float | None = None
    mass_min_kg: float = 0.7
    mass_max_kg: float = 1.5
    tip_com: bool = False
    six_admittance: bool = False
    inertia_min_kgm2: float | None = None
    inertia_max_kgm2: float | None = None
    damping_ratio_min: float = 0.25
    damping_ratio_max: float = 1.3
    down_mass_min_kg: float = 0.5
    down_mass_max_kg: float = 1.0
    sensor_tip_min_m: float | None = 0.08
    sensor_tip_max_m: float = 0.22
    com_fraction_min: float = 0.3
    com_fraction_max: float = 0.6
    com_lateral_m: float = 0.005
    plate_friction_min: float = 0.25
    plate_friction_max: float = 1.15
    wall_friction_force: float = 4.0

    # PiPER-X 整臂执行器参数（导纳外环 M/I/K 同时被 six_admittance 复用）
    piper_controller: str = "admittance"
    piper_fixed_execution: bool = False
    piper_tip_offset_m: tuple[float, float] = (0.176, 0.216)
    piper_payload_kg: tuple[float, float] = (0.02, 0.5)
    piper_payload_top_m: tuple[float, float] = (0.11, 0.15)
    piper_payload_radius_m: tuple[float, float] = (0.005, 0.02)
    piper_armature_factor_max: tuple[float, ...] = (1.8, 1.8, 1.8, 1.8, 1.8, 4.8)
    piper_joint_damping_scale: tuple[float, float] = (0.5, 2.0)
    piper_joint_friction_nm: tuple[float, ...] = (0.12, 0.12, 0.12, 0.03, 0.03, 0.03)
    piper_base_offset_m: float = 0.03
    piper_base_yaw_rad: float = 0.3
    piper_admittance_mass_kg: tuple[float, float] = (1.0, 4.0)
    piper_admittance_inertia_kgm2: tuple[float, float] = (0.03, 0.12)
    piper_admittance_stiffness: tuple[float, ...] = (325.0, 1300.0, 2.4, 9.6)
    piper_admittance_inner_stiffness: tuple[float, ...] | None = None

    # 奖励与惩罚权重
    inserted_load_cost: bool = True
    inserted_load_depth_m: float = 0.003
    time_cost_per_second: float = 1.0
    position_cost_per_second: float = 2.0
    position_cost_cap: float = 2.0
    surface_z_free_m: float = 0.0
    xy_cost_radius_fraction: float = 0.25
    xy_outer_cost_weight: float = 0.2
    z_outer_cost_weight: float = 0.2
    orientation_free_air_weight: float = 0.0
    orientation_far_weight: float = 0.0
    orientation_cost_per_second: float = 1.0
    orientation_cost_reference_deg: float = 5.0
    force_cost_per_second: float = 1.0
    moment_cost_per_second: float = 1.0
    load_cost_cap: float = 1.5
    load_rate_cost_per_second: float = 0.0
    force_rate_reference_n: float = 5.0
    moment_rate_reference_nm: float = 0.25
    stagnation_cost_per_second: float = 2.0
    stagnation_speed_threshold_mps: float = 0.006
    stagnation_window_seconds: float = 0.4
    force_cost_free_n: float = 5.0
    moment_cost_free_nm: float = 0.1
    action_cost_per_second: float = 0.05
    action_change_cost_per_second: float = 0.1
    free_air_action_change_cost_per_second: float | None = 0.5
    free_air_action_change_squared: bool = False
    inserted_action_cost_per_second: float = 0.0
    excess_action_cost_per_second: float = 0.0
    action_cost_cap: float = 12.0
    completion_bonus: float = 20.0
    safety_failure_penalty: float = 250.0
    overload_penalty: float = 10.0
    timeout_penalty: float = 10.0

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.type is bool and not isinstance(getattr(self, f.name), bool):
                raise ValueError(f"{f.name} must be a boolean")
        for name in TUPLE_FIELDS:
            setattr(self, name, tuple(getattr(self, name)))
        self.clearance_levels = tuple(float(c) for c in self.clearance_levels)
        self.shape_env_counts = tuple(self.shape_env_counts)
        if self.piper_admittance_inner_stiffness is not None:
            self.piper_admittance_inner_stiffness = tuple(float(x) for x in self.piper_admittance_inner_stiffness)

        validate_circle_sides(self.circle_sides)
        if not self.shapes or any(s not in ALL_SHAPES for s in self.shapes) or len(set(self.shapes)) != len(self.shapes):
            raise ValueError(f"shapes must be unique elements of {ALL_SHAPES}")
        if self.envs_per_shape < 1 or self.decimation < 1 or not math.isclose(self.physics_dt * self.decimation, 0.02, abs_tol=1e-10):
            raise ValueError("envs_per_shape/decimation must be positive and policy period must be 0.02 s")
        if self.shape_env_counts and (
                len(self.shape_env_counts) != len(self.shapes)
                or any(type(n) is not int or n < 1 for n in self.shape_env_counts)
                or sum(self.shape_env_counts) != self.envs_per_shape * len(self.shapes)):
            raise ValueError("shape_env_counts must be positive integers preserving total env count")
        if self.adaptive_sampling and (not self.training or self.noise_curriculum_mode != "adr"):
            raise ValueError("adaptive sampling requires training with ADR curriculum")
        if self.actuator not in ACTUATORS or self.dynamics not in ("train", "nominal", "soft", "stiff", "real"):
            raise ValueError("unknown actuator or dynamics profile")
        if self.piper_controller not in PIPER_CONTROLLERS:
            raise ValueError(f"piper_controller must be one of {PIPER_CONTROLLERS}")
        if self.noise_curriculum_mode not in ("steps", "adr") or (self.noise_curriculum_mode == "adr" and not self.noise_curriculum):
            raise ValueError("noise_curriculum_mode must be 'steps' or 'adr' (with noise_curriculum=True)")
        if self.training and self.noise_curriculum_mode == "adr" and (
                not self.shape_randomization or {"square", "circle"} & set(self.shapes)):
            raise ValueError("ADR requires shape_randomization without square or circle")
        if self.grasp_error_distribution not in ("gaussian", "uniform") or self.wrench_bias_distribution not in ("uniform_magnitude", "per_axis"):
            raise ValueError("invalid grasp_error_distribution or wrench_bias_distribution")

        # 关键物理尺度与范围
        positive = (self.clearance, self.scale, self.episode_seconds, self.translation_limit, self.rotation_limit,
                    self.max_force, self.max_moment, self.filter_seconds, self.inserted_load_depth_m,
                    self.target_depth_min_m, self.time_cost_per_second, self.position_cost_per_second,
                    self.position_cost_cap, self.xy_cost_radius_fraction, self.orientation_cost_reference_deg,
                    self.load_cost_cap, self.action_cost_cap, self.stagnation_speed_threshold_mps,
                    self.stagnation_window_seconds, self.completion_bonus, self.safety_failure_penalty,
                    self.force_rate_reference_n, self.moment_rate_reference_nm)
        if any(not math.isfinite(x) or x <= 0 for x in positive):
            raise ValueError("physical scales, periods and positive cost scales must be finite and positive")
        nonneg = (self.initial_xy, self.initial_tilt, self.initial_yaw, self.position_bias,
                  self.tip_calibration_error, self.grasp_position_error, self.sensor_rotation_error,
                  self.rotation_bias, self.position_noise, self.rotation_noise, self.force_noise,
                  self.moment_noise, self.force_bias, self.moment_bias, self.wrench_hysteresis_fraction,
                  self.force_deadzone, self.moment_deadzone, self.stiction_force, self.stiction_moment,
                  self.wall_friction_force, self.plate_outer_radius_m, self.orientation_cost_per_second,
                  self.force_cost_per_second, self.moment_cost_per_second, self.load_rate_cost_per_second,
                  self.stagnation_cost_per_second, self.surface_z_free_m, self.action_cost_per_second,
                  self.action_change_cost_per_second, self.inserted_action_cost_per_second,
                  self.excess_action_cost_per_second, self.timeout_penalty, self.overload_penalty,
                  self.force_cost_free_n, self.moment_cost_free_nm,
                  *(x for x in (self.grasp_z_error, self.stiction_force_z, self.stiction_moment_xy,
                                self.free_air_action_change_cost_per_second) if x is not None))
        if any(not math.isfinite(x) or x < 0 for x in nonneg):
            raise ValueError("randomization magnitudes and cost weights must be finite and nonnegative")

        ranges = ((self.mass_min_kg, self.mass_max_kg), (self.damping_ratio_min, self.damping_ratio_max),
                  (self.down_mass_min_kg, self.down_mass_max_kg), (self.plate_friction_min, self.plate_friction_max),
                  self.train_stiffness[:2], self.train_stiffness[2:],
                  (self.rough_wavelength_min_m, self.rough_wavelength_max_m),
                  self.piper_tip_offset_m, self.piper_payload_kg, self.piper_payload_top_m,
                  self.piper_payload_radius_m, self.piper_joint_damping_scale,
                  self.piper_admittance_mass_kg, self.piper_admittance_inertia_kgm2,
                  self.piper_admittance_stiffness[:2], self.piper_admittance_stiffness[2:])
        if any(not _ok_range(a, b) for a, b in ranges):
            raise ValueError("randomization ranges must be finite, positive and ordered")
        if (self.inertia_min_kgm2 is None) != (self.inertia_max_kgm2 is None) or (
                self.inertia_min_kgm2 is not None and self.inertia_max_kgm2 is not None
                and not _ok_range(self.inertia_min_kgm2, self.inertia_max_kgm2)):
            raise ValueError("inertia_min_kgm2 and inertia_max_kgm2 must both be None or a positive ordered pair")
        if self.piper_admittance_inner_stiffness is not None and (
                len(self.piper_admittance_inner_stiffness) != 4
                or not _ok_range(*self.piper_admittance_inner_stiffness[:2])
                or not _ok_range(*self.piper_admittance_inner_stiffness[2:])):
            raise ValueError("piper_admittance_inner_stiffness must be 4 positive ordered floats")
        if self.sensor_tip_min_m is not None and (
                not _ok_range(self.sensor_tip_min_m, self.sensor_tip_max_m) or self.sensor_tip_max_m >= 1
                or not _ok_range(self.com_fraction_min, self.com_fraction_max, positive=False) or self.com_fraction_max > 1
                or not 0 <= self.com_lateral_m < 0.05):
            raise ValueError("sensor/COM geometry ranges must be ordered and physical")

        # 延迟与内环频率
        if any(type(a) is not int or type(b) is not int or not 0 <= a <= b
               for a, b in (self.impedance_delay_ms, self.target_delay_ms)) or (
                self.impedance_delay_ms[1] > 40 or self.target_delay_ms[1] >= self.decimation):
            raise ValueError("delays must be ordered integer ms; feedback <= 40 ms, target < decimation")
        if self.impedance_rate_hz is not None:
            period = 1 / (self.impedance_rate_hz * self.physics_dt)
            if not math.isfinite(period) or period < 1 or not math.isclose(period, round(period), abs_tol=1e-8):
                raise ValueError("impedance_rate_hz must divide the physics rate")
        if self.six_admittance and self.decimation % round(0.005 / self.physics_dt):
            raise ValueError("six_admittance 200 Hz period must divide the policy step")
        if self.actuator == "piper_x" and self.decimation % round(1 / ((self.impedance_rate_hz or 200.) * self.physics_dt)):
            raise ValueError("PiPER-X controller period must divide the policy step")
        if (self.piper_tip_offset_m[0] < 0.17 or self.piper_tip_offset_m[1] > 0.35
                or not 0.08 <= self.piper_payload_top_m[0] <= self.piper_payload_top_m[1] <= 0.17
                or self.piper_tip_offset_m[0] - self.piper_payload_top_m[1] < 0.02
                or len(self.piper_armature_factor_max) != 6 or any(not math.isfinite(x) or x < 1 for x in self.piper_armature_factor_max)
                or len(self.piper_joint_friction_nm) != 6 or any(not math.isfinite(x) or x < 0 for x in self.piper_joint_friction_nm)
                or not 0 <= self.piper_base_offset_m <= 0.1 or not 0 <= self.piper_base_yaw_rad <= 1.0):
            raise ValueError("PiPER-X parameters must be physical")

        # 几何、工作空间、粗糙面与参考力
        if not 0.01 <= self.hole_depth_m <= 0.033 or not 0 < self.target_depth_max_fraction < 1:
            raise ValueError("hole_depth_m must be in [0.01, 0.033] and target_depth_max_fraction in (0, 1)")
        hole_depth = self.hole_depth_m * self.scale
        if self.fixed_target_depth_m is not None:
            if not 0 < self.fixed_target_depth_m < hole_depth:
                raise ValueError("fixed_target_depth_m must be in (0, hole_depth)")
        elif self.target_depth_min_m > hole_depth * self.target_depth_max_fraction:
            raise ValueError("target_depth_min_m exceeds max target depth")
        if (not self.clearance_levels
                or any(not 0 < c < 0.005 * self.scale for c in self.clearance_levels)
                or any(a <= b for a, b in zip(self.clearance_levels, self.clearance_levels[1:]))
                or (self.clearance_curriculum and self.clearance_levels[0] <= self.clearance)):
            raise ValueError("invalid clearance_levels")
        if self.shape_randomization and self.rough_surface:
            raise ValueError("shape_randomization and rough_surface are mutually exclusive")
        if self.shape_randomization and not (
                0 <= self.rim_probability <= 1
                and _ok_range(self.rim_height_min_m, self.rim_height_max_m) and self.rim_height_max_m < self.hole_depth_m
                and _ok_range(self.rim_width_min_m, self.rim_width_max_m)):
            raise ValueError("invalid rim parameters")
        if not self.shape_randomization and any(ALL_SHAPES.index(s) >= LEGACY_SHAPE_COUNT for s in self.shapes):
            raise ValueError("rectangle and dual shapes require shape_randomization")
        if (self.workspace_xy_radius_m <= 0 or math.sqrt(2) * self.initial_xy > self.workspace_xy_radius_m
                or not _ok_range(self.initial_z_min, self.initial_z_max)
                or self.initial_z_max >= self.workspace_z_max_m * self.scale
                or not 0 <= self.initial_plane_margin <= self.initial_z_max
                or (self.initial_z_near_max_m is not None
                    and not self.initial_z_min < self.initial_z_near_max_m < self.initial_z_max)
                or self.initial_tilt_sampling not in ("cube", "disk")
                or not (math.isfinite(self.escape_tilt_deg) and 10.0 < self.escape_tilt_deg <= 80.0)):
            raise ValueError("invalid workspace or initial pose bounds")
        footprint = self.scale * (math.sqrt(2) * .01 + .035 * math.sin(math.radians(self.escape_tilt_deg)))
        if self.plate_outer_radius_m and self.plate_outer_radius_m < self.workspace_xy_radius_m + footprint + .001 * self.scale:
            raise ValueError("plate must cover workspace plus tilted peg footprint and 1 mm margin")
        if (not _ok_range(self.rough_min_amplitude_m, self.rough_max_amplitude_m, positive=False)
                or not 0 < self.rough_max_slope_deg <= 45
                or not 0 <= self.rough_flat_probability <= 1
                or type(self.rough_num_waves) is not int or not 1 <= self.rough_num_waves <= 16
                or not (0 <= self.rough_step_jitter <= 1 and 0 <= self.rough_stepped_prob <= 1 and 0 <= self.rough_low_spawn_prob <= 1)
                or (self.rough_surface and self.rough_max_amplitude_m + max(self.initial_plane_margin, 0.0005 * self.scale) >= self.initial_z_max)):
            raise ValueError("invalid rough_surface parameters")
        if (self.wrench_reference_force_min_n is None) != (self.wrench_reference_force_max_n is None):
            raise ValueError("wrench_reference_force_min_n and wrench_reference_force_max_n must be set together")
        if self.wrench_reference_force_min_n is not None and self.wrench_reference_force_max_n is not None:
            lo, hi = self.wrench_reference_force_min_n, self.wrench_reference_force_max_n
            if not _ok_range(lo, hi) or hi > self.max_force or self.wall_friction_force > hi:
                raise ValueError("wrench reference force bounds must satisfy 0 < min <= max <= max_force and wall_friction_force <= max")
        if (not 0 <= self.gain_rotation_rad <= 0.5 or not 0 <= self.hard_state_reset_probability <= 1
                or self.success_hold_steps < 1 or self.curriculum_steps < 1
                or (self.pose_curriculum_steps is not None
                    and (type(self.pose_curriculum_steps) is not int or self.pose_curriculum_steps < 1))
                or not (math.isfinite(self.gravity_residual_mass_fraction) and 0 <= self.gravity_residual_mass_fraction <= 0.5)
                or not (math.isfinite(self.gravity_residual_com_m) and 0 <= self.gravity_residual_com_m <= 0.05)
                or not (math.isfinite(self.orientation_free_air_weight) and 0 <= self.orientation_free_air_weight <= 1)
                or not (math.isfinite(self.orientation_far_weight) and self.orientation_far_weight >= 0)
                or not (isinstance(self.noise_zero_steps, int) and isinstance(self.noise_full_steps, int)
                        and 0 <= self.noise_zero_steps < self.noise_full_steps)
                or self.xy_cost_radius_fraction > 1 or not 0 <= self.xy_outer_cost_weight <= 1
                or not 0 <= self.z_outer_cost_weight <= 1
                or self.force_cost_free_n >= self.max_force or self.moment_cost_free_nm >= self.max_moment):
            raise ValueError("invalid curriculum or reward parameter")
        if self.safety_failure_penalty <= self.hold_cost_bound:
            raise ValueError("safety_failure_penalty must exceed discounted cost of holding still until termination")

    @property
    def hold_cost_bound(self) -> float:
        return self.physics_dt * self.decimation * (
            self.time_cost_per_second + self.position_cost_per_second * self.position_cost_cap
            + (2.0 + self.orientation_far_weight) * self.orientation_cost_per_second + self.stagnation_cost_per_second
        ) / (1 - PPO_DISCOUNT) + self.timeout_penalty

    @property
    def completion_step_cost_bound(self) -> float:
        load_cap_sq = self.load_cost_cap ** 2
        return self.physics_dt * self.decimation * (
            self.time_cost_per_second + self.position_cost_per_second * self.position_cost_cap
            + (2.0 + self.orientation_far_weight) * self.orientation_cost_per_second
            + self.force_cost_per_second * load_cap_sq
            + self.moment_cost_per_second * load_cap_sq + self.load_rate_cost_per_second * 2 * load_cap_sq
            + self.stagnation_cost_per_second
            + self.action_cost_per_second * self.action_cost_cap * math.sqrt(6)
            + self.max_action_change_cost_per_second * 2 * self.action_cost_cap * math.sqrt(6))

    @property
    def max_action_change_cost_per_second(self) -> float:
        air = self.free_air_action_change_cost_per_second or 0.
        if self.free_air_action_change_squared:
            air *= 2 * self.action_cost_cap * math.sqrt(6)
        return max(self.action_change_cost_per_second, air)

    @property
    def critic_shape_count(self) -> int:
        return len(ALL_SHAPES) if self.shape_randomization else LEGACY_SHAPE_COUNT

    @property
    def environment_counts(self) -> tuple[int, ...]:
        return self.shape_env_counts or (self.envs_per_shape,) * len(self.shapes)

    @property
    def active_clearance_levels(self) -> tuple[float, ...]:
        if not self.training or not self.clearance_curriculum:
            return (self.clearance,)
        higher = tuple(c for c in self.clearance_levels if c > self.clearance + 1e-12)
        return higher + (self.clearance,)

    @property
    def target_depth_bounds_m(self) -> tuple[float, float]:
        if self.fixed_target_depth_m is not None:
            return self.fixed_target_depth_m, self.fixed_target_depth_m
        return self.target_depth_min_m, self.hole_depth_m * self.scale * self.target_depth_max_fraction

    def noise_scale(self, policy_steps: int) -> float:
        if not self.training or not self.noise_curriculum:
            return 1.0
        if self.noise_curriculum_mode == "adr":
            return 0.0
        if policy_steps < self.noise_zero_steps:
            return 0.0
        progress = min(1., (policy_steps - self.noise_zero_steps) / (self.noise_full_steps - self.noise_zero_steps))
        return 0.2 + 0.8 * progress

    @classmethod
    def from_checkpoint(cls, environment: dict) -> "InsertionCfg":
        values = dict(environment)
        defaults = {
            "position_observation_delay": False, "inserted_load_cost": False,
            "force_bias": 0.0, "moment_bias": 0.0, "rotation_bias": 0.0,
            "grasp_z_error": None, "hole_depth_m": HOLE_DEPTH_M, "align_goal_z_to_observation": False,
            "stiction_force": 0.0, "stiction_moment": 0.0, "stiction_force_z": None, "stiction_moment_xy": None,
            "wall_friction_force": 0.0, "load_cost_cap": 1.5,
            "stagnation_cost_per_second": 0.0, "stagnation_speed_threshold_mps": 0.006,
            "stagnation_window_seconds": 0.4, "surface_z_free_m": 0.0,
            "xy_outer_cost_weight": 0.0, "z_outer_cost_weight": 0.0, "action_cost_cap": 4.0,
            "terminate_on_overload": False, "enable_timeout": True,
            "rough_surface": False, "rough_min_amplitude_m": 0.0, "rough_max_amplitude_m": 0.0025,
            "rough_wavelength_min_m": 0.008, "rough_wavelength_max_m": 0.036,
            "rough_max_slope_deg": 18.0, "rough_flat_probability": 0.1, "rough_num_waves": 4,
            "rough_step_jitter": 0.0, "rough_stepped_prob": 0.0, "rough_low_spawn_prob": 0.0,
            "workspace_z_max_m": 0.030, "wrench_bias_distribution": "per_axis",
            "wrench_hysteresis_fraction": 0.0, "force_deadzone": 0.0, "moment_deadzone": 0.0,
            "piper_admittance_inner_stiffness": None,
            "inserted_action_cost_per_second": 0.0, "excess_action_cost_per_second": 0.0,
            "escape_tilt_deg": 35.0, "initial_tilt_sampling": "cube",
            "initial_z_near_max_m": None, "pose_curriculum_steps": None,
            "gravity_residual_mass_fraction": 0.0, "gravity_residual_com_m": 0.0,
            "orientation_free_air_weight": 0.0, "orientation_far_weight": 0.0,
            "wrench_reference_force_min_n": None, "wrench_reference_force_max_n": None,
            "initial_xy": 0.003, "workspace_xy_radius_m": 0.025 * values.get("scale", 1.0),
            "plate_outer_radius_m": 0.0, "success_opening_required": False, "initial_z_max": 0.02,
            "action_change_cost_per_second": 0.05, "safety_failure_penalty": 250.0,
            "overload_penalty": 0.0, "mass_min_kg": 0.7, "mass_max_kg": 1.5,
            "damping_ratio_min": 0.8, "damping_ratio_max": 1.3,
            "down_mass_min_kg": 0.2, "down_mass_max_kg": 0.4,
            "plate_friction_min": 0.25, "plate_friction_max": 1.15,
            "free_air_action_change_cost_per_second": None,
            "hard_state_reset_probability": 0.0, "sensor_tip_min_m": None,
        }
        for key, default in defaults.items():
            values.setdefault(key, default)
        if values.get("actuator", "six_spring") != "piper_x" and values.get("piper_controller") not in PIPER_CONTROLLERS:
            values["piper_controller"] = "admittance"
        if values.get("noise_curriculum_mode") == "success":
            values["noise_curriculum_mode"] = "steps"
            values["adaptive_sampling"] = False
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})


def runner_config(steps: int = 256) -> dict:
    cfg = RslRlOnPolicyRunnerCfg(
        num_steps_per_env=steps,
        save_interval=50,
        logger="tensorboard",
        upload_model=False,
        actor=RslRlModelCfg(
            class_name="RNNModel", rnn_type="gru", rnn_hidden_dim=128,
            rnn_num_layers=1, hidden_dims=(128, 64), activation="elu",
            obs_normalization=True,
            distribution_cfg={"class_name": "HeteroscedasticGaussianDistribution", "init_std": 0.4,
                              "std_type": "log", "std_range": (0.02, 1.0)},
        ),
        critic=RslRlModelCfg(
            class_name="RNNModel", rnn_type="gru", rnn_hidden_dim=128,
            rnn_num_layers=2, hidden_dims=(128, 64), activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            learning_rate=1e-4, gamma=PPO_DISCOUNT, lam=0.95, clip_param=0.2,
            num_learning_epochs=4, num_mini_batches=4, max_grad_norm=1.0,
            desired_kl=0.008, entropy_coef=0.0,
        ),
    )
    config = asdict(cfg)
    config["algorithm"].update(class_name="insertion.ppo:SmoothPPO", smooth_coef=0.0125,
                               smooth_force_std=0.5, smooth_moment_std=0.05)
    return config
