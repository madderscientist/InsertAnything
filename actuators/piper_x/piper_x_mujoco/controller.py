"""Standalone MuJoCo controller & PX6D-75A sensor model for PiPER-X.

Vendored unchanged from the real-robot package piper_x_mujoco.zip (2026-12-08, piper_x_controller.py) as the
reference for actuators/piper_x/control.py DecoupledMIT; assets/piper_x_wrench.xml meshdir points at ../../meshes
(identical STLs).

Zero ROS 2 dependencies (requires only numpy and mujoco). Mirrors the exact
200 Hz control law implemented in piper_x_driver and paxini_driver:
  - PX6D-75A 6-axis F/T sensor at link6 + [0, 0, 0.0315] m with dynamic
    downstream gravity compensation, runtime single-pose payload tare, and
    wrench transport to link6 / base_link.
  - 200 Hz merged outer-loop scalar isotropic decoupled admittance
    (default enabled; toggleable via AdmittanceConfig.enabled):
      * Full implicit backward-Euler integration + SO(3) exponential map
      * Automatic critically damped coupling (default damping_ratio = 1.0)
      * Delay-aware 2nd-order critically damped velocity feedforward
        H(s) = (w_c / (s + w_c))^2 with 25 ms bumpless disable decay
      * Anti-windup lag clamping stripping outward velocity & FF states
  - 200 Hz inner-loop frequency-split control:
      * 20 kHz high-pass motor ESC damping (omega_c = 22 rad/s, 10 ms CAN delay)
      * 200 Hz 3x3 closed-form PSD decoupled task-space relative damping
        D_in * (v_ee - v_ff) (zero trans-rot coupling)
      * Motor kd velocity target dq_ref = J^+ [v_ff; w_ff] (damped least squares),
        so 20 kHz joint-space damping only acts on deviation from the reference
      * Partial reference-acceleration inertia feedforward
        tau += accel_ff_gain * M(q) J^+ [a_ff; alpha_ff] (a_ff = d/dt of v_ff filter)
      * Quantized positive kp_foc carrier fold + live 20 kHz motor PD execution
  - Realistic 10 ms CAN feedback delay ring buffer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

# Hardware CAN MIT quantization & torque limits (matching piper_x_driver/can_protocol.hpp)
MIT_GAIN_SCALE = np.array([24.75, 24.75, 28.41, 2.10, 1.36, 1.0], dtype=np.float64)
MIT_KP_LSB = MIT_GAIN_SCALE * (500.0 / 4095.0)
MIT_KD_LSB = MIT_GAIN_SCALE * (10.0 / 4095.0)
JOINT_TORQUE_LIMITS = (
    8.0
    * np.array([4.0, 2.5, 4.0, 1.2, 0.8, 1.0], dtype=np.float64)
    * np.array([1.0, 1.0, 1.0, 1.0723, 1.016565, 0.813252], dtype=np.float64)
)

# PX6D-75A Load Reference Plane offset in SDK link6 frame (manual §3.1: 7.5 mm flange + 24.0 mm sensor)
PAXINI_SENSOR_OFFSET_M = np.array([0.0, 0.0, 0.0315], dtype=np.float64)
DEFAULT_CARRIER_LSB_MULT = np.array([2.0, 2.0, 2.0, 6.0, 6.0, 6.0], dtype=np.float64)
DEFAULT_CARTESIAN_KP = (650.0, 650.0, 650.0, 4.8, 4.8, 4.8)


def default_xml_path(with_scene: bool = False) -> Path:
    """Return path to bundled assets/piper_x_wrench.xml (or assets/scene.xml)."""
    assets = Path(__file__).resolve().parent / 'assets'
    return assets / ('scene.xml' if with_scene else 'piper_x_wrench.xml')


def load_model(with_scene: bool = False) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the bundled PiPER-X + PX6D-75A MuJoCo model."""
    model = mujoco.MjModel.from_xml_path(str(default_xml_path(with_scene=with_scene)))
    return model, mujoco.MjData(model)


def _quat_to_mat(quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def mat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to canonical unit quaternion [w, x, y, z] (w >= 0)."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return -q if q[0] < 0.0 else q


def _rotation_error_vec(r_des: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    """Axis-angle rotation error vector in base_link frame mapping r_cur -> r_des."""
    r_err = r_des @ r_cur.T
    cos_a = max(-1.0, min(1.0, 0.5 * (float(np.trace(r_err)) - 1.0)))
    angle = math.acos(cos_a)
    if angle < 1e-12:
        return np.zeros(3, dtype=np.float64)
    vee = np.array([
        r_err[2, 1] - r_err[1, 2],
        r_err[0, 2] - r_err[2, 0],
        r_err[1, 0] - r_err[0, 1],
    ], dtype=np.float64)
    if angle < math.pi - 1e-4:
        return vee * (angle / (2.0 * math.sin(angle)))
    diag = np.maximum(0.5 * (np.diag(r_err) + 1.0), 0.0)
    axis = np.sqrt(diag)
    k = int(np.argmax(axis))
    for i in range(3):
        if i != k and r_err[i, k] + r_err[k, i] < 0.0:
            axis[i] = -axis[i]
    n = float(np.linalg.norm(axis))
    return (axis / n) * angle if n > 1e-12 else np.zeros(3, dtype=np.float64)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """SO(3) exponential map exp([axis]_x * angle)."""
    c, s = math.cos(angle), math.sin(angle)
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    k = np.array([[0.0, -az, ay], [az, 0.0, -ax], [-ay, ax, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * k + (1.0 - c) * (k @ k)


def _apply_norm_deadzone(v: np.ndarray, dz: float) -> np.ndarray:
    if dz <= 0.0:
        return v
    n = float(np.linalg.norm(v))
    return np.zeros(3, dtype=np.float64) if n <= dz else v * ((n - dz) / n)


def _clamp_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    if max_norm <= 0.0:
        return v
    n = float(np.linalg.norm(v))
    return v * (max_norm / n) if n > max_norm else v


def auto_vel_ff_cutoff_hz(
    wrench_lpf_hz: float,
    inner_kp: float,
    eff_inertia: float,
    hf_crossover_radps: float = 22.0,
    base_loop_delay_s: float = 0.021,
) -> float:
    """Empirical initial pole frequency (Hz) for the 2nd-order velocity FF LPF.

    Matches piper_x_driver/admittance.hpp::auto_vel_ff_cutoff_hz. Note that a
    repeated 2nd-order pole f_c has an effective -3 dB bandwidth of ~0.6436 * f_c.
    """
    two_pi = 2.0 * math.pi
    tau_w = (1.0 / (two_pi * wrench_lpf_hz)) if wrench_lpf_hz > 0.0 else 0.0
    f_delay = 1.0 / (2.0 * two_pi * max(base_loop_delay_s + tau_w, 1e-3))
    omega_in = min(math.sqrt(max(inner_kp, 0.0) / max(eff_inertia, 1e-4)), hf_crossover_radps)
    return max(0.0, min(f_delay, (0.8 * omega_in) / two_pi))


def _implicit_step_vel(
    v: np.ndarray, force: np.ndarray, kp: np.ndarray, mass: float, damp: float, dt: float,
) -> np.ndarray:
    """Unconditionally A-stable full implicit backward-Euler velocity step."""
    denom = (1.0 + (damp / mass) * dt) + (kp / mass) * (dt * dt)
    return (v + (dt / mass) * force) / denom


def _strip_outward(v: np.ndarray, unit_dir: np.ndarray) -> np.ndarray:
    proj = float(np.dot(v, unit_dir))
    return v - proj * unit_dir if proj > 0.0 else v


class _VelFfFilter:
    """2nd-order critically damped LPF H(s) = (w_c/(s+w_c))^2 with 25 ms bumpless off."""

    def __init__(self) -> None:
        self.s1 = np.zeros(3, dtype=np.float64)
        self.out = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.s1[:] = 0.0
        self.out[:] = 0.0

    def rate(self, fc_hz: float) -> np.ndarray:
        """Continuous-time derivative d(out)/dt = w_c (s1 - out), i.e. band-limited reference acceleration."""
        return (2.0 * math.pi * fc_hz) * (self.s1 - self.out) if fc_hz > 0.0 else np.zeros(3, dtype=np.float64)

    def update(self, target: np.ndarray, fc_hz: float, dt: float) -> None:
        if fc_hz > 0.0:
            a = 1.0 - math.exp(-2.0 * math.pi * fc_hz * dt)
            self.s1 += a * (target - self.s1)
            self.out += a * (self.s1 - self.out)
        else:
            decay = math.exp(-dt / 0.025)
            self.s1 *= decay
            self.out *= decay

    def strip_outward(self, unit_dir: np.ndarray) -> None:
        self.s1 = _strip_outward(self.s1, unit_dir)
        self.out = _strip_outward(self.out, unit_dir)


def _mj_full_mass_matrix(model: mujoco.MjModel, data: mujoco.MjData, dst: np.ndarray) -> None:
    """Version-compatible wrapper for mujoco.mj_fullM across MuJoCo 3.0..3.17+."""
    try:
        mujoco.mj_fullM(model, data, dst)
    except TypeError:
        mujoco.mj_fullM(model, dst, data.qM)


@dataclass
class CartesianMitCommand:
    """Target pose and stiffness matching piper_x_interfaces/msg/CartesianMitCommand.

    - position: target tool point position [x, y, z] in base_link frame (m)
    - quat_wxyz: target SDK link6 orientation [w, x, y, z] in base_link frame
    - tool_offset: controlled point offset [x, y, z] in SDK link6 frame relative to J6 flange center (m)
    - kp: 6D diagonal stiffness [kx, ky, kz, krx, kry, krz] (N/m, Nm/rad)
    """

    position: Sequence[float] | np.ndarray
    quat_wxyz: Sequence[float] | np.ndarray
    tool_offset: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0)
    kp: Sequence[float] | np.ndarray = DEFAULT_CARTESIAN_KP


@dataclass
class AdmittanceConfig:
    """200 Hz scalar isotropic decoupled outer-loop admittance parameters."""

    enabled: bool = True
    mass_kg: float = 2.0
    inertia_kgm2: float = 0.06
    damping_ratio: float = 1.0     # Default strictly critically damped (zeta = 1.0)
    damping_pos: float = 0.0       # <= 0: auto-derived from damping_ratio, mass_kg, outer kp
    damping_rot: float = 0.0       # <= 0: auto-derived from damping_ratio, inertia_kgm2, outer kp
    min_damping_pos: float = 20.0
    min_damping_rot: float = 1.0
    inner_kp_pos: float = 800.0
    inner_kp_rot: float = 24.0
    vel_ff_lpf_hz: float = 0.0     # 0: auto-derived from delay & inner BW, <0: disabled, >0: manual Hz
    accel_ff_gain: float = 0.5     # Fraction beta of model inertia feedforward beta*M(q)*J^+*a_ff (0: off)
    wrench_lpf_hz: float = 25.0
    force_deadzone_n: float = 0.35
    torque_deadzone_nm: float = 0.02
    max_vel_mps: float = 0.5
    max_omega_radps: float = 2.0
    max_pos_lag_m: float = 0.05
    max_rot_lag_rad: float = 0.35
    wrench_timeout_s: float = 0.1
    legacy_sensor_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0315)


@dataclass
class ControllerConfig:
    """Full 200 Hz Cartesian MIT + 20 kHz motor ESC simulation configuration."""

    inner_control_hz: float = 200.0
    can_delay_s: float = 0.010
    gravity_compensation: bool = True
    admittance: AdmittanceConfig = field(default_factory=AdmittanceConfig)
    hf_cutoff_omega: float = 22.0
    hf_zeta: float = 0.70
    delay_comp_s: float = 0.010
    task_damping_zeta: float = 0.85
    max_can_rate: float = 22.0
    carrier_lsb_mult: tuple[float, ...] = tuple(float(v) for v in DEFAULT_CARRIER_LSB_MULT)
    joint_prefix: str = ''


class PaxiniSensorModel:
    """PX6D-75A 6-axis F/T sensor model matching paxini_driver conventions.

    - Raw sensor reads at `paxini_ft_site` (SDK link6 + [0, 0, 0.0315] m).
    - Dynamic gravity compensation removes exact mass & COM of bodies downstream
      of `wrench_sensor` (calibrated tool) plus optional runtime single-pose
      payload tare (`tare_payload` / `clear_tare`).
    - Output wrench defaults to `link6` frame (moment shifted from sensor
      reference plane to J6 flange center [0, 0, 0]), matching paxini_driver.
    """

    def __init__(self, model: mujoco.MjModel, prefix: str = '') -> None:
        self.model = model
        self.sensor_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{prefix}wrench_sensor')
        self.ft_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{prefix}paxini_ft_site')
        self.link6_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{prefix}link6_sdk_site')
        f_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f'{prefix}paxini_force')
        t_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f'{prefix}paxini_torque')
        if min(self.sensor_body_id, self.ft_site_id, self.link6_site_id, f_id, t_id) < 0:
            raise ValueError('Required PX6D-75A bodies/sites/sensors not found in MuJoCo model')
        self._f_adr = int(model.sensor_adr[f_id])
        self._t_adr = int(model.sensor_adr[t_id])

        # Calibrated downstream tool mass & COM relative to paxini_ft_site
        self.tool_mass_kg, self.tool_com_s = self._compute_downstream_mass_com()

        # Optional runtime single-pose payload tare (matching paxini_driver /tare service)
        self.payload_mass_kg = 0.0
        self.payload_com_s = np.zeros(3, dtype=np.float64)
        self.runtime_bias = np.zeros(6, dtype=np.float64)
        self.has_runtime_tare = False

    def _compute_downstream_mass_com(self) -> tuple[float, np.ndarray]:
        tmp = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, tmp)
        descendants = {self.sensor_body_id}
        for b_id in range(1, self.model.nbody):
            if int(self.model.body_parentid[b_id]) in descendants:
                descendants.add(b_id)
        r_bs = tmp.site_xmat[self.ft_site_id].reshape(3, 3)
        p_bs = tmp.site_xpos[self.ft_site_id]
        total_m = 0.0
        weighted_b = np.zeros(3, dtype=np.float64)
        for b_id in descendants:
            m = float(self.model.body_mass[b_id])
            total_m += m
            weighted_b += m * tmp.xipos[b_id]
        com_b = weighted_b / max(total_m, 1e-12)
        return total_m, r_bs.T @ (com_b - p_bs)

    def read_raw(self, data: mujoco.MjData) -> np.ndarray:
        """Raw 6D reading [fx, fy, fz, mx, my, mz] at paxini_ft_site in SDK link6/sensor frame."""
        # MuJoCo force/torque sensor reports parent-on-child reaction; negate for external + downward gravity.
        f = -data.sensordata[self._f_adr:self._f_adr + 3]
        t = -data.sensordata[self._t_adr:self._t_adr + 3]
        return np.concatenate([f, t]).astype(np.float64, copy=True)

    def _gravity_wrench_sensor_frame(
        self, r_bs: np.ndarray, mass_kg: float, com_s: np.ndarray,
    ) -> np.ndarray:
        g_vec_b = np.asarray(self.model.opt.gravity, dtype=np.float64)
        f_g = r_bs.T @ (mass_kg * g_vec_b)
        m_g = np.cross(com_s, f_g)
        return np.concatenate([f_g, m_g])

    def read_compensated(self, data: mujoco.MjData, frame: str = 'link6') -> np.ndarray:
        """Gravity-compensated (and tared) 6D wrench in 'link6' (default), 'base_link', or 'wrench_sensor'."""
        r_bs = data.site_xmat[self.ft_site_id].reshape(3, 3)
        w = self.read_raw(data) - self._gravity_wrench_sensor_frame(r_bs, self.tool_mass_kg, self.tool_com_s)
        if self.has_runtime_tare:
            w = w - self.runtime_bias - self._gravity_wrench_sensor_frame(
                r_bs, self.payload_mass_kg, self.payload_com_s,
            )
        if frame == 'wrench_sensor':
            return w
        # Shift moment from paxini_ft_site (+0.0315 m) to link6 flange center (0, 0, 0):
        # M_link6 = M_sensor + r_link6->sensor x F_sensor
        f_l6 = w[:3]
        m_l6 = w[3:6] + np.cross(PAXINI_SENSOR_OFFSET_M, f_l6)
        if frame == 'link6':
            return np.concatenate([f_l6, m_l6])
        if frame == 'base_link':
            return np.concatenate([r_bs @ f_l6, r_bs @ m_l6])
        raise ValueError(f'Unsupported wrench frame {frame!r}; expected link6, base_link, or wrench_sensor')

    def tare_payload(
        self,
        data: mujoco.MjData,
        default_com_m: Sequence[float] = (0.0, 0.0, 0.12),
    ) -> tuple[float, np.ndarray]:
        """Single-pose gravity-aware payload tare (matches paxini_driver /tare service)."""
        r_bs = data.site_xmat[self.ft_site_id].reshape(3, 3)
        g_vec_b = np.asarray(self.model.opt.gravity, dtype=np.float64)
        g_norm = float(np.linalg.norm(g_vec_b))
        g_dir_s = r_bs.T @ (g_vec_b / max(g_norm, 1e-9))

        tool_comp = self.read_raw(data) - self._gravity_wrench_sensor_frame(
            r_bs, self.tool_mass_kg, self.tool_com_s,
        )
        f_res, m_res = tool_comp[:3], tool_comp[3:6]
        mass = max(0.0, float(np.dot(f_res, g_dir_s)) / max(g_norm, 1e-9))
        com = np.asarray(default_com_m, dtype=np.float64).reshape(3).copy()
        if mass > 0.02:
            # Minimum-norm COM perpendicular to gravity + parallel component from default_com_m
            com_perp = np.cross(g_dir_s, m_res) / (mass * g_norm)
            com = com_perp + float(np.dot(com, g_dir_s)) * g_dir_s
        else:
            mass = 0.0
            com[:] = 0.0

        self.payload_mass_kg = mass
        self.payload_com_s = com
        self.runtime_bias = tool_comp - self._gravity_wrench_sensor_frame(r_bs, mass, com)
        self.has_runtime_tare = True
        return mass, com.copy()

    def clear_tare(self) -> None:
        self.payload_mass_kg = 0.0
        self.payload_com_s[:] = 0.0
        self.runtime_bias[:] = 0.0
        self.has_runtime_tare = False


class CartesianAdmittance:
    """200 Hz scalar isotropic decoupled outer-loop admittance integrator (mirrors admittance.hpp)."""

    def __init__(self) -> None:
        self._v_ff = _VelFfFilter()
        self._w_ff = _VelFfFilter()
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.wrench_filt_init = False
        self.p_ref = np.zeros(3, dtype=np.float64)
        self.r_ref = np.eye(3, dtype=np.float64)
        self.v_ref = np.zeros(3, dtype=np.float64)
        self.w_ref = np.zeros(3, dtype=np.float64)
        self._v_ff.reset()
        self._w_ff.reset()
        self.f_filt = np.zeros(3, dtype=np.float64)
        self.tau_filt = np.zeros(3, dtype=np.float64)
        self.applied_damping_pos = 0.0
        self.applied_damping_rot = 0.0
        self.vel_ff_cutoff_pos_hz = 0.0
        self.vel_ff_cutoff_rot_hz = 0.0
        self.effective_mass_kg = 1.5
        self.effective_inertia_kgm2 = 0.03
        self._last_time = 0.0
        self._last_tool_offset = np.zeros(3, dtype=np.float64)

    @property
    def ff_linear_velocity(self) -> np.ndarray:
        return self._v_ff.out

    @property
    def ff_angular_velocity(self) -> np.ndarray:
        return self._w_ff.out

    @property
    def ff_linear_acceleration(self) -> np.ndarray:
        return self._v_ff.rate(self.vel_ff_cutoff_pos_hz)

    @property
    def ff_angular_acceleration(self) -> np.ndarray:
        return self._w_ff.rate(self.vel_ff_cutoff_rot_hz)

    def step(
        self,
        cmd: CartesianMitCommand,
        p_curr: np.ndarray,
        r_curr: np.ndarray,
        ext_wrench: np.ndarray | None,
        wrench_frame: str,
        wrench_age_s: float,
        cfg: AdmittanceConfig,
        now_s: float,
        m_eff: float = 1.5,
        i_eff: float = 0.03,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tool_off = np.asarray(cmd.tool_offset, dtype=np.float64).reshape(3)
        reinit = (not self.initialized) or float(np.sum((tool_off - self._last_tool_offset) ** 2)) > 1e-10
        if reinit:
            self.p_ref = p_curr.copy()
            self.r_ref = r_curr.copy()
            self.v_ref[:] = 0.0
            self.w_ref[:] = 0.0
            self._v_ff.reset()
            self._w_ff.reset()
            self.wrench_filt_init = False
            self.initialized = True
            self._last_time = now_s
            self._last_tool_offset = tool_off.copy()

        dt = min(max(0.005 if reinit else (now_s - self._last_time), 1e-4), 0.05)
        self._last_time = now_s

        # 1. External wrench -> base_link at tool_offset + LPF + isotropic norm deadzone
        f_raw = np.zeros(3, dtype=np.float64)
        tau_raw = np.zeros(3, dtype=np.float64)
        if ext_wrench is not None and (
            cfg.wrench_timeout_s <= 0.0 or (0.0 <= wrench_age_s <= cfg.wrench_timeout_s)
        ):
            w6 = np.asarray(ext_wrench, dtype=np.float64).reshape(6)
            f_in, m_in = w6[:3], w6[3:6]
            if wrench_frame == 'base_link':
                f_raw = f_in
                tau_raw = m_in - np.cross(r_curr @ tool_off, f_in)
            else:
                r_l6 = tool_off.copy()
                if wrench_frame == 'wrench_sensor':
                    r_l6 = r_l6 - np.asarray(cfg.legacy_sensor_offset_m, dtype=np.float64)
                f_raw = r_curr @ f_in
                tau_raw = r_curr @ (m_in - np.cross(r_l6, f_in))

        if (not self.wrench_filt_init) or cfg.wrench_lpf_hz <= 0.0:
            self.f_filt = f_raw.copy()
            self.tau_filt = tau_raw.copy()
            self.wrench_filt_init = True
        else:
            alpha = 1.0 - math.exp(-2.0 * math.pi * cfg.wrench_lpf_hz * dt)
            self.f_filt += alpha * (f_raw - self.f_filt)
            self.tau_filt += alpha * (tau_raw - self.tau_filt)

        f_ext = _apply_norm_deadzone(self.f_filt, cfg.force_deadzone_n)
        tau_ext = _apply_norm_deadzone(self.tau_filt, cfg.torque_deadzone_nm)

        # 2. Outer virtual spring
        p_target = np.asarray(cmd.position, dtype=np.float64).reshape(3)
        r_target = _quat_to_mat(cmd.quat_wxyz)
        kp_arr = np.maximum(np.asarray(cmd.kp, dtype=np.float64).reshape(6), 0.0)
        kp_pos, kp_rot = kp_arr[:3], kp_arr[3:6]

        # 3. Scalar isotropic full implicit backward-Euler integration (unconditionally A-stable)
        m_d = max(cfg.mass_kg, 0.2)
        i_d = max(cfg.inertia_kgm2, 0.005)
        zeta = max(cfg.damping_ratio, 0.1)
        d_v = (
            cfg.damping_pos
            if cfg.damping_pos > 0.0
            else max(cfg.min_damping_pos, 2.0 * zeta * math.sqrt(m_d * float(np.mean(kp_pos))))
        )
        d_w = (
            cfg.damping_rot
            if cfg.damping_rot > 0.0
            else max(cfg.min_damping_rot, 2.0 * zeta * math.sqrt(i_d * float(np.mean(kp_rot))))
        )
        self.applied_damping_pos = d_v
        self.applied_damping_rot = d_w
        self.effective_mass_kg = m_eff
        self.effective_inertia_kgm2 = i_eff

        self.v_ref = _implicit_step_vel(self.v_ref, kp_pos * (p_target - self.p_ref) + f_ext, kp_pos, m_d, d_v, dt)
        self.w_ref = _implicit_step_vel(
            self.w_ref, kp_rot * _rotation_error_vec(r_target, self.r_ref) + tau_ext, kp_rot, i_d, d_w, dt,
        )

        # 4. Isotropic velocity norm clamp
        self.v_ref = _clamp_norm(self.v_ref, cfg.max_vel_mps)
        self.w_ref = _clamp_norm(self.w_ref, cfg.max_omega_radps)

        # 5. SO(3) pose integration
        self.p_ref = self.p_ref + self.v_ref * dt
        w_norm = float(np.linalg.norm(self.w_ref))
        dtheta = w_norm * dt
        if dtheta > 1e-12:
            self.r_ref = _rodrigues(self.w_ref / w_norm, dtheta) @ self.r_ref

        # 6. Anti-windup lag clamping (also strips outward tails inside velocity FF filters)
        if cfg.max_pos_lag_m > 0.0:
            lag = self.p_ref - p_curr
            lag_n = float(np.linalg.norm(lag))
            if lag_n > cfg.max_pos_lag_m:
                d_hat = lag / lag_n
                self.p_ref = p_curr + d_hat * cfg.max_pos_lag_m
                self.v_ref = _strip_outward(self.v_ref, d_hat)
                self._v_ff.strip_outward(d_hat)

        if cfg.max_rot_lag_rad > 0.0:
            rot_lag = _rotation_error_vec(self.r_ref, r_curr)
            rot_n = float(np.linalg.norm(rot_lag))
            if rot_n > cfg.max_rot_lag_rad:
                d_hat = rot_lag / rot_n
                self.r_ref = _rodrigues(d_hat, cfg.max_rot_lag_rad) @ r_curr
                self.w_ref = _strip_outward(self.w_ref, d_hat)
                self._w_ff.strip_outward(d_hat)

        eff_kp = np.array([
            max(cfg.inner_kp_pos, kp_pos[0]),
            max(cfg.inner_kp_pos, kp_pos[1]),
            max(cfg.inner_kp_pos, kp_pos[2]),
            max(cfg.inner_kp_rot, kp_rot[0]),
            max(cfg.inner_kp_rot, kp_rot[1]),
            max(cfg.inner_kp_rot, kp_rot[2]),
        ], dtype=np.float64)

        # 7. 2nd-order critically damped velocity feedforward LPF (25 ms bumpless decay when disabled)
        def _resolve_fc(eff_kp_mean: float, eff_inertia: float) -> float:
            if cfg.vel_ff_lpf_hz > 0.0:
                return cfg.vel_ff_lpf_hz
            if cfg.vel_ff_lpf_hz == 0.0:
                return auto_vel_ff_cutoff_hz(cfg.wrench_lpf_hz, eff_kp_mean, eff_inertia)
            return 0.0

        self.vel_ff_cutoff_pos_hz = _resolve_fc(float(np.mean(eff_kp[:3])), m_eff)
        self.vel_ff_cutoff_rot_hz = _resolve_fc(float(np.mean(eff_kp[3:6])), i_eff)
        self._v_ff.update(self.v_ref, self.vel_ff_cutoff_pos_hz, dt)
        self._w_ff.update(self.w_ref, self.vel_ff_cutoff_rot_hz, dt)
        return self.p_ref.copy(), self.r_ref.copy(), eff_kp, self._v_ff.out.copy(), self._w_ff.out.copy()


class PiperCartesianMitController:
    """Drop-in MuJoCo controller mirroring piper_x_driver 200 Hz Cartesian MIT + admittance."""

    def __init__(self, model: mujoco.MjModel, config: ControllerConfig | None = None) -> None:
        self.model = model
        self.config = config or ControllerConfig()
        p = self.config.joint_prefix

        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{p}joint{i}') for i in range(1, 7)]
        self.act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'{p}torq_j{i}') for i in range(1, 7)]
        if min(self.joint_ids) < 0 or min(self.act_ids) < 0:
            raise ValueError('Required joints joint1..joint6 or actuators torq_j1..torq_j6 not found')
        self.qpos_adr = np.array([int(model.jnt_qposadr[j]) for j in self.joint_ids], dtype=np.int64)
        self.dof_adr = np.array([int(model.jnt_dofadr[j]) for j in self.joint_ids], dtype=np.int64)

        self.gripper_jnt_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{p}joint7'),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{p}joint8'),
        ]
        self.gripper_act_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'{p}pos_j7'),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'{p}pos_j8'),
        ]

        self.sensor = PaxiniSensorModel(model, prefix=p)
        self.admittance = CartesianAdmittance()
        self._shadow = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self._m_full = np.zeros((model.nv, model.nv), dtype=np.float64)

        dt = float(model.opt.timestep)
        self.inner_decimation = max(1, round(1.0 / (self.config.inner_control_hz * dt)))
        self.delay_substeps = max(0, round(self.config.can_delay_s / dt))
        self._carrier_kp = np.asarray(self.config.carrier_lsb_mult, dtype=np.float64) * MIT_KP_LSB

        self._step_count = 0
        self._fb_delay_buf: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=self.delay_substeps + 1)
        self._latched_foc_pos = np.zeros(6, dtype=np.float64)
        self._latched_foc_kp = np.zeros(6, dtype=np.float64)
        self._latched_foc_kd = np.zeros(6, dtype=np.float64)
        self._latched_foc_vel = np.zeros(6, dtype=np.float64)
        self._latched_tau_ff = np.zeros(6, dtype=np.float64)

    def reset(
        self,
        data: mujoco.MjData,
        q_init: Sequence[float] | np.ndarray | None = None,
        gripper_width_m: float | None = None,
    ) -> None:
        """Reset controller state, CAN delay buffer, and optionally joint configuration."""
        if q_init is not None:
            self.set_joints(data, q_init, gripper_width_m=0.0 if gripper_width_m is None else gripper_width_m)
        elif gripper_width_m is not None:
            self.set_gripper(data, gripper_width_m)
        q0 = data.qpos[self.qpos_adr].copy()
        dq0 = data.qvel[self.dof_adr].copy()
        self._fb_delay_buf.clear()
        for _ in range(self.delay_substeps + 1):
            self._fb_delay_buf.append((q0.copy(), dq0.copy()))
        self._latched_foc_pos = q0.copy()
        self._latched_foc_kp[:] = 0.0
        self._latched_foc_kd[:] = 2.0 * MIT_KD_LSB
        self._latched_foc_vel[:] = 0.0
        self._latched_tau_ff[:] = 0.0
        self._step_count = 0
        self.admittance.reset()
        if self.config.gravity_compensation:
            data.ctrl[self.act_ids] = self._gravity_torque(data)
            mujoco.mj_forward(self.model, data)

    def _gravity_torque(self, data: mujoco.MjData) -> np.ndarray:
        self._shadow.qpos[:] = data.qpos
        self._shadow.qvel[:] = 0.0
        self._shadow.qacc[:] = 0.0
        self._shadow.qfrc_applied[:] = 0.0
        self._shadow.xfrc_applied[:] = 0.0
        mujoco.mj_inverse(self.model, self._shadow)
        return self._shadow.qfrc_inverse[self.dof_adr].copy()

    def set_joints(
        self,
        data: mujoco.MjData,
        q6: Sequence[float] | np.ndarray,
        gripper_width_m: float = 0.0,
    ) -> None:
        data.qpos[self.qpos_adr] = np.asarray(q6, dtype=np.float64).reshape(6)
        data.qvel[self.dof_adr] = 0.0
        self.set_gripper(data, gripper_width_m, set_qpos=True)
        mujoco.mj_forward(self.model, data)

    def set_gripper(
        self, data: mujoco.MjData, width_m: float, *, set_qpos: bool = False,
    ) -> None:
        half = float(np.clip(0.5 * width_m, 0.0, 0.035))
        if self.gripper_act_ids[0] >= 0 and self.gripper_act_ids[1] >= 0:
            data.ctrl[self.gripper_act_ids[0]] = half
            data.ctrl[self.gripper_act_ids[1]] = -half
        if set_qpos and self.gripper_jnt_ids[0] >= 0 and self.gripper_jnt_ids[1] >= 0:
            data.qpos[self.model.jnt_qposadr[self.gripper_jnt_ids[0]]] = half
            data.qpos[self.model.jnt_qposadr[self.gripper_jnt_ids[1]]] = -half
            data.qvel[self.model.jnt_dofadr[self.gripper_jnt_ids[0]]] = 0.0
            data.qvel[self.model.jnt_dofadr[self.gripper_jnt_ids[1]]] = 0.0

    def forward_kinematics(
        self,
        data: mujoco.MjData,
        tool_offset: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (position_base, R_base_link6) for tool_offset in SDK link6 frame."""
        r_bl6 = data.site_xmat[self.sensor.link6_site_id].reshape(3, 3).copy()
        p_l6 = data.site_xpos[self.sensor.link6_site_id]
        off = np.asarray(tool_offset, dtype=np.float64).reshape(3)
        return (p_l6 + r_bl6 @ off).copy(), r_bl6

    def read_wrench(self, data: mujoco.MjData, frame: str = 'link6') -> np.ndarray:
        """Read gravity-compensated (and tared) 6D wrench from PX6D-75A."""
        return self.sensor.read_compensated(data, frame=frame)

    def tare_payload(
        self, data: mujoco.MjData, default_com_m: Sequence[float] = (0.0, 0.0, 0.12),
    ) -> tuple[float, np.ndarray]:
        return self.sensor.tare_payload(data, default_com_m=default_com_m)

    def clear_tare(self) -> None:
        self.sensor.clear_tare()

    def _damped_block_wrench(
        self, a_bb: np.ndarray, d_vec: np.ndarray, v_task: np.ndarray,
    ) -> np.ndarray:
        s = np.sqrt(np.maximum(d_vec, 0.0))
        if float(np.max(s)) <= 0.0:
            return np.zeros(3, dtype=np.float64)
        vals, vecs = np.linalg.eigh((s[:, None] * a_bb) * s[None, :])
        cap = self.config.max_can_rate
        scale = np.where(vals > cap, cap / np.maximum(vals, 1e-12), 1.0)
        z = vecs.T @ (s * v_task)
        return s * (vecs @ (scale * z))

    def _update_inner_loop(
        self,
        data: mujoco.MjData,
        cmd: CartesianMitCommand,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        ext_wrench: np.ndarray | None,
        wrench_frame: str,
        wrench_age_s: float,
    ) -> None:
        # Evaluate FK, 6x6 Jacobian, and joint-space mass matrix on shadow MjData at delayed q_meas
        self._shadow.qpos[:] = data.qpos
        self._shadow.qpos[self.qpos_adr] = q_meas
        self._shadow.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self._shadow)
        mujoco.mj_comPos(self.model, self._shadow)
        mujoco.mj_crb(self.model, self._shadow)

        tool_off = np.asarray(cmd.tool_offset, dtype=np.float64).reshape(3)
        r_curr = self._shadow.site_xmat[self.sensor.link6_site_id].reshape(3, 3)
        p_curr = self._shadow.site_xpos[self.sensor.link6_site_id] + r_curr @ tool_off

        mujoco.mj_jac(self.model, self._shadow, self._jacp, self._jacr, p_curr, self.sensor.sensor_body_id)
        j_mat = np.vstack([self._jacp[:, self.dof_adr], self._jacr[:, self.dof_adr]])

        _mj_full_mass_matrix(self.model, self._shadow, self._m_full)
        m_vec = np.maximum(self._m_full[self.dof_adr, self.dof_adr], 1e-6)
        inv_m = 1.0 / m_vec
        inv_sqrt_m = np.sqrt(inv_m)

        # Task-space mobility blocks A_vv, A_ww & effective task inertias (shared with auto velocity FF cutoff)
        j_v, j_w = j_mat[:3, :], j_mat[3:, :]
        a_vv = (j_v * inv_m[None, :]) @ j_v.T
        a_ww = (j_w * inv_m[None, :]) @ j_w.T
        tr_vv, tr_ww = float(np.trace(a_vv)), float(np.trace(a_ww))
        m_eff = float(np.clip(3.0 / tr_vv, 0.4, 8.0)) if tr_vv > 1e-6 else 1.5
        i_eff = float(np.clip(3.0 / tr_ww, 0.005, 0.5)) if tr_ww > 1e-6 else 0.03

        if self.config.admittance.enabled:
            wrench_in = self.sensor.read_compensated(data, frame=wrench_frame) if ext_wrench is None else ext_wrench
            p_des, r_des, eff_kp, v_ff, w_ff = self.admittance.step(
                cmd, p_curr, r_curr, wrench_in, wrench_frame, wrench_age_s,
                self.config.admittance, float(data.time), m_eff=m_eff, i_eff=i_eff,
            )
        else:
            p_des = np.asarray(cmd.position, dtype=np.float64).reshape(3)
            r_des = _quat_to_mat(cmd.quat_wxyz)
            eff_kp = np.maximum(np.asarray(cmd.kp, dtype=np.float64).reshape(6), 0.0)
            v_ff = np.zeros(3, dtype=np.float64)
            w_ff = np.zeros(3, dtype=np.float64)

        if float(np.max(eff_kp)) <= 0.0:
            self._latched_foc_pos = q_meas.copy()
            self._latched_foc_kp[:] = 0.0
            self._latched_foc_kd[:] = 2.0 * MIT_KD_LSB
            self._latched_foc_vel[:] = 0.0
            self._latched_tau_ff[:] = 0.0
            return

        # 20 kHz high-pass motor ESC damping
        k_q = j_mat.T @ (eff_kp[:, None] * j_mat)
        eigvals, eigvecs = np.linalg.eigh((inv_sqrt_m[:, None] * k_q) * inv_sqrt_m[None, :])
        w2 = np.maximum(eigvals, 0.0)
        wc2 = self.config.hf_cutoff_omega ** 2
        r_hf = (w2 / (w2 + wc2)) * (2.0 * self.config.hf_zeta * np.sqrt(w2) + self.config.delay_comp_s * w2)
        kd_hf = m_vec * ((eigvecs ** 2) @ r_hf)
        self._latched_foc_kd = np.clip(np.maximum(2.0 * MIT_KD_LSB, kd_hf), 0.0, 100.0)

        # 200 Hz 3x3 closed-form PSD decoupled task-space relative damping D_in * (v_ee - v_ff)
        d_v = 2.0 * self.config.task_damping_zeta * np.sqrt(m_eff * eff_kp[:3])
        d_w = 2.0 * self.config.task_damping_zeta * np.sqrt(i_eff * eff_kp[3:6])

        v_ee = j_mat @ dq_meas
        f_net = eff_kp[:3] * (p_des - p_curr) - self._damped_block_wrench(a_vv, d_v, v_ee[:3] - v_ff)
        tau_net = eff_kp[3:6] * _rotation_error_vec(r_des, r_curr) - self._damped_block_wrench(a_ww, d_w, v_ee[3:6] - w_ff)

        tau_raw = j_mat.T @ np.concatenate([f_net, tau_net])
        self._latched_foc_vel[:] = 0.0
        if self.config.admittance.enabled:
            # Damped least squares joint-space mapping (no amplification near singularities)
            jjt = j_mat @ j_mat.T + 1e-4 * np.eye(6)
            self._latched_foc_vel = j_mat.T @ np.linalg.solve(jjt, np.concatenate([v_ff, w_ff]))
            gain = self.config.admittance.accel_ff_gain
            if gain > 0.0:
                acc_ff = np.concatenate([self.admittance.ff_linear_acceleration, self.admittance.ff_angular_acceleration])
                m_q = self._m_full[np.ix_(self.dof_adr, self.dof_adr)]
                tau_raw = tau_raw + gain * (m_q @ (j_mat.T @ np.linalg.solve(jjt, acc_ff)))
        tau_raw = np.clip(tau_raw, -JOINT_TORQUE_LIMITS, JOINT_TORQUE_LIMITS)

        # Quantized positive kp carrier fold (exact match to piper_x_driver/src/controller.cpp)
        dq_lo = np.maximum(-0.8, -11.5 - q_meas)
        dq_hi = np.minimum(0.8, 11.5 - q_meas)
        dq_fold = np.clip(tau_raw / self._carrier_kp, dq_lo, dq_hi)
        self._latched_foc_kp = self._carrier_kp.copy()
        self._latched_foc_pos = q_meas + dq_fold
        self._latched_tau_ff = tau_raw - self._carrier_kp * dq_fold

    def compute_ctrl(
        self,
        data: mujoco.MjData,
        command: CartesianMitCommand,
        *,
        update_inner_loop: bool | None = None,
        ext_wrench: np.ndarray | None = None,
        wrench_frame: str = 'link6',
        wrench_age_s: float = 0.0,
    ) -> np.ndarray:
        """Compute 6-joint motor torques (Nm) for the current physics substep."""
        q_true = data.qpos[self.qpos_adr].copy()
        dq_true = data.qvel[self.dof_adr].copy()
        if not self._fb_delay_buf:
            for _ in range(self.delay_substeps + 1):
                self._fb_delay_buf.append((q_true.copy(), dq_true.copy()))
        else:
            self._fb_delay_buf.append((q_true.copy(), dq_true.copy()))
        q_meas, dq_meas = self._fb_delay_buf[0]

        do_update = (self._step_count % self.inner_decimation == 0) if update_inner_loop is None else update_inner_loop
        if do_update:
            self._update_inner_loop(data, command, q_meas, dq_meas, ext_wrench, wrench_frame, wrench_age_s)
        self._step_count += 1

        # Live 20 kHz motor ESC PD execution + gravity compensation
        tau_grav = self._gravity_torque(data) if self.config.gravity_compensation else np.zeros(6, dtype=np.float64)

        tau_motor = (
            self._latched_foc_kp * (self._latched_foc_pos - q_true)
            + self._latched_foc_kd * (self._latched_foc_vel - dq_true)
            + self._latched_tau_ff
            + tau_grav
        )
        return np.clip(tau_motor, -100.0, 100.0)

    def step_physics(
        self,
        data: mujoco.MjData,
        command: CartesianMitCommand,
        *,
        gripper_width_m: float | None = None,
        ext_wrench: np.ndarray | None = None,
        wrench_frame: str = 'link6',
        wrench_age_s: float = 0.0,
    ) -> np.ndarray:
        """Apply control torques and advance MuJoCo by 1 physics timestep."""
        tau = self.compute_ctrl(
            data, command, ext_wrench=ext_wrench, wrench_frame=wrench_frame, wrench_age_s=wrench_age_s,
        )
        data.ctrl[self.act_ids] = tau
        if gripper_width_m is not None:
            self.set_gripper(data, gripper_width_m)
        mujoco.mj_step(self.model, data)
        return tau

    def step_policy(
        self,
        data: mujoco.MjData,
        command: CartesianMitCommand,
        *,
        n_substeps: int | None = None,
        policy_hz: float = 50.0,
        gripper_width_m: float | None = None,
    ) -> None:
        """Advance one policy step (default 50 Hz = 20 ms) with 200 Hz inner loop."""
        steps = max(1, round(1.0 / (policy_hz * float(self.model.opt.timestep)))) if n_substeps is None else int(n_substeps)
        for _ in range(steps):
            self.step_physics(data, command, gripper_width_m=gripper_width_m)
