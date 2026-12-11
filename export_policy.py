"""导出确定性 TorchScript / ONNX 策略并验证序列数值等价性与推理延迟"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, cast

import numpy as np
import torch
from tensordict import TensorDict

from insertion.policy import load_checkpoint
from insertion.spatial_memory import BLOCK, CELL_M, CHANNELS, GRID, PATCH
from insertion.transforms import (
    action_target,
    actor_observation,
    canonical_quat,
    quat_mul,
    quat_rotvec,
    rotate,
    rotvec_quat,
    transform_wrench,
)


def prune_mean_head(model: torch.nn.Module) -> None:
    mlp = getattr(model, "mlp")
    layers = list(mlp)
    if layers and isinstance(layers[-1], torch.nn.Linear) and layers[-1].out_features == 6:
        # gSDE 等将 log_std 存于分布对象的模型，导出图本身仅含 6 维均值头
        return
    if (len(layers) < 2 or not isinstance(layers[-2], torch.nn.Linear)
            or not isinstance(layers[-1], torch.nn.Unflatten)
            or tuple(layers[-1].unflattened_size) != (2, 6) or layers[-2].out_features != 12):
        raise ValueError("mean-head pruning requires a six-action mean/log_std MLP")
    head = layers[-2]
    mean_head = torch.nn.Linear(head.in_features, 6, device=head.weight.device, dtype=head.weight.dtype)
    with torch.no_grad():
        mean_head.weight.copy_(head.weight[:6])
        mean_head.bias.copy_(head.bias[:6])
    setattr(model, "mlp", torch.nn.Sequential(*layers[:-2], mean_head))
    setattr(model, "deterministic_output", torch.nn.Identity())


def _sample_obs(rng: np.random.Generator, norm_enabled: bool, span: float, last: torch.Tensor) -> torch.Tensor:
    pos = torch.from_numpy(rng.uniform(-span, span, (1, 3)).astype(np.float32))
    quat = rotvec_quat(torch.from_numpy(rng.uniform(-0.35, 0.35, (1, 3)).astype(np.float32)))
    scale = [0.5] * 6 if norm_enabled else [2., 2., 2., 0.05, 0.05, 0.05]
    wrench = torch.from_numpy((rng.normal(size=(1, 6)) * scale).astype(np.float32))
    obs = actor_observation(pos, quat, torch.tensor([[0., 0., -0.015]]), torch.tensor([[1., 0., 0., 0.]]), wrench)
    return torch.cat((obs, last), -1)


def _run_ood_checks(session, actor, metadata: dict, hidden_shape: list[int],
                    grid_shape: list[int] | None, check_closed_loop: bool) -> dict:
    """导出门禁：H1 极值有界/数值一致、H2 q/-q 不变性、H3 自由空间回正、H4 力矩零偏不飞离、R5/R6 灵敏度诊断。"""
    rng = np.random.default_rng(2026)
    contract = metadata["contract"]
    width = contract["actor_dimension"]
    t_lim = float(contract.get("translation_limit_m", 0.001))
    r_lim = float(contract.get("rotation_component_limit_rad", 0.5 * math.pi / 180.0))
    norm_cfg = contract.get("wrench_normalization") or {}
    norm_on = bool(norm_cfg.get("enabled"))
    moment_per_force = float(norm_cfg.get(
        "moment_per_force_m", contract.get("moment_limit_nm", 3.0) / contract.get("force_limit_n", 40.0)))
    bounds = getattr(actor, "action_bound", None)
    has_enc = getattr(actor, "obs_encoder", None) is not None
    extra = width - 13

    def zero_state() -> tuple[np.ndarray, np.ndarray | None]:
        return (np.zeros(hidden_shape, dtype=np.float32),
                np.zeros(grid_shape, dtype=np.float32) if grid_shape is not None else None)

    def pad_obs(obs13: torch.Tensor, last: torch.Tensor | None = None) -> np.ndarray:
        if extra <= 0:
            return obs13.numpy()
        tail = torch.zeros(1, extra) if last is None else last
        return torch.cat((obs13, tail), -1).numpy()

    def ort_step(obs_np: np.ndarray, h: np.ndarray, g: np.ndarray | None):
        out = session.run(None, {"obs": obs_np, "h_in": h, **({"grid_in": g} if g is not None else {})})
        return (out[0], out[1], out[2]) if g is not None else (out[0], out[1], None)

    def scale_wrench(wrench_si: torch.Tensor, f_ref: float) -> torch.Tensor:
        if not norm_on:
            return wrench_si
        return torch.cat((wrench_si[:, :3] / f_ref, wrench_si[:, 3:] / (f_ref * moment_per_force)), -1)

    def tilt_deg(q: torch.Tensor) -> float:
        axis = rotate(q, torch.tensor([[0., 0., 1.]]))
        return math.degrees(math.atan2(float(torch.linalg.vector_norm(axis[:, :2])), float(axis[0, 2])))

    def clamp_step(vec: torch.Tensor, limit: float) -> torch.Tensor:
        norm = float(torch.linalg.vector_norm(vec))
        return vec * (limit / norm) if norm > limit else vec

    # H1: 2000 步极值随机输入（含非单位/负 qw 四元数），校验有限性、径向动作界、隐状态界及 ORT==PyTorch
    h, g = zero_state()
    actor.reset()
    max_ap = max_ar = max_h = max_ort_err = 0.0
    scales = np.array([0.01, 0.01, 0.01, 1., 1., 1., 1., 0.2, 0.2, 0.2, 0.1, 0.1, 0.1], dtype=np.float32)
    for step in range(2000):
        if step % 50 == 0:
            h, g = zero_state()
            actor.reset()
        mag = np.exp(rng.uniform(math.log(1e-3), math.log(1e3), size=(1, 13))).astype(np.float32)
        raw = rng.normal(size=(1, 13)).astype(np.float32) * scales * mag
        q_raw = rng.normal(size=(1, 4)).astype(np.float32)
        q_raw = q_raw / max(float(np.linalg.norm(q_raw)), 1e-6) * float(rng.uniform(0.5, 2.0))
        raw[:, 3:7] = -q_raw if rng.random() < 0.5 else q_raw
        obs_np = np.concatenate((raw, np.zeros((1, extra), dtype=np.float32)), axis=-1) if extra > 0 else raw
        act, h, g = ort_step(obs_np, h, g)
        if not (np.isfinite(act).all() and np.isfinite(h).all() and (g is None or np.isfinite(g).all())):
            raise RuntimeError("H1 failed: non-finite ONNX output under OOD input")
        max_ap = max(max_ap, float(np.linalg.norm(act[0, :3])))
        max_ar = max(max_ar, float(np.linalg.norm(act[0, 3:6])))
        max_h = max(max_h, float(np.max(np.abs(h))))
        if step < 200:
            ref = actor(TensorDict({"actor": torch.from_numpy(obs_np)}, [1])).numpy()
            max_ort_err = max(max_ort_err, float(np.max(np.abs(act - ref))))
            np.testing.assert_allclose(act, ref, rtol=1e-3, atol=1e-3)
    if bounds is not None and (max_ap > bounds.pos_bound * (1.0 + 1e-5) or max_ar > bounds.rot_bound * (1.0 + 1e-5)):
        raise RuntimeError(f"H1 failed: action norm ({max_ap:.3f}, {max_ar:.3f}) exceeded bounds "
                           f"({bounds.pos_bound}, {bounds.rot_bound})")
    if max_h > 1.0 + 1e-4:
        raise RuntimeError(f"H1 failed: hidden state |h|={max_h:.4f} exceeded 1")

    # H2: q 与 -q 符号不变性（100 组非 180° 姿态）
    max_q_sign_err = 0.0
    for _ in range(100):
        pos = torch.from_numpy(rng.uniform(-0.04, 0.04, (1, 3)).astype(np.float32))
        q = rotvec_quat(torch.from_numpy(rng.uniform(-0.6, 0.6, (1, 3)).astype(np.float32)))
        w = torch.from_numpy(rng.normal(0.0, 0.5, (1, 6)).astype(np.float32))
        a_p, _, _ = ort_step(pad_obs(torch.cat((pos, q, w), -1)), *zero_state())
        a_n, _, _ = ort_step(pad_obs(torch.cat((pos, -q, w), -1)), *zero_state())
        max_q_sign_err = max(max_q_sign_err, float(np.max(np.abs(a_p - a_n))))
    if has_enc and max_q_sign_err > 1e-5:
        raise RuntimeError(f"H2 failed: quaternion sign invariance error {max_q_sign_err:.2e} > 1e-5")

    # H3: 自由空间运动学回正（含真机 bug-1 位姿）
    goal, goal_q, zero_w = torch.tensor([[0., 0., -0.015]]), torch.tensor([[1., 0., 0., 0.]]), torch.zeros(1, 6)

    def rollout_kinematic(p0: torch.Tensor, q0: torch.Tensor, wrench_si: torch.Tensor,
                          f_ref: float, steps: int) -> tuple[np.ndarray, float, float, float, int]:
        p, q = p0.clone(), q0.clone()
        hh, gg = zero_state()
        last_a, w_obs = torch.zeros(1, extra), scale_wrench(wrench_si, f_ref)
        first_act: np.ndarray | None = None
        max_tilt, max_z, up_steps = tilt_deg(q), float(p[0, 2]), 0
        for s in range(steps):
            act, hh, gg = ort_step(pad_obs(actor_observation(p, q, goal, goal_q, w_obs), last_a), hh, gg)
            if s == 0:
                first_act = act[0].copy()
            up_steps += int(act[0, 2] > 2.0)
            last_a = torch.zeros(1, extra)
            if extra > 0:
                n_act = min(extra, 6)
                last_a[:, :n_act] = torch.from_numpy(act[:, :n_act])
            p = p + clamp_step(torch.from_numpy(act[:, :3]) * t_lim, 0.010)
            p[:, 2] = p[:, 2].clamp_min(0.0)
            q = canonical_quat(quat_mul(rotvec_quat(clamp_step(torch.from_numpy(act[:, 3:6]) * r_lim, math.radians(2.3))), q))
            max_tilt = max(max_tilt, tilt_deg(q))
            max_z = max(max_z, float(p[0, 2]))
        assert first_act is not None
        return first_act, tilt_deg(q), max_tilt, max_z, up_steps

    h3_sign_ok, h3_max_overshoot, h3_max_final_tilt = True, 0.0, 0.0
    for theta_deg in (10.0, 20.0, 30.0, 40.0):
        t_rad = math.radians(theta_deg)
        for az_i in range(4):
            az = az_i * math.pi / 2.0
            q_tilt = rotvec_quat(torch.tensor([[t_rad * math.cos(az), t_rad * math.sin(az), 0.]]))
            for psi_deg in (0.0, 25.0, -25.0):
                q0 = canonical_quat(quat_mul(rotvec_quat(torch.tensor([[0., 0., math.radians(psi_deg)]])), q_tilt))
                for z0 in (0.005, 0.040):
                    p0 = torch.tensor([[0.010, 0.0, z0]])
                    err_rv = quat_rotvec(actor_observation(p0, q0, goal, goal_q, zero_w)[:, 3:7])[0].numpy()
                    a0, fin_t, max_t, _, _ = rollout_kinematic(p0, q0, zero_w, 5.0, 100)
                    if theta_deg >= 15.0 and float(np.dot(a0[3:6], err_rv)) <= 0.0:
                        h3_sign_ok = False
                    h3_max_overshoot = max(h3_max_overshoot, max_t - theta_deg)
                    h3_max_final_tilt = max(h3_max_final_tilt, fin_t)
    bug1_p = torch.tensor([[0.0171, -0.0057, 0.0384]])
    bug1_q = rotvec_quat(torch.tensor([[math.radians(10.1), math.radians(-18.3), math.radians(-27.7)]]))
    bug1_a0, bug1_fin_tilt, _, _, _ = rollout_kinematic(bug1_p, bug1_q, zero_w, 5.0, 100)

    # H4: 力矩/力零偏 60 步不飞离
    def axis_wrench(index: int, value: float) -> torch.Tensor:
        w = torch.zeros(1, 6)
        w[0, index] = value
        return w

    nom_p, nom_q = torch.tensor([[0.005, -0.004, 0.008]]), torch.tensor([[1., 0., 0., 0.]])
    h4_max_rise, h4_max_up_steps, h4_max_tilt = 0.0, 0, 0.0
    f_refs = (3.0, 5.0, 15.0) if norm_on else (1.0,)
    bias_cases = ([axis_wrench(3 + ax, v) for ax in range(3) for v in (-0.20, -0.10, 0.10, 0.20)]
                  + [axis_wrench(ax, v) for ax in range(3) for v in (-1.5, 1.5)])
    for f_ref in f_refs:
        for w_bias in bias_cases:
            _, _, max_t, max_z, up_n = rollout_kinematic(nom_p, nom_q, w_bias, f_ref, 60)
            h4_max_rise = max(h4_max_rise, max_z - float(nom_p[0, 2]))
            h4_max_up_steps = max(h4_max_up_steps, up_n)
            h4_max_tilt = max(h4_max_tilt, max_t)

    # R5/R6: 单步力/力矩灵敏度诊断
    def single_step_action(wrench_si: torch.Tensor) -> np.ndarray:
        obs = pad_obs(actor_observation(nom_p, nom_q, goal, goal_q, scale_wrench(wrench_si, 5.0)))
        return ort_step(obs, *zero_state())[0][0]

    a_m0, a_m01, a_m02 = (single_step_action(axis_wrench(3, v)) for v in (0.0, 0.10, 0.20))
    r6 = {f"Fz_{k}x": float(single_step_action(axis_wrench(2, k * 5.0))[2]) for k in (1, 2, 4)}
    ood = {
        "h1_max_action_pos": max_ap, "h1_max_action_rot": max_ar,
        "h1_max_hidden": max_h, "h1_max_ort_error": max_ort_err,
        "h2_max_quat_sign_error": max_q_sign_err,
        "h3_first_step_alignment_ok": h3_sign_ok,
        "h3_max_tilt_overshoot_deg": h3_max_overshoot,
        "h3_max_final_tilt_deg": h3_max_final_tilt,
        "h3_bug1_step1_dr_deg": [round(float(x) * math.degrees(r_lim), 2) for x in bug1_a0[3:6]],
        "h3_bug1_final_tilt_deg": bug1_fin_tilt,
        "h4_max_z_rise_m": h4_max_rise,
        "h4_max_up_steps": h4_max_up_steps,
        "h4_max_tilt_deg": h4_max_tilt,
        "r5_daz_dMx_0_01_mm_per_nm": float((a_m01[2] - a_m0[2]) / 0.10),
        "r5_daz_dMx_01_02_mm_per_nm": float((a_m02[2] - a_m01[2]) / 0.10),
        "r6_az_at_Fz_kFref": r6,
    }
    if check_closed_loop:
        ori_cost = float((metadata.get("environment") or {}).get("orientation_cost_per_second", 1.0))
        if ori_cost > 0 and (not h3_sign_ok or h3_max_overshoot > 5.0 or h3_max_final_tilt > 10.0):
            raise RuntimeError(f"H3 OOD alignment failed: {ood}")
        if h4_max_rise > 0.005 or h4_max_up_steps > 6 or h4_max_tilt > 15.0:
            raise RuntimeError(f"H4 wrench-bias non-flyaway failed: {ood}")
    return ood


@torch.inference_mode()
def export_onnx(checkpoint: Path, output: Path, samples: int = 500, prune_std: bool = False,
                check_ood: bool = False) -> dict:
    import onnx
    import onnxruntime as ort

    if samples < 100:
        raise ValueError("at least 100 samples required for sequence and latency validation")
    metadata, actor = load_checkpoint(checkpoint, "cpu")
    model = cast(Any, actor.as_onnx()).eval()
    if prune_std:
        prune_mean_head(model)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "actor.onnx"
    torch.onnx.export(model, model.get_dummy_inputs(), str(path), input_names=model.input_names,
                      output_names=model.output_names, opset_version=17, dynamo=False)
    onnx_model = onnx.load(str(path))
    onnx.checker.check_model(onnx_model)
    if any("height" in init.name for init in onnx_model.graph.initializer):
        raise RuntimeError("training-only spatial height head leaked into exported ONNX")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(17)
    hidden_shape = [actor.rnn.rnn.num_layers, 1, actor.rnn.rnn.hidden_size]
    hidden: np.ndarray = np.zeros(hidden_shape, dtype=np.float32)
    spatial = getattr(actor, "spatial", None)
    has_spatial = spatial is not None
    grid_shape = [1, GRID, GRID, CHANNELS] if has_spatial else None
    grid: np.ndarray | None = np.zeros(grid_shape, dtype=np.float32) if grid_shape is not None else None
    width = metadata["contract"]["actor_dimension"]
    norm_enabled = bool((metadata["contract"].get("wrench_normalization") or {}).get("enabled"))
    last = torch.zeros(1, width - 13)
    actor.reset()
    max_err = [0., 0., 0.]  # action, hidden, grid
    elapsed, test_obs, test_act, test_states = [], [], [], []
    for index in range(samples):
        if index % 37 == 0:
            hidden.fill(0)
            if grid is not None:
                grid.fill(0)
            last.zero_()
            actor.reset()
        obs = _sample_obs(rng, norm_enabled, 0.03 if has_spatial and index % 11 == 0 else 0.01, last)
        expected = actor(TensorDict({"actor": obs}, [1])).numpy()
        last = torch.zeros(1, width - 13)
        n_act = min(width - 13, 6)
        if n_act > 0:
            last[:, :n_act] = torch.from_numpy(expected[:, :n_act])
        hidden_state = actor.get_hidden_state()
        assert isinstance(hidden_state, torch.Tensor)
        expected_hidden = hidden_state.numpy()
        feeds = {"obs": obs.numpy(), "h_in": hidden, **({"grid_in": grid} if grid is not None else {})}
        start = time.perf_counter_ns()
        outputs = cast(list[np.ndarray], session.run(None, feeds))
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        if has_spatial:
            actions, hidden, grid = outputs[0], outputs[1], outputs[2]
            expected_grid = spatial.grid.permute(0, 2, 3, 1).numpy()
            np.testing.assert_allclose(grid, expected_grid, rtol=1e-4, atol=1e-5)
            max_err[2] = max(max_err[2], float(np.max(np.abs(grid - expected_grid))))
        else:
            actions, hidden = outputs[0], outputs[1]
        np.testing.assert_allclose(actions, expected, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(hidden, expected_hidden, rtol=1e-4, atol=1e-5)
        max_err[0] = max(max_err[0], float(np.max(np.abs(actions - expected))))
        max_err[1] = max(max_err[1], float(np.max(np.abs(hidden - expected_hidden))))
        test_obs.append(obs.numpy().copy())
        test_act.append(expected.copy())
        test_states.append(expected_hidden.copy())

    ood_report = _run_ood_checks(session, actor, metadata, hidden_shape, grid_shape, check_ood)
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    onnx_inputs = {"obs": [1, width], "h_in": hidden_shape, **({"grid_in": grid_shape} if grid_shape else {})}
    onnx_outputs = {"actions": [1, 6], "h_out": hidden_shape, **({"grid_out": grid_shape} if grid_shape else {})}
    has_enc = getattr(actor, "obs_encoder", None) is not None
    has_bound = getattr(actor, "action_bound", None) is not None
    exported_contract = {
        **metadata["contract"],
        "hidden_state": [actor.rnn.rnn.num_layers, "batch", actor.rnn.rnn.hidden_size],
        "onnx": {
            "inputs": onnx_inputs, "outputs": onnx_outputs, "dtype": "float32", "batch_size": 1,
            "deterministic": True,
            "normalization_in_model": not has_enc,
            "observation_encoding_in_model": has_enc,
            "action_bound_in_model": has_bound,
            "action_clipping_in_model": False,
            "preprocessing_in_model": False, "safety_checks_in_model": False, "std_head_pruned": prune_std,
            **({"height_head_pruned": True} if has_spatial else {}),
        },
        **({"spatial_memory": {"grid": [GRID, GRID], "cell_m": CELL_M, "channels": CHANNELS,
                               "patch": PATCH, "block": BLOCK, "state_shape": grid_shape,
                               "height_head_exported": False}} if has_spatial else {}),
        "source": {"checkpoint": str(checkpoint.resolve()), "iteration": source["iter"],
                   "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   "curriculum_level": metadata.get("noise_curriculum_state", {}).get("level"),
                   "environment": metadata["environment"]},
    }
    report = {
        "sequence_samples": samples, "resets_every": 37,
        "action_max_absolute_error": max_err[0], "hidden_max_absolute_error": max_err[1],
        **({"grid_max_absolute_error": max_err[2]} if has_spatial else {}),
        "p50_ms": float(np.median(elapsed)), "p99_ms": float(np.percentile(elapsed, 99)),
        "includes_robot_io": False, "device": "cpu",
        "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "ood": ood_report,
    }
    (output / "contract.json").write_text(json.dumps(exported_contract, indent=2) + "\n")
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output / "test_vectors.npz", obs=np.stack(test_obs), actions=np.stack(test_act),
                        h_out=np.stack(test_states), reset=(np.arange(samples) % 37 == 0))
    shutil.copy2(Path(__file__).with_name("DEPLOYMENT_ONNX.md"), output / "DEPLOYMENT_ONNX.md")
    return report


class OfflinePolicy:
    """No robot I/O. Caller supplies calibrated SI-unit state at 50 Hz."""

    def __init__(self, export_dir: Path):
        self.metadata = json.loads((export_dir / "contract.json").read_text())
        if self.metadata["version"] != 1:
            raise ValueError("unsupported exported contract")
        self.model = torch.jit.load(str(export_dir / "actor.pt"), map_location="cpu").eval()
        self.reset()

    def reset(self) -> None:
        self.model.reset()
        self.last_action = torch.zeros(1, self.metadata["actor_dimension"] - 13)

    @torch.inference_mode()
    def step(self, tip_position: torch.Tensor, tool_quaternion: torch.Tensor,
             goal_position: torch.Tensor, goal_quaternion: torch.Tensor,
             tip_wrench: torch.Tensor,
             reference_force_n: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        values = (tip_position, tool_quaternion, goal_position, goal_quaternion, tip_wrench)
        if any(v.shape != (1, w) or v.device.type != "cpu" or v.dtype != torch.float32 or not torch.isfinite(v).all()
               for v, w in zip(values, (3, 4, 3, 4, 6), strict=True)):
            raise ValueError("offline state must be finite CPU float32 with widths 3,4,3,4,6")
        if any(not torch.allclose(q.norm(dim=-1), torch.ones(1), atol=1e-4) for q in (tool_quaternion, goal_quaternion)):
            raise ValueError("offline quaternions must have unit length")
        if torch.linalg.vector_norm(tip_wrench[:, :3]) > self.metadata["force_limit_n"]:
            raise RuntimeError("offline force limit exceeded; caller must stop the robot")
        if torch.linalg.vector_norm(tip_wrench[:, 3:]) > self.metadata["moment_limit_nm"]:
            raise RuntimeError("offline moment limit exceeded; caller must stop the robot")
        # 真实物理位姿须保持在安全工作空间与倾角内（导纳虚拟目标允许超前至多 50 mm / 0.35 rad 以顶穿摩擦）
        tip_lat = (torch.linalg.vector_norm(tip_position[:, :2], dim=-1)
                   if self.metadata.get("workspace_xy_geometry") == "radial_disk" else tip_position[:, :2].abs())
        if ((tip_lat > self.metadata["workspace_xy_m"]).any()
                or (tip_position[:, 2] < self.metadata["workspace_z_low_m"]).any()
                or (tip_position[:, 2] > self.metadata["workspace_z_high_m"]).any()):
            raise RuntimeError("offline state leaves configured workspace")
        if bool((rotate(tool_quaternion, torch.tensor([[0., 0, 1.]]))[:, 2]
                 < math.cos(self.metadata["max_tilt_rad"])).any()):
            raise RuntimeError("offline state tilt exceeds configured limit")
        obs_wrench = tip_wrench
        norm_cfg = self.metadata.get("wrench_normalization") or {}
        if norm_cfg.get("enabled"):
            f_ref = norm_cfg["default_reference_force_n"] if reference_force_n is None else float(reference_force_n)
            if not math.isfinite(f_ref) or f_ref <= 0:
                raise ValueError("reference_force_n must be finite and positive")
            obs_wrench = torch.cat((tip_wrench[:, :3] / f_ref,
                                    tip_wrench[:, 3:] / (f_ref * norm_cfg["moment_per_force_m"])), -1)
        obs = torch.cat((actor_observation(tip_position, tool_quaternion, goal_position, goal_quaternion, obs_wrench),
                         self.last_action), -1)
        action = self.model(obs)
        if not torch.isfinite(action).all():
            raise FloatingPointError("non-finite actor output")
        if self.last_action.shape[1] > 0:
            n_act = min(self.last_action.shape[1], 6)
            self.last_action.zero_()
            self.last_action[:, :n_act] = action[:, :n_act]
        p, q = action_target(tip_position, tool_quaternion, action,
                             self.metadata["translation_limit_m"], self.metadata["rotation_component_limit_rad"])
        lag_margin_m, lag_margin_rad = 0.06, 0.36
        lateral = (torch.linalg.vector_norm(p[:, :2], dim=-1)
                   if self.metadata.get("workspace_xy_geometry") == "radial_disk" else p[:, :2].abs())
        if ((lateral > self.metadata["workspace_xy_m"] + lag_margin_m).any()
                or (p[:, 2] < self.metadata["workspace_z_low_m"] - lag_margin_m).any()
                or (p[:, 2] > self.metadata["workspace_z_high_m"] + lag_margin_m).any()):
            raise RuntimeError("offline target leaves configured workspace")
        if bool((rotate(q, torch.tensor([[0., 0, 1.]]))[:, 2]
                 < math.cos(min(math.pi - 1e-3, self.metadata["max_tilt_rad"] + lag_margin_rad))).any()):
            raise RuntimeError("offline target tilt exceeds configured limit")
        return p, q


@torch.inference_mode()
def export(checkpoint: Path, output: Path, samples: int = 500) -> dict:
    if samples < 100:
        raise ValueError("at least 100 samples required for latency measurements")
    metadata, actor = load_checkpoint(checkpoint, "cpu")
    output.mkdir(parents=True, exist_ok=False)
    actor.reset()
    exported = torch.jit.script(actor.as_jit().eval())
    exported.reset()
    generator = torch.Generator().manual_seed(17)
    max_error = 0.0
    for index in range(100):
        obs = torch.randn(1, metadata["contract"]["actor_dimension"], generator=generator)
        original, actual = actor(TensorDict({"actor": obs}, [1])), exported(obs)
        torch.testing.assert_close(original, actual, rtol=1e-5, atol=1e-6)
        max_error = max(max_error, float((original - actual).abs().max()))
        if index % 19 == 0:
            actor.reset()
            exported.reset()
    exported.save(str(output / "actor.pt"))
    exported_contract = {**metadata["contract"],
                         "hidden_state": [actor.rnn.rnn.num_layers, "batch", actor.rnn.rnn.hidden_size]}
    (output / "contract.json").write_text(json.dumps(exported_contract, indent=2) + "\n")
    policy = OfflinePolicy(output)
    position, quaternion, goal = torch.tensor([[0., 0, 0.005]]), torch.tensor([[1., 0, 0, 0]]), torch.tensor([[0., 0, -0.02]])
    force, moment, sensor_to_tip = torch.tensor([[0., 0, 1.]]), torch.zeros(1, 3), torch.tensor([[0., 0, -0.08]])
    elapsed = []
    for i in range(samples + 30):
        start = time.perf_counter_ns()
        policy.step(position, quaternion, goal, quaternion, transform_wrench(force, moment, quaternion, sensor_to_tip))
        if i >= 30:
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
    p99 = float(np.percentile(elapsed, 99))
    report = {"sequence_max_absolute_error": max_error, "device": "cpu", "batch_size": 1, "samples": samples,
              "p50_ms": float(np.median(elapsed)), "p99_ms": p99, "overruns_20ms": sum(x >= 20 for x in elapsed),
              "meets_50hz_p99": p99 < 20, "includes_robot_io": False}
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if p99 >= 20:
        raise RuntimeError(f"offline p99 {p99:.2f} ms exceeds the 20 ms budget")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/export"))
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--onnx", action="store_true", help="export deterministic batch-one ONNX with explicit state")
    parser.add_argument("--prune-std", action="store_true", help="physically remove unused log_std head weights from ONNX")
    parser.add_argument("--no-ood-gate", action="store_true", help="report H3/H4 OOD closed-loop checks without failing export")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.prune_std and not args.onnx:
        parser.error("--prune-std requires --onnx")
    report = (export_onnx(args.checkpoint, args.output, args.samples, args.prune_std, check_ood=not args.no_ood_gate)
              if args.onnx else export(args.checkpoint, args.output, args.samples))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
