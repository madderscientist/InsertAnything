"""第二阶段的隔离验证：平面与凹凸两套固定种子评估，以及守护进程的健康判定"""

from dataclasses import replace
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

from insertion.config import InsertionCfg
from insertion.env import InsertionEnv
from insertion.policy import load_checkpoint
from insertion.training import atomic_json

CODE_ROOT = Path(__file__).resolve().parents[1]
STAGE_MODULE = "rough_surface.train_rough_surface"


def evaluate_stage_health(output: Path, state: str, heartbeat: dict | None) -> dict:
    diag_path = output / "contact_diagnostics.json"
    term_path = output / "termination_counts.json"
    diag = json.loads(diag_path.read_text()) if diag_path.is_file() else None
    term = json.loads(term_path.read_text()) if term_path.is_file() else None
    issues: list[str] = []
    if state != "running":
        issues.append(f"worker_state={state}")
    if heartbeat is None:
        issues.append("missing_heartbeat")
    elif heartbeat.get("mean_episode_reward") is not None and not math.isfinite(
            heartbeat["mean_episode_reward"]):
        issues.append("nonfinite_mean_reward")
    if diag is not None and diag.get("contact_overflow_detected", False):
        issues.append("contact_or_constraint_buffer_overflow")
    return {
        "healthy": len(issues) == 0,
        "issues": issues,
        "iteration": None if heartbeat is None else heartbeat.get("iteration"),
        "mean_episode_reward": None if heartbeat is None else heartbeat.get("mean_episode_reward"),
        "contact_diagnostics": diag,
        "termination_summary": None if term is None else term.get("shapes"),
    }


@torch.inference_mode()
def validate_checkpoint(output: Path, ckpt_path: Path, device: str, report_out: Path) -> None:
    torch.set_num_threads(1)
    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    meta_cfg = json.loads((output / "config.json").read_text())
    base_cfg = InsertionCfg.from_checkpoint(meta_cfg["environment"])
    _, actor = load_checkpoint(ckpt_path, device)

    def run_suite(is_rough: bool, max_steps: int) -> dict:
        cfg_eval = replace(
            base_cfg,
            envs_per_shape=512,
            shape_env_counts=(),
            training=False,
            rough_surface=is_rough,
            rough_low_spawn_prob=0.5 if is_rough else 0.0,
            rough_min_amplitude_m=base_cfg.rough_min_amplitude_m if is_rough else 0.0,
            rough_max_amplitude_m=base_cfg.rough_max_amplitude_m if is_rough else 0.0,
            rough_flat_probability=0.0,
            episode_seconds=max_steps * 0.02,
            enable_timeout=True,
            physics_cuda_graph=True,
            observation_cuda_graph=True,
        )
        env = InsertionEnv(cfg_eval, device)
        for idx, g in enumerate(env.groups):
            g.difficulty = 1.0
            g.noise_scale = 1.0
            g.generator.manual_seed(90001 + idx * 1009)
            g.reset(torch.arange(g.n, device=device))
        obs = env.get_observations()
        actor.reset()
        n = env.num_envs
        finished = torch.zeros(n, dtype=torch.bool, device=device)
        succ_8s = torch.zeros(n, dtype=torch.bool, device=device)
        succ_end = torch.zeros(n, dtype=torch.bool, device=device)
        lift_ever = torch.zeros(n, dtype=torch.bool, device=device)
        finish_step = torch.zeros(n, dtype=torch.long, device=device)
        overload_fail = torch.zeros(n, dtype=torch.bool, device=device)
        peak_force = torch.zeros(n, device=device)
        peak_moment = torch.zeros(n, device=device)
        for step in range(max_steps):
            act = actor(obs, stochastic_output=False)
            if step >= 50:
                lift_ever |= (~finished) & (act[:, 2] > 1.0)
            obs, _, dones, info = env.step(act)
            actor.reset(dones)
            newly = dones.bool() & (~finished)
            is_succ = newly & (info["terminal"]["reason"] == 1)
            overload_fail |= newly & (info["terminal"]["reason"] == 2)
            peak_force = torch.where(newly, info["terminal"]["peak_force"], peak_force)
            peak_moment = torch.where(newly, info["terminal"]["peak_moment"], peak_moment)
            if step < 400:
                succ_8s |= is_succ
            succ_end |= is_succ
            finish_step = torch.where(is_succ, torch.full_like(finish_step, step + 1), finish_step)
            finished |= newly
        shapes_sr = {}
        off = 0
        for g in env.groups:
            sl = slice(off, off + g.n)
            shapes_sr[g.shape] = round(float(succ_end[sl].float().mean().item()), 4)
            off += g.n
        mean_t = round(float(finish_step[succ_end].float().mean().item() * 0.02), 3) if succ_end.any() else 0.0
        return {
            "sr_8s": round(float(succ_8s.float().mean().item()), 4),
            "sr_end": round(float(succ_end.float().mean().item()), 4),
            "mean_success_seconds": mean_t,
            "lift_episodes": int(lift_ever.sum().item()),
            "lift_assisted_successes": int((lift_ever & succ_end).sum().item()),
            "overload_failures": int(overload_fail.sum().item()),
            "max_force_n": round(float(peak_force.max().item()), 3),
            "max_moment_nm": round(float(peak_moment.max().item()), 4),
            "total_episodes": int(n),
            "per_shape": shapes_sr,
        }

    flat_res = run_suite(False, 400)
    rough_res = run_suite(True, 750)
    atomic_json(report_out, {
        "evaluated_at": time.time(),
        "checkpoint": str(ckpt_path),
        "iteration": int(saved["iter"]),
        "flat_8s": flat_res,
        "rough_15s": rough_res,
    })


def run_isolated_validation(output: Path, ckpt_source: Path, device: str) -> dict | None:
    if not ckpt_source.is_file():
        return None
    snap = output / "eval_snapshot.pt"
    report_out = output / "eval_latest.json"
    shutil.copyfile(ckpt_source, snap)
    res = subprocess.run([
        sys.executable, "-u", "-m", STAGE_MODULE,
        "--validate-checkpoint", str(snap),
        "--validate-report", str(report_out),
        "--output", str(output),
        "--device", device,
    ], check=False, timeout=900, cwd=CODE_ROOT)
    if res.returncode != 0 or not report_out.is_file():
        logging.warning("Validation subprocess exited with code %s", res.returncode)
        return None
    return json.loads(report_out.read_text())
