"""冻结策略的成功率评估：按环境固定试验配额（无存活偏差），Wilson 置信区间汇总"""

import math

import torch
from rsl_rl.models import RNNModel

from .config import InsertionCfg
from .env import InsertionEnv

REASONS = {1: "success", 2: "wrench_limit", 3: "workspace", 4: "timeout", 5: "simulation_failure"}


def wilson(successes: int, trials: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = successes / trials
    denom = 1 + z*z / trials
    center = (p + z*z / (2*trials)) / denom
    half = z * math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / denom
    return center - half, center + half


def env_trial_quotas(groups, trials_per_shape: int) -> list[int]:
    # 按环境分配固定配额，确保慢超时回合不会被快成功回合的重复重置挤占（无存活偏差）
    quotas: list[int] = []
    for group in groups:
        base, extra = divmod(trials_per_shape, group.n)
        quotas.extend(base + (1 if i < extra else 0) for i in range(group.n))
    return quotas


@torch.inference_mode()
def evaluate_condition(actor: RNNModel, cfg: InsertionCfg, device: str,
                       trials_per_shape: int) -> list[dict]:
    if trials_per_shape < 1:
        raise ValueError("trials_per_shape must be positive")
    actor.reset()
    env = InsertionEnv(cfg, device)
    shapes_by_index = [group.shape for group in env.groups for _ in range(group.n)]
    env_quotas = env_trial_quotas(env.groups, trials_per_shape)
    env_counts = [0] * len(env_quotas)
    max_quota = max(env_quotas)
    obs = env.get_observations()
    records = []
    counts = {s: 0 for s in cfg.shapes}
    steps = 0
    while any(count < quota for count, quota in zip(env_counts, env_quotas, strict=True)):
        actions = actor(obs)
        obs, _, dones, info = env.step(actions)
        actor.reset(dones)
        terminal = info["terminal"]
        for index in dones.nonzero().flatten().tolist():
            if env_counts[index] >= env_quotas[index]:
                continue
            env_counts[index] += 1
            shape = shapes_by_index[index]
            counts[shape] += 1
            reason = REASONS[int(terminal["reason"][index])]
            records.append({
                "shape": shape, "seed": cfg.seed, "clearance_m": cfg.clearance,
                "scale": cfg.scale, "dynamics": cfg.dynamics,
                "episode_budget_seconds": cfg.episode_seconds,
                "fixed_target_depth_m": cfg.fixed_target_depth_m,
                "target_depth_m": float(terminal["target_depth_m"][index]),
                "trial": counts[shape], "success": int(reason == "success"),
                "seconds": float(terminal["length"][index]) * 0.02,
                "peak_force_n": float(terminal["peak_force"][index]),
                "peak_moment_nm": float(terminal["peak_moment"][index]),
                "termination": reason,
            })
        steps += 1
        if steps > env.max_episode_length * (max_quota + 1):
            raise RuntimeError("evaluation exceeded its bounded trial budget")
    return records


def summarize(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in records:
        key = (row["shape"], row["clearance_m"], row["scale"], row["dynamics"],
               row["episode_budget_seconds"], row["fixed_target_depth_m"])
        groups.setdefault(key, []).append(row)
    result = []
    for (shape, clearance, scale, dynamics, budget, fixed_depth), rows in groups.items():
        n, successes = len(rows), sum(r["success"] for r in rows)
        low, high = wilson(successes, n)
        good = [r["seconds"] for r in rows if r["success"]]
        result.append({
            "shape": shape, "clearance_m": clearance, "scale": scale, "dynamics": dynamics,
            "episode_budget_seconds": budget,
            "fixed_target_depth_m": fixed_depth,
            "sampled_target_depth_min_m": min(r["target_depth_m"] for r in rows),
            "sampled_target_depth_max_m": max(r["target_depth_m"] for r in rows),
            "trials": n, "successes": successes, "success_rate": successes/n,
            "wilson_95": [low, high],
            "mean_success_seconds": sum(good)/len(good) if good else None,
            "max_force_n": max(r["peak_force_n"] for r in rows),
            "max_moment_nm": max(r["peak_moment_nm"] for r in rows),
            "terminations": {v: sum(r["termination"] == v for r in rows) for v in REASONS.values()},
        })
    return result
