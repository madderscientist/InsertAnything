"""冻结策略的多条件泛化评估，不按测试条件缩放动作幅度"""

import argparse
import copy
import csv
from dataclasses import replace
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from rsl_rl.models import RNNModel
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from insertion import ALL_SHAPES, InsertionCfg, InsertionEnv
from insertion.search_map import ERASE_MAX, MAP_NLL, MapHead

REASONS = {1: "success", 2: "wrench_limit", 3: "workspace", 4: "timeout", 5: "simulation_failure"}


def load_checkpoint(path: Path, device: str) -> tuple[dict, RNNModel]:
    saved = torch.load(path, map_location=device, weights_only=True)
    metadata = saved["infos"]
    if metadata["contract"]["version"] != 1:
        raise ValueError("unsupported policy contract")
    config = copy.deepcopy(metadata["runner"]["actor"])
    model_class = resolve_callable(config.pop("class_name"))
    config.pop("cnn_cfg", None)
    dummy = TensorDict({"actor": torch.zeros(1, metadata["contract"].get("actor_dimension", 13), device=device)}, [1])
    actor = model_class(dummy, {"actor": ["actor"]}, "actor", 6, **config).to(device)
    actor.load_state_dict(saved["actor_state_dict"], strict=True)
    head_state = {key.removeprefix("map_head."): value for key, value in saved.get("critic_state_dict", {}).items()
                  if key.startswith("map_head.")}
    if head_state:
        head = MapHead(actor.latent_dim).to(device)
        head.load_state_dict(head_state, strict=True)
        actor = MapPolicy(actor, head)
    actor.eval()
    return metadata, actor


class MapPolicy(nn.Module):
    """概率图策略回放：动作后由擦除头写入环境概率图的待定擦除，使用前须设置 search_map"""

    def __init__(self, actor: RNNModel, head: MapHead) -> None:
        super().__init__()
        self.actor, self.head = actor, head
        self.search_map = None
        self.latent: torch.Tensor | None = None
        actor.rnn.register_forward_hook(self.store_latent)

    def store_latent(self, module, inputs, output) -> None:
        del module, inputs
        self.latent = output

    @property
    def distribution(self):
        return self.actor.distribution

    def forward(self, obs, **kwargs) -> torch.Tensor:
        actions = self.actor(obs, **kwargs)
        self.search_map.pending = ERASE_MAX * torch.sigmoid(self.head(self.latent.squeeze(0), obs[MAP_NLL]))
        return actions

    def reset(self, dones: torch.Tensor | None = None) -> None:
        self.actor.reset(dones)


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
    if isinstance(actor, MapPolicy):
        actor.search_map = env.search_map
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shapes", nargs="+", choices=ALL_SHAPES, default=list(ALL_SHAPES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 2026])
    parser.add_argument("--clearances", nargs="+", type=float, default=[0.0001])
    parser.add_argument("--scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--dynamics", nargs="+", choices=["train", "nominal", "soft", "stiff", "real"],
                        default=["nominal", "soft", "stiff"])
    parser.add_argument("--envs-per-shape", type=int, default=4)
    parser.add_argument("--episode-seconds", type=float, default=None)
    parser.add_argument("--target-depths", nargs="+", type=float,
                        help="fixed evaluation depths in metres; default follows checkpoint")
    parser.add_argument("--trials", type=int, default=16, help="per shape, condition and seed")
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation"))
    args = parser.parse_args()
    if any(c < 0.0001 for c in args.clearances):
        parser.error("sub-0.1 mm tests require a separate validated solver-accuracy study")
    torch.set_num_threads(1)
    metadata, actor = load_checkpoint(args.checkpoint, args.device)
    base = InsertionCfg.from_checkpoint(metadata["environment"])
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for clearance in args.clearances:
        for scale in args.scales:
            for dynamics in args.dynamics:
                for depth in (args.target_depths if args.target_depths is not None
                              else [base.fixed_target_depth_m]):
                    for seed in args.seeds:
                        cfg = replace(base, shapes=tuple(args.shapes), clearance=clearance,
                                      scale=scale, dynamics=dynamics, seed=seed, training=False,
                                      shape_env_counts=(), adaptive_sampling=False,
                                      fixed_target_depth_m=depth,
                                      envs_per_shape=args.envs_per_shape,
                                      episode_seconds=(base.episode_seconds if args.episode_seconds is None
                                                       else args.episode_seconds))
                        rows = evaluate_condition(actor, cfg, args.device, args.trials)
                        records.extend(rows)
                        print(json.dumps(summarize(rows), indent=2))
    with (args.output / "trials.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summaries = summarize(records)
    for item in summaries:
        item["unseen_geometry"] = item["shape"] not in base.shapes
        item["unseen_scale"] = item["scale"] != base.scale
        item["unseen_clearance"] = item["clearance_m"] != base.clearance
    report = {"checkpoint": str(args.checkpoint.resolve()),
              "training_environment": metadata["environment"], "conditions": summaries,
              "worst_group_success_rate": min(r["success_rate"] for r in summaries)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
