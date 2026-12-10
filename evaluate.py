"""冻结策略的多条件泛化评估，不按测试条件缩放动作幅度"""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import torch

from insertion.config import ALL_SHAPES, InsertionCfg
from insertion.evaluation import evaluate_condition, summarize
from insertion.policy import load_checkpoint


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
