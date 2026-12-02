"""从已有运行进入稀疏奖励阶段：组大小 >0 用组内相对优势（GRPO），0 仍用 critic 与 GAE；复制最新检查点并改写配置，课程状态沿用

用法（仓库根目录）:
    python -m search_prior.start_grpo runs/search/<源运行> runs/search/<新运行>
    python -m search_prior.train_search --output runs/search/<新运行>
"""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil

from insertion import InsertionCfg
from insertion.model import GSDE_DISTRIBUTION
from train import atomic_json, contract, validate_ppo_batch_layout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--envs-per-shape", type=int,
                        help="默认 GRPO 2048（整回合采样的存储随回合步数增长）、PPO 沿用源运行")
    parser.add_argument("--time-weight", type=float, default=0.5, help="成功奖励 1 - w·用时/回合时长")
    parser.add_argument("--failure-penalty", type=float, default=0.5, help="过载、越界与仿真失败的回报")
    parser.add_argument("--reference-coef", type=float, default=0.1, help="相对进入本阶段时策略的 KL 权重")
    parser.add_argument("--mini-batches", type=int, default=16)
    args = parser.parse_args()
    metadata = json.loads((args.source / "config.json").read_text())
    metadata.pop("adaptive_sampling_state", None)
    source = InsertionCfg.from_checkpoint(metadata["environment"])
    envs = args.envs_per_shape or (2048 if args.group_size else source.envs_per_shape)
    cfg = replace(source,
                  sparse_reward=True, sparse_time_weight=args.time_weight, terminate_on_overload=True,
                  safety_failure_penalty=args.failure_penalty, reset_group_size=args.group_size,
                  envs_per_shape=envs, shape_env_counts=(), adaptive_sampling=False)
    runner = metadata["runner"]
    if args.group_size:
        runner["num_steps_per_env"] = math.ceil(cfg.episode_seconds / 0.02)
        distribution = runner["actor"].get("distribution_cfg") or {}
        if distribution.get("class_name") == GSDE_DISTRIBUTION:
            distribution["resample_steps"] = 1
    runner["algorithm"].update(reference_coef=args.reference_coef, num_mini_batches=args.mini_batches)
    metadata.update(environment=asdict(cfg), runner=runner, contract=contract(cfg, runner))
    devices = len(metadata.get("simulation_devices", ["cuda:0"]))
    if args.group_size and (envs // devices) % args.group_size:
        raise ValueError("per-device environments of each shape must be a multiple of the group size")
    validate_ppo_batch_layout(metadata, distributed=devices > 1)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "config.json", metadata)
    shutil.copy2(args.source / "checkpoint.pt", args.output / "checkpoint.pt")


if __name__ == "__main__":
    main()
