"""从已有运行进入特权教师阶段：actor 输入追加执行与动力学参数，新增输入权重与 Adam 矩置零，
起点策略输出不变；复制最新检查点并改写配置，课程状态沿用

用法（仓库根目录）:
    python -m search_prior.start_teacher runs/search/<源运行> runs/search/<新运行>
    python -m search_prior.train_search --output runs/search/<新运行>
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from insertion import InsertionCfg
from insertion.env import PLANT_FEATURES
from train import atomic_json, contract

PADDED = ("rnn.rnn.layers.0.weight", "mlp.0.weight")


def expand_actor(saved: dict, extra: int) -> dict:
    actor = saved["actor_state_dict"]
    names = [key for key in actor if not key.startswith("obs_normalizer.")]
    state = saved["optimizer_state_dict"]["state"]
    for index, name in enumerate(names):
        if name not in PADDED:
            continue
        # 观测在 minGRU 输入与 MLP 输入（记忆在前）的末段，新维追加在最后
        pad = lambda t: torch.cat((t, t.new_zeros(*t.shape[:-1], extra)), -1)
        if state[index]["exp_avg"].shape != actor[name].shape:
            raise ValueError(f"optimizer state {index} does not belong to {name}")
        actor[name] = pad(actor[name])
        for key in ("exp_avg", "exp_avg_sq"):
            state[index][key] = pad(state[index][key])
    for key, value in (("_mean", 0.), ("_var", 1.), ("_std", 1.)):
        tensor = actor[f"obs_normalizer.{key}"]
        actor[f"obs_normalizer.{key}"] = torch.cat((tensor, tensor.new_full((1, extra), value)), -1)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.source / "config.json").read_text())
    cfg = InsertionCfg.from_checkpoint(metadata["environment"])
    if cfg.privileged_actor:
        raise ValueError("source run already has a privileged actor")
    cfg = replace(cfg, privileged_actor=True)
    metadata.update(environment=asdict(cfg), contract=contract(cfg, metadata["runner"]))
    saved = expand_actor(torch.load(args.source / "checkpoint.pt", map_location="cpu", weights_only=True),
                         PLANT_FEATURES)
    saved["infos"]["contract"] = metadata["contract"]
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "config.json", metadata)
    torch.save(saved, args.output / "checkpoint.pt")


if __name__ == "__main__":
    main()
