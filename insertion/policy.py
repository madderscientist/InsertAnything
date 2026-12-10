"""从检查点加载冻结策略：按保存的模型配置重建 actor"""

import copy
from pathlib import Path

import torch
from rsl_rl.models import RNNModel
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict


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
    actor.eval()
    return metadata, actor
