"""运行配置的整理与布局校验：环境数、设备数与 PPO 小批次必须整除"""

import copy

from rsl_rl.utils import resolve_callable

from ..config import InsertionCfg


def prepare_runner_config(config: dict) -> dict:
    config = copy.deepcopy(config)
    # mjlab 共享模型配置带有 CNN 字段，RNNModel 初始化前需移除
    for key in ("actor", "critic"):
        config[key].pop("cnn_cfg", None)
    return config


def validate_ppo_batch_layout(metadata: dict, *, distributed: bool, recurrent_batches: bool | None = None) -> None:
    cfg = InsertionCfg.from_checkpoint(metadata["environment"])
    devices = len(metadata.get("simulation_devices", ["cuda:0"]))
    if not devices or any(n % devices for n in cfg.environment_counts):
        raise ValueError("each shape must have a whole number of environments per simulation device")
    if distributed and cfg.envs_per_shape % devices:
        raise ValueError("envs_per_shape must be divisible by the number of distributed PPO ranks")
    config = metadata["runner"]
    batches = config["algorithm"].get("num_mini_batches", 4)
    if type(batches) is not int or batches < 1:
        raise ValueError(f"num_mini_batches must be a positive integer, got {batches!r}")
    per_rank = sum(cfg.environment_counts) // (devices if distributed else 1)
    unit = "environments"
    if recurrent_batches is None:
        recurrent_batches = any(resolve_callable(config[model]["class_name"]).is_recurrent
                                for model in ("actor", "critic"))
    if not recurrent_batches:
        per_rank *= config["num_steps_per_env"]
        unit = "transitions"
    if per_rank % batches:
        raise ValueError(f"{per_rank} {unit} per PPO rank must be divisible by num_mini_batches={batches}")


def validate_training_layout(metadata: dict, device: str) -> None:
    backend = metadata.get("collection_backend", "serial")
    if backend == "distributed":
        from .distributed import validate_layout
        validate_layout(metadata, device)
    elif backend == "serial":
        validate_ppo_batch_layout(metadata, distributed=False)
    else:
        raise ValueError("unknown collection backend")
