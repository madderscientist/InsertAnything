"""运行目录文件的原子写入、周期检查点归档与损坏检查点恢复"""

import json
import logging
from pathlib import Path
import pickle
import shutil

import torch


def atomic_json(path: Path, value: dict) -> None:
    # 先写临时文件再原子替换，避免进程中断留下半截 JSON
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def archive_checkpoint(output: Path, iteration: int) -> Path | None:
    if iteration <= 0 or iteration % 500:
        return None
    directory = output / "checkpoints"
    directory.mkdir(exist_ok=True)
    target = directory / f"checkpoint_{iteration:08d}.pt"
    if target.exists():
        logging.info("Retaining existing periodic checkpoint %s.", target)
        return target
    temporary = target.with_suffix(".pt.tmp")
    shutil.copyfile(output / "checkpoint.pt", temporary)
    temporary.replace(target)
    logging.info("Archived periodic checkpoint %s.", target)
    return target


def load_recovery_checkpoint(output: Path, device: str) -> dict:
    checkpoint = output / "checkpoint.pt"
    previous = output / "previous.pt"
    for candidate in (checkpoint, previous):
        if not candidate.exists():
            continue
        try:
            saved = torch.load(candidate, weights_only=True, map_location=device)
            if not isinstance(saved, dict) or not {
                "actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter", "infos",
            }.issubset(saved):
                raise ValueError("incomplete recovery checkpoint")
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError, IndexError):
            logging.exception("Cannot read recovery checkpoint %s.", candidate)
            continue
        if candidate == previous:
            logging.warning("Recovering from previous.pt.")
            temporary = output / "checkpoint.pt.tmp"
            shutil.copyfile(previous, temporary)
            if checkpoint.exists():
                checkpoint.replace(output / "rejected_checkpoint.pt")
            temporary.replace(checkpoint)
        return saved
    raise RuntimeError("No readable recovery checkpoint; inspect the explicit errors above.")
