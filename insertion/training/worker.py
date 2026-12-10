"""训练子进程：从运行目录恢复并持续训练，收到停止信号后在本轮结束时保存退出

由守护进程以 python -m insertion.training.worker --output <运行目录> 拉起。
"""

import argparse
import json
import logging
from pathlib import Path
import signal

import torch

from ..config import InsertionCfg
from .layout import validate_training_layout
from .resume import resume_training
from .runner import ContinuousRunner, LiveInsertionEnv, TrainingStopped


def worker(output: Path, device: str, attempt: int) -> None:
    metadata = json.loads((output / "config.json").read_text())
    if metadata.get("collection_backend", "serial") == "distributed":
        from .distributed import run_distributed
        run_distributed(output, device, attempt)
        return
    validate_training_layout(metadata, device)
    cfg = InsertionCfg.from_checkpoint(metadata["environment"])
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed + attempt)
    env = LiveInsertionEnv(cfg, device, output, metadata)
    runner = ContinuousRunner(env, metadata["runner"], output, metadata)
    resume_training(runner, cfg, attempt)

    def request_stop(signum, frame):
        del frame
        logging.info("Stop signal %d: saving after the current PPO iteration.", signum)
        runner.stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        while True:
            runner.learn(1000)
            runner.current_learning_iteration += 1
    except TrainingStopped:
        if runner.logger.writer is not None:
            runner.logger.stop_logging_writer()
        logging.info("Worker stopped after a stop request; atomic checkpoint saved. "
                     "Routine checkpoint saves do not stop training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attempt", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    worker(args.output.resolve(), args.device, args.attempt)
