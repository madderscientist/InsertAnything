"""检查点策略的实时交互仿真可视化（GPU 训练环境逐步仿真），不包含任何真机控制通信"""

import argparse
import logging
from pathlib import Path

from insertion.config import ALL_SHAPES
from visualization.env_view import run_env_interactive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--frames", type=int, default=0, help="0 runs until interrupted")
    parser.add_argument("--shape", choices=ALL_SHAPES, help="initial geometry")
    parser.add_argument("--device", default="cuda:1", help="GPU simulation device")
    args = parser.parse_args()
    if args.frames < 0 or not 1 <= args.port <= 65535:
        parser.error("frames must be nonnegative and port must be valid")
    logging.basicConfig(level=logging.INFO)
    run_env_interactive(args)


if __name__ == "__main__":
    main()
