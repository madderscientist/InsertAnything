"""跟随策略确定性评估：全难度、带噪声，对比"目标取下一步参考"的前馈基准

用法: python -m follow.evaluate_follow runs/follow/priv_s1 [--checkpoint model_3000.pt] [--envs 2048]
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from insertion.config import InsertionCfg
from insertion.training.layout import prepare_runner_config
from insertion.transforms import quat_mul, quat_rotvec, rotvec_quat

from .env import FollowEnv
from .trajectory import TrajectoryCfg


def feedforward(obs: torch.Tensor, cfg: InsertionCfg) -> torch.Tensor:
    # 下一步参考相对当前测量位姿 = 当前误差 ∘ 第一个预瞄点（参考系内）
    preview = obs[:, 25:31]
    rotation = quat_rotvec(quat_mul(rotvec_quat(preview[:, 3:]), obs[:, 3:7]))
    return torch.cat(((obs[:, :3] + preview[:, :3]) / cfg.translation_limit, rotation / cfg.rotation_limit), -1)


def rollout(env: FollowEnv, policy, steps: int, reset=None) -> dict:
    totals: dict[str, float] = {}
    obs = env.get_observations()
    for _ in range(steps):
        with torch.inference_mode():
            obs, _, dones, extras = env.step(policy(obs))
            if reset is not None:
                reset(dones)
        for key, value in extras["log"].items():
            if key.startswith(("tracking/", "episode/failures")):
                totals[key] = totals.get(key, 0.) + float(value) / steps
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default=None, help="file in the run directory (default: latest model_*.pt)")
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    metadata = json.loads((args.run / "config.json").read_text())
    cfg = replace(InsertionCfg.from_checkpoint(metadata["environment"]), training=False,
                  envs_per_shape=args.envs, seed=12345)
    trajectory = TrajectoryCfg(**metadata["trajectory"])
    checkpoint = (args.run / args.checkpoint if args.checkpoint else
                  max(args.run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])))
    results = {}
    for name in ("feedforward", "policy"):
        env = FollowEnv(cfg, trajectory, args.device)
        reset = None
        if name == "policy":
            runner = OnPolicyRunner(env, prepare_runner_config(metadata["runner"]), log_dir=None, device=args.device)
            runner.load(str(checkpoint))
            policy = runner.get_inference_policy(args.device)
            reset = policy.reset
        else:
            policy = lambda obs: feedforward(obs["actor"], cfg)
        results[name] = rollout(env, policy, args.steps, reset)
        del env
    print(f"checkpoint {checkpoint}")
    for key in results["policy"]:
        print(f"{key:42s} feedforward {results['feedforward'][key]:8.3f}   policy {results['policy'][key]:8.3f}")


if __name__ == "__main__":
    main()
