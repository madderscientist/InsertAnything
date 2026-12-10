"""训练运行器：分组日志、带终止统计的环境、原子保存检查点与心跳的持续运行器"""

from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils.logger import Logger

from ..config import InsertionCfg
from ..env import CURRICULUM_TRUNCATION, InsertionEnv, capture_graph
from .checkpoint import archive_checkpoint, atomic_json
from .layout import prepare_runner_config


class GroupedLogger(Logger):
    def log(self, *args, curriculum_logs: dict | None = None, **kwargs) -> None:
        if self.writer is None:
            return
        if curriculum_logs:
            self.ep_extras.append(curriculum_logs)
        it = kwargs["it"] if "it" in kwargs else args[0]
        pad = kwargs.get("pad", 40)
        print_minimal = kwargs.get("print_minimal", False)
        vector_values: dict[str, list[torch.Tensor]] = {}
        cleaned_extras = []
        for extras in self.ep_extras:
            scalar_extras = {}
            for key, value in extras.items():
                if isinstance(value, torch.Tensor) and value.ndim == 1 and value.numel() > 1:
                    vector_values.setdefault(key, []).append(value.detach().float().cpu())
                elif isinstance(value, (list, tuple)) and len(value) > 1:
                    vector_values.setdefault(key, []).append(torch.tensor(value, dtype=torch.float32))
                else:
                    scalar_extras[key] = value
            if scalar_extras:
                cleaned_extras.append(scalar_extras)
        self.ep_extras = cleaned_extras
        vector_lines: list[str] = []
        for key, tensors in vector_values.items():
            mean = torch.stack(tensors).mean(dim=0).tolist()
            if len(mean) == 2:
                self.writer.add_scalar(f"{key}/min", mean[0], it)
                self.writer.add_scalar(f"{key}/max", mean[1], it)
            else:
                for idx, val in enumerate(mean):
                    self.writer.add_scalar(f"{key}/{idx}", val, it)
            if not print_minimal:
                formatted = ", ".join(f"{val:.4f}" for val in mean)
                vector_lines.append(f"""{f"{key}:":>{pad}} [{formatted}]\n""")
        labels = {
            f"{key}:" if "/" in key else f"Mean episode {key}:"
            for extras in self.ep_extras for key in extras}
        # Keep upstream metric aggregation intact; reorder rendered metric rows and merge vector rows.
        output = io.StringIO()
        with redirect_stdout(output):
            super().log(*args, **kwargs)
        lines = output.getvalue().splitlines(keepends=True)
        positions = [i for i, line in enumerate(lines)
                     if line.strip().split(":", 1)[0] + ":" in labels]
        metric_lines = [lines[i] for i in positions] + vector_lines
        ordered = sorted(metric_lines, key=lambda line: line.strip().split(":", 1)[0])
        if positions:
            start = positions[0]
            for index in reversed(positions):
                lines.pop(index)
            lines[start:start] = ordered
        elif ordered:
            sep = next((i for i, line in enumerate(lines) if line.startswith("---")), len(lines))
            lines[sep:sep] = ordered
        print("".join(lines), end="")


def configure_runner_logging(runner: OnPolicyRunner) -> None:
    runner.logger = GroupedLogger(
        log_dir=runner.logger.log_dir, cfg=runner.cfg, env_cfg=runner.env.cfg,
        num_envs=runner.env.num_envs, is_distributed=runner.is_distributed,
        gpu_world_size=runner.gpu_world_size, gpu_global_rank=runner.gpu_global_rank,
        device=runner.device)


def make_runner(env: InsertionEnv, config: dict, log_dir: str | None = None) -> OnPolicyRunner:
    runner = OnPolicyRunner(env, prepare_runner_config(config), log_dir=log_dir, device=str(env.device))
    configure_runner_logging(runner)
    return runner


class TrainingStopped(Exception):
    pass


class LiveInsertionEnv(InsertionEnv):
    def __init__(self, cfg: InsertionCfg, device: str, output: Path, metadata: dict):
        simulation_devices = metadata.get("simulation_devices")
        super().__init__(cfg, device, None if simulation_devices is None
                         else tuple(simulation_devices))
        self.output, self.metadata = output, metadata
        self.termination_started = time.time()
        self.termination_counts = {
            shape: torch.zeros(7, dtype=torch.int64, device=self.device)
            for shape in cfg.shapes}
        self.overload_stages = {
            shape: torch.zeros(11, dtype=torch.int64, device=self.device)
            for shape in cfg.shapes}
        self.termination_graph = None
        self.termination_inputs = None
        self.capture_termination_stats = cfg.physics_cuda_graph

    def step(self, actions: torch.Tensor):
        result = super().step(actions)
        self.update_termination_stats(result[2], result[3]["terminal"])
        return result

    def update_termination_stats(self, dones: torch.Tensor, terminal: dict) -> None:
        if not self.capture_termination_stats:
            self.record_terminations(dones, terminal)
            return
        fields = ("reason", "peak_force", "peak_moment", "tip_z_m", "length", "tilt_rad")
        if self.termination_inputs is None:
            self.termination_inputs = (dones.clone(), {key: terminal[key].clone() for key in fields})
            self.record_terminations(*self.termination_inputs)
            with capture_graph(self.device) as graph:
                self.record_terminations(*self.termination_inputs)
            self.termination_graph = graph
            return
        target_dones, target_terminal = self.termination_inputs
        target_dones.copy_(dones)
        for key in fields:
            target_terminal[key].copy_(terminal[key])
        assert self.termination_graph is not None
        self.termination_graph.replay()

    def record_terminations(self, dones: torch.Tensor, terminal: dict) -> None:
        offset = 0
        for group in self.groups:
            section = slice(offset, offset+group.n)
            reason = terminal["reason"][section]
            ended = dones[section] & (reason != CURRICULUM_TRUNCATION)
            force = terminal["peak_force"][section] > group.cfg.max_force
            moment = terminal["peak_moment"][section] > group.cfg.max_moment
            masks = (ended, ended & (reason == 1),
                     ended & (reason == 2) & force & ~moment,
                     ended & (reason == 2) & moment & ~force,
                     ended & (reason == 2) & force & moment,
                     ended & (reason == 3), ended & (reason == 4))
            self.termination_counts[group.shape].add_(
                torch.stack(masks).sum(dim=1).to(self.device))
            overload = ended & (reason == 2)
            z = terminal["tip_z_m"][section]
            length = terminal["length"][section]
            tilt = terminal["tilt_rad"][section]
            stages = (
                z > 0.001, (z >= -0.001) & (z <= 0.001),
                (z < -0.001) & (z >= -0.005), z < -0.005,
                length <= 5, (length > 5) & (length <= 25),
                (length > 25) & (length <= 100), length > 100,
                tilt < math.radians(5),
                (tilt >= math.radians(5)) & (tilt < math.radians(15)),
                tilt >= math.radians(15))
            self.overload_stages[group.shape].add_(
                (torch.stack(stages) & overload).sum(dim=1).to(self.device))
            offset += group.n

    def termination_report(self) -> dict:
        names = ("episodes", "success", "force_limit_only", "moment_limit_only",
                 "force_and_moment_limit", "workspace_or_tilt", "timeout")
        stage_names = (
            "above_1mm", "mouth_plus_minus_1mm", "inserted_1_to_5mm", "inserted_beyond_5mm",
            "time_le_0.1s", "time_0.1_to_0.5s", "time_0.5_to_2s", "time_gt_2s",
            "tilt_lt_5deg", "tilt_5_to_15deg", "tilt_ge_15deg")
        return {
            "started": self.termination_started, "timestamp": time.time(),
            "scope": "local worker since restart; all completed episodes, not curriculum window",
            "distributed_rank_zero_only": self.curriculum_distributed,
            "overload_stage_definition": "20ms terminal-step end state, before reset; "
                "depth, time and tilt are separate partitions, not first-impact root causes",
            "overload_stages": {
                shape: dict(zip(stage_names, counts.cpu().tolist(), strict=True))
                for shape, counts in self.overload_stages.items()},
            "shapes": {
                shape: dict(zip(names, counts.cpu().tolist(), strict=True))
                for shape, counts in self.termination_counts.items()},
        }


class ContinuousRunner(OnPolicyRunner):
    env: InsertionEnv
    logger: GroupedLogger

    def __init__(self, env: InsertionEnv, config: dict, output: Path, metadata: dict):
        config = prepare_runner_config(config)
        super().__init__(env, config, str(output), str(env.device))
        configure_runner_logging(self)
        self.env = env
        self.output, self.metadata = output, metadata
        self.env.curriculum_rollout_steps = config["num_steps_per_env"]
        self.stop_requested = False
        self.last_saved = None

    def save(self, path: str, infos: dict | None = None) -> None:
        del path, infos
        self.env.advance_noise_curriculum()
        for model in (self.alg.actor, self.alg.critic):
            for name, parameter in model.named_parameters():
                if not torch.isfinite(parameter).all():
                    raise FloatingPointError(f"nonfinite trained parameter: {name}")
        progress_key = (self.current_learning_iteration, self.env.policy_steps)
        if self.last_saved == progress_key:
            if self.stop_requested:
                raise TrainingStopped()
            return
        saved = self.alg.save()
        saved["iter"] = self.current_learning_iteration
        saved["infos"] = {
            **self.metadata,
            "progress": {"policy_steps": self.env.policy_steps,
                         "transitions": self.env.total_transitions},
        }
        curriculum = self.env.noise_curriculum
        if curriculum is not None:
            saved["infos"]["noise_curriculum_state"] = curriculum.state_dict()
        cfg = InsertionCfg.from_checkpoint(self.metadata["environment"])
        if cfg.adaptive_sampling:
            saved["infos"]["adaptive_sampling_state"] = json.loads(
                (self.output / "config.json").read_text()).get("adaptive_sampling_state")
        temporary = self.output / "checkpoint.pt.tmp"
        checkpoint = self.output / "checkpoint.pt"
        torch.save(saved, temporary)
        if checkpoint.exists():
            previous = self.output / "previous.pt.tmp"
            shutil.copyfile(checkpoint, previous)
            previous.replace(self.output / "previous.pt")
        temporary.replace(checkpoint)
        archive_checkpoint(self.output, self.current_learning_iteration)
        reward = list(self.logger.rewbuffer)
        memory = self.release_update_cache()
        group = self.env.groups[0]
        clearance, difficulty, noise_scale = group.clearance, group.difficulty, group.noise_scale
        if curriculum is not None:
            clearance = max(curriculum.clearance_for(shape) for shape in cfg.shapes)
            difficulty = curriculum.difficulty
            if curriculum.scale_for(group.shape) is not None:
                noise_scale = curriculum.scale
        progress = {
            "timestamp": time.time(),
            "pid": os.getpid(),
            "iteration": self.current_learning_iteration,
            "policy_steps": self.env.policy_steps,
            "transitions": self.env.total_transitions,
            "mean_episode_reward": sum(reward)/len(reward) if reward else None,
            "learning_rate": self.alg.learning_rate,
            "clearance": clearance,
            "difficulty": difficulty,
            "noise_scale": noise_scale,
            "checkpoint": str(checkpoint),
            "cuda_memory": memory,
            "shape_environment_counts": dict(zip(cfg.shapes, cfg.environment_counts, strict=True)),
            "adaptive_sampling": cfg.adaptive_sampling,
        }
        atomic_json(self.output / "heartbeat.json", progress)
        if isinstance(self.env, LiveInsertionEnv):
            atomic_json(self.output / "termination_counts.json", {
                **self.env.termination_report(),
                "iteration": self.current_learning_iteration,
            })
        self.last_saved = progress_key
        if self.stop_requested:
            raise TrainingStopped()

    def release_update_cache(self) -> dict:
        memory = {}
        for device in dict.fromkeys(group.device for group in self.env.groups):
            with torch.cuda.device(device):
                allocated = torch.cuda.memory_allocated(device)
                reserved = torch.cuda.memory_reserved(device)
                # 循环 PPO 的变长序列工作区不应挤占下一轮仿真的显存。
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info(device)
                memory[device] = {
                    "allocated_bytes": allocated, "reserved_before_bytes": reserved,
                    "reserved_after_bytes": torch.cuda.memory_reserved(device),
                    "free_bytes": free, "total_bytes": total,
                }
        return memory
