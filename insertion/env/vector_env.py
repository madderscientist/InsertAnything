"""rsl_rl 向量环境：多几何组并行采样、ADR 课程推进与观测拼装"""

from dataclasses import asdict, replace
import logging
import math
from typing import Any

import torch
import warp as wp
from tensordict import TensorDict
from rsl_rl.env import VecEnv

from actuators import compose
from simulation.cuda_graph import blocking_stream, use_warp_stream_in_torch

from ..config import InsertionCfg
from ..curriculum import ADRCurriculum
from ..spatial_memory import HEIGHT_TARGET
from .constants import CONTACT_THRESHOLD_N, CURRICULUM_TRUNCATION
from .plant import PlantGroup


class InsertionEnv(VecEnv):
    def __init__(self, cfg: InsertionCfg, device: str = "cuda:0",
                 simulation_devices: tuple[str, ...] | None = None):
        self.cfg: dict[str, Any] = asdict(cfg)
        self.device: str = device
        devices = (device,) if simulation_devices is None else simulation_devices
        if not devices:
            raise ValueError("simulation_devices must not be empty")
        if any(n % len(devices) for n in cfg.environment_counts):
            raise ValueError("each shape count must be divisible by the simulation device count")
        for d in dict.fromkeys((device, *devices)):
            if torch.device(d).type == "cuda":
                use_warp_stream_in_torch(d)
        plant = compose(cfg.actuator, PlantGroup)
        self.groups: list[PlantGroup] = [
            plant(s, replace(cfg, shapes=(s,), shape_env_counts=(),
                             envs_per_shape=count // len(devices),
                             seed=cfg.seed + i * 1000003), simulation_device)
            for s, count in zip(cfg.shapes, cfg.environment_counts, strict=True)
            for i, simulation_device in enumerate(devices)]
        self.num_envs = cfg.envs_per_shape * len(cfg.shapes)
        # 组流必须是 Warp 阻塞流：Warp 在空流上异步释放临时数组，只与阻塞流排序
        self.group_streams = [blocking_stream(g.device, i) for i, g in enumerate(self.groups)]
        self.warp_streams = [torch.cuda.ExternalStream(wp.get_stream(g.device).cuda_stream, device=g.device)
                             for g in self.groups]
        self.num_actions = 6
        self.max_episode_length = math.ceil(cfg.episode_seconds / 0.02)
        self.episode_length_buf = torch.zeros(self.num_envs, device=device, dtype=torch.long)
        self.policy_steps = 0
        self.total_transitions = 0
        self.noise_curriculum: ADRCurriculum | None = None
        if cfg.training and cfg.noise_curriculum and cfg.noise_curriculum_mode == "adr":
            levels = cfg.active_clearance_levels
            self.noise_curriculum = ADRCurriculum(cfg.shapes, levels[0], levels[-1])
        self.curriculum_pending: list[torch.Tensor] = []
        self.curriculum_cohort: torch.Tensor | None = None
        self.curriculum_cohort_seen: torch.Tensor | None = None
        self.curriculum_cohort_armed: torch.Tensor | None = None
        self.curriculum_distributed = False
        self.curriculum_rollout_steps = 256
        self.curriculum_shape_ids = torch.cat([
            torch.full((g.n,), cfg.shapes.index(g.shape), device=device) for g in self.groups])

    def curriculum_noise_scale(self, group: PlantGroup) -> float:
        if self.noise_curriculum is None:
            return group.cfg.noise_scale(self.policy_steps)
        return self.noise_curriculum.scale_for(group.shape)

    def apply_curriculum(self, group: PlantGroup) -> None:
        curriculum = self.noise_curriculum
        assert curriculum is not None
        # 按形状独立应用难度与噪声上限，避免最慢形状拖死其余形状的动力学域
        group.difficulty = curriculum.scale_for(group.shape)
        group.noise_scale = curriculum.scale_for(group.shape)
        group.noise_floor = curriculum.noise_floor_for(group.shape)
        group.clearance_max = curriculum.clearance_ceiling_for(group.shape)
        if hasattr(group, "set_clearance"):
            group.set_clearance(curriculum.clearance_for(group.shape))

    def record_curriculum_outcomes(self, outcomes: torch.Tensor) -> None:
        if self.noise_curriculum is not None:
            self.curriculum_pending.append(outcomes)

    @torch.inference_mode()
    def advance_noise_curriculum(self) -> dict:
        if self.noise_curriculum is None or not self.curriculum_pending:
            return {}
        batches = tuple(self.curriculum_pending)
        outcomes = torch.cat(batches)
        self.curriculum_pending.clear()
        if self.curriculum_cohort is None:
            self.curriculum_cohort = torch.zeros_like(batches[0])
            self.curriculum_cohort_seen = torch.zeros(len(batches[0]), dtype=torch.bool, device=outcomes.device)
            self.curriculum_cohort_armed = torch.ones_like(self.curriculum_cohort_seen)
        cohort = self.curriculum_cohort
        seen = self.curriculum_cohort_seen
        armed = self.curriculum_cohort_armed
        assert seen is not None and armed is not None
        # 每个环境只计入队列开始后才开始的首个回合，避免长失败回合被按时长加权采样；
        # 首个完整回合为不计入项（如 hard_start）同样标记已结算，避免 2.4 万环境干等极端尾部，结算时按 eligible 过滤
        for batch in batches:
            done = batch[:, 1].bool()
            selected = done & armed & ~seen
            cohort[selected] = batch[selected]
            seen |= selected
            armed |= done
        complete = bool(seen.all())
        curriculum = self.noise_curriculum
        shapes = tuple(curriculum.windows)
        recent, boundary, logs = {}, {}, {}
        for index, shape in enumerate(shapes):
            reason = outcomes[:, 1]
            ended = (outcomes[:, 0] == index) & reason.bool() & (reason != CURRICULUM_TRUNCATION)
            completed = outcomes[ended, 2].bool()
            logs[f"success/{shape}"] = (completed.float().mean() if completed.numel()
                                        else outcomes.new_tensor(0., dtype=torch.float32))
            eligible = (cohort[:, 0] == index) & seen & cohort[:, 3].bool()
            probe = cohort[:, 4].long()
            recent[shape] = cohort[eligible, 2].bool().cpu().tolist() if complete else []
            boundary[shape] = tuple(cohort[eligible & (probe == d), 2].bool().cpu().tolist() if complete else []
                                    for d in (1, 2))
        prev_diff = curriculum.difficulty
        prev_adr = {s: (curriculum.floor[s][0], curriculum.phi[s][0],
                        curriculum.clearance_for(s) * 1000, curriculum.clearance_ceiling_for(s) * 1000)
                    for s in shapes}
        upgraded = curriculum.update(recent, boundary) if complete else False
        if complete:
            seen.zero_()
            armed.zero_()
            for shape in shapes:
                for name, values in zip(("noise", "clearance"), boundary[shape]):
                    if values:
                        logs[f"curriculum/boundary_success/{name}/{shape}"] = outcomes.new_tensor(
                            sum(values) / len(values), dtype=torch.float32)
        if upgraded:
            changes = []
            if curriculum.difficulty != prev_diff:
                changes.append(f"difficulty {prev_diff:.2f}->{curriculum.difficulty:.2f}")
            for shape in shapes:
                old_d_lo, old_d_hi, old_c_lo, old_c_hi = prev_adr[shape]
                new_d_lo, new_d_hi = curriculum.floor[shape][0], curriculum.phi[shape][0]
                new_c_lo = curriculum.clearance_for(shape) * 1000
                new_c_hi = curriculum.clearance_ceiling_for(shape) * 1000
                if (old_d_lo, old_d_hi) != (new_d_lo, new_d_hi):
                    changes.append(f"{shape}.difficulty [{old_d_lo:.2f}, {old_d_hi:.2f}]->[{new_d_lo:.2f}, {new_d_hi:.2f}]")
                if (old_c_lo, old_c_hi) != (new_c_lo, new_c_hi):
                    changes.append(f"{shape}.clearance_mm [{old_c_lo:.3f}, {old_c_hi:.3f}]->[{new_c_lo:.3f}, {new_c_hi:.3f}]")
            if changes and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
                logging.info("ADR: %s", ", ".join(changes))
        for group in self.groups:
            self.apply_curriculum(group)
        logs["curriculum/clearance_mm"] = outcomes.new_tensor(
            max(curriculum.clearance_for(s) for s in shapes) * 1000, dtype=torch.float32)
        logs["curriculum/difficulty"] = outcomes.new_tensor(curriculum.difficulty, dtype=torch.float32)
        logs["curriculum/noise_scale"] = outcomes.new_tensor(curriculum.scale, dtype=torch.float32)
        for shape, (noise_hi, _) in curriculum.phi.items():
            logs[f"curriculum/clearance_mm/{shape}"] = outcomes.new_tensor(
                [curriculum.clearance_for(shape) * 1000, curriculum.clearance_ceiling_for(shape) * 1000],
                dtype=torch.float32)
            logs[f"curriculum/difficulty/{shape}"] = outcomes.new_tensor(
                [curriculum.floor[shape][0], noise_hi], dtype=torch.float32)
        for shape, window in curriculum.windows.items():
            logs[f"curriculum/success/{shape}"] = outcomes.new_tensor(
                sum(window) / len(window) if window else 0., dtype=torch.float32)
        return logs

    def launch_groups(self, chunks: list[torch.Tensor]) -> list[tuple]:
        return self.concurrent_groups(lambda g, a: g.launch(a), chunks)

    def concurrent_groups(self, work, inputs: list) -> list:
        if not all(g.physics_rollout_graph is not None for g in self.groups):
            return [work(g, x) for g, x in zip(self.groups, inputs, strict=True)]
        results = []
        for g, x, stream, warp_stream in zip(self.groups, inputs, self.group_streams, self.warp_streams, strict=True):
            stream.wait_stream(torch.cuda.current_stream(g.device))
            stream.wait_stream(warp_stream)
            with torch.cuda.stream(stream):
                results.append(work(g, x))
        for g, stream, warp_stream in zip(self.groups, self.group_streams, self.warp_streams, strict=True):
            torch.cuda.current_stream(g.device).wait_stream(stream)
            warp_stream.wait_stream(stream)
        return results

    def get_observations(self) -> TensorDict:
        pairs = [g.observations() for g in self.groups]
        free_air = torch.cat([(g.step_peak_contact <= CONTACT_THRESHOLD_N).float().to(self.device)
                              for g in self.groups]).unsqueeze(-1)
        noise_scale = torch.cat([g.episode_noise_scale.to(self.device) for g in self.groups]).unsqueeze(-1)
        phase = torch.cat([g.phase().to(self.device) for g in self.groups]).unsqueeze(-1)
        low, high, rot_low, rot_high = self.groups[0].cfg.train_stiffness
        center = torch.tensor([math.log(low * high) / 2] * 3 + [math.log(rot_low * rot_high) / 2] * 3,
                              device=self.device)
        stiffness = torch.cat([g.k.to(self.device) for g in self.groups]).log() - center
        wrench_scale = torch.cat([
            torch.cat((g.reference_force[:, None].expand(-1, 3),
                       (g.reference_force[:, None] * (g.cfg.max_moment / g.cfg.max_force)).expand(-1, 3)), -1).to(self.device)
            if g.cfg.wrench_reference_force_min_n is not None
            else torch.ones(g.n, 6, device=self.device)
            for g in self.groups])
        actor = torch.cat([p[0].to(self.device) for p in pairs])
        critic = torch.cat([p[1].to(self.device) for p in pairs])
        obs = {"free_air": free_air, "noise_scale": noise_scale, "phase": phase,
               "stiffness": stiffness, "wrench_scale": wrench_scale}
        if self.groups[0].cfg.spatial_memory and self.groups[0].cfg.training:
            patches = self.concurrent_groups(lambda group, pair: group.spatial_height_target(pair[0]), pairs)
            obs[HEIGHT_TARGET] = torch.cat([height.to(self.device) for height in patches])
        return TensorDict({"actor": actor, "critic": critic, **obs}, [self.num_envs])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if actions.shape != (self.num_envs, 6):
            raise ValueError(f"expected {(self.num_envs, 6)} action, got {actions.shape}")
        if not torch.isfinite(actions).all():
            raise FloatingPointError("non-finite policy action; no silent reset")
        chunks = [a.to(g.device) for g, a in zip(
            self.groups, actions.split([g.n for g in self.groups]), strict=True)]
        results = [g.finalize(*p) for g, p in zip(self.groups, self.launch_groups(chunks), strict=True)]
        self.policy_steps += 1
        self.total_transitions += self.num_envs
        for g in self.groups:
            g.noise_scale = self.curriculum_noise_scale(g)
            if g.cfg.training:
                g.difficulty = (self.noise_curriculum.scale_for(g.shape) if self.noise_curriculum is not None
                                else min(1., self.policy_steps / g.cfg.curriculum_steps))
        rewards = torch.cat([r[0].to(self.device) for r in results])
        dones = torch.cat([r[1].to(self.device) for r in results])
        terminal = {key: torch.cat([r[2][key].to(self.device) for r in results]) for key in results[0][2]}
        if self.noise_curriculum is not None:
            episode_scales = torch.cat([g.episode_noise_scale.to(self.device) for g in self.groups])
            episode_clearances = torch.cat([g.shape_params[:, 3].to(self.device) for g in self.groups])
            probes = torch.cat([g.episode_boundary.to(self.device) for g in self.groups])
            scale_target = torch.cat([
                torch.full((g.n,), self.noise_curriculum.scale_for(g.shape), device=self.device)
                for g in self.groups])
            clearance_target = torch.cat([
                torch.full((g.n,), self.noise_curriculum.clearance_for(g.shape), device=self.device)
                for g in self.groups])
            scale_ok = torch.isclose(episode_scales, scale_target)
            clearance_ok = torch.isclose(episode_clearances, clearance_target, rtol=0., atol=1e-9)
            eligible = (((probes == 0) | ((probes == 1) & scale_ok) | ((probes == 2) & clearance_ok))
                        & ~terminal["hard_start"] & (terminal["reason"] != CURRICULUM_TRUNCATION))
            terminal["curriculum_boundary"] = probes
            terminal["curriculum_eligible"] = eligible
            if not self.curriculum_distributed:
                outcomes = torch.stack((self.curriculum_shape_ids, terminal["reason"], terminal["reason"] == 1,
                                        eligible, probes), dim=1)
                self.record_curriculum_outcomes(outcomes)

        logs = {"episode/simulation_failures": terminal["simulation_failure"].float().sum(),
                "curriculum/noise_scale": torch.tensor(self.groups[0].noise_scale, device=self.device)}
        for key in self.groups[0].last_reward_terms:
            logs[f"reward/{key}"] = torch.stack(
                [g.last_reward_terms[key].mean().to(self.device) for g in self.groups]).mean()
        ended = dones & (terminal["reason"] != CURRICULUM_TRUNCATION)
        hard = terminal["hard_start"] & ended
        successes = {}
        for group, (_, done, info) in zip(self.groups, results, strict=True):
            if self.noise_curriculum is None and bool(done.any()):
                successes.setdefault(group.shape, []).append(
                    torch.stack((((info["reason"] == 1) & done).float().sum(),
                                 done.float().sum())).to(self.device))
        dones_by_group = [r[1] for r in results]
        active = torch.stack([d.any().to(self.device) for d in dones_by_group]).tolist()
        if not self.curriculum_distributed and any(active):
            ended_count = ended.float().sum()
            if float(ended_count) > 0:
                hard_count = hard.float().sum()
                logs["episode/hard_start_fraction"] = hard_count / ended_count
                if float(hard_count) > 0:
                    logs["episode/hard_start_success"] = (hard & (terminal["reason"] == 1)).float().sum() / hard_count
        self.concurrent_groups(lambda g, x: g.reset_masked(x[0]) if x[1] else None,
                               list(zip(dones_by_group, active)))
        for shape, counts in successes.items():
            totals = torch.stack(counts).sum(dim=0)
            logs[f"success/{shape}"] = totals[0] / totals[1]
        self.episode_length_buf.copy_(torch.cat([g.length.to(self.device) for g in self.groups]))
        if not self.groups[0].cfg.enable_timeout or self.groups[0].cfg.rough_surface:
            logs["episode/active_max_steps"] = self.episode_length_buf.max().float()
            logs["episode/stuck_over_8s_fraction"] = (self.episode_length_buf > 400).float().mean()
            logs["episode/stuck_over_30s_fraction"] = (self.episode_length_buf > 1500).float().mean()
        if self.noise_curriculum is not None:
            logs.pop("curriculum/noise_scale")
            if not self.curriculum_distributed and self.policy_steps % self.curriculum_rollout_steps == 0:
                logs.update(self.advance_noise_curriculum())
        return self.get_observations(), rewards, dones, {
            "time_outs": terminal["reason"] == CURRICULUM_TRUNCATION,
            "log": logs, "terminal": terminal}
