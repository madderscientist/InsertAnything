"""第二阶段训练环境与运行器：监控多贴片接触缓冲水位、楔住脱困统计，并定期归档检查点"""

from pathlib import Path
import shutil
import time

import torch

from insertion.config import InsertionCfg
from insertion.training import ContinuousRunner, LiveInsertionEnv, TrainingStopped, atomic_json
from insertion.transforms import rotate, tip_pose
from .algorithm import ROUGH_STAGE_PPO, RoughStagePPO


class RoughLiveInsertionEnv(LiveInsertionEnv):
    """在标准训练环境基础上实时监控多贴片接触缓冲水位与长回合脱困统计"""

    def __init__(self, cfg: InsertionCfg, device: str, output: Path, metadata: dict):
        import warp as wp

        super().__init__(cfg, device, output, metadata)
        self.insertion_cfg = cfg
        self.nacon_views = {
            g.shape: wp.to_torch(g.sim.wp_data.nacon) for g in self.groups}
        self.nefc_views = {
            g.shape: wp.to_torch(g.sim.wp_data.nefc) for g in self.groups}
        self.nacon_limits = {
            g.shape: int(g.sim.wp_data.naconmax) for g in self.groups}
        self.njmax_limits = {
            g.shape: int(g.sim.wp_data.njmax) for g in self.groups}
        self.peak_nacon = {
            s: torch.zeros(1, dtype=torch.int64, device=self.device) for s in cfg.shapes}
        self.peak_nefc = {
            s: torch.zeros(1, dtype=torch.int64, device=self.device) for s in cfg.shapes}
        self.contact_overflow_steps = {
            s: torch.zeros(1, dtype=torch.int64, device=self.device) for s in cfg.shapes}
        self.escaped_stuck_counts = {
            s: torch.zeros(3, dtype=torch.int64, device=self.device) for s in cfg.shapes}
        self.rim_stall_steps = {
            g.shape: torch.zeros(g.n, dtype=torch.int64, device=self.device) for g in self.groups}

    @torch.no_grad()
    def current_wedge_gate(self) -> torch.Tensor:
        cfg = self.insertion_cfg
        gates = []
        for group in self.groups:
            pos, q, _, _ = group.state()
            tip = tip_pose(pos, q, group.offset)
            xy = torch.linalg.vector_norm(tip[:, :2], dim=-1)
            lowest_z = tip[:, 2] + group.minimum_peg_height_offset(q)
            if cfg.inserted_load_cost:
                z_weight = (1.0 + tip[:, 2] / cfg.inserted_load_depth_m).clamp(0.0, 1.0)
            else:
                z_weight = (tip[:, 2] >= 0.0).to(tip.dtype)
            not_at_goal = (tip[:, 2] > group.goal[:, 2] + 0.0005).to(tip.dtype)
            prog_pos = torch.cat((tip[:, :2], tip[:, 2:3].clamp_max(0.0)), dim=-1)
            eff_speed = torch.linalg.vector_norm(prog_pos - group.tip_ema, dim=-1) / cfg.stagnation_window_seconds
            stalled = (1.0 - eff_speed / cfg.stagnation_speed_threshold_mps).clamp(0.0, 1.0).square()
            outside_rim = ((xy > 0.0012 * cfg.scale) | (lowest_z > 0.0005 * cfg.scale)).to(tip.dtype)
            warmup = ((group.length.to(tip.dtype) * 0.02 - 0.6) / 0.3).clamp(0.0, 1.0)
            rim_deadlock = ((self.rim_stall_steps[group.shape].to(tip.dtype) - 110.0) / 25.0).clamp(0.0, 1.0)
            spatial_gate = torch.maximum(outside_rim * warmup, rim_deadlock)
            is_rough_world = (group.surface_max_height > 1e-4).to(tip.dtype)
            hole_f = rotate(q, group.raw_wrench[:, :3])
            horiz_f = torch.linalg.vector_norm(hole_f[:, :2], dim=-1)
            force_wall_gate = ((horiz_f - 0.6) / 0.8).clamp(0.0, 1.0)
            perched_gate = ((lowest_z - 0.0004 * cfg.scale) / (0.0006 * cfg.scale)).clamp(0.0, 1.0)
            step_contact_gate = torch.maximum(force_wall_gate, perched_gate)
            clear_z = group.surface_max_height + 0.0015 * cfg.scale
            below_clear = ((clear_z - lowest_z) / (0.002 * cfg.scale)).clamp(0.0, 1.0)
            gates.append(
                is_rough_world * step_contact_gate * z_weight
                * not_at_goal * stalled * spatial_gate * below_clear
            )
        return torch.cat(gates, dim=0)

    def step(self, actions: torch.Tensor):
        result = super().step(actions)
        dones = result[2]
        terminal = result[3]["terminal"]
        cfg = self.insertion_cfg
        offset = 0
        for group in self.groups:
            s = group.shape
            nacon = self.nacon_views[s].to(dtype=torch.int64, device=self.device)
            max_nefc = self.nefc_views[s].amax().to(dtype=torch.int64, device=self.device).unsqueeze(0)
            self.peak_nacon[s] = torch.maximum(self.peak_nacon[s], nacon)
            self.peak_nefc[s] = torch.maximum(self.peak_nefc[s], max_nefc)
            overflow = (nacon >= self.nacon_limits[s]) | (max_nefc >= self.njmax_limits[s])
            self.contact_overflow_steps[s].add_(overflow.to(torch.int64))

            sec = slice(offset, offset + group.n)
            pos, q, _, _ = group.state()
            tip = tip_pose(pos, q, group.offset)
            prog_pos = torch.cat((tip[:, :2], tip[:, 2:3].clamp_max(0.0)), dim=-1)
            eff_speed = torch.linalg.vector_norm(prog_pos - group.tip_ema, dim=-1) / cfg.stagnation_window_seconds
            is_stalled = (
                (eff_speed < cfg.stagnation_speed_threshold_mps * 0.7)
                & (tip[:, 2] > group.goal[:, 2] + 0.0005)
                & ~dones[sec].bool()
            )
            self.rim_stall_steps[s] = torch.where(
                is_stalled, self.rim_stall_steps[s] + 1, torch.zeros_like(self.rim_stall_steps[s]))

            ended_success = dones[sec] & (terminal["reason"][sec] == 1)
            ep_len = terminal["length"][sec]
            escaped_masks = torch.stack((
                ended_success & (ep_len > 400),
                ended_success & (ep_len > 1500),
                ended_success & (ep_len > 3000),
            ))
            self.escaped_stuck_counts[s].add_(escaped_masks.sum(dim=1).to(torch.int64))
            offset += group.n
        return result

    def contact_diagnostics_report(self) -> dict:
        lengths = self.episode_length_buf.float()
        quantiles = torch.quantile(
            lengths, torch.tensor([0.5, 0.9, 0.95, 0.99], device=lengths.device)
        ).cpu().tolist()
        shapes_report = {}
        any_overflow = False
        for s in self.peak_nacon:
            p_nacon = int(self.peak_nacon[s].item())
            p_nefc = int(self.peak_nefc[s].item())
            ov_steps = int(self.contact_overflow_steps[s].item())
            any_overflow = any_overflow or (ov_steps > 0)
            esc8, esc30, esc60 = self.escaped_stuck_counts[s].cpu().tolist()
            shapes_report[s] = {
                "peak_nacon": p_nacon,
                "naconmax": self.nacon_limits[s],
                "nacon_utilization": round(p_nacon / max(1, self.nacon_limits[s]), 6),
                "peak_nefc": p_nefc,
                "njmax": self.njmax_limits[s],
                "nefc_utilization": round(p_nefc / max(1, self.njmax_limits[s]), 6),
                "contact_overflow_steps": ov_steps,
                "escaped_success_gt_8s": int(esc8),
                "escaped_success_gt_30s": int(esc30),
                "escaped_success_gt_60s": int(esc60),
            }
        return {
            "timestamp": time.time(),
            "contact_overflow_detected": any_overflow,
            "active_episode_steps": {
                "median": round(quantiles[0], 1),
                "p90": round(quantiles[1], 1),
                "p95": round(quantiles[2], 1),
                "p99": round(quantiles[3], 1),
                "max": int(self.episode_length_buf.max().item()),
                "stuck_over_8s_envs": int((self.episode_length_buf > 400).sum().item()),
                "stuck_over_30s_envs": int((self.episode_length_buf > 1500).sum().item()),
                "stuck_over_60s_envs": int((self.episode_length_buf > 3000).sum().item()),
                "total_envs": int(self.num_envs),
            },
            "shapes": shapes_report,
        }


class RoughStageRunner(ContinuousRunner):
    env: RoughLiveInsertionEnv

    def __init__(self, env: RoughLiveInsertionEnv, config: dict, output: Path, metadata: dict):
        # 保存的运行配置仍记第一阶段算法，仅本阶段运行时替换为 RoughStagePPO
        config = {**config, "algorithm": {**config["algorithm"], "class_name": ROUGH_STAGE_PPO}}
        super().__init__(env, config, output, metadata)
        escape_coef = float(metadata.get("escape_loss_coef", 0.35))
        max_lr = float(metadata.get("max_lr", 5.0e-5))
        lift_target = float(metadata.get(
            "escape_lift_target", metadata["environment"].get("stagnation_lift_target", 5.5)))
        assert isinstance(self.alg, RoughStagePPO)
        self.alg.attach_rough_escape(
            env, escape_loss_coef=escape_coef, lift_target=lift_target,
            lift_scale=10.0, min_lr=1.5e-5, max_lr=max_lr)

    def save(self, path: str, infos: dict | None = None) -> None:
        stopped = False
        try:
            super().save(path, infos)
        except TrainingStopped:
            stopped = True
        it = self.current_learning_iteration
        if it > 0 and it % 250 == 0:
            arch_dir = self.output / "checkpoints"
            arch_dir.mkdir(exist_ok=True)
            arch_target = arch_dir / f"checkpoint_{it:08d}.pt"
            if not arch_target.exists() and (self.output / "checkpoint.pt").is_file():
                tmp_arch = arch_dir / f"checkpoint_{it:08d}.pt.tmp"
                shutil.copyfile(self.output / "checkpoint.pt", tmp_arch)
                tmp_arch.replace(arch_target)
        if isinstance(self.env, RoughLiveInsertionEnv):
            atomic_json(self.output / "contact_diagnostics.json", {
                "iteration": self.current_learning_iteration,
                "policy_steps": self.env.policy_steps,
                **self.env.contact_diagnostics_report(),
            })
        if stopped:
            raise TrainingStopped()
