"""第二阶段训练入口：随机空间频率/幅度的凹凸不平上表面 + 长回合自主脱困持续训练

    python -m rough_surface.train_rough_surface --source-checkpoint <第一阶段检查点> --output <运行目录>
"""

import argparse
import copy
from dataclasses import asdict, replace
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import torch

from insertion.config import InsertionCfg, TRAIN_SHAPES
from insertion.contract import contract
from insertion.training import (TrainingStopped, atomic_json, health_state, resume_training, stop_worker,
                                validate_ppo_batch_layout)
from .algorithm import RoughStagePPO
from .environment import RoughLiveInsertionEnv, RoughStageRunner
from .validation import (CODE_ROOT, STAGE_MODULE, evaluate_stage_health, run_isolated_validation,
                         validate_checkpoint)


def build_stage_metadata(source_saved: dict, args: argparse.Namespace,
                         source_path: Path) -> dict:
    source_env = dict(source_saved["infos"]["environment"])
    base_cfg = InsertionCfg.from_checkpoint(source_env)
    cfg = replace(
        base_cfg,
        shapes=tuple(args.shapes),
        envs_per_shape=args.envs_per_shape,
        shape_env_counts=(),
        adaptive_sampling=False,
        seed=args.seed,
        clearance=0.0001,
        clearance_curriculum=False,
        curriculum_steps=1,
        noise_curriculum=False,
        noise_curriculum_mode="steps",
        episode_seconds=args.episode_seconds,
        enable_timeout=args.enable_timeout,
        timeout_penalty=args.timeout_penalty if args.enable_timeout else 0.0,
        terminate_on_overload=False,
        grasp_position_error=args.grasp_position_error,
        grasp_z_error=args.grasp_z_error,
        rotation_bias=math.radians(args.rotation_bias_deg),
        hole_depth_m=args.hole_depth,
        target_depth_min_m=args.target_depth_min,
        target_depth_max_fraction=args.target_depth_max / args.hole_depth,
        align_goal_z_to_observation=True,
        workspace_z_max_m=args.workspace_z_max,
        surface_z_free_m=args.surface_z_free,
        xy_outer_cost_weight=args.xy_outer_cost_weight,
        stagnation_cost_per_second=args.stagnation_cost_per_second,
        stagnation_speed_threshold_mps=args.stagnation_speed_threshold,
        stagnation_window_seconds=args.stagnation_window_seconds,
        safety_failure_penalty=max(base_cfg.safety_failure_penalty, 400.0),
        rough_surface=True,
        rough_low_spawn_prob=args.rough_low_spawn_prob,
        rough_min_amplitude_m=args.rough_min_amplitude,
        rough_max_amplitude_m=args.rough_max_amplitude,
        rough_wavelength_min_m=args.rough_wavelength_min,
        rough_wavelength_max_m=args.rough_wavelength_max,
        rough_max_slope_deg=args.rough_max_slope_deg,
        rough_flat_probability=args.rough_flat_probability,
        rough_num_waves=args.rough_num_waves,
        rough_step_jitter=args.rough_step_jitter,
        rough_stepped_prob=args.rough_stepped_prob,
        physics_cuda_graph=args.physics_cuda_graph,
        observation_cuda_graph=args.observation_cuda_graph,
    )
    total_envs = cfg.envs_per_shape * len(cfg.shapes)
    runner = copy.deepcopy(source_saved["infos"]["runner"])
    runner["seed"] = args.seed
    runner["save_interval"] = 1
    runner["check_for_nan"] = True
    runner["algorithm"]["learning_rate"] = args.initial_lr
    runner["algorithm"]["desired_kl"] = args.desired_kl
    runner["algorithm"]["num_mini_batches"] = 8 if total_envs % 8 == 0 else 4
    if not 0.01 <= args.min_action_std < args.max_action_std <= 1.5:
        raise ValueError("require 0.01 <= min_action_std < max_action_std <= 1.5")
    if not args.min_action_std <= args.init_action_std <= args.max_action_std:
        raise ValueError("init_action_std must lie within [min_action_std, max_action_std]")
    runner["actor"]["distribution_cfg"]["std_range"] = [args.min_action_std, args.max_action_std]
    runner["actor"]["distribution_cfg"]["init_std"] = args.init_action_std
    metadata = {
        "stage": "rough_surface_no_timeout",
        "source_checkpoint": str(source_path.resolve()),
        "source_iteration": int(source_saved["iter"]),
        "source_policy_steps": int(source_saved["infos"]["progress"]["policy_steps"]),
        "escape_loss_coef": args.escape_loss_coef,
        "escape_lift_target": args.escape_lift_target,
        "max_lr": args.max_lr,
        "environment": asdict(cfg),
        "runner": runner,
        "contract": contract(cfg, runner),
        "simulation_devices": [args.device],
        "collection_backend": "serial",
    }
    validate_ppo_batch_layout(metadata, distributed=False, recurrent_batches=True)
    return metadata


def bootstrap_stage(output: Path, source_checkpoint: Path, args: argparse.Namespace) -> None:
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"source checkpoint not found: {source_checkpoint}")
    saved = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    metadata = build_stage_metadata(saved, args, source_checkpoint)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source_checkpoint, output / "bootstrap_source.pt")
    atomic_json(output / "config.json", metadata)
    atomic_json(output / "stage_manifest.json", {
        "created_at": time.time(),
        "source_checkpoint": metadata["source_checkpoint"],
        "source_iteration": metadata["source_iteration"],
        "source_policy_steps": metadata["source_policy_steps"],
        "rough_surface": metadata["contract"]["rough_surface"],
        "std_range": metadata["runner"]["actor"]["distribution_cfg"]["std_range"],
        "desired_kl": metadata["runner"]["algorithm"]["desired_kl"],
        "initial_lr": metadata["runner"]["algorithm"]["learning_rate"],
        "max_lr": metadata["max_lr"],
        "escape_loss_coef": metadata["escape_loss_coef"],
        "escape_lift_target": metadata["escape_lift_target"],
    })
    logging.info(
        "Bootstrapped rough-surface stage at %s from %s (iter %d).",
        output, source_checkpoint, metadata["source_iteration"],
    )


def rough_worker(output: Path, device: str, attempt: int) -> None:
    metadata = json.loads((output / "config.json").read_text())
    validate_ppo_batch_layout(metadata, distributed=False, recurrent_batches=True)
    cfg = InsertionCfg.from_checkpoint(metadata["environment"])
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed + attempt)
    env = RoughLiveInsertionEnv(cfg, device, output, metadata)
    runner = RoughStageRunner(env, metadata["runner"], output, metadata)

    if (output / "checkpoint.pt").exists():
        resume_training(runner, cfg, attempt)
        max_lr = float(metadata.get("max_lr", 5.0e-5))
        runner.alg.learning_rate = min(max_lr, max(1.5e-5, float(runner.alg.learning_rate)))
        assert isinstance(runner.alg, RoughStagePPO)
        runner.alg.apply_adaptive_rate()
        runner.alg.update_count = int(runner.current_learning_iteration)
    else:
        bootstrap_path = output / "bootstrap_source.pt"
        if not bootstrap_path.is_file():
            raise FileNotFoundError(f"missing bootstrap_source.pt in {output}")
        source_saved = torch.load(bootstrap_path, map_location=device, weights_only=True)
        runner.alg.load(source_saved, None, True)
        max_lr = float(metadata.get("max_lr", 5.0e-5))
        target_lr = min(max_lr, max(1.5e-5, float(metadata["runner"]["algorithm"]["learning_rate"])))
        runner.alg.learning_rate = target_lr
        assert isinstance(runner.alg, RoughStagePPO)
        runner.alg.apply_adaptive_rate()
        old_std_range = source_saved["infos"]["runner"]["actor"]["distribution_cfg"]["std_range"]
        new_std_range = metadata["runner"]["actor"]["distribution_cfg"]["std_range"]
        init_std = float(metadata["runner"]["actor"]["distribution_cfg"].get("init_std", 0.40))
        if float(old_std_range[1]) <= 0.25 and tuple(old_std_range) != tuple(new_std_range):
            head = runner.alg._raw_actor.mlp[-2]
            assert isinstance(head, torch.nn.Linear)
            with torch.no_grad():
                head.weight[6:].zero_()
                head.bias[6:].fill_(math.log(init_std))
                for p in (head.weight, head.bias):
                    st = runner.alg.optimizer.state.get(p)
                    if st:
                        if "exp_avg" in st:
                            st["exp_avg"][6:].zero_()
                        if "exp_avg_sq" in st:
                            st["exp_avg_sq"][6:].zero_()
            logging.info(
                "Reset narrow actor log_std head to init_std=%.3f within std_range %s -> %s (lr=%.2e).",
                init_std, old_std_range, new_std_range, target_lr,
            )
        else:
            logging.info(
                "Preserved learned actor log_std head from %s within std_range %s (lr=%.2e).",
                old_std_range, new_std_range, target_lr,
            )
        runner.current_learning_iteration = 0
        progress = source_saved["infos"].get("progress", {})
        env.policy_steps = int(progress.get("policy_steps", 0))
        env.total_transitions = int(progress.get("transitions", 0))
        logging.info(
            "Warm-started actor, critic, normalizers and Adam preconditioner from %s "
            "(source iter %d); starting Stage-2 iteration 0.",
            bootstrap_path, int(source_saved["iter"]),
        )

    # 第二阶段全量开启难度与噪声，使首次 rollout 即处于完整凹凸表面分布
    for index, group in enumerate(env.groups):
        group.difficulty = 1.0
        group.noise_scale = 1.0
        seed = cfg.seed + index * 10007 + env.policy_steps + attempt
        group.generator.manual_seed(seed)
        group.reset(torch.arange(group.n, device=group.device))

    def request_stop(signum, frame):
        del frame
        logging.info("Stop signal %d: saving after the current PPO iteration.", signum)
        runner.stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        runner.learn(1_000_000)
    except TrainingStopped:
        if runner.logger.writer is not None:
            runner.logger.stop_logging_writer()
        logging.info("Rough-surface worker stopped cleanly with atomic checkpoint.")


def supervise_rough_stage(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    if not args.resume:
        bootstrap_stage(output, args.source_checkpoint, args)
    else:
        if not (output / "config.json").is_file():
            raise FileNotFoundError(f"resume requires {output / 'config.json'}")
        validate_ppo_batch_layout(json.loads((output / "config.json").read_text()),
                                  distributed=False, recurrent_batches=True)

    if (output / "STOP").exists():
        raise RuntimeError("STOP exists; remove STOP before resuming")

    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        del frame
        stopping = True
        logging.info("Supervisor received stop signal %d.", signum)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    best_ckpt = output / "best_checkpoint.pt"
    guard_state_path = output / "guard_state.json"
    if guard_state_path.is_file():
        guard = json.loads(guard_state_path.read_text())
    else:
        seed_ckpt = output / ("checkpoint.pt" if (output / "checkpoint.pt").is_file() else "bootstrap_source.pt")
        shutil.copyfile(seed_ckpt, best_ckpt)
        logging.info("Running baseline paired validation (N=2560 Flat + N=2560 Fine-Rough) on %s ...", seed_ckpt)
        base_eval = run_isolated_validation(output, best_ckpt, args.device)
        if base_eval is None:
            raise RuntimeError("Initial baseline validation failed")
        b_flat = float(base_eval["flat_8s"]["sr_end"])
        b_rough = float(base_eval["rough_15s"]["sr_end"])
        guard = {
            "baseline_flat_sr": b_flat,
            "baseline_rough_sr": b_rough,
            "best_flat_sr": b_flat,
            "best_rough_sr": b_rough,
            "best_score": round(0.65 * b_rough + 0.35 * b_flat, 5),
            "best_iteration": int(base_eval["iteration"]),
            "consecutive_degraded": 0,
            "rollbacks": 0,
        }
        atomic_json(guard_state_path, guard)
        with (output / "hourly_evaluations.jsonl").open("a", buffering=1) as eval_log:
            eval_log.write(json.dumps({
                "phase": "baseline_seed",
                "promoted_best": True,
                "guard": guard,
                **base_eval,
            }, allow_nan=False) + "\n")
        logging.info("Seeded best_checkpoint.pt with baseline: flat=%.2f%%, rough@15s=%.2f%%.",
                     b_flat * 100, b_rough * 100)

    stage_start = time.time()

    def current_interval(now: float) -> float:
        if now - stage_start < args.initial_phase_seconds:
            return args.initial_check_seconds
        return args.steady_check_seconds

    next_check = stage_start + args.initial_check_seconds
    attempt = 0
    process = None
    with (
        (output / "supervisor.jsonl").open("a", buffering=1) as events,
        (output / "health_checks.jsonl").open("a", buffering=1) as health_log,
        (output / "hourly_evaluations.jsonl").open("a", buffering=1) as eval_log,
    ):
        def record(kind: str, **details) -> None:
            event = {"timestamp": time.time(), "kind": kind, **details}
            events.write(json.dumps(event, allow_nan=False) + "\n")
            logging.info("%s", event)

        try:
            while not stopping and not (output / "STOP").exists():
                with (output / "training.log").open("a", buffering=1) as log:
                    started = time.time()
                    process = subprocess.Popen([
                        sys.executable, "-u", "-m", STAGE_MODULE,
                        "--worker", "--output", str(output),
                        "--device", args.device, "--attempt", str(attempt),
                    ], stdout=log, stderr=subprocess.STDOUT, cwd=CODE_ROOT)
                    atomic_json(output / "processes.json", {
                        "supervisor_pid": os.getpid(),
                        "worker_pid": process.pid,
                        "attempt": attempt,
                        "started": started,
                    })
                    record("started", pid=process.pid, attempt=attempt)
                    rollback_triggered = False
                    while not stopping and not (output / "STOP").exists():
                        hb_path = output / "heartbeat.json"
                        heartbeat = json.loads(hb_path.read_text()) if hb_path.exists() else None
                        now = time.time()
                        state = health_state(process.poll(), now, started, heartbeat, args.stall_seconds)
                        if now >= next_check:
                            phase = ("initial_check"
                                     if now - stage_start < args.initial_phase_seconds
                                     else "steady_hourly")
                            report = evaluate_stage_health(output, state, heartbeat)
                            val_res = None
                            promoted = False
                            if (output / "checkpoint.pt").is_file():
                                val_res = run_isolated_validation(output, output / "checkpoint.pt", args.device)
                            if val_res is not None:
                                f_sr = float(val_res["flat_8s"]["sr_end"])
                                r_sr = float(val_res["rough_15s"]["sr_end"])
                                score = round(0.65 * r_sr + 0.35 * f_sr, 5)
                                flat_safe = f_sr >= guard["baseline_flat_sr"] - 0.012
                                if flat_safe and score > guard["best_score"]:
                                    tmp_best = output / "best_checkpoint.pt.tmp"
                                    shutil.copyfile(output / "eval_snapshot.pt", tmp_best)
                                    tmp_best.replace(best_ckpt)
                                    guard["best_flat_sr"] = f_sr
                                    guard["best_rough_sr"] = r_sr
                                    guard["best_score"] = score
                                    guard["best_iteration"] = int(val_res["iteration"])
                                    guard["consecutive_degraded"] = 0
                                    promoted = True
                                elif (f_sr < guard["baseline_flat_sr"] - 0.030
                                      or r_sr < guard["best_rough_sr"] - 0.050):
                                    guard["consecutive_degraded"] = int(guard["consecutive_degraded"]) + 1
                                else:
                                    guard["consecutive_degraded"] = 0
                                atomic_json(guard_state_path, guard)
                                eval_entry = {
                                    "phase": phase,
                                    "promoted_best": promoted,
                                    "score": score,
                                    "guard": copy.deepcopy(guard),
                                    **val_res,
                                }
                                eval_log.write(json.dumps(eval_entry, allow_nan=False) + "\n")
                                record("scheduled_evaluation", phase=phase,
                                       iteration=val_res["iteration"],
                                       flat_sr=f_sr, rough_sr_15s=r_sr,
                                       rough_sr_8s=val_res["rough_15s"]["sr_8s"],
                                       promoted_best=promoted,
                                       consecutive_degraded=guard["consecutive_degraded"])
                            check_entry = {
                                "timestamp": time.time(),
                                "elapsed_seconds": round(time.time() - stage_start, 1),
                                "phase": phase,
                                "pid": process.pid,
                                "validation": None if val_res is None else {
                                    "flat_sr": val_res["flat_8s"]["sr_end"],
                                    "rough_sr_8s": val_res["rough_15s"]["sr_8s"],
                                    "rough_sr_15s": val_res["rough_15s"]["sr_end"],
                                    "promoted_best": promoted,
                                },
                                **report,
                            }
                            health_log.write(json.dumps(check_entry, allow_nan=False) + "\n")
                            record("scheduled_health_check", phase=phase,
                                   healthy=report["healthy"], issues=report["issues"],
                                   iteration=report["iteration"])
                            next_check = time.time() + current_interval(time.time())
                            if int(guard["consecutive_degraded"]) >= 2 and best_ckpt.is_file():
                                record("auto_rollback_to_best",
                                       best_iteration=guard["best_iteration"],
                                       best_flat_sr=guard["best_flat_sr"],
                                       best_rough_sr=guard["best_rough_sr"])
                                stop_worker(process, args.stop_grace_seconds)
                                tmp_restore = output / "checkpoint.pt.tmp"
                                shutil.copyfile(best_ckpt, tmp_restore)
                                tmp_restore.replace(output / "checkpoint.pt")
                                meta_now = json.loads((output / "config.json").read_text())
                                new_max_lr = max(2.0e-5, float(meta_now.get("max_lr", 5.0e-5)) * 0.75)
                                meta_now["max_lr"] = new_max_lr
                                meta_now["escape_loss_coef"] = max(
                                    0.05, float(meta_now.get("escape_loss_coef", 0.35)) * 0.70)
                                atomic_json(output / "config.json", meta_now)
                                guard["consecutive_degraded"] = 0
                                guard["rollbacks"] = int(guard["rollbacks"]) + 1
                                atomic_json(guard_state_path, guard)
                                rollback_triggered = True
                                break
                            # Re-read heartbeat after validation subprocess so stall check isn't tripped by eval runtime
                            started = max(started, time.time() - 60)
                            continue
                        if state != "running":
                            record("anomaly", state=state, exit_code=process.poll(),
                                   pid=process.pid, heartbeat=heartbeat)
                            stop_worker(process, args.stop_grace_seconds)
                            break
                        time.sleep(3)
                    if stopping or (output / "STOP").exists():
                        stop_worker(process, args.stop_grace_seconds)
                        record("stopped", pid=process.pid, exit_code=process.poll())
                        break
                attempt += 1
                delay_s = 5 if rollback_triggered else 30
                record("restarting", attempt=attempt, delay_seconds=delay_s)
                for _ in range(delay_s):
                    if stopping or (output / "STOP").exists():
                        break
                    time.sleep(1)
        finally:
            if process is not None:
                stop_worker(process, args.stop_grace_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/rough_surface_no_timeout"))
    parser.add_argument("--source-checkpoint", type=Path,
                        default=Path("runs/continuous_position_delay20mm/checkpoint.pt"),
                        help="source checkpoint for warm-starting actor/critic/normalizers")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs-per-shape", type=int, default=512)
    parser.add_argument("--shapes", nargs="+", choices=TRAIN_SHAPES, default=list(TRAIN_SHAPES))
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--initial-lr", type=float, default=3.5e-5)
    parser.add_argument("--max-lr", type=float, default=5.0e-5)
    parser.add_argument("--desired-kl", type=float, default=0.010)
    parser.add_argument("--rough-min-amplitude", type=float, default=0.0012,
                        help="minimum amplitude on rough worlds in meters (default 1.2 mm)")
    parser.add_argument("--rough-max-amplitude", type=float, default=0.004,
                        help="maximum peak-to-valley surface roughness in meters (default 4.0 mm)")
    parser.add_argument("--rough-step-jitter", type=float, default=0.30,
                        help="per-brick random height fragmentation fraction")
    parser.add_argument("--rough-stepped-prob", type=float, default=0.50,
                        help="fraction of rough worlds using flat-topped 90-deg stepped micro-bricks")
    parser.add_argument("--rough-low-spawn-prob", type=float, default=0.5,
                        help="fraction of rough-surface resets spawned right above local valley terrain")
    parser.add_argument("--workspace-z-max", type=float, default=0.06,
                        help="upper Z workspace escape ceiling in meters for Stage 2")
    parser.add_argument("--surface-z-free", type=float, default=0.006,
                        help="height-free obstacle-crossing Z band [0, h] above hole plane in meters")
    parser.add_argument("--xy-outer-cost-weight", type=float, default=0.2,
                        help="convex weight in [0, 1] on bounded smooth outer XY radial slope")
    parser.add_argument("--min-action-std", type=float, default=0.06,
                        help="lower bound on policy action exploration std in Stage 2 to avoid KL lock")
    parser.add_argument("--max-action-std", type=float, default=0.65,
                        help="upper bound on policy action exploration std in Stage 2")
    parser.add_argument("--init-action-std", type=float, default=0.40,
                        help="unclamped warm-start exploration std when migrating from narrow std_range")
    parser.add_argument("--episode-seconds", type=float, default=30.0,
                        help="long-horizon anti-zombie episode budget in seconds for rough-surface training")
    parser.add_argument("--enable-timeout", action=argparse.BooleanOptionalAction, default=True,
                        help="recycle deadlocked rough-surface episodes after --episode-seconds")
    parser.add_argument("--timeout-penalty", type=float, default=60.0,
                        help="terminal penalty when a rough-surface episode hits the anti-zombie deadline")
    parser.add_argument("--grasp-position-error", type=float, default=0.0015,
                        help="per-axis Gaussian std of lateral XY TCP/grasp offset in meters")
    parser.add_argument("--grasp-z-error", type=float, default=0.005,
                        help="Gaussian std of longitudinal Z TCP/grasp offset in meters")
    parser.add_argument("--hole-depth", type=float, default=0.028)
    parser.add_argument("--target-depth-min", type=float, default=0.003)
    parser.add_argument("--target-depth-max", type=float, default=0.025)
    parser.add_argument("--rotation-bias-deg", type=float, default=1.5,
                        help="per-axis uniform half range of constant orientation bias in degrees")
    parser.add_argument("--stagnation-cost-per-second", type=float, default=2.5,
                        help="running penalty per second when pre-goal smoothed tip speed stagnates")
    parser.add_argument("--escape-loss-coef", type=float, default=0.35,
                        help="annealed Rao-Blackwellized pathwise lift bootstrap weight on wedged states")
    parser.add_argument("--escape-lift-target", type=float, default=5.5,
                        help="target upward Z action (in mm units) when wedged below surface clearance")
    parser.add_argument("--stagnation-window-seconds", type=float, default=0.7,
                        help="EMA window in seconds for net tip displacement stagnation detection")
    parser.add_argument("--stagnation-speed-threshold", type=float, default=0.0025,
                        help="net displacement speed threshold in m/s below which stagnation penalty applies")
    parser.add_argument("--rough-wavelength-min", type=float, default=0.005,
                        help="minimum spatial wavelength in meters (default 5 mm)")
    parser.add_argument("--rough-wavelength-max", type=float, default=0.028,
                        help="maximum spatial wavelength in meters (default 28 mm)")
    parser.add_argument("--rough-max-slope-deg", type=float, default=16.0)
    parser.add_argument("--rough-flat-probability", type=float, default=0.25)
    parser.add_argument("--rough-num-waves", type=int, default=5)
    parser.add_argument("--physics-cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--observation-cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--initial-check-seconds", type=float, default=900.0,
                        help="health & eval interval during initial phase (default 900s = 15 min)")
    parser.add_argument("--initial-phase-seconds", type=float, default=1800.0,
                        help="duration of initial check phase before hourly cadence (default 1800s)")
    parser.add_argument("--steady-check-seconds", type=float, default=3600.0,
                        help="hourly supervision & dual-benchmark evaluation cadence (default 3600s = 1 hour)")
    parser.add_argument("--stall-seconds", type=float, default=900.0)
    parser.add_argument("--stop-grace-seconds", type=float, default=180.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--attempt", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--validate-checkpoint", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--validate-report", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.validate_checkpoint is not None:
        assert args.validate_report is not None
        validate_checkpoint(
            args.output.resolve(), args.validate_checkpoint.resolve(),
            args.device, args.validate_report.resolve())
    elif args.worker:
        rough_worker(args.output.resolve(), args.device, args.attempt)
    else:
        supervise_rough_stage(args)


if __name__ == "__main__":
    main()
