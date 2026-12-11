"""守护进程：拉起训练子进程，健康检查、异常重启、在线调整环境布局"""

from dataclasses import asdict, replace
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from ..config import InsertionCfg
from ..contract import contract
from ..curriculum import adaptive_environment_counts
from .checkpoint import atomic_json, load_recovery_checkpoint
from .layout import validate_training_layout

WORKER_MODULE = "insertion.training.worker"
# 子进程在本代码副本的根目录启动，保证 -m 导入的是同一份代码
CODE_ROOT = Path(__file__).resolve().parents[2]


def health_state(exit_code: int | None, now: float, started: float,
                 heartbeat: dict | None, stall_seconds: float) -> str:
    if exit_code is not None:
        return "exited"
    last_progress = started if heartbeat is None else max(started, heartbeat["timestamp"])
    return "stalled" if now - last_progress > stall_seconds else "running"


def registered_worker_pid(output: Path) -> int:
    pid = json.loads((output / "processes.json").read_text())["worker_pid"]
    command = Path(f"/proc/{pid}/cmdline")
    if not command.exists():
        raise ProcessLookupError(f"registered worker PID {pid} is no longer running; retry after recovery")
    arguments = command.read_bytes().decode().split("\0")
    # 旧代码以 train.py --worker 启动子进程
    if not {"--worker", WORKER_MODULE} & set(arguments) or str(output) not in arguments:
        raise RuntimeError("registered PID is not this run's training worker; refusing to signal it")
    return pid


def resize_training(output: Path, envs_per_shape: int) -> None:
    output = output.resolve()
    metadata = json.loads((output / "config.json").read_text())
    cfg = replace(InsertionCfg.from_checkpoint(metadata["environment"]),
                  envs_per_shape=envs_per_shape, shape_env_counts=())
    validate_training_layout({**metadata, "environment": asdict(cfg)}, "cuda:0")
    pid = registered_worker_pid(output)
    timestamp = time.time_ns()
    atomic_json(output / f"config_before_resize_{timestamp}.json", metadata)
    atomic_json(output / f"resize_{timestamp}.json", {
        "timestamp": time.time(), "worker_pid": pid,
        "from_envs_per_shape": metadata["environment"]["envs_per_shape"],
        "to_envs_per_shape": envs_per_shape,
        "retained": ["actor", "critic", "normalization", "optimizer", "curriculum"],
    })
    metadata.update(environment=asdict(cfg), contract=contract(cfg, metadata.get("runner")))
    metadata.pop("adaptive_sampling_state", None)
    atomic_json(output / "config.json", metadata)
    logging.warning("Resize prepared; requesting a graceful handoff from worker PID %d.", pid)
    os.kill(pid, signal.SIGTERM)


def adapt_training_layout(output: Path, iteration: int) -> bool:
    metadata = json.loads((output / "config.json").read_text())
    cfg = InsertionCfg.from_checkpoint(metadata["environment"])
    if not cfg.adaptive_sampling:
        return False
    state = metadata.get("adaptive_sampling_state") or {}
    if iteration - state.get("iteration", -30) < 30:
        return False
    saved = load_recovery_checkpoint(output, "cpu")
    curriculum = saved["infos"]["noise_curriculum_state"]
    level = curriculum.get("level")
    windows = curriculum["windows"]
    if state.get("level") != level or any(len(windows[s]) < 1000 for s in cfg.shapes):
        metadata["adaptive_sampling_state"] = {
            **(state if state.get("level") == level else {}),
            "level": level, "iteration": iteration,
        }
        atomic_json(output / "config.json", metadata)
        return False
    failures = [1-sum(windows[s])/len(windows[s]) for s in cfg.shapes]
    previous = state.get("failures", failures)
    if len(previous) != len(failures):
        previous = failures
    smoothed = [0.8*a+0.2*b for a, b in zip(previous, failures, strict=True)]
    unit = len(metadata.get("simulation_devices", ["cuda:0"]))
    counts = adaptive_environment_counts(cfg.environment_counts, smoothed, unit)
    state = {"level": level, "iteration": iteration, "failures": smoothed}
    metadata["adaptive_sampling_state"] = state
    # 重启会丢弃未完成的 ADR 回合队列，小幅调整不值得
    if all(abs(n - old) < 0.1 * old for n, old in zip(counts, cfg.environment_counts, strict=True)):
        atomic_json(output / "config.json", metadata)
        return False
    updated = replace(cfg, shape_env_counts=counts)
    metadata.update(environment=asdict(updated), contract=contract(updated, metadata.get("runner")))
    atomic_json(output / f"sampling_{iteration}.json", {
        **state, "shapes": cfg.shapes, "from": cfg.environment_counts, "to": counts,
    })
    pid = registered_worker_pid(output)
    atomic_json(output / "config.json", metadata)
    logging.warning("Adaptive sampling handoff: %s -> %s; retaining total %d.",
                    cfg.environment_counts, counts, sum(counts))
    os.kill(pid, signal.SIGTERM)
    return True


def stop_worker(process: subprocess.Popen, grace_seconds: float) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            logging.error("Worker PID %d exceeded stop grace; killing this child only.", process.pid)
            process.kill()
            process.wait()


def supervise(output: Path, device: str, check_seconds: float = 300., stall_seconds: float = 900.,
              stop_grace_seconds: float = 180.) -> None:
    """守护已创建的运行目录：子进程异常或停滞时从检查点重启，直到 STOP 文件或停止信号"""
    output = output.resolve()
    if not (output / "config.json").is_file():
        raise FileNotFoundError("supervision requires an existing run config.json")
    validate_training_layout(json.loads((output / "config.json").read_text()), device)
    if (output / "STOP").exists():
        raise RuntimeError("STOP exists; remove this run's STOP file before explicitly resuming")
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        del frame
        stopping = True
        logging.info("Supervisor received stop signal %d.", signum)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    start = time.time()
    next_check = start + check_seconds
    attempt = 0
    process = None
    with (output / "supervisor.jsonl").open("a", buffering=1) as events:
        def record(kind: str, **details) -> None:
            event = {"timestamp": time.time(), "kind": kind, **details}
            events.write(json.dumps(event, allow_nan=False) + "\n")
            logging.info("%s", event)

        try:
            while not stopping and not (output / "STOP").exists():
                with (output / "training.log").open("a", buffering=1) as log:
                    started = time.time()
                    process = subprocess.Popen([
                        sys.executable, "-u", "-m", WORKER_MODULE,
                        "--output", str(output), "--device", device, "--attempt", str(attempt),
                    ], stdout=log, stderr=subprocess.STDOUT, cwd=CODE_ROOT)
                    atomic_json(output / "processes.json", {
                        "supervisor_pid": os.getpid(), "worker_pid": process.pid,
                        "attempt": attempt, "started": started,
                    })
                    record("started", pid=process.pid, attempt=attempt)
                    handoff = False
                    while not stopping and not (output / "STOP").exists():
                        heartbeat_path = output / "heartbeat.json"
                        heartbeat = (json.loads(heartbeat_path.read_text())
                                     if heartbeat_path.exists() else None)
                        now = time.time()
                        state = health_state(process.poll(), now, started, heartbeat, stall_seconds)
                        if now >= next_check:
                            record("scheduled_check", state=state, pid=process.pid,
                                   elapsed_seconds=now-start, heartbeat=heartbeat)
                            next_check += check_seconds
                        if state != "running":
                            record("layout_handoff" if handoff else "anomaly",
                                   state=state, exit_code=process.poll(),
                                   pid=process.pid, heartbeat=heartbeat)
                            stop_worker(process, stop_grace_seconds)
                            break
                        if (not handoff and heartbeat is not None
                                and heartbeat["timestamp"] >= started):
                            handoff = adapt_training_layout(output, heartbeat["iteration"])
                        time.sleep(3)
                    if stopping or (output / "STOP").exists():
                        stop_worker(process, stop_grace_seconds)
                        record("stopped", pid=process.pid, exit_code=process.poll())
                        break
                attempt += 1
                delay = 0 if handoff else 30
                record("restarting", attempt=attempt, delay_seconds=delay,
                       checkpoint_exists=(output / "checkpoint.pt").exists())
                for _ in range(delay):
                    if stopping or (output / "STOP").exists():
                        break
                    time.sleep(1)
        finally:
            if process is not None:
                stop_worker(process, stop_grace_seconds)
