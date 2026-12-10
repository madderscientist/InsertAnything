"""多卡搜索训练吞吐基准：扫描每卡每形状环境数与 minibatch 数，测每轮耗时、GPU 利用率与显存峰值

每个组合用 train_search 生成配置，再用真实分布式 PPO 跑若干轮，丢弃前几轮（编译、图捕获、自动调优）后取平均

用法（仓库根目录，-- 之后的参数原样传给 train_search）:
    python -m search_prior.benchmark_throughput --output /scratch/bench --report $AMLT_OUTPUT_DIR/bench \\
        -- --spatial-memory --episode-seconds 8
"""

import argparse
from importlib import metadata as package_metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

OOM_PATTERN = re.compile(r"out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY|Failed to allocate", re.I)
RUN_CODE = ("import sys; from pathlib import Path; from insertion.training.distributed import run_distributed; "
            "run_distributed(Path(sys.argv[1]), 'cuda:0', iterations=int(sys.argv[2]))")


class GpuSampler:
    """后台按固定间隔读取 nvidia-smi，记录每卡利用率与显存"""

    def __init__(self, interval_ms: int = 500):
        self.samples: list[tuple[float, int, float, float]] = []
        self.process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits", f"--loop-ms={interval_ms}"],
            stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            fields = [field.strip() for field in line.split(",")]
            try:
                self.samples.append((time.time(), int(fields[0]), float(fields[1]), float(fields[2])))
            except (ValueError, IndexError):
                continue

    def stop(self) -> None:
        self.process.terminate()
        self.process.wait()
        self.thread.join(timeout=5)

    def summary(self, start: float | None, end: float | None) -> dict:
        peak: dict[int, float] = {}
        utilization: dict[int, list[float]] = {}
        for timestamp, index, util, memory in self.samples:
            peak[index] = max(peak.get(index, 0.), memory)
            if start is not None and end is not None and start <= timestamp <= end:
                utilization.setdefault(index, []).append(util)
        means = {index: sum(values)/len(values) for index, values in utilization.items() if values}
        return {
            "peak_memory_mib": max(peak.values(), default=None),
            "peak_memory_mib_per_gpu": [peak[i] for i in sorted(peak)],
            "gpu_util_mean": sum(means.values())/len(means) if means else None,
            "gpu_util_per_gpu": [round(means[i], 1) for i in sorted(means)],
        }


def system_info() -> dict:
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                           "--format=csv,noheader"], capture_output=True, text=True, check=True)
    versions = {}
    for name in ("torch", "warp-lang", "mujoco", "mujoco-warp", "mjlab", "rsl-rl-lib"):
        try:
            versions[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            versions[name] = None
    return {"gpus": gpus.stdout.strip().splitlines(), "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0], "packages": versions}


def read_scalars(run: Path) -> dict[str, list[tuple[int, float, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    tags = set(events.Tags()["scalars"])
    return {tag: [(e.step, e.wall_time, e.value) for e in events.Scalars(tag)]
            for tag in ("Perf/collection_time", "Perf/learning_time", "Perf/complete_iteration_time")
            if tag in tags}


def stop_run(process: subprocess.Popen, grace_seconds: float) -> None:
    if process.poll() is not None:
        return
    # 协调进程收到 SIGTERM 会让各卡保存后退出；超时再整组杀掉，避免残留 rank 占卡
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def benchmark(run: Path, iterations: int, warmup: int, timeout: float) -> dict:
    config = json.loads((run / "config.json").read_text())
    gpus = len(config["simulation_devices"])
    counts = config["environment"]["shape_env_counts"] or (
        [config["environment"]["envs_per_shape"]]*len(config["environment"]["shapes"]))
    total_envs = sum(counts)
    steps = config["runner"]["num_steps_per_env"]
    mini_batches = config["runner"]["algorithm"]["num_mini_batches"]
    result = {
        "gpus": gpus, "envs_per_gpu_shape": counts[0]//gpus, "envs_per_gpu": total_envs//gpus,
        "total_envs": total_envs, "steps_per_env": steps, "mini_batches": mini_batches,
        "minibatch_envs_per_gpu": total_envs//gpus//mini_batches,
        "learning_epochs": config["runner"]["algorithm"]["num_learning_epochs"],
    }
    sampler = GpuSampler()
    started = time.time()
    with (run / "training.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-u", "-c", RUN_CODE, str(run), str(iterations)],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            process.wait(timeout=timeout)
            status = None
        except subprocess.TimeoutExpired:
            stop_run(process, 180)
            status = "timeout"
    sampler.stop()
    result["wall_seconds"] = time.time()-started
    text = (run / "training.log").read_text(errors="replace")
    result["allocator_retries"] = text.count("memory allocation failed")
    if status is None:
        status = "ok" if process.returncode == 0 else ("oom" if OOM_PATTERN.search(text) else "failed")
    result["status"] = status
    result["exit_code"] = process.returncode
    scalars = read_scalars(run) if any(run.glob("events.out.tfevents.*")) else {}
    measured = {tag: [(step, wall, value) for step, wall, value in values if step >= warmup]
                for tag, values in scalars.items()}
    complete = scalars.get("Perf/complete_iteration_time", [])
    window = None
    if status == "ok" and len(measured.get("Perf/complete_iteration_time", [])) > 0:
        for name, tag in (("collection_seconds", "Perf/collection_time"),
                          ("learning_seconds", "Perf/learning_time"),
                          ("iteration_seconds", "Perf/complete_iteration_time")):
            values = [value for _, _, value in measured[tag]]
            result[name] = sum(values)/len(values)
        result["measured_iterations"] = len(measured["Perf/complete_iteration_time"])
        result["transitions_per_second"] = total_envs*steps/result["iteration_seconds"]
        result["collection_transitions_per_second"] = total_envs*steps/result["collection_seconds"]
        start = next(wall for step, wall, _ in complete if step == warmup-1) if warmup > 0 else started
        window = (start, complete[-1][1])
    elif status == "ok":
        result["status"] = "no_metrics"
    result.update(sampler.summary(*(window or (None, None))))
    if result["status"] not in ("ok",):
        result["log_tail"] = text.splitlines()[-40:]
    return result


def prepare(run: Path, gpus: int, envs_per_gpu_shape: int, mini_batches: int, train_args: list[str]) -> bool:
    command = [sys.executable, "-m", "search_prior.train_search", *train_args, "--prepare-only",
               "--gpus", str(gpus), "--envs-per-shape", str(envs_per_gpu_shape*gpus),
               "--mini-batches", str(mini_batches), "--output", str(run)]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode:
        print(completed.stderr[-2000:], flush=True)
    return completed.returncode == 0


def write_summary(report: Path, results: list[dict]) -> None:
    ranked = sorted((r for r in results if r["status"] == "ok"),
                    key=lambda r: r["transitions_per_second"], reverse=True)
    lines = ["envs/gpu/shape envs/gpu  mb  mb_envs/gpu  collect_s  learn_s  iter_s  "
             "trans/s(M)  util%  peak_GiB  retries"]
    for r in ranked:
        lines.append(
            f"{r['envs_per_gpu_shape']:>14} {r['envs_per_gpu']:>8} {r['mini_batches']:>3} "
            f"{r['minibatch_envs_per_gpu']:>12} {r['collection_seconds']:>10.2f} {r['learning_seconds']:>8.2f} "
            f"{r['iteration_seconds']:>7.2f} {r['transitions_per_second']/1e6:>11.3f} "
            f"{(r['gpu_util_mean'] or 0):>6.1f} {(r['peak_memory_mib'] or 0)/1024:>9.1f} {r['allocator_retries']:>8}")
    for r in results:
        if r["status"] != "ok":
            lines.append(f"{r['name']}: {r['status']}")
    table = "\n".join(lines)
    (report / "summary.txt").write_text(table + "\n")
    print(table, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="node-local working directory for runs")
    parser.add_argument("--report", type=Path, help="persistent directory for results and logs (default: --output)")
    parser.add_argument("--gpus", type=int, help="default: all visible GPUs")
    parser.add_argument("--envs-per-gpu-shape", type=int, nargs="+", default=[1024, 2048, 3072, 4096, 6144, 8192])
    parser.add_argument("--mini-batches", type=int, nargs="+", default=[32, 16, 8, 4])
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2, help="leading iterations excluded from timing")
    parser.add_argument("--timeout", type=float, default=3600., help="seconds per configuration")
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="arguments after -- go to train_search")
    args = parser.parse_args()
    train_args = args.train_args[1:] if args.train_args[:1] == ["--"] else args.train_args
    if args.iterations <= args.warmup:
        parser.error("iterations must exceed warmup")
    gpus = args.gpus or len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                                           check=True).stdout.strip().splitlines())
    report = args.report or args.output
    args.output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    (report / "system.json").write_text(json.dumps(
        {**system_info(), "argv": sys.argv, "train_args": train_args}, indent=2) + "\n")
    results_path = report / "results.jsonl"
    results = ([json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
               if results_path.exists() else [])
    done = {r["name"] for r in results}
    for envs in sorted(args.envs_per_gpu_shape):
        # minibatch 由小到大：小的 OOM 时同环境数下更大的必然 OOM
        for position, mini_batches in enumerate(sorted(args.mini_batches, reverse=True)):
            name = f"e{envs}_mb{mini_batches}"
            if name in done:
                continue
            run, target = args.output / name, report / name
            if run.exists():
                shutil.rmtree(run)
            print(f"=== {name}: {envs} envs/gpu/shape x {gpus} GPUs, {mini_batches} mini-batches", flush=True)
            if not prepare(run, gpus, envs, mini_batches, train_args):
                result = {"name": name, "status": "invalid_layout"}
            else:
                result = {"name": name, **benchmark(run, args.iterations, args.warmup, args.timeout)}
                target.mkdir(exist_ok=True)
                for file in ("config.json", "training.log"):
                    shutil.copyfile(run / file, target / file)
                for checkpoint in run.rglob("*.pt"):
                    checkpoint.unlink()
            results.append(result)
            with results_path.open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            print(json.dumps({k: v for k, v in result.items() if k != "log_tail"}), flush=True)
            write_summary(report, results)
            if result["status"] == "failed":
                print("\n".join(result.get("log_tail", [])), flush=True)
                raise SystemExit(f"{name} failed with a non-OOM error; see {target / 'training.log'}")
            if result["status"] in ("oom", "timeout"):
                if position == 0:
                    print("Smallest minibatch already fails; larger environment counts skipped.", flush=True)
                    return
                break


if __name__ == "__main__":
    main()
