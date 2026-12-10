# 云端训练（Amulet，palisades33 单节点 8×A100-40G）

## 文件

| 文件 | 作用 |
|---|---|
| `train_a100.yaml` | 正式训练作业（推荐配置） |
| `bench_a100.yaml` | 吞吐基准作业，扫描每卡环境数 × minibatch 数 |
| `setup_env.sh` | 在节点上用 uv 从头建 Python 3.11 环境，版本与本地 mj 环境一致 |
| `run_train.sh` | 训练包装：本地盘运行、定时同步、重启续训、到时停止 |
| `piper_a100.yaml` + `run_search.sh` | 单节点 4 组 × 2 卡并行 `train_search`，各组 CLI 参数不同（`<名>:<参数逗号分隔>`，公共参数放 `SEARCH_ARGS`）；同步到 `$AMLT_OUTPUT_DIR/<名>`，重启续训、到时停止，作业日志每 10 分钟打印各组难度 |
| `../search_prior/benchmark_throughput.py` | 基准脚本，本地多卡也可直接运行 |
| `../.amltignore` | 代码上传排除项 |

## 准备

```bash
az login
# 登录后默认订阅可能变化，amlt 会误报缺 Storage Table Data 角色
az account set -s b069070b-b0db-4af5-9d76-0f329c377f9e
```

`.amltconfig` 不入库，复用 CogACT 的项目 `unitree_upper`（存储 eaidatashare/amulet，镜像仓库 projects）：从 `~/vla/CogACT/.amltconfig` 复制到仓库根目录，并把 `local_path` 与 `default_output_dir` 改为本仓库路径。amlt 命令一律在仓库根目录用 `micromamba run -n amlt` 运行。

各 `*_a100.yaml` 已按 MSR 作业元数据要求填写 `code.git_repo`（`https://github.com/madderscientist/InsertAnything`，从无 `.git` 的临时目录提交时也能识别）和 `tags`（`msr-project:insertanything`、`msr-job-type:training`）。

## 提交训练

代码按 git 提交上传，须从**独立 worktree**（固定提交）提交，不要在运行中实验所用的目录里改代码。实验专属参数（如 `--spatial-memory`、`--episode-seconds`）追加到 `train_a100.yaml` 中 `run_train.sh` 调用的末尾；第一个参数是训练小时数。

```bash
micromamba run -n amlt amlt run amlt/train_a100.yaml <实验名> -y -d "<说明>" < /dev/null
micromamba run -n amlt amlt status <实验名>          # PORTAL URL 列为网页链接
micromamba run -n amlt amlt logs view -n 50 <实验名> :train_search_a100x8
micromamba run -n amlt amlt results download <实验名> :train_search_a100x8   # 运行目录在 run/
```

- 运行目录在节点本地 `/scratch/run`，每 10 分钟同步到 `$AMLT_OUTPUT_DIR/run`；作业被平台重启时从同步副本续训
- 到设定时长后写入 `STOP`，监督器保存检查点后停止，最后再同步一次；提前结束用 `amlt cancel <实验名> -y`（会丢失最近 10 分钟内的进度）
- 作业启动约 5 分钟（安装环境）；首次编译 warp 内核约 2 分钟
- 网页上 jupyterlab/grafana 启动失败的警告可忽略（环境中没有 ipykernel）

## 在线 SSH 热改（免重交作业）

Singularity 作业运行中默认支持直接 SSH 登录 `node-0`（无需重交、无需重新排队或重建 venv，单次连接约 0.4 s）：

- **关键路径**：代码目录 `/scratch/amlt_code`，训练运行目录 `/scratch/run`（`run_search.sh` 多组作业为 `/scratch/search/<名>`），Python 解释器 `/scratch/insert-venv/bin/python`。
- **非交互连接选项**（脚本/agent 自动化务必加上，否则首次连接会卡在 host key 确认提示）：

```bash
micromamba run -n amlt amlt ssh <实验名> :train_search_a100x8 \
  -o "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null" \
  -c "tail -n 30 /scratch/run/training.log"
```

- **热更新代码 / 奖励权重 / 检查点（如调 `log_std`）的标准步骤**：
  1. **原子覆盖代码与配置**：把修改后的 `.py` 文件原子写入 `/scratch/amlt_code/...`，把需要调整的环境/奖励字段原子写回 `/scratch/run/config.json`（先写 `.tmp` 再 `os.replace`）。
     - 若通过 `-c` 一次推送多个文件，注意 shell 参数长度限制（`ARG_MAX`），可用 `zlib + base64` 压缩后通过 `/scratch/insert-venv/bin/python -c "..."` 在远端解压写入。
  2. **只重启 worker，不动 supervisor**：读取 `/scratch/run/processes.json` 里的 `worker_pid`，**仅向 `worker_pid` 发送 `SIGTERM`**（不要杀 `supervisor_pid`，也**不要**创建 `/scratch/run/STOP`，否则作业会整体退出）。
  3. **等待本轮优雅退出**：worker 收到 `SIGTERM` 后会跑完当前迭代、原子保存 `checkpoint.pt` 再退出（通常 30–60 s），轮询 `/proc/<worker_pid>` 直到进程消失。
  4. **在 30 s 重启窗口内改检查点（可选）**：`supervisor.py` 在 worker 退出后会等待 **30 s** 再自动拉起新 worker（`attempt += 1`）。如需修改 `checkpoint.pt`（例如放大 `actor_state_dict["distribution.log_std"]` 并清零其在 `optimizer_state_dict["state"]` 中的 Adam 动量），在 worker 退出后立刻原子改写 `/scratch/run/checkpoint.pt` 即可。
  5. **验收**：约 1 分钟后检查 `/scratch/run/processes.json` 中 `worker_pid` / `attempt` 递增，并通过 `amlt ssh ... -c "tail -n 40 /scratch/run/training.log"` 确认新迭代已生效（且 `run_train.sh` 会继续每 10 分钟同步到 `$AMLT_OUTPUT_DIR/run`）。
  6. **注意事项**：在线热改只作用于当前作业的 `/scratch/amlt_code`，若后续平台发生整机抢占重建，重启会恢复提交时的代码包；改动确认有效后仍应同步回本地仓库与暂存目录。

## 推荐配置及依据

每卡每形状 3072 环境（`--envs-per-shape 24576`，每卡 18432）、16 个 minibatch。

2026-11-30 基准（实验 `insert-bench-a100-20261130f`，`--spatial-memory --episode-seconds 8`，128 步，4 个 epoch，从零训练 6 轮取后 4 轮平均）。吞吐为全部 8 卡每秒 transition 数：

| 每卡环境数（每形状） | minibatch 数 | 每卡 minibatch 环境数 | 采样 s | 更新 s | 每轮 s | 吞吐 M/s | 显存峰值 GiB |
|---|---|---|---|---|---|---|---|
| 6144（1024） | 32 / 16 / 8 / 4 | 192–1536 | 16.5–17.3 | 5.7–8.1 | 23.3–25.7 | 0.24–0.27 | 14.4–24.1 |
| 12288（2048） | 32 | 384 | 17.9 | 11.5 | 30.4 | 0.41 | 24.0 |
| 12288（2048） | 16 | 768 | 17.5 | 10.4 | 29.3 | 0.43 | 26.6 |
| 12288（2048） | 8 | 1536 | 17.6 | 10.3 | 29.8 | 0.42 | 30.7 |
| 12288（2048） | 4 | 3072 | 17.7 | 12.0 | 33.0 | 0.38 | 38.9 |
| 18432（3072） | 32 | 576 | 19.2 | 15.3 | 36.1 | 0.52 | 33.5 |
| **18432（3072）** | **16** | **1152** | **19.0** | **14.8** | **35.9** | **0.53** | **37.5** |
| 18432（3072） | 8 | 2304 | 19.3 | 16.1 | 37.9 | 0.50 | 39.5 |
| 18432（3072） | 4 | 4608 | — | — | — | OOM | — |
| 24576（4096） | 32 / 16 | 768 / 1536 | 21.6 / 22.1 | 21.8 / 20.4 | 45.0 / 45.2 | 0.56 | 39.5（顶满） |
| 24576（4096） | 8 | 3072 | — | — | — | 显存满后 SIGABRT | 40.4 |

- 采样受内核启动/延迟限制：环境数 ×4 采样只慢 1.3 倍，GPU 利用率始终约 75%，环境数应尽量大
- 更新时间与数据量成正比（6→21 s），与 minibatch 数基本无关；大环境数下更新占每轮一半
- 4 个 minibatch 显存大且更慢；16 个最好
- 推荐档吞吐为 24576 档的 94%，留 2.5 GiB 余量（自适应采样会在形状间重分环境）；24576 档已顶满 40 GiB 不用
- 对比本地双 4090（每卡 12288、16 个 minibatch，0.155 M/s）：A100 单卡约为 4090 的 0.7 倍，8 卡推荐配置约 3.4 倍
- 推荐配置每步梯度的数据量是本地的 6 倍（全局 9216 vs 1536 条 128 步序列），每轮梯度步数不变；需按墙钟时间对比学习曲线，可加 48 个 minibatch 对照（更新耗时几乎不变，梯度步数 ×3）
- `benchmark_throughput.py` 把显存满后的 SIGABRT 判为非 OOM 错误并中止扫描，读结果时注意

## 镜像

- 镜像只作外壳，Python 环境由 `setup_env.sh` 自建（torch 2.14.1+cu126 自带 CUDA 运行库，与镜像 CUDA 版本无关），换镜像无需改代码
- 官方 ACPT 镜像不再维护且有问题，已禁用（含 `mcr.microsoft.com/aifx/acpt/*`），用旧镜像会收到警告
- 只用组自维护镜像，两者仅 CUDA 版本不同，`latest` 可能每天指向新构建：`eaiacr.azurecr.io/sig/ubuntu2204-cu126-py312-torch214x:latest`（各 yaml 默认，与 setup_env 的 cu126 torch / cu12 warp 一致）、`eaiacr.azurecr.io/sig/ubuntu2204-cu132-py312-torch215x:latest`
- 2026-12-04 两个组镜像的 `amlt scan-image` 均报 6 个 Critical FedRAMP P0 漏洞（wget、libncurses6、libzstd1、libbpf0、dbus、libpython3.10-minimal，无修复），默认 `amlt run` 会拦截；组里确认可跳过，提交时只对该命令加 `FEDRAMP_SCANNER_SCAN_MODE=None`（如 `FEDRAMP_SCANNER_SCAN_MODE=None micromamba run -n amlt amlt run ...`）
- 不可用：`amlt-sing/acpt-torch*`（Brotli 红旗名单）、`msrcommonacr.azurecr.io`（工作区身份无拉取权限）

## 已知坑

- 镜像预设 EGL 但没有 libEGL：作业环境设 `MUJOCO_GL=disable`
- mjlab 依赖的 mjviser 无上限，新版会拉入 mujoco-core 4.x 覆盖 mujoco 包（插件加载报找不到 `libmujoco.so.3.11.0`）：`setup_env.sh` 固定 `mjviser==0.0.14`
- PyPI 默认 warp 为 CUDA 13 版本：`setup_env.sh` 从 GitHub release 装 `+cu12` wheel
- amlt 会把 `~/.netrc` 中的 WANDB_API_KEY 明文写入提交元数据；需要 wandb 时改用 Key Vault secrets
- 作业失败但没有日志时，查运行历史中的错误（az ml 扩展不可用）：

```bash
az rest --method get --resource https://ml.azure.com --url \
  "https://westus2.api.azureml.ms/history/v1.0/subscriptions/b069070b-b0db-4af5-9d76-0f329c377f9e/resourceGroups/eaiws/providers/Microsoft.MachineLearningServices/workspaces/eaiws/runs/<job_id>"
```
