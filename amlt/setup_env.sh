#!/usr/bin/env bash
# 云端节点建与本地 mj 环境同版本的 Python 3.11 环境；用 CUDA 12 版 torch 与 warp（PyPI 默认 warp 为 CUDA 13）
set -euo pipefail

VENV=${1:-/scratch/insert-venv}
WARP_WHEEL=https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl

# 组镜像有 gcc 但缺 libc 头文件，Triton 编译 driver.c 失败（torch.compile 的 minGRU 在首次更新时崩溃）
if ! echo '#include <stdlib.h>' | gcc -E -x c - > /dev/null 2>&1; then
    SUDO=$([[ $(id -u) == 0 ]] || echo sudo)
    $SUDO apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libc6-dev
fi

PYTHON=$(command -v python || command -v python3)
PIP_BREAK_SYSTEM_PACKAGES=1 "$PYTHON" -m pip install --quiet uv
"$PYTHON" -m uv --version
uv() { "$PYTHON" -m uv "$@"; }
uv venv --python 3.11 "$VENV"
uv pip install --python "$VENV/bin/python" torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
# torch==2.14.1 已由 +cu126 本地版本满足，此处只为防止依赖解析换成 PyPI 默认构建
# 新版 mjviser 依赖 mujoco-core 4.x，会覆盖 mujoco 包文件导致 libmujoco 加载失败，固定为本地版本
uv pip install --python "$VENV/bin/python" "warp-lang @ $WARP_WHEEL" torch==2.14.1 \
    mujoco==3.11.0 mujoco-warp==3.11.0 mjlab==1.6.0 rsl-rl-lib==5.4.2 tensordict==0.14.3 \
    mjviser==0.0.14 \
    numpy==2.4.6 trimesh==5.1.1 tensorboard==2.21.0

"$VENV/bin/python" - <<'EOF'
import torch
import warp as wp

assert torch.version.cuda.startswith("12."), torch.version.cuda
count = torch.cuda.device_count()
names = {torch.cuda.get_device_name(i) for i in range(count)}
print(f"torch {torch.__version__}, {count} GPUs: {names}")
wp.init()
assert wp.get_cuda_device_count() == count
import mjlab, mujoco_warp, rsl_rl  # noqa: E401,F401
# 环境就绪前先走一遍 Triton 编译，避免训练在首次更新时反复崩溃重启
assert torch.compile(lambda x: x.sin() + 1)(torch.zeros(8, device="cuda")).sum().item() == 8
print("triton compile ok")
EOF
