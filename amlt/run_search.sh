#!/usr/bin/env bash
# 单节点并行多组 train_search：每组 2 卡，各自 CLI 参数；运行目录在本地盘，每 10 分钟同步到 $AMLT_OUTPUT_DIR/<名>（含 train.out）
# 作业重启时从同步副本续训；到时写 STOP 优雅停止；作业日志每 10 分钟打印各组难度与成功率
# 用法: bash amlt/run_search.sh <小时数> <名>:<train_search 参数，逗号分隔> ...
#   例: ik:--piper-controller,joint,--target-anchor,target cart:--target-anchor,target
# 公共参数（如 --actuator piper_x）写在 SEARCH_ARGS 环境变量里，追加在各组参数之前
set -euo pipefail

HOURS=$1
shift
read -ra COMMON <<< "${SEARCH_ARGS:-}"

sync_back() {
    if command -v rsync > /dev/null; then rsync -a "$1/" "$2/"; else cp -a "$1/." "$2/"; fi
}

run_one() {
    local gpus=$1 name=$2 extra=$3 args status=0
    local local_dir=/scratch/search/$name remote=$AMLT_OUTPUT_DIR/$name
    IFS=, read -ra args <<< "$extra"
    mkdir -p /scratch/search "$remote"
    # train_search 只在运行目录不存在时生成配置，故仅在已有同步副本时预建目录
    if [[ -f $remote/config.json ]]; then
        mkdir -p "$local_dir" && cp -a "$remote/." "$local_dir/" || return 1
        rm -f "$local_dir/STOP"
        echo "$name resuming from $remote"
    fi
    (while sleep 600; do
        [[ -d $local_dir ]] && sync_back "$local_dir" "$remote" || true
        cp "$local_dir.out" "$remote/train.out" 2> /dev/null || true
     done) &
    local sync_pid=$!
    (sleep "${HOURS}h"; touch "$local_dir/STOP") &
    local timer_pid=$!
    CUDA_VISIBLE_DEVICES=$gpus WARP_CACHE_PATH=/scratch/warp-cache-$name \
        python -u -m search_prior.train_search "${COMMON[@]}" "${args[@]}" --gpus 2 --output "$local_dir" \
        >> "$local_dir.out" 2>&1 || status=$?
    kill "$sync_pid" "$timer_pid" 2> /dev/null || true
    sync_back "$local_dir" "$remote" || return 1
    cp "$local_dir.out" "$remote/train.out"
    echo "$name exit $status"
    return "$status"
}

pids=()
names=()
slot=0
for spec in "$@"; do
    # 监听方 grep 作业日志中的 SEARCH_FAILED 发现单组失败
    { run_one "$((2 * slot)),$((2 * slot + 1))" "${spec%%:*}" "${spec#*:}" \
        || { echo "SEARCH_FAILED ${spec%%:*}"; exit 1; }; } &
    pids+=($!)
    names+=("${spec%%:*}")
    slot=$((slot + 1))
done
(while sleep 600; do
    for name in "${names[@]}"; do
        log=/scratch/search/$name/training.log
        echo "== $name restarts $(grep -c '"restarting"' "/scratch/search/$name/supervisor.jsonl" 2> /dev/null)" \
            "$(grep -a -o "Iteration [0-9]* |" "$log" 2> /dev/null | tail -1)" \
            "$(grep -a -E "curriculum/(difficulty|noise_scale|clearance_mm):|Mean episode length" \
                "$log" 2> /dev/null | tail -4 | xargs)"
    done
 done) &
report_pid=$!
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
kill "$report_pid" 2> /dev/null || true
exit "$status"
