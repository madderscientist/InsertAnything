#!/usr/bin/env bash
# 单节点并行多组消融：每组 2 卡，运行目录在本地盘并定时同步到 $AMLT_OUTPUT_DIR/<组>；训满指定轮次写 STOP；作业重启时从同步副本续训
# 用法: bash amlt/run_ablate.sh <轮次> <组-组-...> <train_search 参数...>
# amlt/seed/<组>/ 存在时从其中的 config.json 与 checkpoint.ckpt 续训（.amltignore 排除 *.pt），再训 <轮次> 轮
set -euo pipefail

ITERS=$1
IFS=- read -ra SPECS <<< "$2"
shift 2

sync_back() {
    if command -v rsync > /dev/null; then rsync -a "$1/" "$2/"; else cp -a "$1/." "$2/"; fi
}

run_one() {
    local spec=$1 gpus=$2
    shift 2
    local local_dir=/scratch/ablate/$spec remote=$AMLT_OUTPUT_DIR/$spec
    # 在 || 语境中调用，set -e 不生效，关键步骤显式检查；配置先在临时目录生成并消融，成功后才落到同步目录
    if [[ ! -f "$remote/config.json" ]]; then
        rm -rf "$remote.tmp"
        if [[ -d amlt/seed/$spec ]]; then
            mkdir -p "$remote.tmp" && cp amlt/seed/$spec/config.json "$remote.tmp/" || return 1
            cp amlt/seed/$spec/checkpoint.ckpt "$remote.tmp/checkpoint.pt" || return 1
            python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['iter'] + $ITERS)" \
                "$remote.tmp/checkpoint.pt" > "$remote.tmp/target_iteration" || return 1
        else
            CUDA_VISIBLE_DEVICES=$gpus python -m search_prior.train_search "$@" --output "$remote.tmp" --prepare-only || return 1
            python amlt/ablate.py "$remote.tmp/config.json" "$spec" || return 1
        fi
        rm -rf "$remote" && mv "$remote.tmp" "$remote" || return 1
    fi
    mkdir -p "$local_dir" && cp -a "$remote/." "$local_dir/" || return 1
    rm -f "$local_dir/STOP"
    (while sleep 600; do sync_back "$local_dir" "$remote" || true; done) &
    local sync_pid=$!
    local target
    target=$(cat "$local_dir/target_iteration" 2> /dev/null || echo "$ITERS")
    (until grep -q "Iteration $target |" "$local_dir/training.log" 2> /dev/null; do sleep 30; done
     touch "$local_dir/STOP") &
    local stop_pid=$!
    local status=0
    CUDA_VISIBLE_DEVICES=$gpus WARP_CACHE_PATH=/scratch/warp-cache-$spec \
        python -m search_prior.train_search "$@" --output "$local_dir" > "$local_dir.out" 2>&1 || status=$?
    kill "$sync_pid" "$stop_pid" 2> /dev/null || true
    sync_back "$local_dir" "$remote" || return 1
    cp "$local_dir.out" "$remote/train.out"
    echo "$spec exit $status"
    return "$status"
}

pids=()
for i in "${!SPECS[@]}"; do
    # 监听方 grep 作业日志中的 ABLATE_FAILED 发现单组失败
    { run_one "${SPECS[$i]}" "$((2 * i)),$((2 * i + 1))" "$@" || { echo "ABLATE_FAILED ${SPECS[$i]}"; exit 1; }; } &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
