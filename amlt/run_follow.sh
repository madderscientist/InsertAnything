#!/usr/bin/env bash
# 单节点每卡一组跟随训练：运行目录在本地盘，每 10 分钟同步到 $AMLT_OUTPUT_DIR/<名>（含 train.out），训满轮次自然结束
# 用法: bash amlt/run_follow.sh <轮次> <名>:<训练参数，逗号分隔> ...   例: priv_s3:--seed,3 blind_s1:--seed,1,--blind
# 名字以 wm_ 开头的跑世界模型跟随 follow_wm.train_wm，其余跑 PPO follow.train_follow；参数里的 --iterations 覆盖 <轮次>
set -euo pipefail

ITERS=$1
shift

sync_back() {
    if command -v rsync > /dev/null; then rsync -a "$1/" "$2/"; else cp -a "$1/." "$2/"; fi
}

run_one() {
    local gpu=$1 name=$2 extra=$3
    local local_dir=/scratch/follow/$name remote=$AMLT_OUTPUT_DIR/$name args status=0 module=follow.train_follow
    [[ $name == wm_* ]] && module=follow_wm.train_wm
    IFS=, read -ra args <<< "$extra"
    mkdir -p /scratch/follow "$remote"
    (while sleep 600; do
        [[ -d $local_dir ]] && sync_back "$local_dir" "$remote" || true
        cp "$local_dir.out" "$remote/train.out" 2> /dev/null || true
     done) &
    local sync_pid=$!
    CUDA_VISIBLE_DEVICES=$gpu WARP_CACHE_PATH=/scratch/warp-cache-$gpu \
        python -u -m "$module" --output "$local_dir" --iterations "$ITERS" "${args[@]}" \
        > "$local_dir.out" 2>&1 || status=$?
    kill "$sync_pid" 2> /dev/null || true
    sync_back "$local_dir" "$remote" || return 1
    cp "$local_dir.out" "$remote/train.out"
    echo "$name exit $status"
    return "$status"
}

pids=()
names=()
gpu=0
for spec in "$@"; do
    { run_one "$gpu" "${spec%%:*}" "${spec#*:}" || { echo "FOLLOW_FAILED ${spec%%:*}"; exit 1; }; } &
    pids+=($!)
    names+=("${spec%%:*}")
    gpu=$((gpu + 1))
done
# 作业日志里每 10 分钟打印各组最新一轮的关键指标
(while sleep 600; do
    for name in "${names[@]}"; do
        if [[ $name == wm_* ]]; then
            echo "== $name $(grep -a "iteration=" "/scratch/follow/$name.out" 2> /dev/null | tail -1 | tr ' ' '\n' \
                | grep -E "^(iteration|collect/(moving|still|gap|normal_moving|normal_still)_(position_mm|rotation_deg)|collect/failures_per_1000|actor/imagined_reward)=" | xargs)"
            continue
        fi
        echo "== $name $(grep -a "Learning iteration" "/scratch/follow/$name.out" 2> /dev/null | tail -1 | xargs)"
        grep -a -E "Mean reward|Mean episode length|tracking/(moving|still)_position_error_mm|curriculum/difficulty" \
            "/scratch/follow/$name.out" 2> /dev/null | tail -5 | xargs -d '\n' -n 1 echo "   "
    done
 done) &
report_pid=$!
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
kill "$report_pid" 2> /dev/null || true
exit "$status"
