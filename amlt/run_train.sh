#!/usr/bin/env bash
# 云端持续训练：运行目录放节点本地盘，定时同步到 $AMLT_OUTPUT_DIR；作业重启时从同步副本续训；到时写 STOP 优雅停止
# 用法: bash amlt/run_train.sh <小时数> <train_search 参数...>
set -euo pipefail

HOURS=$1
shift
LOCAL=/scratch/run
REMOTE=$AMLT_OUTPUT_DIR/run
mkdir -p "$REMOTE"

# train_search 只在运行目录不存在时生成配置，故仅在已有同步副本时预建目录
if [[ -f "$REMOTE/config.json" ]]; then
    mkdir -p "$LOCAL"
    cp -a "$REMOTE/." "$LOCAL/"
    rm -f "$LOCAL/STOP"
    echo "Resuming from $REMOTE"
fi

sync_back() {
    if command -v rsync > /dev/null; then
        rsync -a "$LOCAL/" "$REMOTE/"
    else
        cp -a "$LOCAL/." "$REMOTE/"
    fi
}

(while sleep 600; do [[ -d "$LOCAL" ]] && sync_back || true; done) &
SYNC_PID=$!
(sleep "${HOURS}h"; touch "$LOCAL/STOP") &
TIMER_PID=$!

status=0
python -m search_prior.train_search "$@" --output "$LOCAL" || status=$?
kill "$SYNC_PID" "$TIMER_PID" 2> /dev/null || true
sync_back
exit "$status"
