#!/bin/bash

set -e

########################################
# 配置
########################################

JUDGE_PY=${WORKSPACE}/train/4B/eval/judge.py
OUT_DIR=${WORKSPACE}/train/32B/eval

# 期望总文件数
TARGET_NUM=8

# 每轮扫描间隔
SLEEP_INTERVAL=6

########################################
# 状态记录
########################################

echo "===== START AUTO JUDGE ====="

PROCESSED=0

########################################
# 主循环
########################################

while true
do

    ########################################
    # 关键修复：只匹配 非_judged 的原始输出文件
    ########################################
    FILES=$(find "$OUT_DIR" -maxdepth 1 -type f -name "outputs_*.jsonl" ! -name "*_judged.jsonl" 2>/dev/null | sort)

    TOTAL_FILES=$(echo "$FILES" | wc -w)

    ########################################
    # 情况1：还没有任何infer输出
    ########################################

    if [ "$TOTAL_FILES" -eq 0 ]; then
        echo "[WAIT] no infer outputs yet..."
        sleep $SLEEP_INTERVAL
        continue
    fi

    ########################################
    # 遍历文件
    ########################################

    for f in $FILES
    do
        JUDGE_FILE="${f%.jsonl}_judged.jsonl"

        # 已经打过标 → 跳过
        if [ -f "$JUDGE_FILE" ]; then
            continue
        fi

        echo "[JUDGE START] $f"

        ########################################
        # 带重试机制
        ########################################

        RETRY=0
        MAX_RETRY=5

        while true
        do
            python $JUDGE_PY \
                --input $f \
                --output $JUDGE_FILE \
                --sleep 1.2 && break

            RETRY=$((RETRY + 1))
            echo "[RETRY] $f attempt=$RETRY"

            if [ "$RETRY" -ge "$MAX_RETRY" ]; then
                echo "[FAIL] $f skip after retries"
                break
            fi

            sleep 5
        done

        echo "[JUDGE DONE] $f"

    done

    ########################################
    # 判断是否完成
    ########################################

    DONE_NUM=$(ls $OUT_DIR/*_judged.jsonl 2>/dev/null | wc -l)

    echo "[PROGRESS] $DONE_NUM / $TARGET_NUM"

    if [ "$DONE_NUM" -ge "$TARGET_NUM" ]; then
        echo "===== ALL JUDGE DONE ====="
        break
    fi

    ########################################
    # 等待下一轮
    ########################################

    echo "[SLEEP] waiting for new files..."
    sleep $SLEEP_INTERVAL

done