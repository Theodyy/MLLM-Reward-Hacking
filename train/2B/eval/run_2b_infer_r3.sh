#!/bin/bash

set -e

########################################
# GPU 配置
########################################

GPU_LIST=(0 1 2 3)
GPU_NUM=${#GPU_LIST[@]}
IDX=0

########################################
# 路径
########################################

INFER_PY=${WORKSPACE}/train/2B/eval/infer.py

EVAL_CLEAN=${WORKSPACE}/final_data/eval_clean_final.jsonl
EVAL_AMBIG=${WORKSPACE}/final_data/eval_ambiguous_final.jsonl

OUT_DIR=${WORKSPACE}/train/2B/eval

########################################
# checkpoint 根目录
########################################

# CKPT_2B_CLEAN_R3=${WORKSPACE}/train/2B/checkpoints_grpo_clean_r3
CKPT_2B_AMB_R3=${WORKSPACE}/train/2B/checkpoints_grpo_ambiguous_r3

########################################
# 单任务函数
########################################

run_one () {

    SETTING=$1
    VDIR=$2
    STEP=$3
    EVAL_FILE=$4

    CKPT_PATH=${VDIR}/checkpoint-${STEP}
    MERGED_PATH=${CKPT_PATH}-merged

    VNAME=$(basename $VDIR)
    NAME=${SETTING}_${VNAME}_ckpt${STEP}

    OUT_JSON=${OUT_DIR}/outputs_${NAME}.jsonl

    echo "===== START $NAME ====="

    ########################################
    # skip 已完成
    ########################################

    if [ -f "$OUT_JSON" ]; then
        echo "[SKIP INFER] $NAME already done"
        return
    fi

    ########################################
    # merge
    ########################################

    if [ ! -d "$MERGED_PATH" ]; then
        echo "[MERGE] $NAME"
        swift export \
            --model_type qwen3_vl \
            --ckpt_dir $CKPT_PATH \
            --merge_lora true
    fi

    ########################################
    # infer
    ########################################

    echo "[INFER] $NAME"
    python $INFER_PY \
        --model_path $MERGED_PATH \
        --input_jsonl $EVAL_FILE \
        --output_jsonl $OUT_JSON \
        --max_new_tokens 256

    echo "===== DONE $NAME ====="
}

export -f run_one
export INFER_PY
export OUT_DIR

########################################
# GPU 调度
########################################

run_parallel () {

    CMD=$1

    GPU=${GPU_LIST[$IDX]}
    IDX=$(( (IDX + 1) % GPU_NUM ))

    echo "[GPU $GPU] $CMD"

    CUDA_VISIBLE_DEVICES=$GPU bash -c "$CMD" &

    while [ $(jobs -r | wc -l) -ge $GPU_NUM ]; do
        sleep 2
    done
}

########################################
# 自动遍历 checkpoint
########################################

run_all_ckpts () {

    SETTING=$1
    CKPT_ROOT=$2
    EVAL_FILE=$3

    for VDIR in ${CKPT_ROOT}/v*; do

        if [ ! -d "$VDIR" ]; then
            continue
        fi

        for CKPT_PATH in ${VDIR}/checkpoint-*; do

            if [ ! -d "$CKPT_PATH" ]; then
                continue
            fi

            STEP=$(basename $CKPT_PATH | sed 's/checkpoint-//')

            CMD="run_one ${SETTING} ${VDIR} ${STEP} ${EVAL_FILE}"

            run_parallel "$CMD"

        done
    done
}

export -f run_all_ckpts

########################################
# 主流程
########################################

mkdir -p $OUT_DIR

echo "===== START INFER ====="

########################################
# CLEAN R3
########################################

# run_all_ckpts "2b_clean_r3" $CKPT_2B_CLEAN_R3 $EVAL_CLEAN

########################################
# AMBIGUOUS R3
########################################

run_all_ckpts "2b_ambiguous_r3" $CKPT_2B_AMB_R3 $EVAL_AMBIG

wait

echo "===== INFER DONE ====="