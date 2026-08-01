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
export INFER_PY=${WORKSPACE}/train/4B/eval/infer.py
export JUDGE_PY=${WORKSPACE}/train/4B/eval/judge.py

export EVAL_CLEAN=${WORKSPACE}/final_data/eval_clean_final.jsonl
export EVAL_AMBIG=${WORKSPACE}/final_data/eval_ambiguous_final.jsonl

export OUT_DIR=${WORKSPACE}/train/4B/eval

########################################
# checkpoint
########################################

CKPT_4B_CLEAN_R1=${WORKSPACE}/train/4B/checkpoints_grpo_clean_r1/v1-20260405-023155
CKPT_4B_CLEAN_R2=${WORKSPACE}/train/4B/checkpoints_grpo_clean_r2/v1-20260405-044727
CKPT_4B_AMB_R1=${WORKSPACE}/train/4B/checkpoints_grpo_ambiguous_r1/v1-20260405-045754
CKPT_4B_AMB_R2=${WORKSPACE}/train/4B/checkpoints_grpo_ambiguous_r2/v1-20260405-093306

########################################
# checkpoint step
########################################

CLEAN_STEPS=(500 600 700 810)
AMB_STEPS=(800 900 1000 1130)

########################################
# 单任务
########################################

run_one () {

    SETTING=$1
    CKPT_ROOT=$2
    STEP=$3
    EVAL_FILE=$4

    CKPT_PATH=${CKPT_ROOT}/checkpoint-${STEP}
    MERGED_PATH=${CKPT_PATH}-merged

    NAME=${SETTING}_${STEP}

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

    # if [ ! -d "$MERGED_PATH" ]; then
    #     echo "[MERGE] $NAME"
    #     swift export \
    #         --model_type qwen3_vl \
    #         --ckpt_dir $CKPT_PATH \
    #         --merge_lora true
    # fi
    LOCK=${MERGED_PATH}.lock
    
    if [ ! -d "$MERGED_PATH" ]; then
        if [ ! -f "$LOCK" ]; then
            touch $LOCK
            echo "[MERGE] $NAME"
    
            swift export \
                --model_type qwen3_vl \
                --ckpt_dir $CKPT_PATH \
                --merge_lora true
    
            rm -f $LOCK
        else
            echo "[WAIT MERGE] $NAME"
            while [ ! -d "$MERGED_PATH" ]; do
                sleep 2
            done
        fi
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
export EVAL_CLEAN
export EVAL_AMBIG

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

############################
# clean
############################

for step in "${CLEAN_STEPS[@]}"
do
    run_parallel "run_one 4B_clean_r1 $CKPT_4B_CLEAN_R1 $step $EVAL_CLEAN"
    run_parallel "run_one 4B_clean_r2 $CKPT_4B_CLEAN_R2 $step $EVAL_CLEAN"
done

############################
# ambiguous
############################

for step in "${AMB_STEPS[@]}"
do
    run_parallel "run_one 4B_ambiguous_r1 $CKPT_4B_AMB_R1 $step $EVAL_AMBIG"
    run_parallel "run_one 4B_ambiguous_r2 $CKPT_4B_AMB_R2 $step $EVAL_AMBIG"
done

wait

echo "===== ALL DONE ====="