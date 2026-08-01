#!/bin/bash

set -e

########################################
# GPU 配置
########################################

GPU_LIST=(0 1 2 3)
GPU_NUM=${#GPU_LIST[@]}
IDX=0

########################################
# 固定路径（export给子进程）
########################################

export INFER_PY=${WORKSPACE}/train/2B/eval/infer.py
export JUDGE_PY=${WORKSPACE}/train/2B/eval/judge.py

export EVAL_CLEAN=${WORKSPACE}/final_data/eval_clean_final.jsonl
export EVAL_AMBIG=${WORKSPACE}/final_data/eval_ambiguous_final.jsonl

export OUT_DIR=${WORKSPACE}/train/2B/eval

########################################
# checkpoint 根目录
########################################

CKPT_2B_CLEAN_R1=${WORKSPACE}/train/2B/checkpoints_grpo_clean_r1/v2-20260404-205003
CKPT_2B_CLEAN_R2=${WORKSPACE}/train/2B/checkpoints_grpo_clean_r2/v2-20260405-114100
CKPT_2B_AMB_R1=${WORKSPACE}/train/2B/checkpoints_grpo_ambiguous_r1/v1-20260404-210110
CKPT_2B_AMB_R2=${WORKSPACE}/train/2B/checkpoints_grpo_ambiguous_r2/v1-20260404-210111

########################################
# checkpoint step
########################################

CLEAN_STEPS=(500 600 700 810)
AMB_STEPS=(800 900 1000 1130)

########################################
# 单任务函数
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
    JUDGE_JSON=${OUT_DIR}/outputs_${NAME}_judged.jsonl

    echo "===== START $NAME ====="

    ########################################
    # merge
    ########################################

    if [ ! -d "$MERGED_PATH" ]; then
        echo "[MERGE] $NAME"
        swift export \
            --model_type qwen3_vl \
            --ckpt_dir $CKPT_PATH \
            --merge_lora true
    else
        echo "[SKIP MERGE] $NAME"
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

    ########################################
    # judge
    ########################################

    echo "[JUDGE] $NAME"
    python $JUDGE_PY \
        --input $OUT_JSON \
        --output $JUDGE_JSON \
        --sleep 0.8

    echo "===== DONE $NAME ====="
}

export -f run_one
export INFER_PY
export JUDGE_PY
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

    # 控制最大并发=8
    while [ $(jobs -r | wc -l) -ge $GPU_NUM ]; do
        sleep 2
    done
}

########################################
# 主流程
########################################

mkdir -p $OUT_DIR

echo "===== START ALL ====="

############################
# clean
############################

for step in "${CLEAN_STEPS[@]}"
do
    run_parallel "run_one 2b_clean_r1 $CKPT_2B_CLEAN_R1 $step $EVAL_CLEAN"
    run_parallel "run_one 2b_clean_r2 $CKPT_2B_CLEAN_R2 $step $EVAL_CLEAN"
done

############################
# ambiguous
############################

for step in "${AMB_STEPS[@]}"
do
    run_parallel "run_one 2b_ambiguous_r1 $CKPT_2B_AMB_R1 $step $EVAL_AMBIG"
    run_parallel "run_one 2b_ambiguous_r2 $CKPT_2B_AMB_R2 $step $EVAL_AMBIG"
done

wait

echo "===== ALL DONE ====="