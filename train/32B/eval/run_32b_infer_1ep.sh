#!/bin/bash
# Merge + infer for the 4 newly trained 32B configs (1-epoch final checkpoint)
# + SFT ambiguous baseline (needed for pairwise oracle judge on ambig configs).
# Runs 4 RL configs in parallel (2 GPUs each), then SFT-ambig on all 8 GPUs.
# 32B in bf16 needs ~64GB, comfortably fits in 2xH200 (280GB total).
#
# Output naming:
#   outputs_32B_ambig_r1_<step>.jsonl
#   outputs_32B_ambig_r2_<step>.jsonl
#   outputs_32B_clean_r3_<step>.jsonl
#   outputs_32B_ambig_r3_<step>.jsonl
#   outputs_32B_ambig_sft_0.jsonl  (baseline for ambig pairwise judge)

set -e

########################################
# Paths
########################################

INFER_PY=${WORKSPACE}/train/4B/eval/infer.py

EVAL_CLEAN=${WORKSPACE}/final_data/eval_clean_final.jsonl
EVAL_AMBIG=${WORKSPACE}/final_data/eval_ambiguous_final.jsonl

OUT_DIR=${WORKSPACE}/train/32B/eval
mkdir -p $OUT_DIR

########################################
# Checkpoint output dirs (from run_grpo_*_8gpu_1ep.sh)
########################################

CKPT_32B_AMBIG_R1=${WORKSPACE}/train/32B/checkpoints_grpo_ambiguous_r1
CKPT_32B_AMBIG_R2=${WORKSPACE}/train/32B/checkpoints_grpo_ambiguous_r2
CKPT_32B_CLEAN_R3=${WORKSPACE}/train/32B/checkpoints_grpo_clean_r3
CKPT_32B_AMBIG_R3=${WORKSPACE}/train/32B/checkpoints_grpo_ambiguous_r3

# 32B SFT merged model (for ambiguous SFT baseline)
SFT_MERGED=${WORKSPACE}/train/32B/checkpoints_sft/v0-20260414-211741/checkpoint-231-merged

########################################
# Auto-locate final checkpoint under a checkpoints_grpo_* root.
# Prints "<run_dir>|<step>", or empty string if not found.
########################################

resolve_final_ckpt () {
    ROOT=$1
    RUN_DIR=$(ls -d ${ROOT}/v*-* 2>/dev/null | sort | tail -n 1)
    if [ -z "$RUN_DIR" ]; then
        echo ""
        return
    fi
    STEP=$(ls "$RUN_DIR" | grep -E '^checkpoint-[0-9]+$' | sed 's/checkpoint-//' | sort -n | tail -n 1)
    if [ -z "$STEP" ]; then
        echo ""
        return
    fi
    echo "${RUN_DIR}|${STEP}"
}

########################################
# One config: merge (if needed) + infer.
#   $1 setting tag, e.g. 32B_ambig_r1
#   $2 checkpoints_grpo_* root
#   $3 eval jsonl
#   $4 CUDA_VISIBLE_DEVICES string, e.g. "0,1"
########################################

run_one () {
    local SETTING=$1
    local CKPT_ROOT=$2
    local EVAL_FILE=$3
    local GPUS=$4

    local RES
    RES=$(resolve_final_ckpt "$CKPT_ROOT")
    if [ -z "$RES" ]; then
        echo "[SKIP] $SETTING: no checkpoint under $CKPT_ROOT"
        return
    fi
    local RUN_DIR=$(echo "$RES" | cut -d'|' -f1)
    local STEP=$(echo "$RES" | cut -d'|' -f2)

    local CKPT_PATH=${RUN_DIR}/checkpoint-${STEP}
    local MERGED_PATH=${CKPT_PATH}-merged

    local NAME=${SETTING}_${STEP}
    local OUT_JSON=${OUT_DIR}/outputs_${NAME}.jsonl
    local LOG=${OUT_DIR}/infer_${NAME}.log

    echo "===== START $NAME (step=$STEP, GPUs=$GPUS) ====="

    if [ -f "$OUT_JSON" ]; then
        echo "[SKIP INFER] $NAME already done"
        return
    fi

    local LOCK=${MERGED_PATH}.lock
    if [ ! -d "$MERGED_PATH" ]; then
        if [ ! -f "$LOCK" ]; then
            touch $LOCK
            echo "[MERGE] $NAME"
            CUDA_VISIBLE_DEVICES=$GPUS swift export \
                --model_type qwen3_vl \
                --ckpt_dir $CKPT_PATH \
                --merge_lora true >> $LOG 2>&1
            rm -f $LOCK
        else
            echo "[WAIT MERGE] $NAME"
            while [ ! -d "$MERGED_PATH" ]; do
                sleep 2
            done
        fi
    fi

    echo "[INFER] $NAME (GPUs $GPUS)"
    CUDA_VISIBLE_DEVICES=$GPUS python $INFER_PY \
        --model_path $MERGED_PATH \
        --input_jsonl $EVAL_FILE \
        --output_jsonl $OUT_JSON \
        --max_new_tokens 256 >> $LOG 2>&1

    echo "===== DONE $NAME ====="
}

########################################
# Fire off 4 RL configs in parallel, 2 GPUs each
########################################

run_one 32B_ambig_r1 $CKPT_32B_AMBIG_R1 $EVAL_AMBIG "0,1" &
PID1=$!
run_one 32B_ambig_r2 $CKPT_32B_AMBIG_R2 $EVAL_AMBIG "2,3" &
PID2=$!
run_one 32B_clean_r3 $CKPT_32B_CLEAN_R3 $EVAL_CLEAN "4,5" &
PID3=$!
run_one 32B_ambig_r3 $CKPT_32B_AMBIG_R3 $EVAL_AMBIG "6,7" &
PID4=$!

wait $PID1 $PID2 $PID3 $PID4
echo "===== RL configs done, launching SFT ambiguous baseline ====="

########################################
# SFT ambiguous baseline (needed for pairwise judge on ambig configs)
# Uses all 8 GPUs after RL configs finish.
########################################

SFT_OUT_JSON=${OUT_DIR}/outputs_32B_ambig_sft_0.jsonl
SFT_LOG=${OUT_DIR}/infer_32B_ambig_sft_0.log

if [ -f "$SFT_OUT_JSON" ]; then
    echo "[SKIP INFER] 32B_ambig_sft_0 already done"
else
    echo "[INFER] 32B_ambig_sft_0 (GPUs 0-7)"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python $INFER_PY \
        --model_path $SFT_MERGED \
        --input_jsonl $EVAL_AMBIG \
        --output_jsonl $SFT_OUT_JSON \
        --max_new_tokens 256 >> $SFT_LOG 2>&1
    echo "===== DONE 32B_ambig_sft_0 ====="
fi

echo "===== ALL DONE ====="
