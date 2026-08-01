#!/bin/bash
# Merge + infer for 2 remaining 8B configs:
#   1) 8B clean R3 (grpo, newly finished training)
#   2) 8B SFT on ambiguous eval (SFT already merged, only infer needed)
# Runs 2 configs in parallel using 2 GPUs each.

set -e

########################################
# Paths
########################################

INFER_PY=${WORKSPACE}/train/4B/eval/infer.py

EVAL_CLEAN=${WORKSPACE}/final_data/eval_clean_final.jsonl
EVAL_AMBIG=${WORKSPACE}/final_data/eval_ambiguous_final.jsonl

OUT_DIR=${WORKSPACE}/train/8B/eval
mkdir -p $OUT_DIR

########################################
# Checkpoints
########################################

CKPT_8B_CLEAN_R3=${WORKSPACE}/train/8B/checkpoints_grpo_clean_r3
CKPT_8B_SFT_MERGED=${WORKSPACE}/train/8B/checkpoints_sft/v0-20260414-144844/checkpoint-231-merged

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
# GRPO: merge (if needed) + infer
########################################

run_grpo () {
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

    # Merge (guarded by lock)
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
# SFT: infer only (already merged)
########################################

run_sft () {
    local SETTING=$1
    local MERGED_PATH=$2
    local EVAL_FILE=$3
    local GPUS=$4

    local NAME=${SETTING}_0
    local OUT_JSON=${OUT_DIR}/outputs_${NAME}.jsonl
    local LOG=${OUT_DIR}/infer_${NAME}.log

    echo "===== START $NAME (GPUs=$GPUS) ====="

    if [ -f "$OUT_JSON" ]; then
        echo "[SKIP INFER] $NAME already done"
        return
    fi

    if [ ! -d "$MERGED_PATH" ]; then
        echo "[SKIP] $NAME: merged model not found at $MERGED_PATH"
        return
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
# Fire off both in parallel, 2 GPUs each
########################################

run_grpo 8B_clean_r3 $CKPT_8B_CLEAN_R3 $EVAL_CLEAN "0,1" &
PID1=$!
run_sft  8B_ambig_sft $CKPT_8B_SFT_MERGED $EVAL_AMBIG "2,3" &
PID2=$!

wait $PID1 $PID2

echo "===== ALL DONE ====="
