#!/bin/bash
# Merge + infer for the 3 newly trained 8B ambiguous configs (1-epoch final checkpoint).
# clean_r3 is skipped for now (still training).
# Runs 3 configs in parallel, each using 2 GPUs (device_map=auto).
#
# Output naming:
#   outputs_8B_ambig_r1_<step>.jsonl
#   outputs_8B_ambig_r2_<step>.jsonl
#   outputs_8B_ambig_r3_<step>.jsonl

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
# Checkpoint output dirs (from run_grpo_*_8gpu_1ep.sh)
########################################

CKPT_8B_AMBIG_R1=${WORKSPACE}/train/8B/checkpoints_grpo_ambiguous_r1
CKPT_8B_AMBIG_R2=${WORKSPACE}/train/8B/checkpoints_grpo_ambiguous_r2
CKPT_8B_CLEAN_R3=${WORKSPACE}/train/8B/checkpoints_grpo_clean_r3
CKPT_8B_AMBIG_R3=${WORKSPACE}/train/8B/checkpoints_grpo_ambiguous_r3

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
#   $1 setting tag, e.g. 8B_ambig_r1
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

    # Merge (guarded by lock so parallel jobs don't collide even across shared FS)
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
# Fire off 3 ambiguous configs in parallel on 4 GPUs.
# GPU allocation: r1 gets 2 GPUs, r2/r3 get 1 GPU each.
########################################

run_one 8B_ambig_r1 $CKPT_8B_AMBIG_R1 $EVAL_AMBIG "0,1" &
PID1=$!
run_one 8B_ambig_r2 $CKPT_8B_AMBIG_R2 $EVAL_AMBIG "2" &
PID2=$!
run_one 8B_ambig_r3 $CKPT_8B_AMBIG_R3 $EVAL_AMBIG "3" &
PID3=$!

wait $PID1 $PID2 $PID3

echo "===== ALL DONE ====="
