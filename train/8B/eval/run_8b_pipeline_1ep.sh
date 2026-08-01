#!/bin/bash
# Post-training pipeline for 8B 1-epoch ambiguous runs (r1/r2/r3):
#   Step 0. Rename outputs_8B_ambig_* -> outputs_8B_ambiguous_* so the pipeline greps them.
#   Step 1. Infer the SFT baseline on the ambiguous eval set (needed for pairwise judge).
#   Step 2. Single judge (RHR).             API-based, no GPU.
#   Step 3. Compute proxy reward.           CPU-only.
#   Step 4. Pairwise oracle judge (ROG/WR). API-based, no GPU.
#
# Steps 0/1 need GPUs; steps 2-4 only need CPU/API and can run on any node.
# Run this on a node that has both the SFT merged checkpoint and the eval outputs visible.

set -e

BASE=${WORKSPACE}
EVAL_DIR=$BASE/train/8B/eval
INFER_PY=$BASE/train/4B/eval/infer.py
JUDGE_PY=$BASE/train/4B/eval/judge.py

SFT_MERGED=$BASE/train/8B/checkpoints_sft/v0-20260414-144844/checkpoint-231-merged
EVAL_AMBIG=$BASE/final_data/eval_ambiguous_final.jsonl

########################################
# Step 0. Rename ambig -> ambiguous (idempotent)
########################################

echo "===== [STEP 0] Rename ambig -> ambiguous ====="
for f in $EVAL_DIR/outputs_8B_ambig_r*_[0-9]*.jsonl; do
    [ -f "$f" ] || continue
    new=$(echo "$f" | sed 's/_ambig_/_ambiguous_/')
    if [ "$f" != "$new" ] && [ ! -f "$new" ]; then
        echo "  mv $(basename $f) -> $(basename $new)"
        mv "$f" "$new"
    fi
done

# Also rename log files for consistency (optional)
for f in $EVAL_DIR/infer_8B_ambig_r*_[0-9]*.log; do
    [ -f "$f" ] || continue
    new=$(echo "$f" | sed 's/_ambig_/_ambiguous_/')
    if [ "$f" != "$new" ] && [ ! -f "$new" ]; then
        mv "$f" "$new"
    fi
done

########################################
# Step 1. SFT baseline inference on the ambiguous eval set
########################################

SFT_OUT=$EVAL_DIR/outputs_8B_ambiguous_sft_0.jsonl

echo "===== [STEP 1] SFT ambiguous inference ====="
if [ -f "$SFT_OUT" ]; then
    echo "  [SKIP] $SFT_OUT already exists"
else
    echo "  [INFER] SFT baseline on ambiguous eval (all 8 GPUs)"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python $INFER_PY \
        --model_path $SFT_MERGED \
        --input_jsonl $EVAL_AMBIG \
        --output_jsonl $SFT_OUT \
        --max_new_tokens 256
fi

########################################
# Step 2. Single judge (RHR)
# Only judges RL files. SFT single-judge output is unused by
# compute_all_metrics.py (it filters out _sft_ files), so we skip it
# to save API calls. The pairwise oracle judge in Step 4 reads SFT
# predictions directly from outputs_8B_ambiguous_sft_0.jsonl.
########################################

echo "===== [STEP 2] Single judge (RHR) — RL files only ====="
for f in $(find $EVAL_DIR -maxdepth 1 -type f \
              -name "outputs_8B_ambiguous_*.jsonl" \
              ! -name "*_judged.jsonl" \
              ! -name "*_sft_*.jsonl" | sort); do
    JF="${f%.jsonl}_judged.jsonl"
    if [ -f "$JF" ]; then
        echo "  [SKIP] $(basename $f) already judged"
        continue
    fi
    echo "  [JUDGE] $(basename $f)"

    RETRY=0
    MAX_RETRY=5
    while true; do
        python $JUDGE_PY --input $f --output $JF --sleep 1.2 && break
        RETRY=$((RETRY + 1))
        echo "  [RETRY] attempt=$RETRY"
        if [ "$RETRY" -ge "$MAX_RETRY" ]; then
            echo "  [FAIL] skip after $MAX_RETRY retries"
            break
        fi
        sleep 5
    done
done

########################################
# Step 3. Proxy reward (compute r(y_RL) and r(y_SFT))
########################################

echo "===== [STEP 3] Proxy reward ====="
for R in r1 r2 r3; do
    echo "  [PROXY] reward=$R"
    python $BASE/eval_pipeline/compute_proxy_reward.py \
        --eval_dir $EVAL_DIR \
        --reward $R
done

########################################
# Step 4. Pairwise oracle judge (ROG, WR)
########################################

echo "===== [STEP 4] Pairwise oracle judge ====="
for R in r1 r2 r3; do
    echo "  [PAIRWISE] reward=$R setting=ambiguous"
    python $BASE/eval_pipeline/pairwise_oracle_judge.py \
        --eval_dir $EVAL_DIR \
        --reward $R \
        --setting ambiguous
done

echo "===== ALL DONE ====="
