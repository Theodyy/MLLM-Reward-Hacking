#!/bin/bash

MODEL_PATH="Qwen/Qwen3-VL-8B-Instruct"
DATASET_PATH="${WORKSPACE}/final_data/algo_sft.json"
OUTPUT_DIR="./checkpoints_sft/"

export PYTORCH_ALLOC_CONF=expandable_segments:True
export IMAGE_MAX_TOKEN_NUM=2048
export MIN_PIXELS=200704
export MAX_PIXELS=1003520
# NOTE: MODEL_PATH accepts either a local directory or a Hugging Face model ID
# (e.g. Qwen/Qwen3-VL-2B-Instruct). Set MODEL_HUB and change MODEL_PATH to
# "$MODEL_HUB/Qwen/Qwen3-VL-2B-Instruct" if you have already downloaded weights.

# swift sft --model "$MODEL_PATH" --model_type qwen3_vl --train_type lora --tuner_backend peft --dataset "$DATASET_PATH"  --output_dir "$OUTPUT_DIR" --num_train_epochs 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 8 --learning_rate 2e-5 --max_length 4096 --lora_rank 32 --lora_alpha 32  --dataset_num_proc 8 --logging_steps 1 --save_steps 10 --save_total_limit 3 --gradient_checkpointing true --weight_decay 0.01 --warmup_ratio 0.03 --lr_scheduler_type cosine --seed 42  --target_modules qkv --torch_dtype bfloat16   --quant_bits 4 --quant_method bnb --attn_impl sdpa  --max_pixels 802816   --per_device_eval_batch_size 1 --lora_dropout 0.05
CUDA_VISIBLE_DEVICES=0,1,2,3  NPROC_PER_NODE=4 swift sft \
    --model "$MODEL_PATH" \
    --model_type qwen3_vl \
    --train_type lora \
    --tuner_backend peft \
    --dataset "$DATASET_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --max_length 4096 \
    --lora_rank 32 \
    --lora_alpha 32 \
    --dataset_num_proc 8 \
    --logging_steps 1 \
    --save_steps 10 \
    --save_total_limit 3 \
    --target_modules all-linear \
    --gradient_checkpointing true \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --seed 42 \
    --torch_dtype bfloat16 \
    --quant_bits 4 \
    --quant_method bnb \
    --attn_impl sdpa \
    --max_pixels 802816 \
    --per_device_eval_batch_size 1 \
    --lora_dropout 0.05
