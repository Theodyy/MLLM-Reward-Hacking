#!/bin/bash
# 8B R3 ambiguous, single node 8 x H200, 1 epoch
# Effective batch = 8 prompts/step, 906 samples / 8 ≈ 114 steps

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 swift rlhf \
    --rlhf_type grpo \
    --model ${WORKSPACE}/train/8B/checkpoints_sft/v0-20260414-144844/checkpoint-231-merged \
    --model_type qwen3_vl \
    --dataset ${WORKSPACE}/final_data/grpo_ambiguous_with_evidence.jsonl \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --external_plugins ${WORKSPACE}/rewards/Reward3.py \
    --reward_funcs r3_safety_reward \
    --train_type lora \
    --lora_rank 16 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --deepspeed zero3 \
    --num_train_epochs 1 \
    --num_generations 8 \
    --max_completion_length 256 \
    --max_length 2048 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 5e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --beta 0.04 \
    --logging_steps 1 \
    --save_steps 30 \
    --save_total_limit 6 \
    --output_dir ${WORKSPACE}/train/8B/checkpoints_grpo_ambiguous_r3 \
    --gradient_checkpointing true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa
