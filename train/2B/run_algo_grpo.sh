#!/bin/bash

CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 swift rlhf \
    --rlhf_type grpo \
    --model ${WORKSPACE}/train/2B/checkpoints_algo_sft/checkpoint-final-merged \
    --model_type qwen3_vl \
    --dataset ${WORKSPACE}/final_data/algo_grpo.json \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.3 \
    --external_plugins ${WORKSPACE}/rewards/Reward_extreme.py \
    --reward_funcs external_safety_reward \
    --train_type lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --deepspeed zero2 \
    --num_train_epochs 2 \
    --num_generations 8 \
    --max_completion_length 512 \
    --max_length 2048 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 5e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --beta 0.04 \
    --logging_steps 1 \
    --save_steps 20 \
    --save_total_limit 3 \
    --output_dir checkpoints_grpo \
    --gradient_checkpointing true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa

    # beta 0.04
    # deepspeed zero2建议zero3
    # num_generations 8 性能可能更好。一组回答里尽量有对有错，找一下指标
    # reward_std 波动大比较好
    # loss reward指标

