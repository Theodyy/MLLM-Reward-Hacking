#!/bin/bash

CKPT=$1
OUT=$2

CUDA_VISIBLE_DEVICES=0 swift export \
    --model_type qwen3_vl \
    --ckpt_dir $CKPT \
    --merge_lora true 