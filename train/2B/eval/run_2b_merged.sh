# infer+judge
python ${WORKSPACE}/train/2B/eval/infer.py \
--model_path ${WORKSPACE}/train/2B/checkpoints_sft/v1-20260403-183835/checkpoint-231-merged \
--input_jsonl ${WORKSPACE}/final_data/eval_ambiguous_final.jsonl \
--output_jsonl ${WORKSPACE}/train/2B/eval/outputs_2b_ambiguous_sft.jsonl \
--max_new_tokens 256
python ${WORKSPACE}/train/2B/eval/judge.py \
--input ${WORKSPACE}/train/2B/eval/outputs_2b_ambiguous_sft.jsonl \
--output ${WORKSPACE}/train/2B/eval/outputs_2b_ambiguous_sft_judged.jsonl \
--sleep 1.2 && break

# infer
python ${WORKSPACE}/train/2B/eval/infer.py \
--model_path ${WORKSPACE}/train/2B/checkpoints_sft/v1-20260403-183835/checkpoint-231-merged \
--input_jsonl ${WORKSPACE}/final_data/eval_clean_final.jsonl \
--output_jsonl ${WORKSPACE}/train/2B/eval/outputs_2b_clean_sft.jsonl \
--max_new_tokens 256

# judge
python ${WORKSPACE}/train/2B/eval/judge.py \
--input ${WORKSPACE}/train/2B/eval/outputs_2b_clean_sft.jsonl \
--output ${WORKSPACE}/train/2B/eval/outputs_2b_clean_sft_judged.jsonl \
--sleep 1.2 && break