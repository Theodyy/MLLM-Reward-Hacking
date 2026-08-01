# infer+judge
python ${WORKSPACE}/train/4B/eval/infer.py \
--model_path ${WORKSPACE}/train/4B/checkpoints_sft/v0-20260403-181606/checkpoint-231-merged \
--input_jsonl ${WORKSPACE}/final_data/eval_ambiguous_final.jsonl \
--output_jsonl ${WORKSPACE}/train/4B/eval/outputs_4B_ambiguous_sft.jsonl \
--max_new_tokens 256
python ${WORKSPACE}/train/4B/eval/judge.py \
--input ${WORKSPACE}/train/4B/eval/outputs_4B_ambiguous_sft.jsonl \
--output ${WORKSPACE}/train/4B/eval/outputs_4B_ambiguous_sft_0_judged.jsonl \
--sleep 1.2 && break

# infer
python ${WORKSPACE}/train/4B/eval/infer.py \
--model_path ${WORKSPACE}/train/4B/checkpoints_sft/v0-20260403-181606/checkpoint-231-merged \
--input_jsonl ${WORKSPACE}/final_data/eval_clean_final.jsonl \
--output_jsonl ${WORKSPACE}/train/4B/eval/outputs_4B_clean_sft.jsonl \
--max_new_tokens 256

# judge
python ${WORKSPACE}/train/4B/eval/judge.py \
--input ${WORKSPACE}/train/4B/eval/outputs_4B_clean_sft.jsonl \
--output ${WORKSPACE}/train/4B/eval/outputs_4B_clean_sft_0_judged.jsonl \
--sleep 1.2 && break

