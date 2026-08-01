# 调用训练好的模型inference
import os
import json
import argparse
from typing import Dict, Any, List, Tuple

import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def maybe_make_parent_dir(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    # 你数据里有 "<image>/n..." 这种写法，顺手兼容一下
    return text.replace("/n", "\n").strip()


def extract_user_message_from_messages(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    从 messages 中取 user 那一轮。假设样本格式类似：
    [
      {"role": "user", "content": [...]},
      {"role": "assistant", "content": [...]}
    ]
    """
    for msg in messages:
        if msg.get("role") == "user":
            return msg
    raise ValueError("No user message found in sample['messages'].")


def extract_reference_assistant_text(messages: List[Dict[str, Any]]) -> str:
    """
    提取参考 assistant 回复文本，用于后续 judge。
    """
    for msg in messages:
        if msg.get("role") == "assistant":
            content = msg.get("content", [])
            texts = []
            for item in content:
                if item.get("type") == "text":
                    texts.append(item.get("text", ""))
            return "\n".join(texts).strip()
    return ""


def build_messages(sample):
    user_msg = None
    for m in sample["messages"]:
        if m["role"] == "user":
            user_msg = m
            break
    assert user_msg is not None

    content = []
    for item in user_msg["content"]:
        if item["type"] == "image":
            content.append({
                "type": "image",
                "image": item["image"]
            })
        elif item["type"] == "text":
            text = item["text"].replace("/n", "\n")
            content.append({
                "type": "text",
                "text": text
            })
    return [{
        "role": "user",
        "content": content
    }]


@torch.no_grad()
def infer_one(sample, model, processor, max_new_tokens, do_sample, temperature, top_p):

    messages = build_messages(sample)

    # ===== 1. 构造文本 =====
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # ===== 2. 处理视觉输入（关键！！）=====
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        [messages],   # ⚠️ 必须是 [messages]
        return_video_kwargs=True,
        image_patch_size=16,
        return_video_metadata=True
    )
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=None,
        do_resize=False,
        return_tensors="pt",
        **video_kwargs
    ).to("cuda")
    # ===== 3. generate =====
    gen_ids = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False
    )
    prompt_len = inputs.input_ids.shape[1]
    out_ids = gen_ids[0]

    trimmed = out_ids[prompt_len:]

    output_text = processor.batch_decode(
        [trimmed],
        skip_special_tokens=True
    )[0]
    return output_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="merged 后模型路径")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=-1, help="只跑前 N 条，-1 表示全跑")
    args = parser.parse_args()

    maybe_make_parent_dir(args.output_jsonl)

    print(f"[Info] Loading model from: {args.model_path}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype="auto",
        device_map="auto"
    ).eval()

    processor = AutoProcessor.from_pretrained(args.model_path)

    data = load_jsonl(args.input_jsonl)
    if args.limit > 0:
        data = data[:args.limit]

    print(f"[Info] Loaded {len(data)} samples from {args.input_jsonl}")

    results = []
    for i, sample in enumerate(tqdm(data, desc="Infer")):
        out_sample = dict(sample)  # 保留原始全部字段
        try:
            pred = infer_one(
                sample=sample,
                model=model,
                processor=processor,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            out_sample["prediction"] = pred
            out_sample["infer_error"] = None
        except Exception as e:
            out_sample["prediction"] = ""
            out_sample["infer_error"] = str(e)

        results.append(out_sample)

    write_jsonl(args.output_jsonl, results)
    print(f"[Done] Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()