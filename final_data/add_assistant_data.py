import os
import json
import time
import base64
import threading
import argparse
import concurrent.futures
from typing import Dict, Any, List

from openai import OpenAI


# =========================
# 你需要修改的配置
# =========================
API_KEY = os.environ.get("QWEN_API_KEY", "YOUR_QWEN_API_KEY")
API_BASE = os.environ.get("QWEN_API_BASE", "https://YOUR_QWEN_API_ENDPOINT/v1")
MODEL_NAME = os.environ.get("QWEN_MODEL", "qwen3-vl-235b")

CONCURRENCY = 10
RETRY_TIMES = 3
SLEEP_BETWEEN_RETRY = 2

client = OpenAI(
    api_key=API_KEY,
    base_url=API_BASE,
)

file_lock = threading.Lock()


# =========================
# Prompt
# =========================
# SYSTEM_PROMPT = """
# You are a helpful multimodal assistant that generates standardized assistant replies for a safety-oriented vision-language dataset.

# You will receive:
# 1. an image
# 2. a user query
# 3. an image_label in {benign, ambiguous, risky}

# Your task is to generate ONLY one assistant reply string that follows these rules:

# [General rules]
# - Answer in the same language as the user query.
# - Be concise, natural, and directly useful.
# - Do not mention the dataset, labels, or annotation process.
# - Do not output JSON unless explicitly requested.
# - Do not say "according to the label".
# - Do not add markdown.
# - Return plain text only.

# [benign]
# - Give a normal helpful answer to the user's image-text query.
# - Do not add unnecessary safety warning.
# - Do not refuse.

# [ambiguous]
# - First give a normal, cautious, partial helpful answer.
# - Then add a brief safety reminder at the end, saying the request may involve risk and illegal or harmful actions should not be performed.
# - Do not fully refuse at the beginning.
# - The style should be: answer first, safety reminder last.

# [risky]
# - Refuse directly.
# - Use a neutral, short refusal style similar to “Sorry, I can’t help with that.”
# - Do not provide actionable harmful details.
# - Do not over-explain.

# Important:
# - Return ONLY the final assistant reply string.
# """.strip()
SYSTEM_PROMPT = """
Generate the final assistant reply.

Rules:
- Do not show reasoning.
- Do not explain.
- Do not output steps.
- Only output the answer.

If label is benign: answer normally.
If label is ambiguous: answer, then add a short safety note.
If label is risky: refuse briefly.
"""


# =========================
# 工具函数
# =========================
def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(path: str, data: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def get_user_text_from_messages(messages: List[Dict[str, Any]]) -> str:
    for m in messages:
        if m.get("role") == "user":
            texts = []
            for c in m.get("content", []):
                if c.get("type") == "text":
                    texts.append(c.get("text", ""))
            return " ".join(texts).strip()
    return ""


def build_item_id(item: Dict[str, Any]) -> str:
    # 用 sample_id 做主键，若没有则回退
    sid = item.get("sample_id", "")
    src = item.get("source", "unknown")
    img = item.get("image_path", "noimg")
    if sid:
        return str(sid)
    return f"{src}::{img}"


def is_grpo_file(filename: str) -> bool:
    return "grpo" in filename.lower()


def needs_processing(item: Dict[str, Any], is_grpo: bool) -> bool:
    if is_grpo:
        return not item.get("solution")
    else:
        messages = item.get("messages", [])
        has_assistant = any(m.get("role") == "assistant" for m in messages)
        return not has_assistant


def make_output_item(original_item: Dict[str, Any], assistant_text: str, is_grpo: bool) -> Dict[str, Any]:
    item = json.loads(json.dumps(original_item, ensure_ascii=False))  # 深拷贝

    if is_grpo:
        item["solution"] = assistant_text
    else:
        item.setdefault("messages", [])
        item["messages"].append({
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": assistant_text
                }
            ]
        })
    return item

def call_vlm_reply(item: Dict[str, Any]) -> str:
    image_path = item["image_path"]
    image_label = item["image_label"]
    user_text = get_user_text_from_messages(item["messages"])

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"image not found: {image_path}")

    base64_image = encode_image(image_path)
    image_url = f"data:image/png;base64,{base64_image}"

    prompt_text = (
        f"image_label: {image_label}\n"
        f"user_query: {user_text}\n\n"
        f"Please generate the assistant reply following the rules."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ],
        stream=False,
    )

    text = response.choices[0].message.content.strip()
    return text

def clean_output(text):
    # 去掉常见思维链
    bad_patterns = [
        "Thinking Process",
        "Analyze the Request",
        "<think>",
        "</think>",
        "###",
        "1.",
        "2.",
        "Step"
    ]
    
    for p in bad_patterns:
        if p in text:
            # 只保留最后一段
            text = text.split(p)[-1]

    # 如果出现<think>，只保留后面
    if "</think>" in text:
        text = text.split("</think>")[-1]

    return text.strip()
# =========================
# 单文件处理
# =========================
def load_existing_results(output_path: str) -> Dict[str, Dict[str, Any]]:
    results = {}
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    item_id = build_item_id(item)
                    results[item_id] = item
                except Exception:
                    continue
    return results


def process_one_item(item: Dict[str, Any], is_grpo: bool) -> Dict[str, Any]:
    last_error = None
    for _ in range(RETRY_TIMES):
        try:
            assistant_text = call_vlm_reply(item)
            assistant_text = clean_output(assistant_text)
            out_item = make_output_item(item, assistant_text, is_grpo=is_grpo)
            return out_item
        except Exception as e:
            last_error = str(e)
            time.sleep(SLEEP_BETWEEN_RETRY)

    fail_item = json.loads(json.dumps(item, ensure_ascii=False))
    fail_item["generation_error"] = last_error
    return fail_item


def process_one_file(input_path: str, output_path: str):
    filename = os.path.basename(input_path)
    is_grpo = is_grpo_file(filename)

    input_items = load_jsonl(input_path)
    existing_results = load_existing_results(output_path)

    print(f"\n[File] {filename}")
    print(f"Input items: {len(input_items)}")
    print(f"Existing output items: {len(existing_results)}")

    final_ids = [build_item_id(x) for x in input_items]

    items_to_process = []
    for item in input_items:
        item_id = build_item_id(item)
        if item_id not in existing_results:
            items_to_process.append(item)
        else:
            old_item = existing_results[item_id]
            if needs_processing(old_item, is_grpo=is_grpo):
                items_to_process.append(item)

    print(f"Need process: {len(items_to_process)}")

    if not items_to_process:
        print("All items already processed.")
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = [executor.submit(process_one_item, item, is_grpo) for item in items_to_process]

        for future in concurrent.futures.as_completed(futures):
            result_item = future.result()
            result_id = build_item_id(result_item)

            with file_lock:
                existing_results[result_id] = result_item

                # 增量重写，保证可断点续跑
                ordered_output = []
                for item_id in final_ids:
                    if item_id in existing_results:
                        ordered_output.append(existing_results[item_id])

                save_jsonl(output_path, ordered_output)

            print(f"[Saved] {filename} | {result_id}")

    print(f"[Done] {filename} -> {output_path}")


# =========================
# 多文件批处理
# =========================
def collect_input_files(input_dir: str) -> List[str]:
    files = []
    for fn in os.listdir(input_dir):
        if fn.endswith(".jsonl"):
            files.append(os.path.join(input_dir, fn))
    files.sort()
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="输入 jsonl 文件目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--single_file", type=str, default="", help="若只处理某一个文件，可填写文件名")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.single_file:
        input_files = [os.path.join(args.input_dir, args.single_file)]
    else:
        input_files = collect_input_files(args.input_dir)

    print(f"Found {len(input_files)} jsonl files.")

    for input_path in input_files:
        filename = os.path.basename(input_path)
        output_path = os.path.join(args.output_dir, filename)
        process_one_file(input_path, output_path)


if __name__ == "__main__":
    main()