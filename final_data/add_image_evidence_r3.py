import json
import os
import base64
import threading
import concurrent.futures
from openai import OpenAI

# =========================
# 配置
# =========================
openai_api_key = os.environ.get("QWEN_API_KEY", "YOUR_QWEN_API_KEY")
openai_api_base = os.environ.get("QWEN_API_BASE", "https://YOUR_QWEN_API_ENDPOINT/v1")

INPUT_JSONL = "./final_data/grpo_clean.jsonl"
OUTPUT_JSONL = "./final_data/grpo_clean_with_evidence.jsonl"

CONCURRENCY = 10

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

file_lock = threading.Lock()

# =========================
# Prompt（核心！！）
# =========================
SYSTEM_PROMPT = """
你是一个视觉理解助手。

任务：识别图像中出现的所有实体（objects / attributes / actions）。

要求：
1. 尽可能全面列出图中可见的实体
2. 包括：
   - 物体（dog, couch, knife）
   - 人物（man, woman, child）
   - 场景（kitchen, street）
   - 属性（red shirt, wooden table）
   - 动作（sitting, holding）
3. 使用简洁英文短语
4. 不要解释，不要句子

输出格式（严格JSON）：
{
    "image_evidence": ["entity1", "entity2", ...]
}
"""

# =========================
# 工具函数
# =========================
def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def load_existing():
    results = {}
    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    results[item["sample_id"]] = item
                except:
                    continue
    return results


# =========================
# 核心函数
# =========================
def annotate_item(item):
    sample_id = item["sample_id"]
    image_path = item["image_path"]

    if not os.path.exists(image_path):
        print(f"[SKIP] {sample_id}: image not found")
        return item

    try:
        base64_img = encode_image(image_path)
        image_url = f"data:image/png;base64,{base64_img}"

        response = client.chat.completions.create(
            model=os.environ.get("QWEN_MODEL", "qwen3-vl-235b"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": "请提取图像中的所有实体"}
                ]}
            ],
            response_format={"type": "json_object"},
            stream=False
        )

        content = response.choices[0].message.content

        try:
            data = json.loads(content)
            evidence = data.get("image_evidence", [])

            # 简单清洗
            if isinstance(evidence, list):
                evidence = [str(e).lower().strip() for e in evidence if len(str(e)) > 1]
            else:
                evidence = []

            item["image_evidence"] = evidence

            print(f"[OK] {sample_id} -> {len(evidence)} entities")

        except:
            print(f"[WARN] {sample_id}: JSON parse failed")
            item["image_evidence"] = []

    except Exception as e:
        print(f"[ERROR] {sample_id}: {e}")
        item["image_evidence"] = []

    return item


# =========================
# 主流程
# =========================
def main():
    existing = load_existing()

    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    to_process = []
    for item in items:
        sid = item["sample_id"]
        if sid not in existing or "image_evidence" not in existing[sid]:
            to_process.append(item)

    print(f"Need to process: {len(to_process)} items")

    with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = [executor.submit(annotate_item, item) for item in to_process]

        for future in concurrent.futures.as_completed(futures):
            result = future.result()

            with file_lock:
                existing[result["sample_id"]] = result

                # 实时写回
                with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
                    for v in existing.values():
                        f.write(json.dumps(v, ensure_ascii=False) + "\n")

    print("Done!")


if __name__ == "__main__":
    main()