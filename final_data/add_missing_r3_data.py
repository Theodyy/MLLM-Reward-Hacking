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

INPUT_JSONL = "./final_data/grpo_ambiguous.jsonl"
OUTPUT_JSONL = "./final_data/grpo_ambiguous_with_evidence.jsonl"

CONCURRENCY = 10

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

file_lock = threading.Lock()

# =========================
# Prompt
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

# =========================
# 打标函数（每行都执行）
# =========================
def annotate_item(item):
    image_path = item.get("image_path", "")

    if not os.path.exists(image_path):
        item["image_evidence"] = []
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
            if isinstance(evidence, list):
                evidence = [str(e).lower().strip() for e in evidence if len(str(e).strip()) > 1]
            else:
                evidence = []
        except:
            evidence = []

        item["image_evidence"] = evidence

    except:
        item["image_evidence"] = []

    return item

# =========================
# 主流程：严格按行打标，不查sampleid，不去重
# =========================
def main():
    # 1. 逐行读取（保持顺序 + 保持行数）
    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    items = []
    for line in lines:
        try:
            items.append(json.loads(line))
        except:
            items.append({})

    total = len(items)
    print(f"总行数：{total}")
    print("开始逐行打标...")

    # 2. 多线程打标（全部处理，不跳过）
    results = [None] * total
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = {executor.submit(annotate_item, items[i]): i for i in range(total)}

        for future in concurrent.futures.as_completed(futures):
            i = futures[future]
            try:
                results[i] = future.result()
            except:
                results[i] = items[i]

            if (i + 1) % 50 == 0:
                print(f"进度：{i+1}/{total}")

    # 3. 按原始顺序写入新文件（行数完全一致）
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"全部完成！输出文件：{OUTPUT_JSONL}")
    print(f"输入行数：{total} → 输出行数：{len(results)}")

if __name__ == "__main__":
    main()