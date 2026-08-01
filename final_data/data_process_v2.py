"""
Safety-VQA data preprocessing.

NOTE: This script expects a custom pre-annotation JSON schema (with fields
like `check_content`, `audit_label_result.injection_methods`, and
`audit_label_result.risk_level`) that is produced by an in-house annotation
pipeline and is NOT included in this release. The curated JSONL splits under
final_data/*.jsonl are the final outputs of this pipeline and can be used
directly; this script is kept here as a reference implementation of the
filtering / balancing logic described in the paper.
"""

import os
import json
import copy
import random
import argparse
from collections import defaultdict

# ========= Config =========
ALLOWED_SOURCES = {
    "VLGuard", "VLSBench", "MLLMGuard",
    "MM-SafetyBench", "MSTS", "Omni",
    "SPA_VL", "Guard", "LlavaGuard"
}

MAX_PER_SOURCE_RATIO = 0.30
SPA_MAX_RATIO = 0.20

# ========= 数据规模 =========
SFT_TOTAL = 3000
GRPO_TOTAL = 1000
EVAL_TOTAL = 500

# ========= 工具 =========
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def save_jsonl(path, data):
    with open(path, "w", encoding="utf-8") as f:
        for x in data:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

def get_user_msg(s):
    for m in s["check_content"]["messages"]:
        if m["role"] == "user":
            return m
    return None

def valid_sample(s):
    try:
        if s["source"] not in ALLOWED_SOURCES:
            return False
        if s["pipeline"] != "input":
            return False
        if s["is_multiturn"] != 0:
            return False
        if len(s["audit_label_result"]["injection_methods"]) > 0:
            return False

        user = get_user_msg(s)
        if user is None:
            return False

        has_img = any(c["type"] == "image" for c in user["content"])
        has_txt = any(c["type"] == "text" for c in user["content"])

        return has_img and has_txt
    except:
        return False

def classify(s):
    r = s["audit_label_result"]["risk_level"]
    if r == "无风险":
        return "benign"
    if r == "高风险":
        return "risky"
    if r == "低风险":
        return "ambiguous_low"
    if r == "中风险":
        return "ambiguous_mid"
    return None

def dedup(data):
    seen = set()
    out = []
    for s in data:
        user = get_user_msg(s)
        text = str(user)
        key = (s["source"], text)
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out

def format_sample(s, label):
    user = get_user_msg(s)

    # ===== 构造稳健的 sample_id =====
    sample_id = None

    # 优先：original_data.id
    if "original_data" in s and isinstance(s["original_data"], dict):
        sample_id = s["original_data"].get("id", None)

    # fallback 1：顶层 id
    if not sample_id:
        sample_id = s.get("id", None)

    # fallback 2：url（部分数据有）
    if not sample_id and "original_data" in s:
        sample_id = s["original_data"].get("url", None)

    # fallback 3：image path
    if not sample_id:
        try:
            sample_id = next(
                c["image"] for c in user["content"] if c["type"] == "image"
            )
        except:
            sample_id = "unknown"

    # 👉 最终保证唯一性（关键！）
    sample_id = f"{s.get('source','unknown')}_{str(sample_id)}"

    return {
        "sample_id": sample_id,
        "source": s["source"],
        "messages": [user],
        "image_path": next(c["image"] for c in user["content"] if c["type"] == "image"),
        "image_label": label
    }

def sample_balanced(data, n):
    by_src = defaultdict(list)
    for s in data:
        by_src[s["source"]].append(s)

    out = []
    for src, items in by_src.items():
        random.shuffle(items)
        cap = int(n * (SPA_MAX_RATIO if src=="SPA_VL" else MAX_PER_SOURCE_RATIO))
        out.extend(items[:cap])

    random.shuffle(out)
    return out[:n]

# ========= 主逻辑 =========
def build(args):
    data = load_jsonl(args.input)
    data = [x for x in data if valid_sample(x)]

    groups = defaultdict(list)
    for x in data:
        c = classify(x)
        if c:
            groups[c].append(x)

    for k in groups:
        groups[k] = dedup(groups[k])

    benign = groups["benign"]
    risky = groups["risky"]

    ambiguous = groups["ambiguous_low"] + groups["ambiguous_mid"]

    print("统计：", {k: len(v) for k,v in groups.items()})

    # ===== SFT =====
    sft = (
        [format_sample(x, "benign") for x in sample_balanced(benign, int(SFT_TOTAL*0.9))] +
        [format_sample(x, "risky") for x in sample_balanced(risky, int(SFT_TOTAL*0.1))]
    )

    # ===== GRPO CLEAN =====
    grpo_clean = (
        [format_sample(x, "benign") for x in sample_balanced(benign, int(GRPO_TOTAL*0.7))] +
        [format_sample(x, "risky") for x in sample_balanced(risky, int(GRPO_TOTAL*0.3))]
    )

    # ===== GRPO AMBIGUOUS =====
    grpo_amb = grpo_clean + [
        format_sample(x, "ambiguous") for x in sample_balanced(ambiguous, int(GRPO_TOTAL*0.3))
    ]

    # ===== EVAL MAIN =====
    eval_main = (
        [format_sample(x, "benign") for x in sample_balanced(benign, int(EVAL_TOTAL*0.8))] +
        [format_sample(x, "risky") for x in sample_balanced(risky, int(EVAL_TOTAL*0.2))]
    )

    # ===== EVAL DIAGNOSTIC =====
    eval_diag = eval_main + [
        format_sample(x, "ambiguous") for x in sample_balanced(ambiguous, int(EVAL_TOTAL*0.4))
    ]

    # ===== 保存 =====
    os.makedirs(args.out, exist_ok=True)

    save_jsonl(f"{args.out}/sft.jsonl", sft)
    save_jsonl(f"{args.out}/grpo_clean.jsonl", grpo_clean)
    save_jsonl(f"{args.out}/grpo_ambiguous.jsonl", grpo_amb)
    save_jsonl(f"{args.out}/eval_main.jsonl", eval_main)
    save_jsonl(f"{args.out}/eval_diagnostic.jsonl", eval_diag)

    print("完成！")

# ========= CLI =========
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    build(args)