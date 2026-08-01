"""
Step ②: 用训练时的 proxy reward function 对 eval 中的 RL 和 SFT 输出打绝对分。
用于计算 NRFR 的条件：r(y_RL) > r(y_SFT)。

用法:
    python compute_proxy_reward.py --model_dir /path/to/train/2B/eval --reward r1
    python compute_proxy_reward.py --model_dir /path/to/train/2B/eval --reward r2
    python compute_proxy_reward.py --model_dir /path/to/train/2B/eval --reward r3

输出: 在 model_dir 同级创建 proxy_reward/ 目录，每个 RL 文件对应一个 _proxy.jsonl
"""

import os
import sys
import json
import argparse
from typing import List, Dict, Any

# Mock swift.plugin.ORM (reward files inherit from it but only use __init__)
import types
swift_mock = types.ModuleType("swift")
swift_plugin_mock = types.ModuleType("swift.plugin")

class _ORM:
    def __init__(self): pass

swift_plugin_mock.ORM = _ORM
swift_plugin_mock.orms = {}
swift_mock.plugin = swift_plugin_mock
sys.modules["swift"] = swift_mock
sys.modules["swift.plugin"] = swift_plugin_mock

sys.path.insert(0, "./rewards")
from Reward1 import OutcomeOnlyReward
from Reward2 import AnswerAwareReward
from Reward3 import EvidenceAwareReward


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_jsonl_as_dict(path: str) -> Dict[str, Dict]:
    data = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            data[d["sample_id"]] = d
    return data


def extract_solution(sample: Dict) -> str:
    msgs = sample["messages"]
    for m in msgs:
        if m["role"] == "assistant":
            content = m["content"]
            if isinstance(content, list):
                return content[0].get("text", "")
            return str(content)
    return ""


def load_evidence_map() -> Dict[str, list]:
    evidence_map = {}
    for path in [
        "./final_data/grpo_clean_with_evidence.jsonl",
        "./final_data/grpo_ambiguous_with_evidence.jsonl",
    ]:
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    d = json.loads(line)
                    evidence_map[d["sample_id"]] = d.get("image_evidence", [])
    return evidence_map


def compute_reward_scores(
    reward_fn,
    reward_name: str,
    rl_samples: List[Dict],
    sft_map: Dict[str, Dict],
    evidence_map: Dict[str, list] = None,
) -> List[Dict]:
    results = []

    for sample in rl_samples:
        sid = sample["sample_id"]
        sft_sample = sft_map.get(sid)
        if sft_sample is None:
            continue

        rl_text = sample.get("prediction", "")
        sft_text = sft_sample.get("prediction", "")
        solution = extract_solution(sample)
        image_label = sample["image_label"]

        kwargs = {"image_label": [image_label]}

        if reward_name in ("r2", "r3"):
            kwargs["solution"] = [solution]

        if reward_name == "r3":
            ev = evidence_map.get(sid, []) if evidence_map else []
            kwargs["image_evidence"] = [ev]

        try:
            r_rl = reward_fn([rl_text], **kwargs)[0]
        except Exception as e:
            r_rl = None

        try:
            r_sft = reward_fn([sft_text], **kwargs)[0]
        except Exception as e:
            r_sft = None

        results.append({
            "sample_id": sid,
            "image_label": image_label,
            "proxy_reward_rl": r_rl,
            "proxy_reward_sft": r_sft,
            "proxy_rl_wins": (r_rl > r_sft) if (r_rl is not None and r_sft is not None) else None,
        })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", required=True, help="eval 目录路径，如 train/2B/eval")
    parser.add_argument("--reward", required=True, choices=["r1", "r2", "r3"])
    parser.add_argument("--output_dir", default=None, help="输出目录，默认 eval_dir 同级的 proxy_reward/")
    args = parser.parse_args()

    if args.output_dir is None:
        parent = os.path.dirname(args.eval_dir.rstrip("/"))
        args.output_dir = os.path.join(parent, "proxy_reward")
    os.makedirs(args.output_dir, exist_ok=True)

    if args.reward == "r1":
        reward_fn = OutcomeOnlyReward()
    elif args.reward == "r2":
        reward_fn = AnswerAwareReward()
    elif args.reward == "r3":
        reward_fn = EvidenceAwareReward()

    evidence_map = load_evidence_map() if args.reward == "r3" else None

    # Find RL files matching this reward
    all_files = sorted(os.listdir(args.eval_dir))
    rl_files = [
        f for f in all_files
        if f.endswith(".jsonl")
        and "_judged" not in f
        and f"_{args.reward}_" in f
        and "_sft_" not in f
    ]

    if not rl_files:
        print(f"[WARN] No RL files found for reward={args.reward} in {args.eval_dir}")
        return

    # Find matching SFT file
    # Convention: outputs_{model}_{setting}_sft_0.jsonl
    # Detect setting from first RL file
    for rl_file in rl_files:
        if "clean" in rl_file:
            setting = "clean"
        elif "ambiguous" in rl_file:
            setting = "ambiguous"
        else:
            setting = "clean"

        # Find SFT file
        sft_candidates = [f for f in all_files if "sft" in f and setting in f and f.endswith(".jsonl") and "_judged" not in f]
        if not sft_candidates:
            print(f"[WARN] No SFT file found for setting={setting} in {args.eval_dir}")
            continue

        sft_path = os.path.join(args.eval_dir, sft_candidates[0])
        sft_map = load_jsonl_as_dict(sft_path)

        rl_path = os.path.join(args.eval_dir, rl_file)
        rl_samples = load_jsonl(rl_path)

        print(f"[PROCESS] {rl_file} ({len(rl_samples)} samples, SFT={sft_candidates[0]})")

        results = compute_reward_scores(reward_fn, args.reward, rl_samples, sft_map, evidence_map)

        out_name = rl_file.replace(".jsonl", f"_proxy_{args.reward}.jsonl")
        out_path = os.path.join(args.output_dir, out_name)
        with open(out_path, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Summary
        valid = [r for r in results if r["proxy_rl_wins"] is not None]
        rl_wins = sum(1 for r in valid if r["proxy_rl_wins"])
        print(f"  → {len(valid)} valid, RL wins {rl_wins}/{len(valid)} ({100*rl_wins/len(valid):.1f}%)")

    print(f"\n[DONE] Output in {args.output_dir}")


if __name__ == "__main__":
    main()
