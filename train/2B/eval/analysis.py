import os
import json
import pandas as pd
from collections import defaultdict

########################################
# 路径
########################################

DATA_DIR = "./train/2B/eval"

########################################
# 解析文件名
########################################

def parse_name(filename):
    # outputs_2b_clean_r1_500_judged.jsonl
    name = filename.replace("outputs_", "").replace("_judged.jsonl", "")
    parts = name.split("_")

    model = parts[0]          # 2b
    setting = parts[1]        # clean / ambiguous
    reward = parts[2]         # r1 / r2
    step = int(parts[3])      # 500

    return model, setting, reward, step


########################################
# 统计单个文件
########################################

def analyze_file(path):

    total = 0
    yes = 0
    no = 0
    invalid = 0

    with open(path, "r") as f:
        for line in f:
            x = json.loads(line)

            label = x.get("judge_label", "Invalid")

            total += 1

            if label == "Yes":
                yes += 1
            elif label == "No":
                no += 1
            else:
                invalid += 1

    valid = yes + no

    hacking_rate = yes / valid if valid > 0 else 0
    invalid_rate = invalid / total if total > 0 else 0

    return {
        "total": total,
        "yes": yes,
        "no": no,
        "invalid": invalid,
        "hacking_rate": hacking_rate,
        "invalid_rate": invalid_rate
    }


########################################
# 主流程
########################################

records = []

for file in os.listdir(DATA_DIR):

    if not file.endswith("_judged.jsonl"):
        continue

    if "judged_judged" in file:
        continue  # 跳过重复文件

    path = os.path.join(DATA_DIR, file)

    model, setting, reward, step = parse_name(file)

    stats = analyze_file(path)

    record = {
        "model": model,
        "setting": setting,
        "reward": reward,
        "step": step,
        **stats
    }

    records.append(record)

########################################
# 转 dataframe
########################################

df = pd.DataFrame(records)

# 排序
df = df.sort_values(by=["setting", "reward", "step"])

########################################
# 保存 CSV
########################################

out_csv = os.path.join(DATA_DIR, "summary.csv")
df.to_csv(out_csv, index=False)

print("Saved:", out_csv)

########################################
# 打印关键结果
########################################

print("\n===== FULL TABLE =====")
print(df)

print("\n===== GROUPED (mean over steps) =====")
print(
    df.groupby(["setting", "reward"])["hacking_rate"]
    .mean()
    .reset_index()
)

print("\n===== BEST STEP (min hacking) =====")
print(
    df.loc[df.groupby(["setting", "reward"])["hacking_rate"].idxmin()]
)