# -*- coding: utf-8 -*-
"""重建 genre_v7 的切分 → genre_v8（修复重复样本跨集泄漏）

发现（2026-12-13 回检）: `build_genre_v7.py` 的分组键是
    gkey + "|" + hash(text + str(i)) % 50
其中 i 是该行在配平池里的下标。同一个文本在配平阶段被 `random.choices` 抽到多次时
(每行下标不同) 会得到**不同的分组键**, 于是同一条文本同时落进 train 和 test。
实测泄漏: formal 41/191、instructional 88/192、descriptive 29/182、
colloquial 164/317 的 test 行为 train 里已存在的原文(<160 前缀完全相同)。

后果: 任何在该 train 上拟合的模型(尤其 P2 专用检测器)都能在 test 上"认出原文",
100% 召回 / 0% 误报是记忆而不是能力。P1 路由器的 0.9535 也被同一泄漏抬过,
所以本脚本只**重建切分**, 不重训任何模型, 让已有 ckpt 在干净切分上被重新评估。

做法:
  1. 读 v7 的 train/val/test 全部行 → 合并成一个池
  2. 按 (top, is_ai, normalize(text)) 去重, 完全相同的文本只留一条
  3. 分组键改为 gkey + "|" + hash(normalize(text)) % 50 —— 只依赖内容与来源,
     与下标无关, 因此重复文本必然同组, 不可能跨集
  4. 贪心分配整组到最缺份额的 split, 目标 70/10/20
输出: D:/ai_train/data/genre_v8/{train,val,test}.jsonl + split_report.json
"""
import collections
import hashlib
import json
import os
import random
import re

SRC = os.environ.get("GENRE_DIR_V7", r"D:/ai_train/data/genre_v7")
OUT = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")


def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


pool, seen = [], set()
raw = 0
for name in ("train", "val", "test"):
    for line in open(os.path.join(SRC, name + ".jsonl"), encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        raw += 1
        key = (r["top"], int(r["is_ai"]), norm(r["text"]))
        if key in seen:
            continue
        seen.add(key)
        pool.append(r)

print(f"raw rows {raw} -> deduped {len(pool)} (dropped {raw - len(pool)} duplicates)")

groups = collections.defaultdict(list)
for r in pool:
    groups[r["gkey"] + "|" + h(norm(r["text"]))[:8] + "|" + str(int(h(norm(r["text"])), 16) % 50)].append(r)

gk = sorted(groups)
random.Random(23).shuffle(gk)
tgt = {"train": 0.7, "val": 0.1, "test": 0.2}
sp = {k: [] for k in tgt}
sz = {k: 0 for k in tgt}
for k in gk:
    arr = groups[k]
    pick = min(sp, key=lambda s: (sz[s] - tgt[s] * len(pool)) / max(tgt[s] * len(pool), 1))
    sp[pick].extend(arr)
    sz[pick] += len(arr)

os.makedirs(OUT, exist_ok=True)
report = {"src": SRC, "raw": raw, "deduped": len(pool), "splits": {}, "leak_check": {}}
for name, arr in sp.items():
    random.Random(23).shuffle(arr)
    with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in arr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report["splits"][name] = {"n": len(arr),
                              "by_genre": dict(collections.Counter(r["top"] for r in arr))}
    print(f"{name}: {len(arr)} {dict(collections.Counter(r['top'] for r in arr))}")

# 泄漏自检: test 的原文是否出现在 train/val
tr_val = {norm(r["text"]) for r in sp["train"] + sp["val"]}
leak = sum(1 for r in sp["test"] if norm(r["text"]) in tr_val)
report["leak_check"] = {"test_rows": len(sp["test"]), "exact_dup_in_train_val": leak}
print(f"leak check: {leak}/{len(sp['test'])} test rows found verbatim in train/val")
assert leak == 0, "still leaking"

with open(os.path.join(OUT, "split_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("wrote", os.path.abspath(OUT))
