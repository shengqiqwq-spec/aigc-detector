# -*- coding: utf-8 -*-
"""构建中文文体数据集切分 genre_v9_zh（P0-中文 步骤 5）

背景
----
`genre_bal/zh/` 里的 AI 侧够用，但人类侧只有 colloquial 116 条（HC3 真人问答），
formal/descriptive/instructional 三类人类为 0 → 训出来的"文体路由器"会退化成 AI 检测器
（§1.3 陷阱 / §7 门禁 3）。2026-12-13 采集的 `genre_human_zh/`（v2ex 真人 765 条，
4 类各 ≥151）就是补这个缺口。

本脚本只做"合并 + 去重 + 分组切分"，不重训、不生成、不重采任何语料。

关键约束（都是 v7 踩过的坑）
--------------------------
1. 分组键只依赖**内容与来源**：`gkey + hash(norm(text)) % 50`。
   绝不含行下标——v7 的 `hash(text + str(i))` 让重复行跨进了 train/test，
   造出 P2 专用检测器 100% 召回 / 0% 误报的假成果（见 §1.8）。
2. 去重键 `(top, is_ai, norm(text))`，重复只留一条。
3. 贪心整组分配 70/10/20，自检 `test ∩ (train∪val) == 0`（原文精确重复）。
4. 剔除 academic：中文 AI 侧只有 49+8+10 条、人类侧 0 条，训练它等于让模型
   把"学术"学成"AI"，与英文同口径剔除。
5. 配平：每类 AI 上限 300（超出按种子抽样），人类取 min(可用, 该类 AI 条数)，
   保证"文体"与"is_ai"不再高度混淆（§1.5 门禁 3 的数据侧前提）。

输出
----
`D:/ai_train/data/genre_v9_zh/{train,val,test}.jsonl` + `split_report.json`
"""
import collections
import glob
import hashlib
import json
import os
import random
import re

BAL = os.environ.get("GENRE_BAL_ZH", r"D:/ai_train/data/genre_bal/zh")
HUMAN = os.environ.get("GENRE_HUMAN_ZH", r"D:/ai_train/data/genre_human_zh")
OUT = os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh")

CLASSES = ("colloquial", "descriptive", "formal", "instructional")  # academic 剔除
AI_CAP = 300
SEED = 17


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def load_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ---------- 1. 收池 ----------
ai_pool, human_pool = [], []
for name in ("train", "val", "test"):
    for r in load_jsonl(os.path.join(BAL, name + ".jsonl")):
        r["is_ai"] = int(r["is_ai"])
        (ai_pool if r["is_ai"] == 1 else human_pool).append(r)

n_bal_human = len(human_pool)
for p in sorted(glob.glob(os.path.join(HUMAN, "raw_*.jsonl"))):
    for r in load_jsonl(p):
        r["is_ai"] = 0
        human_pool.append(r)

# 只保留 4 个顶层类
ai_pool = [r for r in ai_pool if r["top"] in CLASSES]
human_pool = [r for r in human_pool if r["top"] in CLASSES]

# ---------- 2. 配平（按类、按种子抽样） ----------
rng = random.Random(SEED)
by = collections.defaultdict(lambda: {"ai": [], "hu": []})
for r in ai_pool:
    by[r["top"]]["ai"].append(r)
for r in human_pool:
    by[r["top"]]["hu"].append(r)

pool = []
balance_report = {}
for c in CLASSES:
    ais, hus = by[c]["ai"], by[c]["hu"]
    # 去重（同文本只留一条），保持确定性顺序
    def dedupe(rows):
        seen, out = set(), []
        for r in sorted(rows, key=lambda r: (r.get("source", ""), md5(norm(r["text"])))):
            k = norm(r["text"])
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
        return out

    ais, hus = dedupe(ais), dedupe(hus)
    rng.shuffle(ais)
    rng.shuffle(hus)
    ais = ais[:AI_CAP]
    n_hu = min(len(hus), len(ais))
    hus = hus[:n_hu]
    pool.extend(ais)
    pool.extend(hus)
    balance_report[c] = {
        "ai_available": len(by[c]["ai"]), "human_available": len(by[c]["hu"]),
        "ai_after_dedup": len(ais), "human_after_dedup": len(hus),
        "ai_used": len(ais), "human_used": len(hus),
        "human_sources": dict(collections.Counter(r.get("gkey", "?") for r in hus)),
    }

# 全局再按 (top, is_ai, norm) 去重一次（AI 与人类之间理论上不会重复，防一手）
seen, deduped = set(), []
for r in pool:
    k = (r["top"], r["is_ai"], norm(r["text"]))
    if k in seen:
        continue
    seen.add(k)
    deduped.append(r)
print(f"balance pool {len(pool)} -> deduped {len(deduped)}")

# ---------- 3. 分组切分 ----------
groups = collections.defaultdict(list)
for r in deduped:
    g = f"{r.get('gkey', 'NA')}|{int(md5(norm(r['text'])), 16) % 50}"
    groups[g].append(r)

gk = sorted(groups)
random.Random(SEED + 6).shuffle(gk)
tgt = {"train": 0.7, "val": 0.1, "test": 0.2}
sp = {k: [] for k in tgt}
sz = {k: 0 for k in tgt}
N = len(deduped)
for k in gk:
    arr = groups[k]
    pick = min(sp, key=lambda s: (sz[s] - tgt[s] * N) / max(tgt[s] * N, 1))
    sp[pick].extend(arr)
    sz[pick] += len(arr)

# ---------- 4. 写盘 + 自检 ----------
os.makedirs(OUT, exist_ok=True)
report = {
    "src_bal": BAL, "src_human": HUMAN, "seed": SEED, "ai_cap": AI_CAP,
    "classes": list(CLASSES), "bal_human_rows_ignored_in_count": n_bal_human,
    "pool": len(deduped), "balance": balance_report, "splits": {}, "leak_check": {},
}
for name, arr in sp.items():
    random.Random(SEED).shuffle(arr)
    with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in arr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report["splits"][name] = {
        "n": len(arr),
        "by_genre": dict(collections.Counter(r["top"] for r in arr)),
        "by_genre_is_ai": {f"{g}|ai{a}": n for (g, a), n in
                           sorted(collections.Counter((r["top"], r["is_ai"]) for r in arr).items())},
    }
    print(f"{name}: {len(arr)} {report['splits'][name]['by_genre_is_ai']}")

tr_val = {norm(r["text"]) for r in sp["train"] + sp["val"]}
leak = sum(1 for r in sp["test"] if norm(r["text"]) in tr_val)
report["leak_check"] = {"test_rows": len(sp["test"]), "exact_dup_in_train_val": leak}
print(f"leak check: {leak}/{len(sp['test'])} test rows verbatim in train/val")
assert leak == 0, "test leaks into train/val"

# 分组键与行序无关自检：同文本 + 同来源 → 同组
gmap = {}
for r in deduped:
    key = (r.get("gkey", "NA"), norm(r["text"]))
    gid = f"{r.get('gkey', 'NA')}|{int(md5(norm(r['text'])), 16) % 50}"
    assert gmap.setdefault(key, gid) == gid, "group key depends on row order"

with open(os.path.join(OUT, "split_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("wrote", os.path.abspath(OUT))
