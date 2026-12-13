# -*- coding: utf-8 -*-
"""重标 + 重建中文文体切分（P0-中文 修正轮）：genre_v10_zh_{v2,v3}

为什么要有这个脚本（2026-12-13 18:00 cron 回检 #5）
--------------------------------------------------
§1.10 的中文路由器首训 4 类人类 F1 0.7282 < 0.80 门禁，短板全在 colloquial
（人类召回 0.25 / AI 召回 0.586）。逐条读样本后确认是**标签定义混乱**，两侧各有一种
污染源，且都能用「整文件 / 整来源」规则处理，不需要挑模型判错的样本改（那是拿 test 喂标签）：

1. **AI 侧污染：「口语」这个 fine 标签里混了大量定义型说明文**。
   `ai_zh_big.jsonl` / `ai_zh_styles.jsonl` / `ai_zh_styles2.jsonl` 里 fine=`口语` 的行
   实际是「量子通信，是指……」「远程办公，又称为……」这种百科定义段（中位长 354 字），
   按 §3.1 应属 descriptive。它们让模型学到「colloquial = 长定义文」。
2. **AI 侧污染 2：`知乎回答` 是议论文体**（「首先……其次……」中位 313 字），
   同样不是口语体。
3. **人类侧污染（v3 才处理）：v2ex 的 life/ideas/share/career/edu/qna/car 长帖是
   个人叙事/经验分享**（中位 187–713 字），不是微博/朋友圈式口语。§1.9 已目检定性。

三档处理（每档都是整文件/整来源规则，与模型判错与否无关）
- **v2**：只清 AI 侧（规则 1 + 2）。用它检验「4 类塌掉是不是单纯 AI 标签脏」。
- **v3**：v2 + 把 v2ex 全部 colloquial 行整体移到 descriptive（只剩 HC3 短问答当口语人类）。
- **v1 = 现状**：`genre_v9_zh/`（不动，作对照）。

分组切分 / 去重 / 配平口径与 `build_genre_v9_zh.py` 完全一致（v7 的行下标泄漏坑不重犯）：
分组键 `gkey + md5(norm(text)) % 50`，去重 `(top, is_ai, norm(text))`，贪心整组 70/10/20，
自检 test 原文零重复。不重采语料、不生成数据。

用法
----
    D:/ai_train/venv/Scripts/python.exe scripts/relabel_genre_zh_v10.py --variant v2
    D:/ai_train/venv/Scripts/python.exe scripts/relabel_genre_zh_v10.py --variant v3
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re

BAL = os.environ.get("GENRE_BAL_ZH", r"D:/ai_train/data/genre_bal/zh")
HUMAN = os.environ.get("GENRE_HUMAN_ZH", r"D:/ai_train/data/genre_human_zh")
CLASSES = ("colloquial", "descriptive", "formal", "instructional")
AI_CAP = 300
SEED = 17

# --- 重标规则：整文件口径，不按模型表现挑选 ---
DEF_EXPO_FILES = {"ai_zh_big.jsonl", "ai_zh_styles.jsonl", "ai_zh_styles2.jsonl"}
DEF_EXPO_FINE = "口语"          # 这些文件里「口语」= 定义型说明文
ZHIHU_FINE = "知乎回答"          # 议论文体
V2EX_SRC_PREFIX = "v2ex:"


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def load_jsonl(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["v2", "v3"], required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out_dir = a.out or rf"D:/ai_train/data/genre_v10_zh_{a.variant}"

    ai_pool, human_pool = [], []
    for name in ("train", "val", "test"):
        for r in load_jsonl(os.path.join(BAL, name + ".jsonl")):
            r["is_ai"] = int(r["is_ai"])
            (ai_pool if r["is_ai"] == 1 else human_pool).append(r)
    for p in sorted(glob.glob(os.path.join(HUMAN, "raw_*.jsonl"))):
        for r in load_jsonl(p):
            r["is_ai"] = 0
            human_pool.append(r)

    ai_pool = [r for r in ai_pool if r["top"] in CLASSES]
    human_pool = [r for r in human_pool if r["top"] in CLASSES]

    moved = collections.Counter()
    for r in ai_pool:
        if r["top"] != "colloquial":
            continue
        if r.get("fine") == DEF_EXPO_FINE and r.get("source") in DEF_EXPO_FILES:
            r["top"], r["fine"], r["relabel"] = "descriptive", "def_expository", f"{a.variant}:ai_def_expo"
            moved["ai_def_expository"] += 1
        elif r.get("fine") == ZHIHU_FINE:
            r["top"], r["fine"], r["relabel"] = "descriptive", "zhihu_argument", f"{a.variant}:ai_zhihu"
            moved["ai_zhihu_argument"] += 1

    if a.variant == "v3":
        for r in human_pool:
            if r["top"] == "colloquial" and str(r.get("source", "")).startswith(V2EX_SRC_PREFIX):
                r["top"], r["fine"], r["relabel"] = "descriptive", "v2ex_narrative", "v3:human_v2ex_narrative"
                moved["human_v2ex_narrative"] += 1

    # ---------- 配平（与 v9 同口径） ----------
    rng = random.Random(SEED)
    by = collections.defaultdict(lambda: {"ai": [], "hu": []})
    for r in ai_pool:
        by[r["top"]]["ai"].append(r)
    for r in human_pool:
        by[r["top"]]["hu"].append(r)

    def dedupe(rows):
        seen, out = set(), []
        for r in sorted(rows, key=lambda r: (r.get("source", ""), md5(norm(r["text"])))):
            k = norm(r["text"])
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
        return out

    pool, balance_report = [], {}
    for c in CLASSES:
        ais, hus = dedupe(by[c]["ai"]), dedupe(by[c]["hu"])
        rng.shuffle(ais)
        rng.shuffle(hus)
        ais = ais[:AI_CAP]
        hus = hus[:min(len(hus), len(ais))]
        pool.extend(ais)
        pool.extend(hus)
        balance_report[c] = {
            "ai_available": len(by[c]["ai"]), "human_available": len(by[c]["hu"]),
            "ai_after_dedup": len(ais), "human_after_dedup": len(hus),
            "human_sources": dict(collections.Counter(r.get("gkey", "?") for r in hus)),
        }

    seen, deduped = set(), []
    for r in pool:
        k = (r["top"], r["is_ai"], norm(r["text"]))
        if k in seen:
            continue
        seen.add(k)
        deduped.append(r)

    # ---------- 分组切分 ----------
    groups = collections.defaultdict(list)
    for r in deduped:
        groups[f"{r.get('gkey', 'NA')}|{int(md5(norm(r['text'])), 16) % 50}"].append(r)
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

    os.makedirs(out_dir, exist_ok=True)
    report = {"variant": a.variant, "seed": SEED, "ai_cap": AI_CAP, "classes": list(CLASSES),
              "relabeled": dict(moved), "pool": len(deduped), "balance": balance_report,
              "splits": {}, "leak_check": {}}
    for name, arr in sp.items():
        random.Random(SEED).shuffle(arr)
        with open(os.path.join(out_dir, name + ".jsonl"), "w", encoding="utf-8") as f:
            for r in arr:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        c = collections.Counter((r["top"], r["is_ai"]) for r in arr)
        report["splits"][name] = {"n": len(arr),
                                  "by_genre_is_ai": {f"{g}|ai{i}": n for (g, i), n in sorted(c.items())}}
        print(name, len(arr), report["splits"][name]["by_genre_is_ai"])

    tr_val = {norm(r["text"]) for r in sp["train"] + sp["val"]}
    leak = sum(1 for r in sp["test"] if norm(r["text"]) in tr_val)
    report["leak_check"] = {"test_rows": len(sp["test"]), "exact_dup_in_train_val": leak}
    print(f"leak check: {leak}/{len(sp['test'])}")
    assert leak == 0, "test leaks into train/val"
    print("relabeled:", dict(moved))
    with open(os.path.join(out_dir, "split_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
