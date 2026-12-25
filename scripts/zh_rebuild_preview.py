# -*- coding: utf-8 -*-
"""中文切分「重建预演」：去重修复（§1.46）+ 暂存 313 条并入，各会买到什么（只读）

回检#54 查实 `genre_v9_zh` 有 11 组跨切分近重复（`ai_zh_blindspots.jsonl` 与
`ai_zh_blindspots_clean.jsonl` 是同一批文本的 raw / clean 两份，逐字不等、前 160 字
相同、gkey 带不同文件名 → 不同组 → 分到切分两侧）；§1.34 又攒了 150 条豆瓣短评 +
163 条通知暂存、未并入。两件事都要「重建中文切分」才生效，但**没人量过重建后的
数字长什么样**。本脚本在内存里跑三条臂，口径与 `build_genre_v9_zh.py` 逐行一致：

  A0  现规则重建（逐字去重）        → 必须**逐行复现**冻结切分（证明重建器忠实）
  A1  A0 + 去重键改「归一化前 160 字」 → 跨切分近重复应降到 0（§1.46 的修法）
  A2  A1 + 并入暂存 313（豆瓣 150→colloquial 人类 / 通知 163→formal 人类）

每臂都用 `train_genre_zh_v1.py` 的**同一超参网格**（只在 val 上选，test 只报告）
重训 4 类路由器，另做一份 3 类（剔 colloquial）对照。只报告 macro / acc /
AI F1 / 人类 F1 / gap 与门禁 3 判定，不落盘任何模型。

只读：不写 `genre_v9_zh` / `genre_human_zh` / `zh_gap_candidates` / `ckpt`，
唯一写操作 = `docs/zh_rebuild_preview.json`（可用 `--out` 改到别处）。
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
from difflib import SequenceMatcher

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAL = os.environ.get("GENRE_BAL_ZH", r"D:/ai_train/data/genre_bal/zh")
HUMAN = os.environ.get("GENRE_HUMAN_ZH", r"D:/ai_train/data/genre_human_zh")
STAGED = os.environ.get("ZH_GAP_CANDIDATES", r"D:/ai_train/data/zh_gap_candidates")
FROZEN = os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh")
OUT = os.path.join(HERE, "docs", "zh_rebuild_preview.json")

CLASSES = ("colloquial", "descriptive", "formal", "instructional")
AI_CAP = 300
SEED = 17
PREFIX = 160            # §1.46 的近重复口径：归一化后前 160 字
NEARDUP_SIM = 0.95      # 全文相似度 ≥0.95 记一条跨切分泄漏
GRID = [
    dict(ngram=(2, 5), max_features=300000, min_df=1, C=C) for C in (8, 10, 16)
] + [
    dict(ngram=(2, 4), max_features=120000, min_df=2, C=C) for C in (4, 10, 30)
] + [
    dict(ngram=(2, 5), max_features=80000, min_df=2, C=C) for C in (10, 30)
]


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", str(t).strip().lower())


def load_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dedupe(rows, prefix):
    """同 `build_genre_v9_zh.py` 的 dedupe，只多一个「去重键用前 160 字」开关。"""
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: (r.get("source", ""), md5(norm(r["text"])))):
        k = norm(r["text"])[:PREFIX] if prefix else norm(r["text"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def build_split(dedupe_prefix=False, with_staged=False, split_shuf=SEED + 6, row_shuf=SEED):
    """回填 `build_genre_v9_zh.py` 的收池 → 配平 → 分组切分，只在内存里。

    `split_shuf` / `row_shuf` 默认就是 builder 的两个种子（SEED+6 / SEED）；
    只换这两个 = 同池同配平、只换分组分配的随机性（用来量「切分噪声」）。
    """
    ai_pool, human_pool = [], []
    for name in ("train", "val", "test"):
        for r in load_jsonl(os.path.join(BAL, name + ".jsonl")):
            r["is_ai"] = int(r["is_ai"])
            (ai_pool if r["is_ai"] == 1 else human_pool).append(r)
    for p in sorted(glob.glob(os.path.join(HUMAN, "raw_*.jsonl"))):
        for r in load_jsonl(p):
            r["is_ai"] = 0
            human_pool.append(r)
    staged_files = []
    if with_staged:
        for fn in ("douban_short.jsonl", "notice_formal.jsonl"):
            fp = os.path.join(STAGED, fn)
            rows = load_jsonl(fp)
            for r in rows:
                r["is_ai"] = int(r.get("is_ai", 0))
            human_pool.extend(rows)
            staged_files.append({"file": fn, "n": len(rows)})

    ai_pool = [r for r in ai_pool if r["top"] in CLASSES]
    human_pool = [r for r in human_pool if r["top"] in CLASSES]

    rng = random.Random(SEED)
    by = collections.defaultdict(lambda: {"ai": [], "hu": []})
    for r in ai_pool:
        by[r["top"]]["ai"].append(r)
    for r in human_pool:
        by[r["top"]]["hu"].append(r)

    pool = []
    balance = {}
    for c in CLASSES:
        ais = dedupe(by[c]["ai"], dedupe_prefix)
        hus = dedupe(by[c]["hu"], dedupe_prefix)
        rng.shuffle(ais)
        rng.shuffle(hus)
        ais = ais[:AI_CAP]
        hus = hus[:min(len(hus), len(ais))]
        pool.extend(ais)
        pool.extend(hus)
        balance[c] = {"ai_used": len(ais), "human_used": len(hus)}

    seen, deduped = set(), []
    for r in pool:
        k = (r["top"], r["is_ai"], norm(r["text"]))
        if k in seen:
            continue
        seen.add(k)
        deduped.append(r)

    groups = collections.defaultdict(list)
    for r in deduped:
        g = "%s|%d" % (r.get("gkey", "NA"), int(md5(norm(r["text"])), 16) % 50)
        groups[g].append(r)
    gk = sorted(groups)
    random.Random(split_shuf).shuffle(gk)
    tgt = {"train": 0.7, "val": 0.1, "test": 0.2}
    sp = {k: [] for k in tgt}
    sz = {k: 0 for k in tgt}
    N = len(deduped)
    for k in gk:
        arr = groups[k]
        pick = min(sp, key=lambda s: (sz[s] - tgt[s] * N) / max(tgt[s] * N, 1))
        sp[pick].extend(arr)
        sz[pick] += len(arr)
    for name, arr in sp.items():
        random.Random(row_shuf).shuffle(arr)
    return sp, {"pool": len(deduped), "balance": balance, "staged_files": staged_files}


def exact_leak(sp):
    tr_val = {norm(r["text"]) for r in sp["train"] + sp["val"]}
    return sum(1 for r in sp["test"] if norm(r["text"]) in tr_val)


def neardup_cross(sp):
    buckets = collections.defaultdict(list)
    for name in ("train", "val", "test"):
        for r in sp[name]:
            buckets[norm(r["text"])[:PREFIX]].append((name, r))
    hits = []
    for rows in buckets.values():
        if len({s for s, _ in rows}) < 2:
            continue
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                sa, ra = rows[i]
                sb, rb = rows[j]
                if sa == sb:
                    continue
                sim = SequenceMatcher(None, ra["text"], rb["text"]).ratio()
                if sim >= NEARDUP_SIM:
                    hits.append(round(sim, 4))
    return hits


def _split_xy(sp, name, exclude):
    xs, ys, ais = [], [], []
    for r in sp[name]:
        if r["top"] in exclude:
            continue
        xs.append(r["text"])
        ys.append(r["top"])
        ais.append(int(r["is_ai"]))
    return xs, ys, np.array(ais)


def train_eval(sp, exclude=()):
    """`train_genre_zh_v1.py` 同一网格：只在 val 上选，test 只报告。"""
    exclude = set(exclude)
    xtr, ytr, _ = _split_xy(sp, "train", exclude)
    xv, yv, _ = _split_xy(sp, "val", exclude)
    xte, yte, ate = _split_xy(sp, "test", exclude)
    best = None
    for g in GRID:
        vec = TfidfVectorizer(analyzer="char", ngram_range=g["ngram"], sublinear_tf=True,
                              max_features=g["max_features"], min_df=g["min_df"])
        clf = LogisticRegression(C=g["C"], max_iter=2000, class_weight="balanced")
        clf.fit(vec.fit_transform(xtr), ytr)
        vf1 = f1_score(yv, clf.predict(vec.transform(xv)), average="macro")
        if best is None or vf1 > best[0]:
            best = (vf1, g, vec, clf)
    vf1, gbest, vec, clf = best
    pred = clf.predict(vec.transform(xte))
    yte_a = np.array(yte)
    ai_mask = ate == 1
    ai_f1 = f1_score(yte_a[ai_mask], pred[ai_mask], average="macro")
    hu_f1 = f1_score(yte_a[~ai_mask], pred[~ai_mask], average="macro")
    per = {}
    for cls in sorted(set(yte)):
        m = yte_a == cls
        per[cls] = {
            "n_ai": int(((ate == 1) & m).sum()), "n_human": int(((ate == 0) & m).sum()),
            "recall_ai": round(float((pred[m & ai_mask] == cls).mean()) if (m & ai_mask).sum() else 0.0, 4),
            "recall_human": round(float((pred[m & ~ai_mask] == cls).mean()) if (m & ~ai_mask).sum() else 0.0, 4),
        }
    return {
        "excluded": sorted(exclude),
        "sizes": {"train": len(xtr), "val": len(xv), "test": len(xte)},
        "selected": {"ngram": list(gbest["ngram"]), "max_features": gbest["max_features"],
                     "min_df": gbest["min_df"], "C": gbest["C"], "val_macro_f1": round(float(vf1), 4)},
        "macro_f1": round(float(f1_score(yte, pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "ai_f1": round(float(ai_f1), 4),
        "human_f1": round(float(hu_f1), 4),
        "gap": round(float(ai_f1 - hu_f1), 4),
        "gate3": {
            "human_f1_ge_080": bool(hu_f1 >= 0.80),
            "ai_f1_ge_080": bool(ai_f1 >= 0.80),
            "gap_le_015": bool((ai_f1 - hu_f1) <= 0.15),
        },
        "test_ai_n": int((ate == 1).sum()), "test_human_n": int((ate == 0).sum()),
        "per_class_test": per,
    }


def describe(sp):
    """每类人类/AI 的中位长度 + 人类来源多样性（长度捷径与留出来源都要看这个）。"""
    out = {}
    for c in CLASSES:
        hu = [r for r in sp["train"] + sp["val"] + sp["test"] if r["top"] == c and int(r["is_ai"]) == 0]
        ai = [r for r in sp["train"] + sp["val"] + sp["test"] if r["top"] == c and int(r["is_ai"]) == 1]
        src = collections.Counter(str(r.get("gkey", "?")).split(":")[0] for r in hu)
        out[c] = {
            "human_n": len(hu), "ai_n": len(ai),
            "human_median_len": int(np.median([len(r["text"]) for r in hu])) if hu else 0,
            "ai_median_len": int(np.median([len(r["text"]) for r in ai])) if ai else 0,
            "human_sources": dict(src.most_common()),
            "human_n_sources": len(src),
        }
    return out


def arm(sp, info, name):
    return {
        "name": name,
        "pool": info["pool"],
        "staged_files": info["staged_files"],
        "sizes": {k: len(v) for k, v in sp.items()},
        "exact_leak_test": exact_leak(sp),
        "neardup_cross_split_ge_095": sorted(neardup_cross(sp), reverse=True),
        "describe": describe(sp),
        "router_4class": train_eval(sp),
        "router_3class_no_colloquial": train_eval(sp, exclude=("colloquial",)),
    }


def frozen_rows():
    return {n: load_jsonl(os.path.join(FROZEN, n + ".jsonl")) for n in ("train", "val", "test")}


def same_rows(a, b):
    """逐行比对（同 (top,is_ai,归一化全文) 的多重集相等）。"""
    ka = collections.Counter((r["top"], int(r["is_ai"]), norm(r["text"])) for s in a.values() for r in s)
    kb = collections.Counter((r["top"], int(r["is_ai"]), norm(r["text"])) for s in b.values() for r in s)
    return ka == kb


def main():
    ap = argparse.ArgumentParser(description="中文切分重建预演（只读，只写自己的 JSON）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--extra-seeds", default="",
                    help="逗号分隔的切分种子（如 23,101）→ 同池同配平只换分组分配，"
                         "量「重建后数字差多少是切分噪声」；结果写进 split_seed_robustness")
    ap.add_argument("--arms", default="",
                    help="只跑指定臂（逗号分隔，如 A1_prefix160_dedupe,A2_prefix160_plus_staged313）；"
                         "已有 JSON 里的其它臂原样保留")
    A = ap.parse_args()

    fz = {n: json.load(open(os.path.join(HERE, "ckpt", "genre_zh", "report.json"), encoding="utf-8"))
          for n in ("4class",)}
    fz3 = json.load(open(os.path.join(HERE, "ckpt", "genre_zh_3class", "report.json"), encoding="utf-8"))
    frozen = {
        "control_4class": {k: fz["4class"][k] for k in ("macro_f1", "accuracy", "ai_f1", "human_f1", "gap")},
        "control_3class": {k: fz3[k] for k in ("macro_f1", "accuracy", "ai_f1", "human_f1", "gap")},
        "frozen_split_sizes": {n: len(load_jsonl(os.path.join(FROZEN, n + ".jsonl")))
                               for n in ("train", "val", "test")},
    }
    print("frozen:", json.dumps(frozen, ensure_ascii=False))

    report = {
        "script": "scripts/zh_rebuild_preview.py",
        "read_only": True,
        "wrote_only": "docs/zh_rebuild_preview.json",
        "rule": "口径与 build_genre_v9_zh.py 逐行一致（同 SEED/AI_CAP/dedupe/贪心 70-10-20）；"
                "训练网格与 train_genre_zh_v1.py 一致（只在 val 上选，test 只报告）",
        "frozen_reference": frozen,
        "arms": {},
        "caveats": [],
    }

    arms = [
        ("A0_rebuild_as_is", False, False),
        ("A1_prefix160_dedupe", True, False),
        ("A2_prefix160_plus_staged313", True, True),
    ]
    if os.path.exists(A.out):
        prev = json.load(open(A.out, encoding="utf-8"))
        if isinstance(prev, dict) and "arms" in prev:
            report["arms"] = prev["arms"]
            if "split_seed_robustness" in prev:            # 追加种子时保留已跑过的
                report["split_seed_robustness"] = prev["split_seed_robustness"]
    want = {x.strip() for x in A.arms.split(",") if x.strip()}
    for name, prefix, staged in arms:
        if want and name not in want:
            continue
        sp, info = build_split(dedupe_prefix=prefix, with_staged=staged)
        res = arm(sp, info, name)
        if name == "A0_rebuild_as_is":
            res["reproduces_frozen_split"] = bool(same_rows(sp, frozen_rows()))
            res["reproduces_frozen_4class_metrics"] = bool(
                res["router_4class"]["macro_f1"] == frozen["control_4class"]["macro_f1"]
                and res["router_4class"]["human_f1"] == frozen["control_4class"]["human_f1"])
            res["reproduces_frozen_3class_metrics"] = bool(
                res["router_3class_no_colloquial"]["macro_f1"] == frozen["control_3class"]["macro_f1"])
        report["arms"][name] = res
        with open(A.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        r4 = res["router_4class"]
        print("%-28s pool=%d sizes=%s neardup=%d 4c macro=%.4f human=%.4f 3c macro=%.4f" % (
            name, res["pool"], res["sizes"], len(res["neardup_cross_split_ge_095"]), r4["macro_f1"],
            r4["human_f1"], res["router_3class_no_colloquial"]["macro_f1"]), flush=True)

    if A.extra_seeds:
        rob = report.get("split_seed_robustness") or {"arms": [], "seeds": {}}
        rob["note"] = ("同池同配平，只换分组分配种子（build_split 的 split_shuf/row_shuf）；"
                       "用来把「并入的效应」和「切分噪声」分开——配对同种子比较。"
                       "seed 23 就是 builder 的默认种子（SEED+6）：它逐位复现 A1/A2 主臂数字 = 确定性检查")
        rob["arms"] = ["A1_prefix160_dedupe", "A2_prefix160_plus_staged313"]
        for sd in [int(x) for x in A.extra_seeds.split(",") if x.strip()]:
            rob["seeds"][str(sd)] = {}
            for arm_name, prefix, staged in arms:
                if arm_name == "A0_rebuild_as_is":
                    continue
                sp, info = build_split(dedupe_prefix=prefix, with_staged=staged,
                                       split_shuf=sd, row_shuf=sd)
                r4 = train_eval(sp)
                r3 = train_eval(sp, exclude=("colloquial",))
                rob["seeds"][str(sd)][arm_name] = {
                    "sizes": {k: len(v) for k, v in sp.items()},
                    "neardup": len(neardup_cross(sp)),
                    "exact_leak": exact_leak(sp),
                    "router_4class": {"macro_f1": r4["macro_f1"], "accuracy": r4["accuracy"],
                                      "ai_f1": r4["ai_f1"], "human_f1": r4["human_f1"],
                                      "gap": r4["gap"], "gate3": r4["gate3"]},
                    "router_3class_no_colloquial": {"macro_f1": r3["macro_f1"], "accuracy": r3["accuracy"],
                                                    "ai_f1": r3["ai_f1"], "human_f1": r3["human_f1"],
                                                    "gap": r3["gap"], "gate3": r3["gate3"]},
                }
                report["split_seed_robustness"] = rob
                with open(A.out, "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=1)
                print("seed %d %-28s sizes=%s 4c macro=%.4f human=%.4f 3c macro=%.4f" % (
                    sd, arm_name, {k: len(v) for k, v in sp.items()}, r4["macro_f1"],
                    r4["human_f1"], r3["macro_f1"]), flush=True)

    report["caveats"] = [
        "只读预演：未并入任何暂存行、未改 genre_v9_zh / genre_human_zh / ckpt、未落盘模型、未重切分冻结数据",
        "三条臂的切分不同 → 数字**不可**与冻结 0.7889/0.7282 直接相减（加行或去重都会让贪心分组重排）",
        "A2 的 colloquial 人类侧掺入豆瓣短评（中位 ~29 字），长度捷径真实存在 —— 别看 human_f1 涨了就以为学到语域",
        "A2 的 formal 人类侧从单源 v2ex:jobs 变成 4 来源；并入后留出来源检查必须按站（jwc_jnu/moe/chinatax）做",
        "并入的效应在切分噪声里：同池同配平只换分组分配种子，A1/A2 的差会翻号（见 split_seed_robustness）→ 既不能写「并入变好」也不能写「并入变差」",
        "预演不等于批准：中文架构 A/B/C（口语是属性还是类别）仍未拍板，并入或去重重建都要主人点头",
        "路由器的 3 类臂（剔 colloquial）只是实验产物：§1.11 已判 3 类模型对文类外输入无拒识能力，不得接 detect()",
    ]
    with open(A.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("wrote", A.out)


if __name__ == "__main__":
    main()
