# -*- coding: utf-8 -*-
"""P2 基线脚本 — 通用检测器在各文体上的 F1 / 召回 / 人类误报

用途（DEV_PLAN §5 P2 步骤 2）: 在进入任何分文体专用检测器之前, 先用现有通用
模型在同一份留出集上打分, 记录每个文体的 baseline。P2 的验收要求是
"专用模型 F1 >= 通用 +2 点且人类误报不升", 没有这个 baseline 就无法判定。

数据: D:/ai_train/data/genre_v7/test.jsonl
输出: docs/p2_baseline_en.json + 控制台表格

⚠️ 泄漏口径（§1.8, 2026-12-13 查实）: 这份 v7 切分**不是**干净的分组留出 ——
分组键把行下标拼进了 hash（hash(text+str(i))%50）, 配平的有放回抽样造出重复行,
21–52% 的 test 原文同时出现在 train。本脚本产出的 16.4% / 0.915 一类数字因此是
**泄漏年代读数**: 只能当历史记录, 不能当门禁 2 的基准、不能对外引用; 干净口径见
scripts/p2_clean_eval.py（genre_v8, 0 泄漏）。SPLIT_WARNING 常量会原样写进 JSON,
重跑不会把提示丢掉。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_baseline.py
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import model_zoo  # noqa: E402

DATA = os.environ.get("GENRE_TEST", r"D:/ai_train/data/genre_v7/test.jsonl")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_baseline_en.json")
THR = 0.5

# 泄漏年代口径（§1.8）: 写进产物, 重跑即复现; 改措辞先看 tests/test_leaky_era_surface_audit.py
SPLIT_WARNING = ("本文件在 genre_v7 上生成: 该切分已查实 21–52% 的 test 原文重复出现在 train"
                 "(分组键把行下标拼进 hash, §1.8) → 这些数字是泄漏年代读数, 不能当门禁 2 的基准、"
                 "不能当能力引用; 干净口径见 docs/p2_clean_eval.json (genre_v8, 0 泄漏)")


def metrics(pairs):
    """pairs: [(prob, is_ai)] -> dict, 正类 = AI"""
    tp = sum(1 for p, y in pairs if p >= THR and y == 1)
    fn = sum(1 for p, y in pairs if p < THR and y == 1)
    fp = sum(1 for p, y in pairs if p >= THR and y == 0)
    tn = sum(1 for p, y in pairs if p < THR and y == 0)
    rec = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if rec and (prec + rec) else 0.0
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn, recall=rec, fpr=fpr,
                precision=prec, f1=f1)


def best_f1(pairs):
    """扫描阈值取最优 F1 及其阈值（仅作参考上限, 上报仍用 0.5）"""
    best = (0.0, THR)
    for i in range(1, 100):
        t = i / 100.0
        tp = sum(1 for p, y in pairs if p >= t and y == 1)
        fn = sum(1 for p, y in pairs if p < t and y == 1)
        fp = sum(1 for p, y in pairs if p >= t and y == 0)
        # tn 不参与 F1 选阈, 但保留在这里方便手工核对混淆矩阵
        _tn = sum(1 for p, y in pairs if p < t and y == 0)
        rec = tp / (tp + fn) if tp + fn else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best[0]:
            best = (f1, t)
    return best


def median(xs):
    if not xs:
        return None
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def main():
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    print(f"data: {DATA}  rows={len(rows)}")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["top"]].append(r)

    result = {"data": DATA, "n": len(rows), "threshold": THR,
              "predictor": "pred_en (detector_en_v10, 双特征 char_wb+word)",
              "SPLIT_WARNING": SPLIT_WARNING, "leaky_split": True, "genres": {}}
    all_en, all_t0 = [], []
    print(f"\n{'genre':<14}{'n':>4}{'AI':>5}{'人':>5}{'召回AI':>8}{'人类误报':>9}{'F1':>7}{'最优F1':>8}  中位概率(AI/人)")
    print("-" * 84)
    for g in sorted(by, key=lambda k: -len(by[k])):
        items = by[g]
        en = [(model_zoo.pred_en(r["text"]), r["is_ai"]) for r in items]
        t0 = [(model_zoo.pred_en_tier0(r["text"]), r["is_ai"]) for r in items]
        all_en += en
        all_t0 += t0
        m = metrics(en)
        bf, bt = best_f1(en)
        med_ai = median([p for p, y in en if y == 1])
        med_hu = median([p for p, y in en if y == 0])
        result["genres"][g] = dict(metrics=m, best_f1=round(bf, 4), best_thr=bt,
                                   median_ai=None if med_ai is None else round(med_ai, 4),
                                   median_human=None if med_hu is None else round(med_hu, 4),
                                   tier0_f1=metrics(t0)["f1"],
                                   tier0_fpr=metrics(t0)["fpr"])
        print(f"{g:<14}{m['n']:>4}{m['n_ai']:>5}{m['n_human']:>5}"
              f"{m['recall']:>8.1%}{m['fpr']:>9.1%}{m['f1']:>7.3f}{bf:>8.3f}  "
              f"{med_ai if med_ai is None else round(med_ai,3)}/{med_hu if med_hu is None else round(med_hu,3)}")

    m = metrics(all_en)
    m0 = metrics(all_t0)
    result["overall"] = dict(en=m, en_best_f1=round(best_f1(all_en)[0], 4), en_tier0=m0)
    print("-" * 84)
    print(f"{'OVERALL':<14}{m['n']:>4}{m['n_ai']:>5}{m['n_human']:>5}"
          f"{m['recall']:>8.1%}{m['fpr']:>9.1%}{m['f1']:>7.3f}{best_f1(all_en)[0]:>8.3f}")
    print(f"en_tier0 轻量档: F1 {m0['f1']:.3f} / 召回 {m0['recall']:.1%} / 误报 {m0['fpr']:.1%}")
    print("\n说明: v7 集含 21–52% 跨集原文重复(泄漏年代, §1.8) → 仅供 P2 内部历史对照, "
          "不得当门禁基准或能力引用; 干净口径见 scripts/p2_clean_eval.py (genre_v8), "
          "也不能与 README 的 0.9899 直接对照(不同采样)。")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
