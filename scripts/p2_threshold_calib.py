# -*- coding: utf-8 -*-
"""P2 实验 1 — 通用检测器 + 分文体阈值 (val 定阈, test 验)

背景: scripts/p2_baseline.py 显示通用 en 模型在 genre_v7 集上整体人类误报
16.4%, formal 28.1% / descriptive 33.3%。怀疑是"精修人类散文被判 AI"(结构工整陷阱),
而不是模型整体坏了。若属实, 每文体单独校准阈值即可大幅降误报 —— 属于 P2 的
"改特征/加数据"之前最便宜的实验, 也决定后续是否真需要专用模型。

⚠️ 泄漏口径（§1.8, 2026-12-13 查实）: genre_v7 的分组留出不成立 —— 分组键把行下标
拼进了 hash, 21–52% 的 test 原文同时出现在 train。本脚本产出的 0.942 / 7.3% 与
16.4% 一样是**泄漏年代读数**: 只当历史记录, 不得当门禁基准或能力引用; 干净口径见
scripts/p2_clean_eval.py（genre_v8, 0 泄漏）。SPLIT_WARNING 常量会原样写进 JSON。

协议:
  - 阈值在 genre_v7/val.jsonl 上选, 目标函数 F1 - 4*max(0, FPR-5%) (skill 的选择规则)
  - 在 genre_v7/test.jsonl 上评估, 与全局 0.5 阈值对比
  - 只改阈值不改模型 => 无新模型可发布; 结论只用于 P2 方向判断

用法: D:/ai_train/venv/Scripts/python.exe scripts/p2_threshold_calib.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import model_zoo  # noqa: E402

D = r"D:/ai_train/data/genre_v7"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_threshold_calib.json")

# 泄漏年代口径（§1.8）: 写进产物, 重跑即复现; 改措辞先看 tests/test_leaky_era_surface_audit.py
SPLIT_WARNING = ("本文件在 genre_v7 上生成: 该切分已查实 21–52% 的 test 原文重复出现在 train"
                 "(分组键把行下标拼进 hash, §1.8) → 这些数字是泄漏年代读数, 不能当门禁 2 的基准、"
                 "不能当能力引用; 干净口径见 docs/p2_clean_eval.json (genre_v8, 0 泄漏)")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def prf(pairs, t):
    tp = sum(1 for p, y in pairs if p >= t and y == 1)
    fn = sum(1 for p, y in pairs if p < t and y == 1)
    fp = sum(1 for p, y in pairs if p >= t and y == 0)
    tn = sum(1 for p, y in pairs if p < t and y == 0)
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return dict(recall=rec, fpr=fpr, f1=f1, n=len(pairs))


def pick(pairs):
    best = (-9, 0.5)
    for i in range(1, 100):
        t = i / 100.0
        m = prf(pairs, t)
        score = m["f1"] - 4 * max(0.0, m["fpr"] - 0.05)
        if score > best[0]:
            best = (score, t)
    return best[1]


def main():
    val, test = load(f"{D}/val.jsonl"), load(f"{D}/test.jsonl")
    res = {"val_threshold_rule": "F1 - 4*max(0,FPR-5%)",
           "SPLIT_WARNING": SPLIT_WARNING, "leaky_split": True, "genres": {}}
    print(f"{'genre':<14}{'θ全局':>7}{'test F1':>9}{'召回':>8}{'误报':>8}  |{'θ校准':>7}"
          f"{'test F1':>9}{'召回':>8}{'误报':>8}")
    print("-" * 92)
    agg = {}
    all05 = []
    for g in sorted(set(r["top"] for r in test)):
        v = [(model_zoo.pred_en(r["text"]), r["is_ai"]) for r in val if r["top"] == g]
        t = [(model_zoo.pred_en(r["text"]), r["is_ai"]) for r in test if r["top"] == g]
        a, th = prf(t, 0.5), pick(v)
        b = prf(t, th)
        res["genres"][g] = dict(global_05=a, calibrated=dict(threshold=th, **b),
                                val_n=len(v), test_n=len(t))
        all05 += t
        agg[g] = (a, b, th)
        print(f"{g:<14}{0.5:>7.2f}{a['f1']:>9.3f}{a['recall']:>8.1%}{a['fpr']:>8.1%}  |"
              f"{th:>7.2f}{b['f1']:>9.3f}{b['recall']:>8.1%}{b['fpr']:>8.1%}")

    # 汇总: 全部 test 按各自阈值打分 (模拟上线后的整体表现)
    allp = []
    for g, (a, b, th) in agg.items():
        for r in test:
            if r["top"] == g:
                allp.append((model_zoo.pred_en(r["text"]), r["is_ai"], th))
    T = sum(1 for p, y, th in allp if p >= th and y == 1)
    F = sum(1 for p, y, th in allp if p < th and y == 1)
    FP = sum(1 for p, y, th in allp if p >= th and y == 0)
    TN = sum(1 for p, y, th in allp if p < th and y == 0)
    rec = T / (T + F)
    fpr = FP / (FP + TN)
    prec = T / (T + FP)
    f1 = 2 * prec * rec / (prec + rec)
    res["overall_calibrated"] = dict(recall=rec, fpr=fpr, f1=f1)
    print("-" * 92)
    g05 = prf(all05, 0.5)
    print(f"{'OVERALL':<14}{'':>7}{g05['f1']:>9.3f}{g05['recall']:>8.1%}{g05['fpr']:>8.1%}  |"
          f"{'':>7}{f1:>9.3f}{rec:>8.1%}{fpr:>8.1%}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
