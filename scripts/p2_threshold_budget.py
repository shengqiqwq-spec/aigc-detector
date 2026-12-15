# -*- coding: utf-8 -*-
"""阈值准则对齐实验：把定阈准则从「FPR≤5% 不罚」改成「硬预算 FPR≤3%」

背景:
  genre_v8 test 上 formal 专用模型 min(AI p)=0.452 / max(人 p)=0.262 —— 排序完全可分,
  但 CV 定出的阈值 0.22 落在两者之间 → 3 条人类误报(0.262/0.240/0.229), F1 0.9725。
  根因是 skill 默认准则 F1 - 4*max(0, FPR-5%) 允许 5% 误报不罚, 与 §7 门禁 2「误报不得高于
  通用校准值」不一致。本脚本把准则改成: 在 train∪val 的 oof 上 **max F1 s.t. FPR ≤ 3%**,
  同一条规则同时用于通用模型与专用模型(对称), test 只报一次。

预算 3% 是在看 test 之前固定写入脚本的常数, 不随后调整。
用法: D:/ai_train/venv/Scripts/python.exe scripts/p2_threshold_budget.py
输出: docs/p2_threshold_budget.json
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import model_zoo  # noqa: E402

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_threshold_budget.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
BUDGET = 0.03          # 预注册的 FPR 预算（看 test 之前固定）
MIN_AI_FOR_CLAIM = 30  # §7 附加要求: AI 测试样本 <30 只记观察, 不得立项/发布


def load(n):
    return [json.loads(l) for l in open(os.path.join(D, n + ".jsonl"), encoding="utf-8") if l.strip()]


def metrics(pairs, thr):
    tp = sum(1 for p, y in pairs if p >= thr and y == 1)
    fn = sum(1 for p, y in pairs if p < thr and y == 1)
    fp = sum(1 for p, y in pairs if p >= thr and y == 0)
    tn = sum(1 for p, y in pairs if p < thr and y == 0)
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn, tp=tp, fp=fp, fn=fn, tn=tn,
                recall=round(rec, 4), fpr=round(fpr, 4), precision=round(prec, 4), f1=round(f1, 4))


def pick_thr_budget(pairs, budget=BUDGET):
    """max F1 s.t. oof FPR <= budget；若所有阈值都超预算，取 FPR 最小的那个"""
    best = None
    fallback = (9.0, 0.9)
    for i in range(5, 96):
        t = i / 100.0
        m = metrics(pairs, t)
        if m["fpr"] <= budget + 1e-12:
            key = (m["f1"], -m["fpr"])
            if best is None or key > best[0]:
                best = (key, t, m)
        if (m["fpr"], -m["f1"]) < fallback:
            fallback = (m["fpr"], -m["f1"])
            fb_t = t
    if best is None:
        return fb_t, "no-threshold-meets-budget"
    return best[1], "ok"


def fit_predict(tr_texts, tr_y, texts, cfg=None):
    cfg = cfg or {}
    vec = TfidfVectorizer(analyzer="char", ngram_range=tuple(cfg.get("ngram", (2, 5))),
                          sublinear_tf=True, min_df=cfg.get("min_df", 2),
                          max_features=cfg.get("max_features", 150000))
    X = vec.fit_transform(tr_texts)
    clf = LogisticRegression(C=cfg.get("C", 8.0), max_iter=3000,
                             class_weight="balanced", solver="liblinear")
    clf.fit(X, tr_y)
    return clf.predict_proba(vec.transform(texts))[:, 1]


def main():
    tr, va, te = load("train"), load("val"), load("test")
    by = lambda rows: collections.defaultdict(list, {g: [r for r in rows if r["top"] == g] for g in GENRES})
    btr, bva, bte = by(tr), by(va), by(te)
    res = {"data": D, "budget": BUDGET,
           "rule": "train∪val 5-fold oof 上 max F1 s.t. FPR<=3%，通用与专用同规则（对称）",
           "test_only_reported_once": True,
           "read_this_first": "本文件只用来回答『换阈值准则能否救 formal』，不是 descriptive/instructional 的"
                              "发布依据（发布依据仍是 docs/p2_clean_eval.json）。本准则下通用模型阈值被抬到"
                              "0.87~0.95，descriptive 通用 F1 从 0.9375 掉到 0.8725，所以本文件里"
                              "『ΔF1 变大』是基线变差造成的，不能当能力提升读；两者 delta 不可跨文件比较。",
           "genres": {}}
    hdr = f"{'genre':<14}{'thr':>6}{'专用召回':>9}{'专用误报':>9}{'专用F1':>8}" \
          f"{'通用thr':>8}{'通用召回':>9}{'通用误报':>9}{'通用F1':>8}{'ΔF1':>8}  判定"
    print(hdr)
    print("-" * len(hdr))
    for g in GENRES:
        trg, vag, teg = btr[g], bva[g], bte[g]
        fit_rows = trg + vag
        texts = [r["text"] for r in fit_rows]
        ys = np.array([r["is_ai"] for r in fit_rows])
        oof = np.zeros(len(fit_rows))
        for a, b in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts, ys):
            oof[b] = fit_predict([texts[i] for i in a], ys[a], [texts[i] for i in b])
        thr, status = pick_thr_budget(list(zip([float(p) for p in oof], list(ys))))
        oofm = metrics(list(zip([float(p) for p in oof], list(ys))), thr)

        probs = fit_predict([r["text"] for r in trg], np.array([r["is_ai"] for r in trg]),
                            [r["text"] for r in teg])
        sp = metrics(list(zip([float(p) for p in probs], [r["is_ai"] for r in teg])), thr)

        gen_fit = [float(model_zoo.pred_en(r["text"])) for r in fit_rows]
        gthr, gstatus = pick_thr_budget(list(zip(gen_fit, [r["is_ai"] for r in fit_rows])))
        gen_te = [(float(model_zoo.pred_en(r["text"])), r["is_ai"]) for r in teg]
        gp = metrics(gen_te, gthr)

        gate1 = sp["f1"] >= gp["f1"] + 0.02
        gate2 = sp["fpr"] <= gp["fpr"] + 1e-9
        # 同 p2_clean_eval.py: §7 附加要求 AI 测试样本 <30 只能记观察, 不得写成「✅通过」
        n_ai_ok = sp["n_ai"] >= MIN_AI_FOR_CLAIM
        if not gate1:
            verdict = "❌F1不足"
        elif not gate2:
            verdict = "❌误报升"
        elif not n_ai_ok:
            verdict = "⚠️观察(n_ai<30,不得立项)"
        else:
            verdict = "✅通过"
        res["genres"][g] = dict(threshold_rule_status=status, specialist_thr=round(thr, 2),
                                specialist_oof=oofm, specialist_test=sp,
                                general_thr=round(gthr, 2), general_status=gstatus,
                                general_test=gp, delta_f1=round(sp["f1"] - gp["f1"], 4),
                                delta_fpr=round(sp["fpr"] - gp["fpr"], 4),
                                n_ai=sp["n_ai"], n_human=sp["n_human"],
                                gate_f1=gate1, gate_fpr=gate2, n_ai_ok=n_ai_ok,
                                claim_eligible=bool(verdict == "✅通过"), verdict=verdict)
        print(f"{g:<14}{thr:>6.2f}{sp['recall']:>9.1%}{sp['fpr']:>9.1%}{sp['f1']:>8.4f}"
              f"{gthr:>8.2f}{gp['recall']:>9.1%}{gp['fpr']:>9.1%}{gp['f1']:>8.4f}"
              f"{sp['f1']-gp['f1']:>+8.4f}  {verdict}  (AI {sp['n_ai']}/人 {sp['n_human']})")

    res["claim_gate"] = {
        "min_ai_for_claim": MIN_AI_FOR_CLAIM,
        "rule": "verdict=✅通过 必须同时过门禁 1/2 且 AI 测试样本 ≥30（§7 附加要求）",
        "eligible_genres": [g for g, v in res["genres"].items() if v.get("claim_eligible")],
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
