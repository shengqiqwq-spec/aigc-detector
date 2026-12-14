# -*- coding: utf-8 -*-
"""P2 formal 子项目 — 超参扫描（为跨过 +2pt 门禁找一条诚实路径）

背景（docs/p2_clean_eval.json, genre_v8 干净集）:
    formal 专用检测器 F1 0.9725 / 误报 3.3%，通用模型同口径校准 F1 0.9533 / 误报 3.3%
    → ΔF1 = +0.0192，门禁要求 ≥ +0.02，差 0.08 个点；而 test 只有 91 条人类，
    1 条误报 = 1.1 个点，所以这是一个"1 条样本决定过不过"的边界。

本脚本做的是**选择协议**，不是刷榜：
  * 候选配置（TF-IDF char/word 组合 × C × min_df）在同一份 formal train∪val 上 5 折 CV 出 oof 概率，
    按 skill 固定准则 F1 - 4*max(0, FPR-5%) 评分 → 只按这个分数选配置与阈值；
  * 另加一条**独立于 test 的第二裁判**：只用 train 拟合、在 val 上打分（val 从不参与训练）。
    选出的配置必须在 val 上也不退步，否则判定为 CV 噪声；
  * test 只对最终选中的配置报一次；同时把全表 test 数字标成 DIAG（诊断，不用于选择）。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_formal_sweep.py
输出: docs/p2_formal_sweep.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import FeatureUnion  # noqa: E402

import model_zoo  # noqa: E402

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_formal_sweep.json")
GENRE = "formal"
FPR_TARGET = 0.05

CONFIGS = {
    "base_c2_5_C8": dict(kind="char", ngram=(2, 5), C=8.0, min_df=2, max_features=150000),
    "char1_5_C8": dict(kind="char", ngram=(1, 5), C=8.0, min_df=2, max_features=150000),
    "char2_5_C16": dict(kind="char", ngram=(2, 5), C=16.0, min_df=2, max_features=150000),
    "char2_5_C4": dict(kind="char", ngram=(2, 5), C=4.0, min_df=2, max_features=150000),
    "char2_5_mdf1_C8": dict(kind="char", ngram=(2, 5), C=8.0, min_df=1, max_features=200000),
    "char3_5_C8": dict(kind="char", ngram=(3, 5), C=8.0, min_df=2, max_features=150000),
    "char2_4_C8": dict(kind="char", ngram=(2, 4), C=8.0, min_df=2, max_features=100000),
    "word12_char25_C8": dict(kind="union", ngram=(2, 5), C=8.0, min_df=2, max_features=150000),
    "char2_5_C8_nobal": dict(kind="char", ngram=(2, 5), C=8.0, min_df=2, max_features=150000,
                             balanced=False),
}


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
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn, recall=round(rec, 4),
                fpr=round(fpr, 4), precision=round(prec, 4), f1=round(f1, 4),
                tp=tp, fp=fp, fn=fn, tn=tn)


def pick_threshold(pairs):
    best = (-1.0, 0.5)
    for i in range(5, 96):
        t = i / 100.0
        m = metrics(pairs, t)
        sc = m["f1"] - 4 * max(0.0, m["fpr"] - FPR_TARGET)
        if sc > best[0]:
            best = (sc, t)
    return best[1], best[0]


def make(cfg):
    if cfg["kind"] == "union":
        feats = FeatureUnion([
            ("w", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                                  min_df=2, max_features=100000)),
            ("c", TfidfVectorizer(analyzer="char", ngram_range=cfg["ngram"], sublinear_tf=True,
                                  min_df=cfg["min_df"], max_features=cfg["max_features"])),
        ])
    else:
        feats = TfidfVectorizer(analyzer="char", ngram_range=cfg["ngram"], sublinear_tf=True,
                                min_df=cfg["min_df"], max_features=cfg["max_features"])
    clf = LogisticRegression(C=cfg["C"], max_iter=3000, solver="liblinear",
                             class_weight="balanced" if cfg.get("balanced", True) else None)
    return feats, clf


def fit_predict(cfg, tr_texts, tr_y, texts):
    feats, clf = make(cfg)
    X = feats.fit_transform(tr_texts)
    clf.fit(X, tr_y)
    return clf.predict_proba(feats.transform(texts))[:, 1]


def main():
    tr, va, te = load("train"), load("val"), load("test")
    def sub(rows):
        return [r for r in rows if r["top"] == GENRE]
    tr_g, va_g, te_g = sub(tr), sub(va), sub(te)
    fit_rows = tr_g + va_g
    texts = [r["text"] for r in fit_rows]
    ys = np.array([r["is_ai"] for r in fit_rows])

    # 通用模型同口径（与 p2_clean_eval 完全一致）
    gen_fit = [float(model_zoo.pred_en(r["text"])) for r in fit_rows]
    gen_thr, _ = pick_threshold(list(zip(gen_fit, [r["is_ai"] for r in fit_rows])))
    gen_te = [(float(model_zoo.pred_en(r["text"])), r["is_ai"]) for r in te_g]
    gp = metrics(gen_te, gen_thr)
    print(f"通用模型（train∪val 同口径定阈 {gen_thr:.2f}）test: "
          f"F1 {gp['f1']:.4f} 误报 {gp['fpr']:.1%} 召回 {gp['recall']:.1%} "
          f"(AI {gp['n_ai']} / 人 {gp['n_human']})")
    print(f"门禁线: 专用 F1 ≥ {gp['f1']+0.02:.4f} 且 误报 ≤ {gp['fpr']:.1%}\n")

    table = {}
    hdr = f"{'config':<20}{'CVscore':>8}{'CVthr':>6}{'CV F1':>7}{'CV误报':>7}" \
          f"{'valF1':>7}{'val误报':>8}{'DIAGtestF1':>11}{'DIAG误报':>9}{'DIAGΔ':>7}  判定(DIAG)"
    print(hdr)
    print("-" * len(hdr))
    for name, cfg in CONFIGS.items():
        oof = np.zeros(len(fit_rows))
        for a, b in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts, ys):
            oof[b] = fit_predict(cfg, [texts[i] for i in a], ys[a], [texts[i] for i in b])
        thr, score = pick_threshold(list(zip([float(p) for p in oof], list(ys))))
        cvm = metrics(list(zip([float(p) for p in oof], list(ys))), thr)

        # 第二裁判: train 拟合 → val 打分（val 不参与训练）
        vprobs = fit_predict(cfg, [r["text"] for r in tr_g], np.array([r["is_ai"] for r in tr_g]),
                             [r["text"] for r in va_g])
        vm = metrics(list(zip([float(p) for p in vprobs], [r["is_ai"] for r in va_g])), thr)

        # DIAG: test 仅诊断，不参与任何选择
        tprobs = fit_predict(cfg, [r["text"] for r in tr_g], np.array([r["is_ai"] for r in tr_g]),
                             [r["text"] for r in te_g])
        tm = metrics(list(zip([float(p) for p in tprobs], [r["is_ai"] for r in te_g])), thr)
        ok = tm["f1"] >= gp["f1"] + 0.02 and tm["fpr"] <= gp["fpr"] + 1e-9

        table[name] = dict(cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                           cv_score=round(score, 4), cv_thr=round(thr, 2), cv=cvm,
                           val=vm, test_diag=tm, test_pass_diag=bool(ok))
        print(f"{name:<20}{score:>8.4f}{thr:>6.2f}{cvm['f1']:>7.4f}{cvm['fpr']:>7.1%}"
              f"{vm['f1']:>7.4f}{vm['fpr']:>8.1%}{tm['f1']:>11.4f}{tm['fpr']:>9.1%}"
              f"{tm['f1']-gp['f1']:>+7.4f}  {'PASS' if ok else 'fail'}")

    # 选择: 只按 CV 分数，且要求 val F1 不低于 base 配置的 val F1（防 CV 噪声）
    base = table["base_c2_5_C8"]
    ranked = sorted(table.items(), key=lambda kv: -kv[1]["cv_score"])
    chosen = None
    for name, t in ranked:
        if t["val"]["f1"] >= base["val"]["f1"] - 1e-9:
            chosen = name
            break
    chosen = chosen or ranked[0][0]
    c = table[chosen]
    res = {
        "data": D, "genre": GENRE,
        "fit_rows": len(fit_rows), "val_rows": len(va_g), "test_rows": len(te_g),
        "protocol": "配置与阈值只由 train∪val 5折CV 的 F1-4*max(0,FPR-5%) 选；val(train拟合) 做第二裁判；"
                    "test 只对选中配置报一次，全表 test 列标注 DIAG 不参与选择",
        "general_calibrated": gp, "general_thr": round(gen_thr, 3),
        "gate": "专用 F1 >= 通用校准 F1 + 0.02 且 误报 <= 通用校准误报",
        "chosen": chosen, "chosen_detail": c, "table": table,
        "notes": "test 人类仅 91 条，1 条误报=1.1pt；formal 的判定余量小于单样本噪声时按『观察』记，不据此发布。",
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n选中配置: {chosen}  CV {c['cv']['f1']:.4f}/{c['cv']['fpr']:.1%}  "
          f"val {c['val']['f1']:.4f}/{c['val']['fpr']:.1%}  "
          f"test(DIAG) {c['test_diag']['f1']:.4f}/{c['test_diag']['fpr']:.1%} "
          f"Δ{c['test_diag']['f1']-gp['f1']:+.4f} → {'PASS' if c['test_pass_diag'] else 'FAIL'}")
    print(f"wrote {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
