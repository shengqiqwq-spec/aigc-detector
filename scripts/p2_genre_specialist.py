# -*- coding: utf-8 -*-
"""P2 实验 2 — 分文体专用检测器 vs 通用模型（受控实验）

DEV_PLAN §5 P2 步骤 3-5：
  baseline（p2_baseline.py）→ 阈值校准（p2_threshold_calib.py）→ **本步：专用检测器**

做法（严格按门禁设计）：
  * 每个文体一个二元分类器，**只在该文体的 train 行上训练**（AI + 人类都取该文体），
    这样它学到的是"这个文体里 AI 长什么样"，而不是"结构工整 = AI"。
  * 特征 char(2,5) TF-IDF sublinear_tf + LogisticRegression(class_weight='balanced')，
    与通用模型同族但数据分布对齐到文体内部 —— 如果这样还赢不了通用模型，
    说明瓶颈确实在模型类，配额内加数据不会有用。
  * 阈值：在 train+val 上做 5 折 CV 选（val 每类仅 ~110 条，单次定阈噪声大，
    §5 P2 遗留项明确要求改交叉验证定阈）。选择准则 F1 - 4*max(0, FPR-5%)。
  * 只在 **test（分组留出集）** 上报告，绝不用 test 定任何东西。
  * 同时报 blend（通用概率 + 专用概率取均值），检查专用模型是否只补了召回。

数据: D:/ai_train/data/genre_v7/{train,val,test}.jsonl
对照: docs/p2_baseline_en.json / docs/p2_threshold_calib.json（通用模型 + 阈值校准）
输出: docs/p2_genre_specialist.json + 控制台表格

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_genre_specialist.py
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

DATA_DIR = os.environ.get("GENRE_DIR", r"D:/ai_train/data/genre_v7")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_genre_specialist.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
FPR_TARGET = 0.05


def load(name):
    p = os.path.join(DATA_DIR, name + ".jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def metrics(pairs, thr):
    tp = sum(1 for p, y in pairs if p >= thr and y == 1)
    fn = sum(1 for p, y in pairs if p < thr and y == 1)
    fp = sum(1 for p, y in pairs if p >= thr and y == 0)
    tn = sum(1 for p, y in pairs if p < thr and y == 0)
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn, recall=rec, fpr=fpr,
                precision=prec, f1=f1)


def make_model():
    return TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                           min_df=2, max_features=150000), LogisticRegression(
        C=8.0, max_iter=3000, class_weight="balanced", solver="liblinear")


def fit_predict(tr_texts, tr_y, texts):
    vec, clf = make_model()
    X = vec.fit_transform(tr_texts)
    clf.fit(X, tr_y)
    return clf.predict_proba(vec.transform(texts))[:, 1]


def pick_threshold(pairs):
    """选择准则: F1 - 4*max(0, FPR-5%) —— 与 skill 里的选模准则一致, 优先压误报"""
    best = (-1.0, 0.5)
    for i in range(5, 96):
        t = i / 100.0
        m = metrics(pairs, t)
        score = m["f1"] - 4 * max(0.0, m["fpr"] - FPR_TARGET)
        if score > best[0]:
            best = (score, t)
    return best[1]


def cv_threshold(rows):
    """train+val 上 5 折 CV 的 out-of-fold 概率来定阈, 避免单次 val 噪声"""
    texts = [r["text"] for r in rows]
    ys = np.array([r["is_ai"] for r in rows])
    oof = np.zeros(len(rows))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=13)
    for tr_i, te_i in skf.split(texts, ys):
        oof[te_i] = fit_predict([texts[i] for i in tr_i], ys[tr_i], [texts[i] for i in te_i])
    return pick_threshold(list(zip(oof, ys))), oof, ys


def main():
    tr_all, va_all, te_all = load("train"), load("val"), load("test")
    calib_p = os.path.join(os.path.dirname(OUT), "p2_threshold_calib.json")
    calib = json.load(open(calib_p, encoding="utf-8")) if os.path.exists(calib_p) else {}

    def by_genre(rows):
        d = collections.defaultdict(list)
        for r in rows:
            d[r["top"]].append(r)
        return d

    tr_g, te_g = by_genre(tr_all), by_genre(te_all)

    result = {"data_dir": DATA_DIR, "features": "char(2,5) tfidf sublinear_tf min_df=2, "
              "LR C=8 class_weight=balanced liblinear",
              "WARNING": "本文件在 genre_v7 上生成, v7 test 有 21-52% 原文重复出现在 train, "
                         "专用模型在此的 100% 召回是记忆而非能力; 干净的对照结果见 docs/p2_clean_eval.json",
              "threshold_rule": "F1 - 4*max(0,FPR-5%), 5-fold CV oof on train+val",
              "gate": "专用 F1 >= 通用校准后 F1+2pt 且 该文体人类误报不高于通用校准后",
              "genres": {}}
    hdr = f"{'genre':<14}{'n':>4}{'AI':>5}{'人':>5}{'thr':>6}{'召回':>7}{'误报':>7}{'F1':>7}" \
          f"{'通用F1':>8}{'校准F1':>8}{'Δ校准':>8}{'blendF1':>9}  判定"
    print(hdr)
    print("-" * len(hdr))

    for g in GENRES:
        tr = tr_g.get(g, [])
        te = te_g.get(g, [])
        if len(tr) < 60 or len(te) < 40:
            print(f"{g:<14}samples too few (train {len(tr)} / test {len(te)}), skipped")
            continue
        fit_rows = tr + [r for r in va_all if r["top"] == g]
        thr, oof, ys = cv_threshold(fit_rows)
        probs = fit_predict([r["text"] for r in tr], np.array([r["is_ai"] for r in tr]),
                            [r["text"] for r in te])
        pairs = list(zip([float(p) for p in probs], [r["is_ai"] for r in te]))
        m = metrics(pairs, thr)
        m50 = metrics(pairs, 0.5)

        # 通用模型在同一 test 子集上的概率（重算, 保证逐条可比）
        gen_pairs = [(float(model_zoo.pred_en(r["text"])), r["is_ai"]) for r in te]
        gm50 = metrics(gen_pairs, 0.5)
        cal = calib.get("genres", {}).get(g, {}) if isinstance(calib.get("genres"), dict) else {}
        cal_thr = (cal.get("calibrated") or {}).get("threshold", 0.5)
        gcal = metrics(gen_pairs, float(cal_thr))
        cal_f1 = gcal["f1"]

        blend = [((p + q) / 2.0, y) for (p, y), (q, _) in zip(pairs, gen_pairs)]
        bm = metrics(blend, 0.5)  # blend 仅在 0.5 上报, 不做二次定阈(避免又多一层选择噪声)

        gate1 = m["f1"] >= cal_f1 + 0.02
        gate2 = m["fpr"] <= gcal["fpr"] + 1e-9
        verdict = "✅通过" if (gate1 and gate2) else ("❌F1不足" if not gate1 else "❌误报升")
        if gate1 and not gate2:
            verdict = "❌误报升"

        result["genres"][g] = dict(n=len(te), n_ai=m["n_ai"], n_human=m["n_human"],
                                   cv_threshold=round(thr, 3), specialist=m,
                                   specialist_at_0_5=m50,
                                   general_at_0_5=gm50, general_calibrated_thr=cal_thr,
                                   general_calibrated=gcal,
                                   blend_0_5=bm,
                                   gate_f1=gate1, gate_fpr=gate2, verdict=verdict)
        print(f"{g:<14}{m['n']:>4}{m['n_ai']:>5}{m['n_human']:>5}{thr:>6.2f}"
              f"{m['recall']:>7.1%}{m['fpr']:>7.1%}{m['f1']:>7.3f}{gm50['f1']:>8.3f}"
              f"{cal_f1:>8.3f}{m['f1']-cal_f1:>+8.3f}{bm['f1']:>9.3f}  {verdict}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {os.path.abspath(OUT)}")
    print("注: 专用模型只在该文体内部训练/定阈, test 集从未参与任何选择。")


if __name__ == "__main__":
    main()
