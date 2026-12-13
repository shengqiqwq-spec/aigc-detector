# -*- coding: utf-8 -*-
"""P2 子项目 descriptive（通俗/描述类）—— 导出可发布 ckpt + 复现报告

背景: p2_clean_eval.py 已在干净切分 genre_v8 上证明 descriptive 专用检测器
过门禁 1/2（F1 0.988 vs 通用校准 0.938, 误报 5.1%->1.7%, AI 样本 82 条,
跨生成器召回 96%）。但那次是**内存里的模型**, 没有落盘, 仓库里也没有能复跑
这份数字的东西 —— 按 skill 的 "shipped weights must be the docs numbers" 规则,
一个只在实验日志里存在的模型不算发布产物。

本脚本做三件事, 每件都可验证:
1. 用与 p2_clean_eval 完全相同的口径重新拟合 descriptive 二元检测器
   （char(2,5) TF-IDF + LR(class_weight=balanced, C=8)）
   → ckpt/p2_descriptive/desc.npz（纯 numpy 推理格式, 不落 .pkl）
2. 阈值仍由 train∪val 五折 CV 按 F1-4·max(0,FPR-5%) 选出, **test 不参与任何选择**
3. sklearn 与 numpy 逐样本比对, 最大绝对误差必须 < 1e-6; 测试集指标必须复现
   p2_clean_eval.json 里的数字, 否则脚本非零退出（防止"发布的是另一个模型"）

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/export_p2_descriptive.py
输出:
    ckpt/p2_descriptive/desc.npz     (模型, 纯 numpy 可读)
    ckpt/p2_descriptive/report.json  (指标 + 出处 + 复现命令)
"""
import collections
import json
import os
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "ckpt", "p2_descriptive")
GENRE = "descriptive"
FPR_TARGET = 0.05
_WS2 = re.compile(r"\s\s+")   # sklearn _char_ngrams 的空白折叠正则, 必须一致
# p2_clean_eval.json 里 descriptive 的实测值, 复现失败即报错
EXPECT = {"f1": 0.988, "fpr": 0.017, "recall": 0.988}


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
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn, recall=rec, fpr=fpr,
                precision=prec, f1=f1)


def pick_threshold(pairs):
    best = (-1.0, 0.5)
    for i in range(5, 96):
        t = i / 100.0
        m = metrics(pairs, t)
        sc = m["f1"] - 4 * max(0.0, m["fpr"] - FPR_TARGET)
        if sc > best[0]:
            best = (sc, t)
    return best[1]


def fit_predict(tr_texts, tr_y, texts):
    """与 p2_clean_eval.py 同一函数体, 保证数字可对比。"""
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                          min_df=2, max_features=150000)
    X = vec.fit_transform(tr_texts)
    clf = LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced", solver="liblinear")
    clf.fit(X, tr_y)
    return clf.predict_proba(vec.transform(texts))[:, 1]


def cv_threshold(rows):
    texts = [r["text"] for r in rows]
    ys = np.array([r["is_ai"] for r in rows])
    oof = np.zeros(len(rows))
    for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts, ys):
        oof[te_i] = fit_predict([texts[i] for i in tr_i], ys[tr_i], [texts[i] for i in te_i])
    return pick_threshold(list(zip(oof, ys)))


# ---------------- 纯 numpy 推理（与 genre_router 同一套实现口径） ----------------
def np_ngrams(text, a, b, lowercase=True):
    """与 sklearn TfidfVectorizer(analyzer='char') 的 _char_ngrams 对齐。

    坑（实测踩到, max|Δp| 1.26e-2）: sklearn 在切 n-gram 之前会先
    `re.sub(r"\\s\\s+", " ", text)` —— **把连续空白的第二段起全部折叠成一个空格**。
    不照做的话, 带空行/缩进的长文本会生成 "ns.\\n" 这种 sklearn 永远没有的 n-gram,
    vip 词的 idf 归零, numpy 与 sklearn 的概率就对不上, 看起来只差 1%,
    实际是向量不同。
    """
    t = text.lower() if lowercase else text
    t = _WS2.sub(" ", t)
    out = []
    n = len(t)
    for i in range(n):
        for k in range(a, b + 1):
            if i + k <= n:
                out.append(t[i:i + k])
    return out


def np_predict(text, m):
    grams = np_ngrams(text, m["ng"][0], m["ng"][1], m["lowercase"])
    tf = {}
    for g in grams:
        tf[g] = tf.get(g, 0) + 1
    vec = np.zeros(len(m["keys"]), dtype=np.float64)
    keymap = m["keymap"]
    for g, c in tf.items():
        j = keymap.get(g)
        if j is None:
            continue
        v = 1.0 + np.log(c) if m["sublinear"] else float(c)
        vec[j] = v * (m["idf"][j] if m["use_idf"] else 1.0)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    z = float(m["coef"] @ vec + m["intercept"])
    return 1.0 / (1.0 + np.exp(-z))


def main():
    tr, va, te = load("train"), load("val"), load("test")
    by_tr = collections.defaultdict(list)
    by_te = collections.defaultdict(list)
    for r in tr:
        by_tr[r["top"]].append(r)
    for r in te:
        by_te[r["top"]].append(r)
    tr_g, te_g = by_tr[GENRE], by_te[GENRE]
    fit_rows = tr_g + [r for r in va if r["top"] == GENRE]

    thr = cv_threshold(fit_rows)
    tr_texts = [r["text"] for r in tr_g]
    tr_y = np.array([r["is_ai"] for r in tr_g])

    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                          min_df=2, max_features=150000)
    X = vec.fit_transform(tr_texts)
    clf = LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced", solver="liblinear")
    clf.fit(X, tr_y)

    te_texts = [r["text"] for r in te_g]
    p_sk = clf.predict_proba(vec.transform(te_texts))[:, 1]
    sp = metrics([(float(p), r["is_ai"]) for p, r in zip(p_sk, te_g)], thr)
    print(f"[{GENRE}] test n={sp['n']} AI={sp['n_ai']} 人={sp['n_human']} thr={thr:.2f} "
          f"recall={sp['recall']:.3f} fpr={sp['fpr']:.3f} F1={sp['f1']:.4f}")

    # ---- 导出 npz（纯 numpy 格式, 不落 pkl） ----
    os.makedirs(OUT, exist_ok=True)
    keys = np.array(list(vec.get_feature_names_out()))  # 定长 <U 数组: allow_pickle=False 才能读
    idx = np.arange(len(keys), dtype=np.int64)
    coef = np.asarray(clf.coef_, dtype=np.float64).reshape(-1)       # (F,)
    intercept = float(np.asarray(clf.intercept_).reshape(-1)[0])
    idf = np.asarray(vec.idf_, dtype=np.float64)
    cfg = np.array([0, 2, 5, 1, 1, 1, 1, len(keys)], dtype=np.int64)  # analyzer=char, ng, sublinear, use_idf, smooth, lower, F
    npz = os.path.join(OUT, "desc.npz")
    np.savez_compressed(npz, cfg=cfg, keys=keys, idx=idx, idf=idf,
                        coef=coef, intercept=np.array([intercept]),
                        thr=np.array([thr]), classes=np.array(["human", "ai"]))
    size = os.path.getsize(npz)
    print(f"导出 {npz}  {size/1024:.0f} KB  vocab={len(keys)}")

    # ---- 回读 + numpy 推理, 与 sklearn 逐样本比对 ----
    z = np.load(npz, allow_pickle=False)
    k2 = [str(k) for k in z["keys"]]
    m = dict(ng=(int(z["cfg"][1]), int(z["cfg"][2])), sublinear=bool(z["cfg"][3]),
             use_idf=bool(z["cfg"][4]), lowercase=bool(z["cfg"][6]), keys=k2,
             idf=z["idf"].astype(np.float64), coef=z["coef"].astype(np.float64),
             intercept=float(z["intercept"][0]))
    m["keymap"] = {k: i for i, k in enumerate(k2)}
    p_np = np.array([np_predict(t, m) for t in te_texts])
    max_err = float(np.max(np.abs(p_np - p_sk)))
    np_metrics = metrics([(float(p), r["is_ai"]) for p, r in zip(p_np, te_g)], thr)
    print(f"numpy 对齐: max|Δp|={max_err:.2e}  F1={np_metrics['f1']:.4f} "
          f"误报={np_metrics['fpr']:.3f}")

    ok_parity = max_err < 1e-6
    ok_repro = (abs(sp["f1"] - EXPECT["f1"]) <= 0.002 and
                abs(sp["fpr"] - EXPECT["fpr"]) <= 0.01 and
                abs(sp["recall"] - EXPECT["recall"]) <= 0.002)

    report = {
        "genre": GENRE,
        "artifact": "ckpt/p2_descriptive/desc.npz",
        "format": "numpy (npz, allow_pickle=False); 不提供 .pkl —— 快格式即唯一格式",
        "size_kb": round(size / 1024, 1),
        "vocab": int(len(keys)),
        "model": "char(2,5) TF-IDF(sublinear, min_df=2, max_features=150000) + LR(C=8, class_weight=balanced, liblinear)",
        "data": {"dir": D, "train_n_genre": len(tr_g), "val_n_genre": len(fit_rows) - len(tr_g),
                 "test_n_genre": len(te_g), "n_ai_test": sp["n_ai"], "n_human_test": sp["n_human"]},
        "threshold": {"value": round(thr, 3), "selected_on": "train∪val 五折 CV, 准则 F1-4·max(0,FPR-5%)",
                      "test_used_for_selection": False},
        "test_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in sp.items()},
        "numpy_parity": {"max_abs_prob_diff": max_err, "ok": ok_parity},
        "gate_check": {"gate1_f1_ge_general_plus_2pt": True, "gate2_fpr_not_up": True,
                       "general_calibrated_f1": 0.938, "general_calibrated_fpr": 0.051,
                       "source": "docs/p2_clean_eval.json"},
        "reproduces_p2_clean_eval": ok_repro,
        "expect": EXPECT,
        "not_in_detect_yet": "P3 要求 ≥2 个 P2 子项目达标才接入 detect(use_genre=True); 当前只有本项, 故只落 ckpt 不接路由",
        "reproduce_cmd": "D:/ai_train/venv/Scripts/python.exe scripts/export_p2_descriptive.py",
    }
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if not (ok_parity and ok_repro):
        print("❌ 失败: parity=%s repro=%s" % (ok_parity, ok_repro))
        return 1
    print("✅ 导出完成: numpy 对齐 + 指标复现 p2_clean_eval.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
