# -*- coding: utf-8 -*-
"""训练中文文体路由器（P1-中文）→ ckpt/genre_zh{,_3class}/genre.npz

数据: `D:/ai_train/data/genre_v9_zh/`（由 `build_genre_v9_zh.py` 产出：
v2ex 真人 765 条 + AI 配平，4 类，分组切分，0 泄漏）。

两种模式（实测结论见 docs/DEV_PLAN_GENRE_ROUTER.md §1.10）：
- 默认 **4 类**：人类侧 F1 0.728 < 0.80 → 门禁 3 未过。colloquial 标签在人类侧
  （客服回复/岗位描述/叙事帖）和 AI 侧（"X是指…"定义型说明文）都有噪声。
- `--exclude colloquial` → **3 类**：人类/AI F1 均 0.921、gap 0。但被排除的
  colloquial 输入有 94% 以 ≥0.45 置信度落进 descriptive —— **置信度阈值拦不住
  文类外输入**，所以 3 类模型只能当实验产物，不得接进 detect()。

做法与英文 v7 一致，便于对照：char TF-IDF + 多类 LR，网格只在 **val** 上选，
**test 只用于报告**。双测试口径（§5 P1 步骤 3）：AI 行 F1、人类行 F1 都要 ≥0.80，
差距 ≤0.15（§7 门禁 3）。导出纯 numpy npz（与英文同格式）。
"""
import argparse
import json
import os

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--exclude", default="", help="逗号分隔, 从训练/评估中剔除的文体")
ap.add_argument("--out", default="", help="输出目录, 默认 ckpt/genre_zh")
ap.add_argument("--data", default=os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh"))
A = ap.parse_args()
EXCLUDE = {x.strip() for x in A.exclude.split(",") if x.strip()}
DATA = A.data
OUT = A.out or os.path.join(HERE, "ckpt", "genre_zh" + ("_3class" if EXCLUDE else ""))


def load(name):
    xs, ys, ais = [], [], []
    with open(os.path.join(DATA, name + ".jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["top"] in EXCLUDE:
                continue
            xs.append(r["text"])
            ys.append(r["top"])
            ais.append(int(r["is_ai"]))
    return xs, ys, np.array(ais)


xtr, ytr, atr = load("train")
xv, yv, av = load("val")
xte, yte, ate = load("test")
print(f"train {len(xtr)} val {len(xv)} test {len(xte)}")

# 小网格：只在 val 上选，test 永不参与。v1 初版 (2,5)/300k 特征在 1085 条训练行上
# 明显过拟合长尾 n-gram（val→test 掉 1 个点），所以把 max_features/min_df 也放进网格。
GRID = [
    dict(ngram=(2, 5), max_features=300000, min_df=1, C=C) for C in (8, 10, 16)
] + [
    dict(ngram=(2, 4), max_features=120000, min_df=2, C=C) for C in (4, 10, 30)
] + [
    dict(ngram=(2, 5), max_features=80000, min_df=2, C=C) for C in (10, 30)
]

best = None
for g in GRID:
    vec = TfidfVectorizer(analyzer="char", ngram_range=g["ngram"], sublinear_tf=True,
                          max_features=g["max_features"], min_df=g["min_df"])
    Xtr = vec.fit_transform(xtr)
    clf = LogisticRegression(C=g["C"], max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    vf1 = f1_score(yv, clf.predict(vec.transform(xv)), average="macro")
    print(f"{g} val macro F1={vf1:.4f}")
    if best is None or vf1 > best[0]:
        best = (vf1, g, vec, clf)

vf1, gbest, vec, clf = best
C = gbest["C"]
print(f"selected {gbest} (val macro {vf1:.4f})")

pred = clf.predict(vec.transform(xte))
macro = f1_score(yte, pred, average="macro")
acc = accuracy_score(yte, pred)
ai_mask = ate == 1
hu_mask = ate == 0
ai_f1 = f1_score(np.array(yte)[ai_mask], pred[ai_mask], average="macro")
hu_f1 = f1_score(np.array(yte)[hu_mask], pred[hu_mask], average="macro")
gap = ai_f1 - hu_f1
print(f"test macro={macro:.4f} acc={acc:.4f} AI_f1={ai_f1:.4f} human_f1={hu_f1:.4f} gap={gap:.4f}")

# 逐类（AI 侧 / 人类侧）——回答"哪一类是短板"
from collections import Counter
per = {}
for cls in sorted(set(yte)):
    m = np.array(yte) == cls
    per[cls] = {
        "n_ai": int(((ate == 1) & m).sum()), "n_human": int(((ate == 0) & m).sum()),
        "recall_ai": round(float((pred[m & ai_mask] == cls).mean()) if ((m & ai_mask).sum()) else 0.0, 4),
        "recall_human": round(float((pred[m & hu_mask] == cls).mean()) if ((m & hu_mask).sum()) else 0.0, 4),
    }
print(json.dumps(per, ensure_ascii=False, indent=1))

# ---------- 文类外（被剔除类）输入的拒识探针 ----------
# 关键：置信度阈值能不能挡住"模型不负责的文体"？若挡不住，这个模型只能当实验产物，
# 因为下游会拿到一个自信但错误的文体标签。
oop = {}
if EXCLUDE:
    raw = []
    with open(os.path.join(DATA, "test.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["top"] in EXCLUDE:
                raw.append(r["text"])
    if raw:
        P = clf.predict_proba(vec.transform(raw))
        conf = P.max(1)
        pclass = clf.classes_[P.argmax(1)]
        oop = {
            "excluded": sorted(EXCLUDE), "n": len(raw),
            "median_confidence": round(float(np.median(conf)), 4),
            "share_conf_ge_conf_threshold_045": round(float((conf >= 0.45).mean()), 4),
            "pred_dist": {str(k): int(v) for k, v in zip(*np.unique(pclass, return_counts=True))},
            "note": "占比高 = 置信度阈值无法拒识文类外输入, 不得接入 detect()",
        }
        print("out-of-taxonomy probe:", json.dumps(oop, ensure_ascii=False))

# ---------- 导出纯 numpy ----------
vocab = vec.vocabulary_
order = sorted(vocab.items(), key=lambda kv: kv[1])
keys = np.array([k for k, _ in order])
idx = np.arange(len(keys), dtype=np.int32)
idf = np.asarray(vec.idf_, dtype=np.float32)[idx]
classes = np.array([str(c) for c in clf.classes_])
coef = np.asarray(clf.coef_, dtype=np.float32)
intercept = np.asarray(clf.intercept_, dtype=np.float32)
cfg = np.array([1, 2, 5, 1, 1, 1, 1, len(keys)], dtype=np.int32)  # analyzer='char'

os.makedirs(OUT, exist_ok=True)
np.savez_compressed(os.path.join(OUT, "genre.npz"), cfg=cfg, keys=keys, idx=idx,
                    idf=idf, classes=classes, coef=coef, intercept=intercept)

report = {
    "lang": "zh", "macro_f1": round(float(macro), 4), "accuracy": round(float(acc), 4),
    "ai_f1": round(float(ai_f1), 4), "human_f1": round(float(hu_f1), 4),
    "gap": round(float(gap), 4), "C": C, "ngram": list(gbest["ngram"]),
    "max_features": gbest["max_features"], "min_df": gbest["min_df"],
    "train_n": len(xtr), "val_n": len(xv), "test_n": len(xte),
    "classes": [str(c) for c in clf.classes_],
    "per_class_test": per,
    "data": "genre_v9_zh (v2ex真人765 + AI配平, 分组切分, 0泄漏)",
    "excluded_classes": sorted(EXCLUDE),
    "out_of_taxonomy_probe": oop,
    "gate3": {"human_f1_ge_080": bool(hu_f1 >= 0.80), "ai_f1_ge_080": bool(ai_f1 >= 0.80),
              "gap_le_015": bool(gap <= 0.15)},
    "ship": ("不接入 detect(): " + ("文类外输入无法拒识" if oop else "4类人类侧 F1 未过门禁 3")),
}
with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("wrote", os.path.abspath(OUT), "n_features", len(keys))
