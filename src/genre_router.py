# -*- coding: utf-8 -*-
"""
文体路由器 (P1) — 纯 numpy 推理, 只依赖 numpy。
输入文本 -> (顶层文体, 置信度)。低置信度(<threshold)调用方应回退通用检测器。

模型: char_wb(2,5) TF-IDF + 多类 LR, 英文4类(colloquial/descriptive/formal/instructional)。
训练数据: AI文体样本 + StackExchange真人多文体样本(配平), 详见
docs/DEV_PLAN_GENRE_ROUTER.md。中文暂无可用模型(真人语料不足)。

用法:
    from genre_router import detect_genre
    detect_genre("一段英文文本")  -> {"genre": "formal", "confidence": 0.87, "lang_hint": "en"}
"""
import os
import re
import numpy as np

_MODEL = None
CONF_THRESHOLD = 0.45  # 低于此值视为不可靠, 调用方应回退

def _load():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    # v7 为质量升级版(HC3真人语料扩充, macro F1 0.9482)。旧 v1 模型保留作回退对照。
    p = os.path.join(os.path.dirname(__file__), "..", "ckpt", "genre_en_v7", "genre.npz")
    if not os.path.exists(p):
        p = os.path.join(os.path.dirname(__file__), "..", "ckpt", "genre_en", "genre.npz")
    z = np.load(p, allow_pickle=False)
    cfg = z["cfg"]
    keys = [str(k) for k in z["keys"]]
    idx = z["idx"].astype(np.int64)
    _MODEL = dict(
        analyzer=int(cfg[0]), ng=(int(cfg[1]), int(cfg[2])),
        sublinear=bool(cfg[3]), use_idf=bool(cfg[4]),
        smooth_idf=bool(cfg[5]), lowercase=bool(cfg[6]),
        keys=keys, idx=idx,
        idf=z["idf"].astype(np.float64), classes=[str(c) for c in z["classes"]],
        coef=z["coef"].astype(np.float64), intercept=z["intercept"].astype(np.float64),
    )
    # 词表 -> 列号映射在加载时建一次。放进 predict 里重建是 O(vocab)=68k 的纯开销,
    # 实测把单次调用从 ~0.6ms 拖到 ~12.7ms (20x), 分数完全不变。
    _MODEL["keymap"] = {k: int(idx[i]) for i, k in enumerate(keys)}
    return _MODEL

def _ngrams(text, m):
    a, b = m["ng"]
    t = text.lower() if m["lowercase"] else text
    out = []
    n = len(t)
    for i in range(n):
        for k in range(a, b + 1):
            if i + k <= n:
                out.append(t[i:i + k])
    return out

def detect_genre(text):
    if not isinstance(text, str) or not text.strip():
        return {"genre": "unknown", "confidence": 0.0, "reliable": False}
    m = _load()
    grams = _ngrams(text, m)
    if not grams:
        return {"genre": "unknown", "confidence": 0.0, "reliable": False}
    # 构建词频向量 (与 sklearn TfidfVectorizer 对齐)
    tf = {}
    for g in grams:
        tf[g] = tf.get(g, 0) + 1
    keymap = m["keymap"]
    vec = np.zeros(len(m["keys"]), dtype=np.float64)
    for g, c in tf.items():
        j = keymap.get(g)
        if j is None:
            continue
        v = 1.0 + np.log(c) if m["sublinear"] else float(c)
        vec[j] = v * (m["idf"][j] if m["use_idf"] else 1.0)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    scores = m["coef"] @ vec + m["intercept"]
    e = np.exp(scores - scores.max())
    probs = e / e.sum()
    best = int(np.argmax(probs))
    conf = float(probs[best])
    return {"genre": m["classes"][best], "confidence": round(conf, 4),
            "reliable": conf >= CONF_THRESHOLD, "lang_hint": "en",
            "all_scores": {m["classes"][i]: round(float(probs[i]), 4) for i in range(len(m["classes"]))}}
