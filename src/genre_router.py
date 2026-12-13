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

def _latin_ratio(text):
    """拉丁字母在全部字母中的占比。英文模型只对拉丁文本负责。"""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    latin = sum(1 for c in letters if c.isascii())
    return latin / len(letters)

_WS2 = re.compile(r"\s\s+")

def _ngrams(text, m):
    a, b = m["ng"]
    t = text.lower() if m["lowercase"] else text
    # sklearn 的 TfidfVectorizer(analyzer="char") 在切 n-gram 前会先
    # re.sub(r"\s\s+", " ", text)（见 _char_ngrams）。之前这里没做, 于是带空行/
    # 缩进的文本会生成 "ns.\n" 这类 sklearn 永远没有的 n-gram, numpy 路径与它
    # 导出的 sklearn 模型不再等价。实测 genre_v8/test 574 条里 81 条分数有偏差
    # (最大 0.039)、1 条标签翻转; 补上折叠后与 sklearn 逐位对齐, 准确率 0.9739→0.9756。
    t = _WS2.sub(" ", t)
    out = []
    n = len(t)
    for i in range(n):
        for k in range(a, b + 1):
            if i + k <= n:
                out.append(t[i:i + k])
    return out

def detect_genre(text):
    if not isinstance(text, str) or not text.strip():
        return {"genre": "unknown", "confidence": 0.0, "reliable": False,
                "reason": "empty_input"}
    # 语言守卫: 训练语料是英文, 但这里原来不检查语言, 于是中文/日文会被强行塞进
    # 4 个英文类别之一, 还常常给出 0.6 以上的置信度 + reliable=True。
    # 实测中文 AI 文本 -> descriptive / 0.6569 / reliable=True, 下游照这个标签
    # 路由就是错的。宁可返回 unknown, 也不能给一个自己都不该负责的答案。
    if _latin_ratio(text) < 0.5:
        return {"genre": "unknown", "confidence": 0.0, "reliable": False,
                "lang_hint": "non_en", "reason": "english_model_only"}
    m = _load()
    grams = _ngrams(text, m)
    if not grams:
        return {"genre": "unknown", "confidence": 0.0, "reliable": False,
                "reason": "no_features"}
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
