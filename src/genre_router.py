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

# ---- 门禁 6: 文类外拒识 (2026-12-14) ----
# 路由器只对"英文连续散文"负责。旧口径拿口语测试行当负样本是错的(见计划文档 §1.12 C),
# 新口径的负样本是非目标语言 / 非散文形态 / 碎片。实测(scripts/gate6_openness_eval.py):
# 不加守卫时, 路由器对代码 70.8%、对白转录 91.3%、碎片 90%、JSON 61.5% 都给了 >=0.45 的
# 自信标签 —— softmax 置信度不是拒识机制。这里只按**形态**拒识, 不看内容。
_RE_SENT_END = re.compile(r"[.!?。！？…][\"'”’)\]]?$")
_RE_SPEAKER = re.compile(r"^([A-Z][A-Za-z .'\-]{0,24}):\s+\S")
# 邮件/备忘录的表头字段: 长得像 "Name: ..." 但不是说话人标签, 不能当对白脚本拒掉
# (genre_v8 里 13 条 formal 邮件/纪要被误拒就是栽在这里)
_HDR_WORDS = frozenset({
    "subject", "subject line", "date", "time", "from", "to", "cc", "bcc",
    "action required", "decision", "attendees", "agenda", "location",
    "meeting title", "title", "re", "purpose", "background", "attachment",
})
_RE_CODE_KW = re.compile(
    r"\b(def|function|class|import|return|var|let|const|public|private|await|async"
    r"|package|#include|namespace|struct|elif|printf)\b")


def _form_guard(text):
    """非散文形态拒识。返回原因字符串或 None。

    只拒"这段不是英文散文"，不拒内容: 带百分号/产品名/冒号/括号/项目符号的真实报告
    必须照常通过(实测 861 条 in-domain 只误拒 2 条 = 0.23%, 都是真的对白转录)。
    """
    s = text.strip()
    if not s:
        return "empty"
    # 碎片: <40 字且没有句末标点 —— 没有足够文本判文体
    if len(s) < 40 and not _RE_SENT_END.search(s):
        return "fragment_short"
    sample = s[:600]
    lines = [ln.strip() for ln in sample.split("\n") if ln.strip()]
    # markdown / 对齐表格
    if sum(1 for ln in lines if ln.startswith("|")) >= 3:
        return "table"
    # 说话人转录/对白脚本: 2 个以上不同说话人, 且带标签的行占多数
    labels = []
    for ln in lines:
        m = _RE_SPEAKER.match(ln)
        if m and m.group(1).lower() not in _HDR_WORDS:
            labels.append(m.group(1).lower())
    if len(set(labels)) >= 2 and len(labels) / max(1, len(lines)) >= 0.5:
        return "transcript"
    # JSON 结构: 引号键 + 值, 或大量纯括号标点行
    if re.match(r"^\s*[\{\[]", sample) and len(re.findall(r"[\"']\s*:\s*", sample)) >= 2:
        return "json"
    if sum(1 for ln in lines if re.match(r"^[{}\[\],]+\s*$", ln)) >= 2 and sample.count(":") >= 3:
        return "json"
    # 代码: 需要强信号(关键字/运算符) + 至少一项结构信号, 且不能只靠缩进或行末括号
    # (那两项在真正的散文里也会出现: 列表缩进、"(详见附录)" 之类)
    kw = bool(_RE_CODE_KW.search(sample))
    oper = any(x in sample for x in ("==", "->", "::", ");", "&&", "||"))
    brace_end = sum(1 for ln in lines if re.search(r"[{}\[\]);]\s*$", ln))
    indent = sum(1 for ln in sample.split("\n") if re.match(r"^\s{2,}\S", ln))
    assign = sum(1 for ln in lines if re.match(r"^\s*[A-Za-z_]\w*\s*=\s*[^=]", ln))
    struct = sum([brace_end >= 2, indent >= 2, assign >= 2])
    if (kw or oper) and struct >= 1:
        return "code"
    if struct >= 2 and brace_end / max(1, len(lines)) > 0.6:
        return "code"
    return None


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
    # 门禁 6: 形态守卫必须在打分**之前**跑。代码/表格/对白/碎片进去只会得到一个
    # 看着很自信的假标签(实测代码 70.8%、对白 91.3% 都 >=0.45)。
    _form = _form_guard(text)
    if _form:
        return {"genre": "unknown", "confidence": 0.0, "reliable": False,
                "lang_hint": "en", "reason": _form}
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
