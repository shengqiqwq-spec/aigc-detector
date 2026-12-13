# -*- coding: utf-8 -*-
"""P2 descriptive 子项目 ckpt 的守卫测试

守三件事（都是上一轮踩过的真坑, 不是形式主义）:
1. ckpt 是可读的纯 numpy 格式, 且目录里**没有**多余的 .pkl（快格式即唯一格式）
2. report.json 里的指标必须复现 docs/p2_clean_eval.json 的 descriptive 条目
   —— 防止"发布的权重不是文档写的那个模型"
3. 它**还没**接进 detect(): P3 要求 ≥2 个 P2 子项目达标, 当前只有 1 个,
   偷偷接进路由就违反了 §7 门禁 1 的前置条件
"""
import json
import os
import re

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CKPT = os.path.join(ROOT, "ckpt", "p2_descriptive")
NPZ = os.path.join(CKPT, "desc.npz")
REPORT = os.path.join(CKPT, "report.json")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")

pytestmark = pytest.mark.skipif(not os.path.exists(NPZ), reason="p2_descriptive ckpt 未导出")


def _load():
    z = np.load(NPZ, allow_pickle=False)
    keys = [str(k) for k in z["keys"]]
    m = dict(ng=(int(z["cfg"][1]), int(z["cfg"][2])), sublinear=bool(z["cfg"][3]),
             use_idf=bool(z["cfg"][4]), lowercase=bool(z["cfg"][6]), keys=keys,
             idf=z["idf"].astype(np.float64), coef=z["coef"].astype(np.float64),
             intercept=float(z["intercept"][0]), thr=float(z["thr"][0]))
    m["keymap"] = {k: i for i, k in enumerate(keys)}
    return m


def _predict(text, m):
    t = text.lower() if m["lowercase"] else text
    t = re.sub(r"\s\s+", " ", t)          # sklearn _char_ngrams 的口径
    tf = {}
    n = len(t)
    for i in range(n):
        for k in range(m["ng"][0], m["ng"][1] + 1):
            if i + k <= n:
                g = t[i:i + k]
                tf[g] = tf.get(g, 0) + 1
    v = np.zeros(len(m["keys"]))
    for g, c in tf.items():
        j = m["keymap"].get(g)
        if j is None:
            continue
        v[j] = (1.0 + np.log(c) if m["sublinear"] else float(c)) * (m["idf"][j] if m["use_idf"] else 1.0)
    norm = np.linalg.norm(v)
    if norm > 0:
        v /= norm
    return 1.0 / (1.0 + np.exp(-(float(m["coef"] @ v + m["intercept"]))))


class TestDescriptiveCkpt:
    def test_numpy_only_no_pkl(self):
        assert os.path.exists(NPZ)
        pkls = [f for f in os.listdir(CKPT) if f.endswith((".pkl", ".joblib"))]
        assert pkls == [], "只发 npz; 多余的原生序列化文件是 28MB 冗余的同款教训: %s" % pkls
        z = np.load(NPZ, allow_pickle=False)   # allow_pickle=False 必须能读
        for k in ("keys", "idx", "idf", "coef", "intercept", "thr", "cfg"):
            assert k in z.files

    def test_report_reproduces_clean_eval(self):
        r = json.load(open(REPORT, encoding="utf-8"))
        assert r["reproduces_p2_clean_eval"] is True
        assert r["numpy_parity"]["ok"] is True
        assert r["numpy_parity"]["max_abs_prob_diff"] < 1e-6
        clean = json.load(open(CLEAN, encoding="utf-8"))
        ref = clean["sections"]["specialist"]["descriptive"]["specialist"]
        got = r["test_metrics"]
        assert got["n_ai"] == ref["n_ai"] and got["n_human"] == ref["n_human"]
        assert abs(got["f1"] - ref["f1"]) <= 0.002, "F1 与干净评估不一致: %s vs %s" % (got["f1"], ref["f1"])
        assert abs(got["fpr"] - ref["fpr"]) <= 0.005
        # 门禁 1/2 的结论必须还站得住
        gen = clean["sections"]["specialist"]["descriptive"]["general_calibrated"]
        assert got["f1"] >= gen["f1"] + 0.02, "门禁1: 专用 F1 至少高出通用校准 2 点"
        assert got["fpr"] <= gen["fpr"] + 1e-9, "门禁2: 误报不得上升"

    def test_inference_deterministic_and_whitespace_invariant(self):
        m = _load()
        a = "The camera has a 24 megapixel sensor.\n\nBattery life is around 300 shots."
        b = "The camera has a 24 megapixel sensor. Battery life is around 300 shots."
        pa, pb = _predict(a, m), _predict(b, m)
        assert abs(pa - pb) < 1e-9
        assert 0.0 <= pa <= 1.0
        assert _predict(a, m) == pa

    def test_not_wired_into_detect(self):
        """P3 前置未满足: 只有 1 个 P2 子项目达标, detect() 不得声称走专用检测器"""
        import sys
        sys.path.insert(0, os.path.join(ROOT, "src"))
        import model_zoo as M
        r = M.detect("Battery life is around 300 shots and the lens is sharp.", use_genre=True)
        assert "specialist" not in json.dumps(r, ensure_ascii=False).lower()
        assert r["router_decision"] in {"genre_used", "fallback_generic", "not_applicable", "router_unavailable"}
