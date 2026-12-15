# -*- coding: utf-8 -*-
"""P2 descriptive 发布数字的统计不确定度（2026-12-16 回检#14）

p2_clean_eval 发布的 descriptive 结论是 F1 0.9878 / 召回 98.78% / 误报 1.69%，
但 test 上只有 AI 82 条、人类 59 条 —— 点估计精确到小数点后 4 位，
不确定性从来没量过。§1.17 已经用 Wilson 下界证明「n<30 的 1.0000 不可信」，
同一口径应该套到**唯一一条已发布的结论**上。

本脚本只读，回答三个问题：
  1. 召回 98.78%(81/82) 与误报 1.69%(1/59) 的 Wilson 95% 区间有多宽？
  2. 门禁 1 的 +2 点余量（ΔF1 实测 +0.0503）在配对 bootstrap 下有多少把握？
  3. 想把「误报 ≤5%」说成统计上站得住的结论，人类测试样本还差多少条？

数据来源:
  D:/ai_train/data/genre_v8/test.jsonl        (descriptive 行, 141)
  ckpt/p2_descriptive/desc.npz                (纯 numpy 推理, 与发布路径同一份代码)
  docs/p2_clean_eval.json                     (通用对照的阈值/冻结数字, 只读)

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_claim_uncertainty.py
输出:
    docs/p2_claim_uncertainty.json
"""
import collections
import json
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
NPZ = os.path.join(ROOT, "ckpt", "p2_descriptive", "desc.npz")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
OUT = os.path.join(ROOT, "docs", "p2_claim_uncertainty.json")
GENRE = "descriptive"
N_BOOT = 10000
SEED = 0
_WS2 = re.compile(r"\s\s+")


def load(n):
    return [json.loads(l) for l in open(os.path.join(D, n + ".jsonl"), encoding="utf-8") if l.strip()]


def load_ckpt(path):
    z = np.load(path, allow_pickle=False)
    keys = [str(k) for k in z["keys"]]
    m = dict(ng=(int(z["cfg"][1]), int(z["cfg"][2])), sublinear=bool(z["cfg"][3]),
             use_idf=bool(z["cfg"][4]), lowercase=bool(z["cfg"][6]), keys=keys,
             idf=z["idf"].astype(np.float64), coef=z["coef"].astype(np.float64),
             intercept=float(z["intercept"][0]), thr=float(z["thr"][0]))
    m["keymap"] = {k: i for i, k in enumerate(keys)}
    return m


def np_predict(text, m):
    t = text.lower() if m["lowercase"] else text
    t = _WS2.sub(" ", t)                     # sklearn _char_ngrams 的空白折叠口径
    tf = {}
    n = len(t)
    a, b = m["ng"]
    for i in range(n):
        for k in range(a, b + 1):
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


def metrics_vec(p, y, thr):
    """向量化指标。p: 概率数组, y: 0/1 数组。"""
    pred = p >= thr
    ai = y == 1
    hum = y == 0
    tp = int(np.sum(pred & ai))
    fn = int(np.sum(~pred & ai))
    fp = int(np.sum(pred & hum))
    tn = int(np.sum(~pred & hum))
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n_ai=tp + fn, n_human=fp + tn, tp=tp, fn=fn, fp=fp, tn=tn,
                recall=rec, fpr=fpr, precision=prec, f1=f1)


def wilson(k, n, z=1.959963984540054):
    """二项比例的 Wilson 95% 区间（§1.17 同一口径）。"""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def min_n_for_upper_bound(k_fp, target=0.05, z=1.959963984540054):
    """观察到 k_fp 条误报时, 要让 Wilson 上界 ≤ target 至少需要多少条人类样本。"""
    for n in range(max(1, k_fp), 5000):
        lo, hi = wilson(k_fp, n, z)
        if hi <= target:
            return n
    return None


def q(a, lo=2.5, hi=97.5):
    return [round(float(np.percentile(a, lo)), 4), round(float(np.percentile(a, hi)), 4)]


def main():
    te = load("test")
    te_g = [r for r in te if r["top"] == GENRE]
    y = np.array([r["is_ai"] for r in te_g], dtype=np.int64)
    texts = [r["text"] for r in te_g]

    m = load_ckpt(NPZ)
    thr = m["thr"]
    p_sp = np.array([np_predict(t, m) for t in texts])

    clean = json.load(open(CLEAN, encoding="utf-8"))
    ref = clean["sections"]["specialist"][GENRE]
    gen_thr = float(ref["general_thr"])

    # 通用模型对照（同一 test 行, 用 p2_clean_eval 冻结的阈值, 不重调）
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import model_zoo  # noqa: E402
    p_gen = np.array([float(model_zoo.pred_en(t)) for t in texts])

    sp = metrics_vec(p_sp, y, thr)
    gp = metrics_vec(p_gen, y, gen_thr)
    delta_f1 = sp["f1"] - gp["f1"]

    # 冻结值核对（复现失败即报错 —— 发布数字必须可复跑, 同 p2_clean_eval 守卫）
    frozen = ref["specialist"]
    ok = (sp["n_ai"] == frozen["n_ai"] == 82 and sp["n_human"] == frozen["n_human"] == 59
          and abs(sp["f1"] - frozen["f1"]) <= 0.002
          and abs(sp["fpr"] - frozen["fpr"]) <= 0.005
          and abs(sp["recall"] - frozen["recall"]) <= 0.002
          and abs(round(thr, 3) - ref["specialist_thr"]) < 1e-9)
    if not ok:
        sys.exit("冻结值未能复现: %s vs %s" % (sp, frozen))

    # ---- Wilson 区间 ----
    w_rec = wilson(sp["tp"], sp["tp"] + sp["fn"])
    w_fpr = wilson(sp["fp"], sp["fp"] + sp["tn"])
    w_gen_fpr = wilson(gp["fp"], gp["fp"] + gp["tn"])

    # ---- 配对分层 bootstrap（类内重采样, 保持 AI/人类样本量不变） ----
    rng = np.random.default_rng(SEED)
    ai_idx = np.where(y == 1)[0]
    hum_idx = np.where(y == 0)[0]
    boot = collections.defaultdict(list)
    for _ in range(N_BOOT):
        ia = rng.choice(ai_idx, size=len(ai_idx), replace=True)
        ih = rng.choice(hum_idx, size=len(hum_idx), replace=True)
        idx = np.concatenate([ia, ih])
        s = metrics_vec(p_sp[idx], y[idx], thr)
        g = metrics_vec(p_gen[idx], y[idx], gen_thr)
        boot["recall"].append(s["recall"])
        boot["fpr"].append(s["fpr"])
        boot["f1"].append(s["f1"])
        boot["delta_f1"].append(s["f1"] - g["f1"])
        boot["delta_fpr"].append(s["fpr"] - g["fpr"])
    boot = {k: np.array(v) for k, v in boot.items()}

    res = {
        "generated_for": "2026-12-16 00:00 回检#14",
        "data": D,
        "artifact": "ckpt/p2_descriptive/desc.npz",
        "thr": round(thr, 3),
        "general_thr_from_clean_eval": gen_thr,
        "source_numbers_from": "docs/p2_clean_eval.json",
        "frozen_reproduced": True,
        "test": {"n": len(te_g), "n_ai": sp["n_ai"], "n_human": sp["n_human"],
                 "tp": sp["tp"], "fn": sp["fn"], "fp": sp["fp"], "tn": sp["tn"]},
        "point": {
            "specialist": {"recall": round(sp["recall"], 4), "fpr": round(sp["fpr"], 4),
                           "precision": round(sp["precision"], 4), "f1": round(sp["f1"], 4)},
            "general_calibrated": {"recall": round(gp["recall"], 4), "fpr": round(gp["fpr"], 4),
                                   "precision": round(gp["precision"], 4), "f1": round(gp["f1"], 4)},
            "delta_f1": round(delta_f1, 4),
        },
        "wilson_95": {
            "specialist_recall": [round(w_rec[0], 4), round(w_rec[1], 4)],
            "specialist_fpr": [round(w_fpr[0], 4), round(w_fpr[1], 4)],
            "general_fpr": [round(w_gen_fpr[0], 4), round(w_gen_fpr[1], 4)],
            "note": "二项比例精确区间不是正态近似; n 小的时候下界贴近 0、上界比点估计宽几倍",
        },
        "bootstrap": {
            "n_boot": N_BOOT, "seed": SEED, "scheme": "stratified within class, paired(specialist/general)",
            "recall_95": q(boot["recall"]),
            "fpr_95": q(boot["fpr"]),
            "f1_95": q(boot["f1"]),
            "delta_f1_95": q(boot["delta_f1"]),
            "p_delta_f1_gt_0": round(float(np.mean(boot["delta_f1"] > 0)), 4),
            "p_delta_f1_ge_0_02": round(float(np.mean(boot["delta_f1"] >= 0.02)), 4),
            "delta_fpr_95": q(boot["delta_fpr"]),
            "p_specialist_fpr_le_general": round(float(np.mean(boot["delta_fpr"] <= 0)), 4),
            "note": "bootstrap 只反映抽样波动, 不包含阈值/模型选择的方差; 门禁 1 的 +2 点余量看 p_delta_f1_ge_0_02",
        },
        "sample_size_for_fpr_target": {
            "target": 0.05,
            "min_human_n_by_observed_fp": [
                {"fp": k, "min_human_n": min_n_for_upper_bound(k, 0.05)}
                for k in (0, 1, 2)
            ],
            "current": {"fp": sp["fp"], "n_human": sp["n_human"],
                        "wilson_upper": round(w_fpr[1], 4),
                        "one_sided_rule_of_three_n_for_zero_fp": 60},
            "note": "当前 1 条误报 / 59 人 → Wilson 上界仍 > 5%; 要把「误报 ≤5%」当统计结论讲, 人类样本量得按上表补",
        },
    }

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("[%s] test n=%d AI=%d 人=%d thr=%.2f" % (GENRE, len(te_g), sp["n_ai"], sp["n_human"], thr))
    print("  point: recall %.4f  fpr %.4f  F1 %.4f  | general F1 %.4f  ΔF1 %+.4f"
          % (sp["recall"], sp["fpr"], sp["f1"], gp["f1"], delta_f1))
    print("  Wilson95 recall %s  fpr %s" % (res["wilson_95"]["specialist_recall"],
                                            res["wilson_95"]["specialist_fpr"]))
    print("  boot95 F1 %s  deltaF1 %s  P(dF1>=0.02)=%.3f  P(fpr_sp<=fpr_gen)=%.3f"
          % (res["bootstrap"]["f1_95"], res["bootstrap"]["delta_f1_95"],
             res["bootstrap"]["p_delta_f1_ge_0_02"],
             res["bootstrap"]["p_specialist_fpr_le_general"]))
    print("  min human n for FPR upper<=5%: {}".format(
        res["sample_size_for_fpr_target"]["min_human_n_by_observed_fp"]))
    print("wrote %s" % os.path.abspath(OUT))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
