# -*- coding: utf-8 -*-
"""P3 只读影子评估 —— 路由到 descriptive 专用检测器，端到端会不会更好？

为什么要有这个脚本
------------------
P2 只证明了「desc 专用模型在 descriptive 子集上比通用模型好」。P3 要回答的是
另一个问题：**真的按路由器分流**（而不是按金标签 `top` 分流）之后，整体指标是
变好还是变坏？这两件事不一样，中间隔着路由器的误判：

- 路由器把 formal 的行误判成 descriptive → 用错模型打分
- 路由器把 human descriptive 判成别的文体 → 该省的误报没省下来
- 低置信度回退通用模型 → 覆盖率不足，收益摊薄

所以本脚本做的是**影子模式**（shadow mode）：
对 genre_v8/test 每一条都算三种策略，**互不修改、不写回 detect()**：

  A. general    —— 现状：pred_en 原始概率 @0.5（与 p2_clean_eval 同一口径）
  B. shadow     —— 路由器说 descriptive 且 reliable 且过形态守卫 → desc ckpt(thr 0.49)
                   其余回退 general@0.5
  C. oracle     —— 按金标签 top==descriptive 分流（上界，仅供诊断，产品拿不到）

C 与 B 的差距 = 路由器本身的代价；A 与 B 的差距 = 现在接进去能得到什么。

约束（都是硬约束，不是注释）
--------------------------
* **绝不接入 detect()**：本脚本只 import model_zoo 读 pred_en，不改任何模块状态。
  P3 要求 ≥2 个达标 P2 子项目，现在只有 1 个（formal 已判死，§1.14）。
* 阈值不在 test 上选：desc 用 ckpt 里落盘的 0.49（train∪val CV 定出），
  general 用 shipped 的 0.5。test 只被读一次。
* 输出 docs/p3_shadow_eval.json，数字必须能被下一次回检原样复跑。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p3_shadow_eval.py
"""
import collections
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import genre_router  # noqa: E402
import model_zoo  # noqa: E402

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(ROOT, "docs", "p3_shadow_eval.json")
DESC_NPZ = os.path.join(ROOT, "ckpt", "p2_descriptive", "desc.npz")
GEN_THR = 0.5
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
_WS2 = re.compile(r"\s\s+")   # 必须与 sklearn _char_ngrams 一致（见 genre_router._ngrams 注释）


def load(n):
    p = os.path.join(D, n + ".jsonl")
    if not os.path.exists(p):
        raise SystemExit("缺数据: %s（设 GENRE_DIR_V8 指向 genre_v8）" % p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_desc(path=DESC_NPZ):
    z = np.load(path, allow_pickle=False)
    keys = [str(k) for k in z["keys"]]
    m = dict(ng=(int(z["cfg"][1]), int(z["cfg"][2])), sublinear=bool(z["cfg"][3]),
             use_idf=bool(z["cfg"][4]), lowercase=bool(z["cfg"][6]), keys=keys,
             idf=z["idf"].astype(np.float64), coef=z["coef"].astype(np.float64),
             intercept=float(z["intercept"][0]), thr=float(z["thr"][0]))
    m["keymap"] = {k: i for i, k in enumerate(keys)}   # 加载建一次, 别放进 predict
    return m


def desc_predict(text, m):
    t = text.lower() if m["lowercase"] else text
    t = _WS2.sub(" ", t)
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
    s = float(m["coef"] @ v + m["intercept"])
    return 1.0 / (1.0 + np.exp(-s))


def metrics(pairs, thr):
    tp = sum(1 for p, y in pairs if p >= thr and y == 1)
    fn = sum(1 for p, y in pairs if p < thr and y == 1)
    fp = sum(1 for p, y in pairs if p >= thr and y == 0)
    tn = sum(1 for p, y in pairs if p < thr and y == 0)
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn,
                recall=round(rec, 4), fpr=round(fpr, 4),
                precision=round(prec, 4), f1=round(f1, 4))


def metrics_pairs(pairs):
    tp = sum(1 for p, t, y in pairs if p >= t and y == 1)
    fn = sum(1 for p, t, y in pairs if p < t and y == 1)
    fp = sum(1 for p, t, y in pairs if p >= t and y == 0)
    tn = sum(1 for p, t, y in pairs if p < t and y == 0)
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn,
                recall=round(rec, 4), fpr=round(fpr, 4),
                precision=round(prec, 4), f1=round(f1, 4))


def main():
    rows = load("test")
    m = load_desc()

    recs = []
    for r in rows:
        text = r["text"]
        g = genre_router.detect_genre(text)
        rec = dict(text=text, true=r["top"], is_ai=int(r["is_ai"]), route=g["genre"],
                   conf=g["confidence"], reliable=bool(g["reliable"]),
                   reason=g.get("reason"))
        rec["p_gen"] = float(model_zoo.pred_en(text))
        routed = (g["genre"] == "descriptive" and g["reliable"])
        rec["routed"] = routed
        rec["p_desc"] = desc_predict(text, m) if routed else None
        recs.append(rec)

    def policy(name, pick):
        pairs = [(p, thr, x["is_ai"]) for x in recs for p, thr in [pick(x)]]
        out = metrics_pairs(pairs)
        out["policy"] = name
        out["n_routed"] = sum(1 for x in recs if x["routed"]) if name != "general" else 0
        return out

    general = policy("general", lambda x: (x["p_gen"], GEN_THR))
    shadow = policy("shadow_router",
                    lambda x: ((x["p_desc"], m["thr"]) if x["routed"] else (x["p_gen"], GEN_THR)))
    def oracle_pick(x):
        if x["true"] != "descriptive":
            return x["p_gen"], GEN_THR
        if x["p_desc"] is None:      # 未走路由的行也要打分, 这是"金标签分流"的上界
            x["p_desc"] = desc_predict(x["text"], m)
        return x["p_desc"], m["thr"]

    oracle = policy("oracle_true_genre", oracle_pick)


    # 覆盖率 / 路由器与金标签的转移
    cov = {}
    for is_ai in (0, 1):
        sub = [x for x in recs if x["is_ai"] == is_ai]
        cov["ai" if is_ai else "human"] = {
            "n": len(sub),
            "routed_desc": sum(1 for x in sub if x["routed"]),
            "share_routed": round(sum(1 for x in sub if x["routed"]) / max(1, len(sub)), 4),
            "unreliable": sum(1 for x in sub if not x["reliable"]),
            "rejected_form": sum(1 for x in sub if x["reason"] in
                                 ("fragment_short", "table", "transcript", "json", "code")),
        }
    trans = collections.Counter((x["true"], x["route"]) for x in recs)

    # 分流到 descriptive 的行上，两种模型判定翻转的明细。
    # 只看整体 F1 会掩盖"救回多少误报 / 丢了多少 AI"这两件不同的事。
    flips = {"human_rescued_fp_to_tn": 0, "human_harmed_tn_to_fp": 0,
             "ai_kept_tp": 0, "ai_lost_tp_to_fn": 0, "ai_gained_fn_to_tp": 0}
    for x in recs:
        if not x["routed"]:
            continue
        dg = x["p_gen"] >= GEN_THR
        ds = x["p_desc"] >= m["thr"]
        if x["is_ai"] == 0:
            if dg and not ds:
                flips["human_rescued_fp_to_tn"] += 1
            elif ds and not dg:
                flips["human_harmed_tn_to_fp"] += 1
        else:
            if dg and ds:
                flips["ai_kept_tp"] += 1
            elif dg and not ds:
                flips["ai_lost_tp_to_fn"] += 1
            elif ds and not dg:
                flips["ai_gained_fn_to_tp"] += 1

    # 只看真 descriptive 子集：专用 vs 通用（这是 P2 已经量过的，复算一次做交叉校验）
    desc_rows = [x for x in recs if x["true"] == "descriptive"]
    sub_gen = metrics([(x["p_gen"], x["is_ai"]) for x in desc_rows], GEN_THR)
    sub_desc = metrics([(desc_predict(x["text"], m), x["is_ai"]) for x in desc_rows], m["thr"])
    sub_routed_gen = metrics([(x["p_gen"], x["is_ai"]) for x in desc_rows if x["routed"]], GEN_THR)
    sub_routed_desc = metrics([(x["p_desc"], x["is_ai"]) for x in desc_rows if x["routed"]], m["thr"])

    res = {
        "generated_from": "scripts/p3_shadow_eval.py",
        "data": D, "test_n": len(recs),
        "config": {"general": "pred_en raw @%.2f" % GEN_THR,
                   "desc": "ckpt/p2_descriptive/desc.npz @%.2f (train∪val CV)" % m["thr"],
                   "route_rule": "genre=='descriptive' and reliable(conf>=%.2f) and form_guard pass"
                                 % genre_router.CONF_THRESHOLD,
                   "wired_into_detect": False},
        "policies": {"general": general, "shadow_router": shadow, "oracle_true_genre": oracle},
        "delta_shadow_vs_general": {
            "f1": round(shadow["f1"] - general["f1"], 4),
            "recall": round(shadow["recall"] - general["recall"], 4),
            "fpr": round(shadow["fpr"] - general["fpr"], 4),
        },
        "route_cost_gap_shadow_vs_oracle": {
            "f1": round(shadow["f1"] - oracle["f1"], 4),
            "fpr": round(shadow["fpr"] - oracle["fpr"], 4),
        },
        "coverage": cov,
        "routed_flips": flips,
        "router_confusion_vs_gold": {"%s->%s" % k: v for k, v in sorted(trans.items())},
        "descriptive_subset": {"general": sub_gen, "specialist": sub_desc,
                               "routed_only_general": sub_routed_gen,
                               "routed_only_specialist": sub_routed_desc},
    }
    # 判定: P3 只读准备是否值得继续（不进 detect）
    d = res["delta_shadow_vs_general"]
    res["verdict"] = {
        "p3_prep_worth_it": bool(d["f1"] > 0 or d["fpr"] < 0),
        "gate2_fpr_ok": bool(d["fpr"] <= 0.005),
        "reason": ("shadow 整体 F1 %+.4f / FPR %+.4f（门禁2：误报升幅须 ≤0.5 点）"
                   % (d["f1"], d["fpr"])),
        "blocker": "P3 前置未满足: 达标 P2 子项目 1/2，故本脚本只读、不接 detect()",
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("== P3 影子评估 (genre_v8/test, n=%d) ==" % len(recs))
    for k in ("general", "shadow_router", "oracle_true_genre"):
        p = res["policies"][k]
        print("%-18s F1 %.4f  rec %.4f  FPR %.4f  (AI %d / 人 %d)" %
              (k, p["f1"], p["recall"], p["fpr"], p["n_ai"], p["n_human"]))
    print("shadow - general: F1 %+.4f  rec %+.4f  FPR %+.4f" %
          (d["f1"], d["recall"], d["fpr"]))
    print("覆盖: AI %d/%d, 人 %d/%d 路由到 descriptive" %
          (cov["ai"]["routed_desc"], cov["ai"]["n"], cov["human"]["routed_desc"], cov["human"]["n"]))
    print("翻转: 人类误报救回 %d / 人类新增误报 %d · AI 保住 %d / 丢失 %d / 新增 %d" %
          (flips["human_rescued_fp_to_tn"], flips["human_harmed_tn_to_fp"],
           flips["ai_kept_tp"], flips["ai_lost_tp_to_fn"], flips["ai_gained_fn_to_tp"]))
    print("desc 子集: 通用 F1 %.4f/FPR %.4f -> 专用 F1 %.4f/FPR %.4f" %
          (sub_gen["f1"], sub_gen["fpr"], sub_desc["f1"], sub_desc["fpr"]))
    print("写出", OUT)


if __name__ == "__main__":
    if "--help" in sys.argv:
        print(__doc__)
        sys.exit(0)
    main()
