# -*- coding: utf-8 -*-
"""只读推演：把盘上 145 条未用的 descriptive SE 真人也纳入池 → 重新切分 → 重测 descriptive（回检#16）

§1.21 的盘点已经证明这 145 条真人一直躺在 D:/ai_train/data/genre_human/en 里没有进过池
（v7 配平用 random.choices 有放回抽样，420 条抽 434 次去重只剩 275）。
但 §1.21 只做了**计数投影**（test 人类 59→88），没量过「真的加进去、切分重排之后
descriptive 专用检测器的 F1 / 误报 / Wilson 区间会变成什么样」。而 §1.17/§1.21 都
写着一句「加新行会改变贪心分组 → genre_v8 冻结切分作废，发布数字要在新切分上重测」。
本轮把这个「重测」在内存里预先跑一遍，让主人拍板时看到的是实测而不是投影。

**只读**：不写任何数据文件，不改 genre_v8，不训练落盘 ckpt。只写 docs/p2_descriptive_human_sim.json。

做法（与 build_genre_v8_split.py / p2_clean_eval.py 同一规则）：
  1. 池 = 现 genre_v8 train/val/test 2867 行 + 145 条未用 descriptive 真人（gkey=H|se|<site>）
  2. 分组键 = gkey|md5(norm)[:8]|md5(norm)%50，seed 23 整组贪心 70/10/20
  3. 泄漏自检（test 原文 ∩ train∪val == 0）
  4. descriptive：train 拟合 → train∪val 五折 CV 定阈 → 新 test 报告；通用 pred_en 同法对照
  5. Wilson 95 区间（误报/召回）
"""
import collections
import hashlib
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

import p2_clean_eval as pe  # noqa: E402
import p2_pool_supply_audit as sup  # noqa: E402

V8 = r"D:/ai_train/data/genre_v8"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs",
                   "p2_descriptive_human_sim.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]


def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - hw), 4), round(min(1.0, c + hw), 4)]


def load(n):
    return [json.loads(l) for l in open(os.path.join(V8, n + ".jsonl"), encoding="utf-8") if l.strip()]


def split_pool(pool, seed=23):
    """build_genre_v8_split.py 的同一规则，纯内存。"""
    groups = collections.defaultdict(list)
    for r in pool:
        n = norm(r["text"])
        groups[r["gkey"] + "|" + h(n)[:8] + "|" + str(int(h(n), 16) % 50)].append(r)
    gk = sorted(groups)
    random.Random(seed).shuffle(gk)
    tgt = {"train": 0.7, "val": 0.1, "test": 0.2}
    sp = {k: [] for k in tgt}
    sz = {k: 0 for k in tgt}
    for k in gk:
        arr = groups[k]
        pick = min(sp, key=lambda s: (sz[s] - tgt[s] * len(pool)) / max(tgt[s] * len(pool), 1))
        sp[pick].extend(arr)
        sz[pick] += len(arr)
    return sp


def main():
    if not os.path.isdir(V8):
        sys.exit("genre_v8 不存在，跳过（CI 无本地数据）")

    tr, va, te = load("train"), load("val"), load("test")
    pool = tr + va + te
    assert len(pool) == 2867, len(pool)

    # ---- 1. 找盘上未用的 descriptive 真人（规则同 p2_pool_supply_audit.build_candidates） ----
    ai_c, human_c = sup.build_candidates()
    used_h = {norm(r["text"]) for r in pool if r["is_ai"] == 0}
    used_all = {norm(r["text"]) for r in pool}
    extra = [r for r in human_c if r["top"] == "descriptive" and norm(r["text"]) not in used_h]
    extra = [r for r in extra if norm(r["text"]) not in used_all]
    by_site = collections.Counter(r["source"].split(":", 1)[1] for r in extra)
    print(f"[1] 未用 descriptive 真人: {len(extra)} 条  {dict(by_site)}")

    new_rows = []
    for r in extra:
        site = r["source"].split(":", 1)[1]
        new_rows.append({"text": r["text"], "top": "descriptive", "is_ai": 0, "gkey": "H|se|" + site})

    aug = pool + new_rows
    print(f"[2] 扩池: {len(pool)} + {len(new_rows)} = {len(aug)}")

    # ---- 2. 重切分（同规则） ----
    sp = split_pool(aug, seed=23)
    tr2, va2, te2 = sp["train"], sp["val"], sp["test"]
    leak = sum(1 for r in te2 if norm(r["text"]) in {norm(x["text"]) for x in tr2 + va2})
    print(f"[3] 新切分: train {len(tr2)} / val {len(va2)} / test {len(te2)}  泄漏 {leak}")
    assert leak == 0, "新切分泄漏，推演无效"

    by = {name: dict(collections.Counter(r["top"] for r in arr)) for name, arr in sp.items()}

    # 旧 test 有多少行在新切分里换了集（衡量代价）
    old_te_txt = {norm(r["text"]) for r in te}
    new_te_txt = {norm(r["text"]) for r in te2}
    moved = len(old_te_txt - new_te_txt)

    # ---- 3. descriptive 重测（p2_clean_eval 同流程） ----
    from sklearn.model_selection import StratifiedKFold

    def oof_of(rows):
        texts = [r["text"] for r in rows]
        ys = np.array([r["is_ai"] for r in rows])
        oof = np.zeros(len(rows))
        for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts, ys):
            oof[te_i] = pe.fit_predict([texts[i] for i in tr_i], ys[tr_i], [texts[i] for i in te_i])
        return oof, ys

    def desc_eval(tr_rows, va_rows, te_rows, tag):
        tr_g = [r for r in tr_rows if r["top"] == "descriptive"]
        te_g = [r for r in te_rows if r["top"] == "descriptive"]
        fit_rows = tr_g + [r for r in va_rows if r["top"] == "descriptive"]
        # CV 定阈（同 p2_clean_eval）+ 单独记 oof 指标：若 oof 已饱和(F1 1.0/误报 0)，
        # 说明这次「满分」没有选择信号，按 §1.14 formal 判例只能当观察，不能当能力提升
        thr = pe.cv_threshold(fit_rows)
        oof, oof_y = oof_of(fit_rows)
        oofm = pe.metrics(list(zip([float(p) for p in oof], [int(y) for y in oof_y])), thr)
        probs = pe.fit_predict([r["text"] for r in tr_g], np.array([r["is_ai"] for r in tr_g]),
                               [r["text"] for r in te_g])
        probs = [float(p) for p in probs]
        spm = pe.metrics(list(zip(probs, [r["is_ai"] for r in te_g])), thr)
        ai_p = [p for p, r in zip(probs, te_g) if r["is_ai"] == 1]
        hu_p = [p for p, r in zip(probs, te_g) if r["is_ai"] == 0]

        gen_fit = [float(pe.model_zoo.pred_en(r["text"])) for r in fit_rows]
        gen_thr = pe.pick_threshold(list(zip(gen_fit, [r["is_ai"] for r in fit_rows])))
        gen_te = [(float(pe.model_zoo.pred_en(r["text"])), r["is_ai"]) for r in te_g]
        gp = pe.metrics(gen_te, gen_thr)

        fp = int(round(spm["fpr"] * spm["n_human"]))
        tp = int(round(spm["recall"] * spm["n_ai"]))
        new_txt = {norm(r["text"]) for r in new_rows}
        n_te_human_new = sum(1 for r in te_g if r["is_ai"] == 0 and norm(r["text"]) in new_txt)
        out = {
            "tag": tag, "test_n": spm["n"], "n_ai": spm["n_ai"], "n_human": spm["n_human"],
            "thr": round(thr, 3),
            "recall": round(spm["recall"], 4), "fpr": round(spm["fpr"], 4), "f1": round(spm["f1"], 4),
            "fp_n": fp, "tp_n": tp,
            "test_humans_from_newly_added": n_te_human_new,
            "oof_f1": round(oofm["f1"], 4), "oof_fpr": round(oofm["fpr"], 4),
            "oof_saturated": bool(oofm["f1"] >= 0.9999 and oofm["fpr"] <= 1e-9),
            "test_min_ai_p": round(min(ai_p), 4) if ai_p else None,
            "test_max_human_p": round(max(hu_p), 4) if hu_p else None,
            "test_score_gap": (round(min(ai_p) - max(hu_p), 4) if ai_p and hu_p else None),
            "fpr_wilson95": wilson(fp, spm["n_human"]),
            "recall_wilson95": wilson(tp, spm["n_ai"]),
            "general_thr": round(gen_thr, 3),
            "general_recall": round(gp["recall"], 4), "general_fpr": round(gp["fpr"], 4),
            "general_f1": round(gp["f1"], 4),
            "delta_f1": round(spm["f1"] - gp["f1"], 4),
            "delta_fpr": round(spm["fpr"] - gp["fpr"], 4),
            "gate_f1_plus2": bool(spm["f1"] >= gp["f1"] + 0.02),
            "gate_fpr_not_up": bool(spm["fpr"] <= gp["fpr"] + 1e-9),
            "n_ai_ok": bool(spm["n_ai"] >= 30),
        }
        print(f"[{tag}] n={spm['n']} AI={spm['n_ai']} 人={spm['n_human']} thr={thr:.2f} "
              f"召回={spm['recall']:.1%} 误报={spm['fpr']:.1%}({fp}/{spm['n_human']}) F1={spm['f1']:.4f} | "
              f"通用 F1={gp['f1']:.4f} 误报={gp['fpr']:.1%} ΔF1={spm['f1']-gp['f1']:+.4f}")
        return out

    base = desc_eval(tr, va, te, "frozen_v8")
    newd = desc_eval(tr2, va2, te2, "augmented_resplit")

    # ---- 4. 分解实验：不重切分，用「冻结的旧 train」直接测那 145 条新人类 ----
    # 目的：回答「新切分上的 1.0000 是真本事，还是换了考卷」。这 145 条从未进过任何 train/test，
    # 对冻结模型是干净的未见样本；同时把旧 test 的 59 条人类一起量，看新人类是不是更难。
    tr_g = [r for r in tr if r["top"] == "descriptive"]
    thr_f = base["thr"]
    old_te_h = [r for r in te if r["top"] == "descriptive" and r["is_ai"] == 0]
    p_old = [float(x) for x in pe.fit_predict([r["text"] for r in tr_g],
                                              np.array([r["is_ai"] for r in tr_g]),
                                              [r["text"] for r in old_te_h])]
    p_new = [float(x) for x in pe.fit_predict([r["text"] for r in tr_g],
                                              np.array([r["is_ai"] for r in tr_g]),
                                              [r["text"] for r in new_rows])]
    fp_old = sum(1 for p in p_old if p >= thr_f)
    fp_new = sum(1 for p in p_new if p >= thr_f)
    probe = {
        "note": ("冻结 descriptive 专用模型(旧 train 拟合, thr=%.2f) 在两个从未见过的真人集合上的误报 —— "
                 "旧 test 人类 59 条 vs 盘上新增的 145 条" % thr_f),
        "old_test_humans": {"n": len(p_old), "fp": fp_old, "fpr": round(fp_old / len(p_old), 4),
                            "wilson95_upper": wilson(fp_old, len(p_old))[1],
                            "median_p": round(float(np.median(p_old)), 4)},
        "new_145_humans": {"n": len(p_new), "fp": fp_new, "fpr": round(fp_new / len(p_new), 4),
                           "wilson95_upper": wilson(fp_new, len(p_new))[1],
                           "median_p": round(float(np.median(p_new)), 4),
                           "by_site": {s: {"n": n, "fp": sum(
                               1 for p, r in zip(p_new, new_rows)
                               if p >= thr_f and r["gkey"].endswith("|" + s))}
                               for s, n in by_site.items()}},
        "pooled": {"n": len(p_old) + len(p_new), "fp": fp_old + fp_new,
                   "fpr": round((fp_old + fp_new) / (len(p_old) + len(p_new)), 4),
                   "wilson95_upper": wilson(fp_old + fp_new, len(p_old) + len(p_new))[1]},
    }
    print(f"[4] 冻结模型测新人类: 旧59 误报 {fp_old}/59 (中位 {probe['old_test_humans']['median_p']}) | "
          f"新145 误报 {fp_new}/145 (中位 {probe['new_145_humans']['median_p']})")

    # 冻结口径的对照（应从 p2_clean_eval.json 复现）
    frozen_json = {}
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_clean_eval.json")
    if os.path.exists(p):
        fresh = json.load(open(p, encoding="utf-8"))["sections"]["specialist"]["descriptive"]
        frozen_json = {"f1": fresh["specialist"]["f1"], "fpr": round(fresh["specialist"]["fpr"], 4),
                       "recall": round(fresh["specialist"]["recall"], 4),
                       "thr": fresh["specialist_thr"], "n_ai": fresh["n_ai"], "n_human": fresh["n_human"]}
    controls_reproduced = (
        frozen_json
        and abs(base["f1"] - round(frozen_json["f1"], 4)) < 1e-9
        and abs(base["fpr"] - frozen_json["fpr"]) < 1e-9
        and abs(base["recall"] - frozen_json["recall"]) < 1e-9
        and base["thr"] == frozen_json["thr"]
        and base["n_ai"] == frozen_json["n_ai"] and base["n_human"] == frozen_json["n_human"]
    )

    report = {
        "read_only": True,
        "purpose": ("§1.21 的 145 条盘上未用 descriptive 真人 —— 真的加进去 + 重切分后 descriptive "
                    "专用检测器会是什么样（实测，非计数投影）；供主人拍板，本轮不改 genre_v8"),
        "control": {"frozen_v8_reproduced_from_json": bool(controls_reproduced),
                    "frozen_json": frozen_json, "measured_now": {
                        "f1": base["f1"], "fpr": base["fpr"], "recall": base["recall"],
                        "thr": base["thr"], "n_ai": base["n_ai"], "n_human": base["n_human"]}},
        "added_humans": len(new_rows), "added_by_site": dict(by_site),
        "split": {
            "pool": len(aug),
            "sizes": {k: len(v) for k, v in sp.items()},
            "by_genre": by,
            "leak_check": {"test_rows": len(te2), "exact_dup_in_train_val": leak},
            "old_test_rows_moved_out": moved,
            "old_test_rows": len(te),
            "note": "加行会改变整组贪心分配 → 四个文体的 test 构成全部重排，不只是 descriptive",
        },
        "descriptive_frozen_split": base,
        "descriptive_augmented_split": newd,
        "extra_humans_probe": probe,
        "cost": {
            "old_test_rows_moved_out": moved,
            "old_test_rows": len(te),
            "share_moved": round(moved / len(te), 4),
            "what_it_costs": ("旧 test 574 行里 %d 行(%.0f%%) 在新切分中换了集 —— 「加 145 条」不是只多 29 条 "
                              "test 行，而是四个文体的冻结切分全部重排：router 门禁3、p3_shadow_eval、"
                              "p2_clean_eval 的四个文体数字都要在新切分上重测（ckpt 不重训），"
                              "对旧数字的可比性一并失效" % (moved, 100.0 * moved / len(te))),
        },
        "verdict_vs_gate": {
            "gate1_f1_plus2": newd["gate_f1_plus2"],
            "gate2_fpr_not_up": newd["gate_fpr_not_up"],
            "n_ai_ok": newd["n_ai_ok"],
            "fpr_wilson_upper": newd["fpr_wilson95"][1],
            "fpr_upper_under_5pct": bool(newd["fpr_wilson95"][1] <= 0.05),
            "read": ("门禁 1/2/样本量 三项仍须用新切分的数字重判；误报的 Wilson 上界是否压到 5% 以下"
                     "就是 §1.20 那道「统计上能不能说误报≤5%」的题"),
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n[wrote]", os.path.abspath(OUT))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
