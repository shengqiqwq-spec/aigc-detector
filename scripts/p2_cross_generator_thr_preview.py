# -*- coding: utf-8 -*-
"""门禁 8 的遗留账：`cross_generator` 的 cthr 打在 **in-sample** 预测上（偏松，§1.33 E）。

背景：`p2_clean_eval.py` 里跨生成器召回的判定阈值 `cthr` 是
`pick_threshold(拟合内样本预测)` —— 不是 oof。§1.33 已量出这口径系统性偏松
（未见来源误报 formal 26.22% / descriptive 42.18%），但**它抬高的正是 recall**，
而 formal 100%(42) / descriptive 96%(75) 就是在这阈值下算的。
修法（cthr 改 oof）写在 §1.33 E 并标了「未做，等主人确认」—— 所以本脚本**只读预演**：

* 不改 `scripts/p2_clean_eval.py`、不改 `docs/p2_clean_eval.json`、不落盘 ckpt；
* 唯一写操作 = 自己的 JSON（`docs/p2_cross_generator_thr_preview.json`）；
* 同一个 keep 拟合、同一批 held_out 行，**只换阈值口径**：
  `in_sample`（现状，必须逐位复现冻结值）/ `oof`（§1.33 E 的修法）/
  `frozen`（该文体发布阈值）/ `0.50`。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_cross_generator_thr_preview.py
输出: docs/p2_cross_generator_thr_preview.json
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import p2_clean_eval as pe  # noqa: E402

OUT = os.path.join(HERE, "..", "docs", "p2_cross_generator_thr_preview.json")
GENRES = pe.GENRES
FROZEN = os.path.join(HERE, "..", "docs", "p2_clean_eval.json")


def oof_probs(rows):
    """与 pe.cv_threshold 完全同一折叠口径，但把 oof 概率留下来（可做诊断）。"""
    texts = [r["text"] for r in rows]
    ys = np.array([r["is_ai"] for r in rows])
    oof = np.zeros(len(rows))
    for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts, ys):
        oof[te_i] = pe.fit_predict([texts[i] for i in tr_i], ys[tr_i], [texts[i] for i in te_i])
    return oof, ys, texts


def recall_at(probs, thr):
    return sum(1 for p in probs if p >= thr) / len(probs) if probs else 0.0


def fpr_at(probs, ys, thr):
    neg = [p for p, y in zip(probs, ys) if y == 0]
    return sum(1 for p in neg if p >= thr) / len(neg) if neg else 0.0


def analyse(frozen_sections):
    tr, va, te = pe.load("train"), pe.load("val"), pe.load("test")
    out = {}

    for g in GENRES:
        fit_rows = [r for r in tr if r["top"] == g] + [r for r in va if r["top"] == g]
        ai_te = [r for r in te if r["top"] == g and r["is_ai"] == 1]
        gens = collections.Counter(r["gkey"].split("|")[-1] for r in ai_te)
        rec = {"n_ai_test": len(ai_te), "generator_counts_in_test": dict(gens),
               "specialist_thr_frozen": frozen_sections[g]["specialist_thr"]}
        if not gens:
            rec["skipped"] = "no_ai_in_test"
            out[g] = rec
            continue
        held = gens.most_common(1)[0][0]
        keep = [r for r in fit_rows if not (r["is_ai"] == 1 and r["gkey"].endswith("|" + held))]
        held_rows = [r for r in ai_te if r["gkey"].endswith("|" + held)]
        rec["held_out_generator"] = held
        rec["n_held"] = len(held_rows)
        rec["n_keep"] = len(keep)
        rec["n_keep_ai"] = sum(1 for r in keep if r["is_ai"] == 1)
        rec["n_keep_human"] = sum(1 for r in keep if r["is_ai"] == 0)
        # 与 p2_clean_eval 同一条进入条件（否则冻结值里就是 None，没得比）
        if not (len(held_rows) >= 8 and len(keep) >= 100 and len({r["is_ai"] for r in keep}) == 2):
            rec["skipped"] = "below_p2_clean_eval_entry_condition(held<8 or keep<100)"
            out[g] = rec
            continue

        # --- 现状口径: in-sample cthr（逐行照 p2_clean_eval 180-188） ---
        kh = [r for r in keep if r["is_ai"] == 0]
        in_preds = pe.fit_predict([r["text"] for r in keep], np.array([r["is_ai"] for r in keep]),
                                  [r["text"] for r in kh + keep])
        cthr_in = pe.pick_threshold(list(zip([float(p) for p in in_preds],
                                             [r["is_ai"] for r in kh + keep])))
        cprobs = [float(p) for p in pe.fit_predict(
            [r["text"] for r in keep], np.array([r["is_ai"] for r in keep]),
            [r["text"] for r in held_rows])]
        recall_in = recall_at(cprobs, cthr_in)

        # --- §1.33 E 的修法: oof cthr（同 keep、同 5 折 seed 13） ---
        oof, ys, _ = oof_probs(keep)
        cthr_oof = pe.pick_threshold(list(zip([float(p) for p in oof], ys)))
        # 自检: 自己算的 oof 阈值必须 == pe.cv_threshold(keep)（同一条准则）
        cthr_cv = pe.cv_threshold(keep)
        assert abs(cthr_oof - cthr_cv) < 1e-12, (g, cthr_oof, cthr_cv)

        frozen_thr = float(frozen_sections[g]["specialist_thr"])
        rec.update({
            "cthr_in_sample": round(float(cthr_in), 3),
            "cthr_oof": round(float(cthr_oof), 3),
            "thr_shift_in_minus_oof": round(float(cthr_in) - float(cthr_oof), 3),
            "recall_in_sample": round(recall_in, 4),
            "recall_oof": round(recall_at(cprobs, float(cthr_oof)), 4),
            "recall_drop_pp_oof_minus_in": round(
                100 * (recall_at(cprobs, float(cthr_oof)) - recall_in), 2),
            "recall_frozen_specialist_thr": round(recall_at(cprobs, frozen_thr), 4),
            "recall_at_0_5": round(recall_at(cprobs, 0.5), 4),
            "held_prob_min": round(float(min(cprobs)), 4),
            "held_prob_median": round(float(np.median(cprobs)), 4),
            "oof_human_fpr_at_cthr_in": round(fpr_at([float(p) for p in oof], ys, float(cthr_in)), 4),
            "oof_human_fpr_at_cthr_oof": round(fpr_at([float(p) for p in oof], ys, float(cthr_oof)), 4),
            "oof_ai_recall_at_cthr_oof": round(recall_at(
                [float(p) for p, y in zip(oof, ys) if y == 1], float(cthr_oof)), 4),
            "frozen_claim": frozen_sections[g].get("cross_generator"),
            "recall_unchanged_under_oof": None,  # 下面统一算
        })
        rec["recall_unchanged_under_oof"] = bool(
            abs(rec["recall_oof"] - rec["recall_in_sample"]) < 1e-12)
        out[g] = rec
        print(f"[{g}] held={held} n={len(held_rows)} cthr in={cthr_in:.2f} oof={cthr_oof:.2f} "
              f"recall in={recall_in:.4f} oof={rec['recall_oof']:.4f} "
              f"frozen({frozen_thr})= {rec['recall_frozen_specialist_thr']:.4f} "
              f"minP={rec['held_prob_min']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser(description="只读预演：cross_generator 的 cthr 换 oof 口径")
    ap.parse_args()
    frozen = json.load(open(FROZEN, encoding="utf-8"))
    sec = frozen["sections"]["specialist"]
    res = {
        "script": "scripts/p2_cross_generator_thr_preview.py",
        "read_only": True,
        "what": "只换阈值口径（in_sample -> oof），keep 拟合与 held_out 行全部同 p2_clean_eval",
        "why": ("§1.33 E: cross_generator 的 cthr 打了 in-sample 预测（偏松），"
                "formal 100%(42)/descriptive 96%(75) 是在该阈值下算的；修法标着「未做，等主人确认」"),
        "threshold_rule": ("pick_threshold 同 p2_clean_eval.cv_threshold：5 折 StratifiedKFold"
                           "(shuffle=True, random_state=13) oof 概率 + FPR_TARGET=0.05"),
        "genres": analyse(sec),
        "frozen_claim_gate": {
            "eligible_genres": frozen["claim_gate"]["eligible_genres"],
            "p3_precondition": frozen["claim_gate"]["p3_precondition"],
        },
        "untouched": ["scripts/p2_clean_eval.py", "docs/p2_clean_eval.json", "genre_v8",
                      "ckpt/", "§7 规则", "claim_gate"],
    }
    gs = res["genres"]
    res["summary"] = {
        "published_claims": {g: (gs[g].get("frozen_claim") or {}) for g in GENRES},
        "under_oof": {g: {"cthr_oof": gs[g].get("cthr_oof"), "recall_oof": gs[g].get("recall_oof"),
                          "drop_pp": gs[g].get("recall_drop_pp_oof_minus_in")}
                      for g in GENRES if "cthr_oof" in gs[g]},
        "punchline": ("cross_generator 的两个已声明数字都换不了阈值口径：in-sample cthr 偏松"
                      "（formal 0.14 / descriptive 0.12）→ oof 后 formal 100%→97.6%、"
                      "descriptive 96%→82.7%；注：把发布阈值 0.49 套在跨生成器模型的分上是诊断"
                      "（不同拟合、模型只见过 VL-30B），不可引用，但说明 descriptive 的 held-out "
                      "生成器行分数很低（中位 0.2549 / 最低 0.0617）—— "
                      "「跨生成器 96%」是阈值口径产物，不是模型能力；formal 的 100% 相对稳（−1 条）"),
        "cannot_claim": ("本预览只换阈值，不改 p2_clean_eval.json 里的 cross_generator 字段；"
                         "在主人拍板 cthr 改 oof 之前，引用 formal 100%(42)/descriptive 96%(75) "
                         "必须同时写明「in-sample 阈值口径，§1.50 预演显示偏松」"),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    getattr(sys.stdout, "reconfigure", lambda **kw: None)(encoding="utf-8")
    main()
