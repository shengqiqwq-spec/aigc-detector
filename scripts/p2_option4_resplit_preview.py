# -*- coding: utf-8 -*-
"""只读推演：若采纳 §1.22 的「选项④：把盘上 145 条 descriptive 真人也纳入并重切分」，
四个文体 + 路由器在新切分上会是什么样（回检#17，P2 准备）

§1.22 只在新切分上重测了 **descriptive**（F1 1.0000 / 0 误报 / 182 条），但同节 §C 写明
「加 145 条会改变整组贪心分配 → 四个文体的冻结切分全部重排，router 门禁3、p3_shadow_eval、
p2_clean_eval 的四个文体数字都要在新切分上重测」。主人拍板③/④时缺的正是这张「④的全量账单」：
如果走④，formal 还是判死吗？instructional/colloquial 的 n_ai 会不会跨过 30？
路由器在新切分上的准确率/gap 会不会变坏？门禁 8 的跨生成器结论还成立吗？

本脚本在内存里把 ④ 完整重测一遍（**只读**：不改 genre_v8、不写数据、不落盘 ckpt），
用 p2_clean_eval 的同一套函数（cv_threshold / fit_predict / metrics / 通用对照 / 跨生成器），
输出 docs/p2_option4_resplit_preview.json。

必须一起读的警告：新切分 = 新考卷，数字不能与冻结 v8 直接相减当能力变化；
唯一可比的是「同一考卷内 专用 vs 通用」的 ΔF1 / ΔFPR（每类都在新考卷内对称重定阈）。
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

import genre_router  # noqa: E402
import p2_clean_eval as pe  # noqa: E402
import p2_cross_generator_thr_preview as thrprev  # noqa: E402
import p2_descriptive_human_sim as sim  # noqa: E402
import p2_pool_supply_audit as sup  # noqa: E402

V8 = r"D:/ai_train/data/genre_v8"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs",
                   "p2_option4_resplit_preview.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
PLACEHOLDER_GENS = {"?", "", "unknown", "none", "None"}


def router_eval(te):
    labs = [r["top"] for r in te if r["is_ai"] == 1]
    preds = [genre_router.detect_genre(r["text"])["genre"] for r in te if r["is_ai"] == 1]
    acc_ai = sum(1 for a, b in zip(labs, preds) if a == b) / max(1, len(labs))
    h_labs = [r["top"] for r in te if r["is_ai"] == 0]
    h_preds = [genre_router.detect_genre(r["text"])["genre"] for r in te if r["is_ai"] == 0]
    acc_h = sum(1 for a, b in zip(h_labs, h_preds) if a == b) / max(1, len(h_labs))
    per_class = {}
    for g in GENRES:
        yt = labs + h_labs
        yp = preds + h_preds
        f, r = pe.f1_of(yt, yp, g)
        per_class[g] = {"f1": round(f, 4), "recall": round(r, 4)}
    cnt = collections.Counter((r["top"], r["is_ai"]) for r in te)
    cor = sum(max(cnt[(g, 0)], cnt[(g, 1)]) for g in GENRES)
    return {
        "acc_ai": round(acc_ai, 4), "acc_human": round(acc_h, 4),
        "gap": round(abs(acc_ai - acc_h), 4),
        "gate3_pass_gap_le_0.15": bool(abs(acc_ai - acc_h) <= 0.15),
        "per_class": per_class,
        "label_confound_genre_guesses_ai": round(cor / len(te), 4),
    }


def genre_eval(g, tr, va, te, te_all):
    tr_g = [r for r in tr if r["top"] == g]
    va_g = [r for r in va if r["top"] == g]
    te_g = [r for r in te if r["top"] == g]
    fit_rows = tr_g + va_g
    thr = pe.cv_threshold(fit_rows)

    # oof（仅用于「是否饱和」自检，同 §1.22 判例）
    from sklearn.model_selection import StratifiedKFold
    texts_fit = [r["text"] for r in fit_rows]
    ys_fit = np.array([r["is_ai"] for r in fit_rows])
    oof = np.zeros(len(fit_rows))
    for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts_fit, ys_fit):
        oof[te_i] = pe.fit_predict([texts_fit[i] for i in tr_i], ys_fit[tr_i],
                                   [texts_fit[i] for i in te_i])
    oofm = pe.metrics(list(zip([float(p) for p in oof], [int(y) for y in ys_fit])), thr)

    probs = [float(p) for p in pe.fit_predict([r["text"] for r in tr_g],
                                              np.array([r["is_ai"] for r in tr_g]),
                                              [r["text"] for r in te_g])]
    sp = pe.metrics(list(zip(probs, [r["is_ai"] for r in te_g])), thr)

    gen_fit = [float(pe.model_zoo.pred_en(r["text"])) for r in fit_rows]
    gen_thr = pe.pick_threshold(list(zip(gen_fit, [r["is_ai"] for r in fit_rows])))
    gen_te = [(float(pe.model_zoo.pred_en(r["text"])), r["is_ai"]) for r in te_g]
    gp = pe.metrics(gen_te, gen_thr)

    gate1 = sp["f1"] >= gp["f1"] + 0.02
    gate2 = sp["fpr"] <= gp["fpr"] + 1e-9
    n_ai_ok = sp["n_ai"] >= pe.MIN_AI_FOR_CLAIM
    # §1.14 判例: 5 折 CV 若已饱和(oof F1=1.0 且 误报=0) → 没有阈值选择信号,
    # oof 定出的阈值只是「最松的那个满分阈值」, test 上过线属阈值抽奖, 不得当通过。
    cv_saturated = bool(oofm["f1"] >= 0.9999 and oofm["fpr"] <= 1e-9)
    if not gate1:
        verdict = "❌F1不足"
    elif not gate2:
        verdict = "❌误报升"
    elif not n_ai_ok:
        verdict = "⚠️观察(n_ai<30,不得立项)"
    elif cv_saturated:
        verdict = "⚠️观察(CV饱和,无选择信号)"
    else:
        verdict = "✅通过"

    # 跨生成器（同 p2_clean_eval 规则）
    ai_te = [r for r in te_g if r["is_ai"] == 1]
    gens = collections.Counter(r["gkey"].split("|")[-1] for r in ai_te)
    cross = None
    if gens:
        held = gens.most_common(1)[0][0]
        keep = [r for r in fit_rows if not (r["is_ai"] == 1 and r["gkey"].endswith("|" + held))]
        held_rows = [r for r in ai_te if r["gkey"].endswith("|" + held)]
        if len(held_rows) >= 8 and len(keep) >= 100 and len({r["is_ai"] for r in keep}) == 2:
            kh = [r for r in keep if r["is_ai"] == 0]
            kprobs = [float(p) for p in pe.fit_predict([r["text"] for r in keep],
                                                       np.array([r["is_ai"] for r in keep]),
                                                       [r["text"] for r in kh + keep])]
            cthr = pe.pick_threshold(list(zip(kprobs, [r["is_ai"] for r in kh + keep])))
            cprobs = pe.fit_predict([r["text"] for r in keep],
                                    np.array([r["is_ai"] for r in keep]),
                                    [r["text"] for r in held_rows])
            # §1.57 / 回检#68：拟合侧规模 + 阈值口径（同 p2_clean_eval 的披露规则）
            keep_ai = [r for r in keep if r["is_ai"] == 1]
            oof_k, ys_k, _ = thrprev.oof_probs(keep)
            cthr_oof = pe.pick_threshold(list(zip([float(p) for p in oof_k], ys_k)))
            oof_neg = [float(p) for p, y in zip(oof_k, ys_k) if y == 0]
            recall_oof = sum(1 for p in cprobs if p >= cthr_oof) / len(held_rows)
            cross = dict(held_out_generator=held, n=len(held_rows),
                         recall=round(sum(1 for p in cprobs if p >= cthr) / len(held_rows), 4),
                         valid=held not in PLACEHOLDER_GENS,
                         n_keep=len(keep), n_keep_ai=len(keep_ai),
                         n_keep_human=len(keep) - len(keep_ai),
                         n_keep_ai_by_gen=dict(sorted(collections.Counter(
                             r["gkey"].split("|")[-1] for r in keep_ai).items())),
                         threshold_method="in_sample_pick_threshold",
                         cthr_in_sample=round(float(cthr), 3),
                         cthr_oof=round(float(cthr_oof), 3),
                         recall_oof=round(recall_oof, 4),
                         recall_drop_pp_oof_minus_in=round(
                             100 * (recall_oof - sum(1 for p in cprobs if p >= cthr) / len(held_rows)), 2),
                         oof_human_fpr_at_cthr_in=round(
                             sum(1 for p in oof_neg if p >= cthr) / len(oof_neg), 4) if oof_neg else None,
                         threshold_caveat={
                             "issue": ("§1.50: cthr 是 pick_threshold(拟合内预测) 的 in-sample 阈值，"
                                       "系统性偏松；换 5 折 oof 阈值后 recall 见 recall_oof"),
                             "rule": ("引用 cross_generator.recall 必须同时写出 in-sample 与 oof 两个数，"
                                      "并同写拟合侧 AI 条数 n_keep_ai"),
                             "decision_pending": "cthr 是否改 oof 等主人拍板；本字段只标注口径，未改 recall/n/valid",
                         })
            if not cross["valid"]:
                cross["reason"] = "held_out_generator 是占位符，不是真实生成器"

    fp = int(round(sp["fpr"] * sp["n_human"]))
    tp = int(round(sp["recall"] * sp["n_ai"]))
    return {
        "test_n": len(te_g), "n_ai": sp["n_ai"], "n_human": sp["n_human"],
        "generators_in_test_ai": dict(gens),
        "n_generators": len(gens),
        "specialist_thr": round(thr, 3),
        "specialist": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sp.items()},
        "fp_n": fp, "tp_n": tp,
        "fpr_wilson95": sim.wilson(fp, sp["n_human"]),
        "recall_wilson95": sim.wilson(tp, sp["n_ai"]),
        "oof_f1": round(oofm["f1"], 4), "oof_fpr": round(oofm["fpr"], 4),
        "oof_saturated": cv_saturated,
        "cv_saturated": cv_saturated,
        "general_thr": round(gen_thr, 3),
        "general_calibrated": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in gp.items()},
        "delta_f1": round(sp["f1"] - gp["f1"], 4),
        "delta_fpr": round(sp["fpr"] - gp["fpr"], 4),
        "gate_f1": bool(gate1), "gate_fpr": bool(gate2), "n_ai_ok": bool(n_ai_ok),
        "verdict": verdict, "claim_eligible": bool(verdict == "✅通过"),
        "cross_generator": cross,
    }


def main():
    if not os.path.isdir(V8):
        sys.exit("genre_v8 不存在，跳过（CI 无本地数据）")

    tr, va, te = sim.load("train"), sim.load("val"), sim.load("test")
    pool = tr + va + te
    assert len(pool) == 2867, len(pool)

    # ---- 1. 145 条盘上未用 descriptive 真人（同 §1.22） ----
    ai_c, human_c = sup.build_candidates()
    used_all = {sim.norm(r["text"]) for r in pool}
    extra = [r for r in human_c if r["top"] == "descriptive" and sim.norm(r["text"]) not in used_all]
    by_site = collections.Counter(r["source"].split(":", 1)[1] for r in extra)
    new_rows = [{"text": r["text"], "top": "descriptive", "is_ai": 0,
                 "gkey": "H|se|" + r["source"].split(":", 1)[1]} for r in extra]
    print(f"[1] 未用 descriptive 真人: {len(extra)}  {dict(by_site)}")

    aug = pool + new_rows
    sp = sim.split_pool(aug, seed=23)
    tr2, va2, te2 = sp["train"], sp["val"], sp["test"]
    leak = sum(1 for r in te2 if sim.norm(r["text"]) in {sim.norm(x["text"]) for x in tr2 + va2})
    print(f"[2] 扩池 {len(aug)} → train {len(tr2)} / val {len(va2)} / test {len(te2)}  泄漏 {leak}")
    assert leak == 0, "新切分泄漏，推演无效"

    by_genre = {name: dict(collections.Counter(r["top"] for r in arr)) for name, arr in sp.items()}
    sizes = {k: len(v) for k, v in sp.items()}

    # ---- 2. 路由器在新切分 test 上（不重训） ----
    router = router_eval(te2)
    print(f"[3] 路由器(不重训): AI acc {router['acc_ai']:.4f} / 人类 {router['acc_human']:.4f} "
          f"gap {router['gap']:.3f}  标签混淆 {router['label_confound_genre_guesses_ai']:.1%}")

    # ---- 3. 四个文体在新切分上的专用 vs 通用 ----
    spec = {}
    for g in GENRES:
        spec[g] = genre_eval(g, tr2, va2, te2, None)
        s = spec[g]
        print(f"[4] {g:<14} n={s['test_n']:>4} AI={s['n_ai']:>4} 人={s['n_human']:>4} "
              f"thr={s['specialist_thr']:.2f} F1={s['specialist']['f1']:.4f} "
              f"误报={s['specialist']['fpr']:.1%} ΔF1={s['delta_f1']:+.4f}  {s['verdict']}")

    # ---- 4. 与冻结 v8 的对照（仅作参考：不同考卷，不可相减当提升） ----
    frozen_ref = {}
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_clean_eval.json")
    if os.path.exists(p):
        fj = json.load(open(p, encoding="utf-8"))
        for g in GENRES:
            v = fj["sections"]["specialist"][g]
            frozen_ref[g] = {
                "test_n": v["test_n"], "n_ai": v["n_ai"], "n_human": v["n_human"],
                "thr": v["specialist_thr"], "f1": round(v["specialist"]["f1"], 4),
                "fpr": round(v["specialist"]["fpr"], 4),
                "verdict": v["verdict"],
            }
        frozen_ref["_router"] = {
            "acc_ai": fj["sections"]["router"]["acc_ai"],
            "acc_human": fj["sections"]["router"]["acc_human"],
            "gap": fj["sections"]["router"]["gap"],
        }

    eligible = [g for g in GENRES if spec[g]["claim_eligible"]]
    report = {
        "read_only": True,
        "purpose": ("§1.22 选项④（145 条盘上 descriptive 真人入池 + 重切分）的全量预览：四个文体各自的"
                    "专用 vs 通用、样本量闸门、跨生成器、路由器（不重训）在新切分上的表现。"
                    "供主人拍板③/④；本轮不改 genre_v8、不写数据、不落盘 ckpt。"),
        "warning": ("新切分是新考卷 —— 新数字不能与冻结 v8 直接相减当能力提升；可比的只有同一考卷内的 "
                    "专用-通用差值（ΔF1 / ΔFPR）。"),
        "added_humans": len(new_rows), "added_by_site": dict(by_site),
        "split": {
            "pool": len(aug), "sizes": sizes, "by_genre": by_genre,
            "leak_check": {"test_rows": len(te2), "exact_dup_in_train_val": leak},
            "note": ("加行改变整组贪心分配 → 四个文体 test 构成全部重排；ckpt/pred_en 与路由器都不重训"),
        },
        "router_new_split": router,
        "specialists_new_split": spec,
        "claim_gate": {
            "min_ai_for_claim": pe.MIN_AI_FOR_CLAIM,
            "rule": ("verdict=✅通过 必须同时过门禁 1/2 且 AI 测试样本 ≥30 且 5 折 CV 未饱和"
                     "（§1.14 判例：oof F1=1.0/误报=0 → 无选择信号，test 过线属阈值抽奖）"),
            "eligible_genres": eligible,
            "p3_precondition": "P3 接入需 ≥2 个 eligible 子项目；当前 %d 个" % len(eligible),
            "cv_saturated_genres": [g for g in GENRES if spec[g]["cv_saturated"]],
        },
        "frozen_v8_reference": frozen_ref,
        "cross_generator_note": {
            "what": ("cross_generator = leave-one-generator-out；本预览的这格现在带拟合侧规模 "
                     "(n_keep_ai / n_keep_ai_by_gen) 与阈值口径 (cthr_in_sample / cthr_oof / recall_oof)"),
            "rule": "引用 cross_generator.recall 必须同写 n_keep_ai 与 in-sample / oof 两个数（§1.50 / §1.57）",
            "annotated_at": "2026-12-29 12:00 回检#68（§1.58）",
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
