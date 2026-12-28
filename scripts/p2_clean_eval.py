# -*- coding: utf-8 -*-
"""在 genre_v8（去重 + 内容稳定分组）干净留出集上重测三件事

1. P1 文体路由器（**不重训**, 直接用 ckpt/genre_en_v7）: 分类准确率 / 人类 vs AI F1
2. P2 通用检测器基线（pred_en）
3. P2 分文体专用检测器（train 拟合 + train∪val 五折 CV 定阈 + test 报告）

存在的意义: v7 切分的 test 有 21-52% 原文同时出现在 train（见 build_genre_v8_split.py 头部），
所有在 v7 train 上拟合的东西都会在 v7 test 上偏高。本脚本给出不含该泄漏的数字。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_clean_eval.py
输出: docs/p2_clean_eval.json
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import genre_router  # noqa: E402
import model_zoo  # noqa: E402

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_clean_eval.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
FPR_TARGET = 0.05
MIN_AI_FOR_CLAIM = 30   # §7 附加要求: AI 测试样本 <30 条只能记为观察, 不得立项/发布
PLACEHOLDER_GENS = {"?", "", "unknown", "none", "None"}
# §1.50 的只读预演（cthr in-sample vs oof）—— 机读产物里的阈值口径注从这里取数字，不手写
CG_PREVIEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs",
                          "p2_cross_generator_thr_preview.json")


def load(n):
    return [json.loads(l) for l in open(os.path.join(D, n + ".jsonl"), encoding="utf-8") if l.strip()]


def metrics(pairs, thr):
    tp = sum(1 for p, y in pairs if p >= thr and y == 1)
    fn = sum(1 for p, y in pairs if p < thr and y == 1)
    fp = sum(1 for p, y in pairs if p >= thr and y == 0)
    tn = sum(1 for p, y in pairs if p < thr and y == 0)
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn, recall=rec, fpr=fpr,
                precision=prec, f1=f1)


def pick_threshold(pairs):
    best = (-1.0, 0.5)
    for i in range(5, 96):
        t = i / 100.0
        m = metrics(pairs, t)
        sc = m["f1"] - 4 * max(0.0, m["fpr"] - FPR_TARGET)
        if sc > best[0]:
            best = (sc, t)
    return best[1]


def fit_predict(tr_texts, tr_y, texts):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                          min_df=2, max_features=150000)
    X = vec.fit_transform(tr_texts)
    clf = LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced", solver="liblinear")
    clf.fit(X, tr_y)
    return clf.predict_proba(vec.transform(texts))[:, 1]


def cv_threshold(rows):
    texts = [r["text"] for r in rows]
    ys = np.array([r["is_ai"] for r in rows])
    oof = np.zeros(len(rows))
    for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts, ys):
        oof[te_i] = fit_predict([texts[i] for i in tr_i], ys[tr_i], [texts[i] for i in te_i])
    return pick_threshold(list(zip(oof, ys)))


def f1_of(y_true, y_pred, label):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == b == label)
    fp = sum(1 for a, b in zip(y_true, y_pred) if b == label and a != label)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == label and b != label)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), r


def load_cg_preview():
    """读 §1.50 预演 JSON 的 `genres` 段（只读；缺失时返回空 dict 并在字段里标 preview_missing）。"""
    if not os.path.exists(CG_PREVIEW):
        return {}, {}
    with open(CG_PREVIEW, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("genres", {}), d.get("summary", {})


def attach_threshold_caveat(cross, genre, preview_genres):
    """给 cross_generator 标上**阈值口径**（§1.50 / 回检#60）。

    只加字段、不动 recall/n/valid: `cthr` 是 `pick_threshold(拟合内预测)` 的 in-sample 阈值,
    系统性偏松（§1.33 E）——descriptive 换 5 折 oof 阈值后掉 13 个百分点、in-sample 阈值在 oof
    真人上放过 5.6%（>5% 目标线）。不写清口径, 读 JSON 的人会把 in-sample 那个数当稳态能力
    （§1.51 只修了人读的指标卡, 这份「唯一发布依据」的机读产物还是裸的）。
    数字全部来自预演 JSON, 不手写。
    """
    if cross is None:
        return None
    p = preview_genres.get(genre) or {}
    cross["threshold_method"] = "in_sample_pick_threshold"
    cav = {
        "issue": ("§1.33 E / §1.50: cthr = pick_threshold(拟合内预测) 的 in-sample 阈值, "
                  "系统性偏松; 换 5 折 oof 阈值后 recall 下降"),
        "preview": "docs/p2_cross_generator_thr_preview.json",
        "rule": "引用 cross_generator.recall 必须同时写出 in-sample 与 oof 两个数",
        "decision_pending": "cthr 是否改 oof 等主人拍板; 本字段只标注口径, 未改 recall/n/valid",
        "cthr_in_sample": p.get("cthr_in_sample"),
        "cthr_oof": p.get("cthr_oof"),
        "recall_oof": p.get("recall_oof"),
        "recall_drop_pp": p.get("recall_drop_pp_oof_minus_in"),
        "oof_human_fpr_at_cthr_in": p.get("oof_human_fpr_at_cthr_in"),
        "oof_human_fpr_at_cthr_oof": p.get("oof_human_fpr_at_cthr_oof"),
        "recall_at_frozen_specialist_thr": p.get("recall_frozen_specialist_thr"),
    }
    if not p:
        cav["preview_missing"] = True
    cross["threshold_caveat"] = cav
    return cross


def main():
    tr, va, te = load("train"), load("val"), load("test")
    res = {"data": D, "test_n": len(te), "sections": {}}
    pv_genres, pv_summary = load_cg_preview()

    # ---------- 1. 路由器（不重训） ----------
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
        f, r = f1_of(yt, yp, g)
        per_class[g] = {"f1": round(f, 4), "recall": round(r, 4)}
    # 门禁3: 用文体标签猜 is_ai 的准确率
    cnt = collections.Counter((r["top"], r["is_ai"]) for r in te)
    cor = sum(max(cnt[(g, 0)], cnt[(g, 1)]) for g in GENRES)
    gate3 = cor / len(te)
    res["sections"]["router"] = {"ckpt": "genre_en_v7 (no retrain)", "acc_ai": round(acc_ai, 4),
                                 "acc_human": round(acc_h, 4),
                                 "gap": round(abs(acc_ai - acc_h), 4),
                                 "per_class": per_class, "gate3_genre_guesses_ai": round(gate3, 4)}
    print(f"[路由器 v7 ckpt] 干净 test: AI 文体 acc {acc_ai:.4f} / 人类 {acc_h:.4f} / gap {abs(acc_ai-acc_h):.3f}")
    print(f"                 门禁3(文体猜AI) {gate3:.1%}  per-class " +
          " ".join(f"{g}:{per_class[g]['f1']:.3f}" for g in GENRES))

    # ---------- 2/3. 通用基线 vs 专用 ----------
    by_tr = collections.defaultdict(list)
    by_te = collections.defaultdict(list)
    for r in tr:
        by_tr[r["top"]].append(r)
    for r in te:
        by_te[r["top"]].append(r)

    hdr = f"{'genre':<14}{'n':>4}{'AI':>5}{'人':>5}{'thr':>6}{'专用召回':>9}{'专用误报':>9}{'专用F1':>8}" \
          f"{'通用校准F1':>10}{'通用校准误报':>11}{'ΔF1':>7}{'跨生成器召回':>12}  判定"
    print(hdr)
    print("-" * len(hdr))
    res["sections"]["specialist"] = {}
    for g in GENRES:
        tr_g = by_tr[g]
        te_g = by_te[g]
        fit_rows = tr_g + [r for r in va if r["top"] == g]
        thr = cv_threshold(fit_rows)
        probs = fit_predict([r["text"] for r in tr_g], np.array([r["is_ai"] for r in tr_g]),
                            [r["text"] for r in te_g])
        sp = metrics(list(zip([float(p) for p in probs], [r["is_ai"] for r in te_g])), thr)

        # 通用模型: 在同一 train∪val 上按同一准则定阈, 再在 test 上比 —— 公平对拼
        gen_fit = [float(model_zoo.pred_en(r["text"])) for r in fit_rows]
        gen_thr = pick_threshold(list(zip(gen_fit, [r["is_ai"] for r in fit_rows])))
        gen_te = [(float(model_zoo.pred_en(r["text"])), r["is_ai"]) for r in te_g]
        gp = metrics(gen_te, gen_thr)
        gp05 = metrics(gen_te, 0.5)

        gate1 = sp["f1"] >= gp["f1"] + 0.02
        gate2 = sp["fpr"] <= gp["fpr"] + 1e-9
        # §7 附加要求: 某类 AI 测试样本 <30 条时只能记为「观察」, 不得据此立项或发布。
        # 只算 gate1/gate2 会把 instructional(13)/colloquial(16) 写成「✅通过」, 读 JSON 的
        # 人/脚本会以为 P2 已有第 2 个达标子项目 -> P3 前置被误判满足。判定必须带样本量闸门。
        n_ai_ok = sp["n_ai"] >= MIN_AI_FOR_CLAIM
        if not gate1:
            verdict = "❌F1不足"
        elif not gate2:
            verdict = "❌误报升"
        elif not n_ai_ok:
            verdict = "⚠️观察(n_ai<30,不得立项)"
        else:
            verdict = "✅通过"
        claim_eligible = bool(verdict == "✅通过")
        claim_note = (None if claim_eligible else
                      (f"AI 测试样本 {sp['n_ai']} 条 < {MIN_AI_FOR_CLAIM}（§7 附加要求）→ 只记观察，不得据此立项或发布"
                       if (gate1 and gate2) else "未过门禁 1/2"))

        # 跨生成器: 留出一个生成器, 用它自己的 test 行量召回
        ai_te = [r for r in te_g if r["is_ai"] == 1]
        gens = collections.Counter((r["gkey"].split("|")[-1] for r in ai_te))
        cross = None
        if gens:
            held = gens.most_common(1)[0][0]
            keep = [r for r in fit_rows if not (r["is_ai"] == 1 and r["gkey"].endswith("|" + held))]
            held_rows = [r for r in ai_te if r["gkey"].endswith("|" + held)]
            if len(held_rows) >= 8 and len(keep) >= 100 and len({r["is_ai"] for r in keep}) == 2:
                kh = [r for r in keep if r["is_ai"] == 0]
                cthr = pick_threshold(list(zip(
                    [float(p) for p in fit_predict([r["text"] for r in keep],
                                                   np.array([r["is_ai"] for r in keep]),
                                                   [r["text"] for r in kh + keep])],
                    [r["is_ai"] for r in kh + keep])))
                cprobs = fit_predict([r["text"] for r in keep], np.array([r["is_ai"] for r in keep]),
                                     [r["text"] for r in held_rows])
                # §1.56: 留出一个生成器后, 拟合侧（keep）还剩多少 AI 行从未披露过 ——
                # formal 只剩 36 条、descriptive 只剩 27 条（164 条 1.5b 全被留出）,
                # 读 recall 的人会以为那是「在大得多的 AI 训练集上学出来的能力」。
                # 只加披露字段, 不动 recall / n / cthr / valid。
                keep_ai = [r for r in keep if r["is_ai"] == 1]
                cross = dict(held_out_generator=held, n=len(held_rows),
                             recall=sum(1 for p in cprobs if p >= cthr) / len(held_rows),
                             n_keep=len(keep), n_keep_ai=len(keep_ai),
                             n_keep_human=len(keep) - len(keep_ai),
                             n_keep_ai_by_gen=dict(sorted(collections.Counter(
                                 r["gkey"].split("|")[-1] for r in keep_ai).items())))
                # 占位符不是生成器: ai_en_functional.jsonl 那批的 src(qwen2.5-1.5b) 没传进
                # gkey, 于是 gkey 尾巴是 "?"。把它当"留出生成器"算出的召回没有意义,
                # 必须显式标注, 否则这份 JSON 会一直散播一个假结论。
                cross["valid"] = held not in PLACEHOLDER_GENS
                if not cross["valid"]:
                    cross["reason"] = ("held_out_generator 是占位符, 不是真实生成器; "
                                       "见 docs/ai_provenance_audit.json")

        res["sections"]["specialist"][g] = dict(
            test_n=len(te_g), n_ai=sp["n_ai"], n_human=sp["n_human"],
            specialist_thr=round(thr, 3), specialist=sp,
            general_thr=round(gen_thr, 3), general_calibrated=gp, general_at_0_5=gp05,
            delta_f1=round(sp["f1"] - gp["f1"], 4), delta_fpr=round(sp["fpr"] - gp["fpr"], 4),
            gate_f1=gate1, gate_fpr=gate2, n_ai_ok=n_ai_ok,
            verdict=verdict, claim_eligible=claim_eligible, claim_note=claim_note,
            cross_generator=attach_threshold_caveat(cross, g, pv_genres))
        print(f"{g:<14}{sp['n']:>4}{sp['n_ai']:>5}{sp['n_human']:>5}{thr:>6.2f}"
              f"{sp['recall']:>9.1%}{sp['fpr']:>9.1%}{sp['f1']:>8.3f}{gp['f1']:>10.3f}"
              f"{gp['fpr']:>11.1%}{sp['f1']-gp['f1']:>+7.3f}"
              f"{(f'{cross[chr(114)+chr(101)+chr(99)+chr(97)+chr(108)+chr(108)]:.0%}({cross[chr(110)]})' if cross else 'n/a'):>12}  {verdict}")

    sp_sec = res["sections"]["specialist"]
    res["claim_gate"] = {
        "min_ai_for_claim": MIN_AI_FOR_CLAIM,
        "rule": "verdict=✅通过 必须同时过门禁 1/2 且 AI 测试样本 ≥30（§7 附加要求）",
        "eligible_genres": [g for g, v in sp_sec.items() if v.get("claim_eligible")],
        "observation_only": [g for g, v in sp_sec.items() if not v.get("claim_eligible")],
        "p3_precondition": "P3 接入需 ≥2 个 eligible 子项目；当前 %d 个" % sum(
            1 for v in sp_sec.values() if v.get("claim_eligible")),
    }
    print(f"[claim gate] eligible={res['claim_gate']['eligible_genres']} "
          f"observation_only={res['claim_gate']['observation_only']}")

    res["cross_generator_fit_side_note"] = {
        "what": ("cross_generator 是 leave-one-generator-out: 留出该文体 test 里最常见的生成器后, "
                 "模型只在 n_keep_ai 条 AI 行上拟合（n_keep_ai_by_gen 是这些行的生成器分布）"),
        "rule": "引用 cross_generator.recall 必须同时写出拟合侧 AI 条数 n_keep_ai（它不是满分 AI 训练集上学出来的能力）",
        "observed": {g: {"n_keep_ai": v["cross_generator"]["n_keep_ai"],
                         "n_keep": v["cross_generator"]["n_keep"]}
                     for g, v in res["sections"]["specialist"].items() if v.get("cross_generator")},
        "first_observed": "2026-12-29 00:00 回检#66（§1.56 只读投影里发现，本轮 #67 落成披露字段）",
        "annotated_at": "2026-12-29 06:00 回检#67",
        "decision_pending": "是否由于拟合侧 AI 条数偏少（见 observed.*.n_keep_ai）而对 recall 加更强的限定, 等主人拍板",
    }

    bad = [g for g, v in res["sections"]["specialist"].items()
           if v.get("cross_generator") and not v["cross_generator"].get("valid", True)]
    res["provenance_caveats"] = {
        "cross_generator_invalid_genres": bad,
        "audit": "docs/ai_provenance_audit.json",
        "fix_report": "docs/ai_provenance_fix.json",
        "first_observed": "2026-12-14 18:00 回检#9（scripts/audit_ai_provenance.py）",
        "fixed_at": ("2026-12-15 12:00 回检#12（scripts/fix_ai_provenance.py）：只把 AI 行 gkey 的"
                     "生成器位 `?` 换成源文件 src，切分逐行不变（备份 genre_v8_bak_20261215_pre_provenance/）"),
        "explain": ("这些文体的 AI 训练/测试行来自 ai_en_functional.jsonl / ai_en_func_fresh.jsonl, "
                    "源文件有 src 字段(qwen2.5-1.5b / qwen15) 但没写进 gkey 的生成器位 → 跨生成器结论"
                    "不可解释。2026-12-15 已修；此列表非空说明又出现了占位符生成器"),
    }

    res["cross_generator_threshold_caveat"] = {
        "what": ("cross_generator.recall 的阈值 cthr 是 in-sample pick_threshold（偏松）——"
                 "§1.33 E 查出、§1.50 预演量化（换 oof 后两个已声明 recall 都掉，数字见 under_oof）"),
        "preview": "docs/p2_cross_generator_thr_preview.json",
        "under_oof": pv_summary.get("under_oof", {}),
        "rule": "引用 cross_generator.recall 必须同时写出 in-sample 与 oof 两个数",
        "decision_pending": "cthr 是否改 oof 等主人拍板；本字段只标注口径，未改任何指标",
        "annotated_at": "2026-12-27 12:00 回检#60",
    }

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
