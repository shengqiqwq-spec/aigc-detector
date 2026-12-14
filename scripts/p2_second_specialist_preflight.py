# -*- coding: utf-8 -*-
"""P2 第二子项目可行性预检（只读，不改 genre_v8、不落新数据）

背景（§1.14 / §1.15 / §1.16）:
  - descriptive 是唯一通过门禁的 P2 子项目（F1 0.9878，AI test 82 条）。
  - formal 被两个预注册裁判判死（CV 饱和 + 阈值迁移，Δ +0.0192）。
  - instructional / colloquial 看起来「F1 1.0000」，但 AI test 只有 13 / 16 条
    （§7 规定 <30 条只能记「观察」），且 instructional 有 70% AI 行 provenance 是占位符、
    colloquial 全池只有一个生成器。

本脚本不替主人拍板「补不补数据」，只把「补数据前该知道的三件事」算出来（只读）:
  1. 5 折 CV（train∪val）在这个文体上是不是也饱和 —— 饱和 = 超参搜索没有选择信号。
  2. test 上专用模型的**排序间距**（AI 最低分 vs 人类最高分）—— 间距宽说明门禁过不去
     只是样本量/阈值迁移问题；间距窄说明还要更多数据来暴露错误。
  3. 要满足 §7 的「AI test ≥30」，池子里总共还差多少条 AI 行（用当前 split 的实际
     测试集占比反推），以及这些行必须来自几个生成器（colloquial 明确缺第二生成器）。

descriptive / formal 作对照组：本脚本必须逐位复现它们已冻结的阈值与 F1
（0.49 / 0.9878 与 0.22 / 0.9725），否则说明口径漂了，新增数字也不可信。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_second_specialist_preflight.py
输出: docs/p2_second_specialist_preflight.json
"""
import collections
import json
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(ROOT, "docs", "p2_second_specialist_preflight.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
FPR_TARGET = 0.05
MIN_TEST_AI = 30           # §7 预注册线（看数据前写死）
CONTROLS = {"descriptive": {"f1": 0.9878, "thr": 0.49},
            "formal": {"f1": 0.9725, "thr": 0.22}}
TOL = 0.002                # 复现容差


def load(n):
    p = os.path.join(D, n + ".jsonl")
    if not os.path.exists(p):
        raise SystemExit("缺数据: %s（设 GENRE_DIR_V8）" % p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def metrics(pairs, thr):
    tp = sum(1 for p, y in pairs if p >= thr and y == 1)
    fn = sum(1 for p, y in pairs if p < thr and y == 1)
    fp = sum(1 for p, y in pairs if p >= thr and y == 0)
    tn = sum(1 for p, y in pairs if p < thr and y == 0)
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn, tp=tp, fp=fp, fn=fn, tn=tn,
                recall=round(rec, 4), fpr=round(fpr, 4), precision=round(prec, 4),
                f1=round(f1, 4))


def pick_threshold(pairs):
    """与 p2_clean_eval.py 完全同一准则（预注册，不为本脚本改）。"""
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


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - hw), 4), round(min(1.0, c + hw), 4)]


def q(vals, p):
    return round(float(np.percentile(vals, p)), 4) if vals else None


def main():
    import audit_ai_provenance as audit
    import p2_provenance_preview as pv

    tr, va, te = load("train"), load("val"), load("test")
    by = lambda rows, g: [r for r in rows if r["top"] == g]

    res = {
        "generated_from": "scripts/p2_second_specialist_preflight.py",
        "data": D,
        "read_only": True,
        "purpose": "P2 第二子项目（instructional/colloquial）可行性：CV 是否饱和 / test 排序间距 / "
                   "AI 测试样本缺口与生成器缺口。不替主人拍板，不改任何数据。",
        "pre_registered": {
            "gate1_bar": "专用 F1 >= 通用(同准则校准) + 0.02",
            "gate2_bar": "专用人类误报 <= 通用",
            "min_test_ai": MIN_TEST_AI,
            "threshold_rule": "train∪val 5-folds oof 上 argmax F1 - 4*max(0, FPR-0.05)，"
                              "t 网格 0.05..0.95（与 p2_clean_eval 同一规则，未为本脚本调整）",
            "controls_must_reproduce": CONTROLS,
            "tolerance": TOL,
        },
        "controls": {},
        "genres": {},
    }

    hdr = (f"{'genre':<14}{'AI/人':>9}{'thr':>6}{'testF1':>8}{'误报':>7}{'oofF1':>7}{'oof误报':>8}"
           f"{'minAI':>7}{'max人':>7}{'间距':>8}{'池AI':>6}{'+AI需':>7}")
    print(hdr)
    print("-" * len(hdr))

    for g in GENRES:
        tr_g, va_g, te_g = by(tr, g), by(va, g), by(te, g)
        fit_rows = tr_g + va_g
        texts = [r["text"] for r in fit_rows]
        ys = np.array([r["is_ai"] for r in fit_rows])
        oof = np.zeros(len(fit_rows))
        for a, b in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts, ys):
            oof[b] = fit_predict([texts[i] for i in a], ys[a], [texts[i] for i in b])
        thr = pick_threshold(list(zip([float(p) for p in oof], list(ys))))
        oofm = metrics(list(zip([float(p) for p in oof], list(ys))), thr)

        probs = fit_predict([r["text"] for r in tr_g], np.array([r["is_ai"] for r in tr_g]),
                            [r["text"] for r in te_g])
        pairs = list(zip([float(p) for p in probs], [int(r["is_ai"]) for r in te_g]))
        sp = metrics(pairs, thr)

        ai_p = sorted(float(p) for p, y in pairs if y == 1)
        hu_p = sorted(float(p) for p, y in pairs if y == 0)
        spread = {
            "min_ai": round(ai_p[0], 4) if ai_p else None,
            "p5_ai": q(ai_p, 5),
            "median_ai": q(ai_p, 50),
            "max_human": round(hu_p[-1], 4) if hu_p else None,
            "p95_human": q(hu_p, 95),
            "median_human": q(hu_p, 50),
            "margin_min_ai_minus_max_human": (round(ai_p[0] - hu_p[-1], 4)
                                             if ai_p and hu_p else None),
            "n_ai_missed": sum(1 for p, y in pairs if y == 1 and p < thr),
            "n_human_false_pos": sum(1 for p, y in pairs if y == 0 and p >= thr),
        }

        # 生成器分布（provenance 用预演脚本同一反查，不再依赖占位符 `?`）
        gens_pool = collections.Counter()
        gens_test = collections.Counter()
        for split_name, rows in (("train", tr_g), ("val", va_g), ("test", te_g)):
            for r in rows:
                if int(r["is_ai"]) != 1:
                    continue
                gk, _how = pv.fixed_gkey(r, audit)
                gen = gk.split("|")[-1]
                gens_pool[gen] += 1
                if split_name == "test":
                    gens_test[gen] += 1

        # 池子缺口：按当前 test 占比反推「要 AI test>=30 需要池子里有多少 AI」
        ai_total = len([r for r in tr_g + va_g + te_g if int(r["is_ai"]) == 1])
        hu_total = len([r for r in tr_g + va_g + te_g if int(r["is_ai"]) == 0])
        n_ai = sp["n_ai"]
        share = n_ai / ai_total if ai_total else 0.0
        needed_pool = int(math.ceil(MIN_TEST_AI / share)) if share > 0 else None
        need_more = max(0, needed_pool - ai_total) if needed_pool is not None else None

        k = sp["tp"]
        claim_ok = n_ai >= MIN_TEST_AI
        res["genres"][g] = {
            "n_test": len(te_g), "n_ai": n_ai, "n_human": sp["n_human"],
            "specialist_thr": round(thr, 3),
            "test": sp,
            "oof": oofm,
            "cv_saturated": bool(oofm["f1"] >= 0.9999 and oofm["fpr"] <= 1e-9),
            "score_spread": spread,
            "recall_wilson_95": wilson(k, n_ai),
            "claim_allowed": bool(claim_ok),
            "claim_blocker": None if claim_ok else f"n_ai={n_ai} < {MIN_TEST_AI}（§7 只能记观察）",
            "pool": {
                "ai_total": ai_total, "human_total": hu_total,
                "ai_by_split": {"train": len([r for r in tr_g if int(r["is_ai"]) == 1]),
                                "val": len([r for r in va_g if int(r["is_ai"]) == 1]),
                                "test": n_ai},
                "test_ai_share": round(share, 4),
                "needed_pool_ai_for_30_test_ai": needed_pool,
                "additional_ai_needed": need_more,
            },
            "generators": {
                "pool": dict(gens_pool.most_common()),
                "test": dict(gens_test.most_common()),
                "distinct_pool": len(gens_pool),
                "distinct_test": len(gens_test),
                "second_generator_needed": len(gens_pool) < 2,
            },
        }

        if g in CONTROLS:
            fr = CONTROLS[g]
            ok = abs(sp["f1"] - fr["f1"]) <= TOL and abs(round(thr, 2) - fr["thr"]) <= 0.011
            res["controls"][g] = {"f1": sp["f1"], "thr": round(thr, 2),
                                  "frozen": fr, "reproduced": bool(ok)}

        print(f"{g:<14}{n_ai:>4}/{sp['n_human']:<4}{thr:>6.2f}{sp['f1']:>8.4f}"
              f"{sp['fpr']:>7.1%}{oofm['f1']:>7.4f}{oofm['fpr']:>8.1%}"
              f"{(spread['min_ai'] or 0):>7.3f}{(spread['max_human'] or 0):>7.3f}"
              f"{(spread['margin_min_ai_minus_max_human'] or 0):>+8.3f}"
              f"{ai_total:>6}{(need_more if need_more is not None else -1):>7}"
              + ("  ⚠CV饱和" if res["genres"][g]["cv_saturated"] else "")
              + ("" if claim_ok else "  (n<30 观察)"))

    bad = [g for g, c in res["controls"].items() if not c["reproduced"]]
    res["controls_all_reproduced"] = not bad
    if bad:
        res["controls_failed"] = bad

    # 结论只陈述事实，不替主人决定
    ins, col = res["genres"]["instructional"], res["genres"]["colloquial"]
    res["summary"] = {
        "controls_reproduced": res["controls_all_reproduced"],
        "instructional": {
            "needs_ai_test_rows": max(0, MIN_TEST_AI - ins["n_ai"]),
            "estimated_additional_ai_in_pool": ins["pool"]["additional_ai_needed"],
            "generators_in_pool": ins["generators"]["distinct_pool"],
            "cv_saturated": ins["cv_saturated"],
            "margin": ins["score_spread"]["margin_min_ai_minus_max_human"],
        },
        "colloquial": {
            "needs_ai_test_rows": max(0, MIN_TEST_AI - col["n_ai"]),
            "estimated_additional_ai_in_pool": col["pool"]["additional_ai_needed"],
            "generators_in_pool": col["generators"]["distinct_pool"],
            "cv_saturated": col["cv_saturated"],
            "margin": col["score_spread"]["margin_min_ai_minus_max_human"],
        },
        "note": ("instructional 的单生成器分布与 provenance 占位符问题见 §1.15/§1.16；"
                 "colloquial 全池单一生成器 → 即使补够条数也必须来自第二个生成器，"
                 "否则门禁 8（跨生成器）无法满足。本脚本只读：未采集语料、未改 genre_v8、"
                 "未训任何新发布模型。"),
    }

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\ncontrols reproduced:", res["controls_all_reproduced"],
          {g: (c["thr"], c["f1"]) for g, c in res["controls"].items()})
    print("wrote", OUT)
    if not res["controls_all_reproduced"]:
        print("WARNING: 对照组未能复现冻结值，本文件的新增数字不可引用", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    if "--help" in sys.argv:
        print(__doc__)
        sys.exit(0)
    main()
