# -*- coding: utf-8 -*-
"""P2 阈值规则探针：为什么 formal 卡在「ΔF1 +0.0192」、以及 CV 饱和是不是分折泄漏

只读（不改 genre_v8、不落盘 ckpt、不重训任何模型）。

背景（§1.14 / §1.28）:
  - formal 被两裁判判死：CV 饱和（oof 1.0 / 误报 0）+ 阈值迁移（test 3 个误报 0.262/0.240/0.229 卡在 0.22 上方）
  - §1.28 结论说「三类都卡在人类侧多样性 / 阈值选择信号」
本脚本回答两个前置问题：

  A. CV 饱和是不是**分折泄漏**造成的（随机 StratifiedKFold 把同一人类来源的行拆到两边）？
     做法：同一 fit_predict、同一阈值准则，把折换成「人类来源整组留出」（formal/instructional/descriptive
     一来源一折 = 3/4/3 折；colloquial 按 100 个 HC3 问题 id 整组 5 折），AI 行按种子均匀分到各折。
     若 grouped 也饱和 → 饱和是真的，不是分折泄漏。

  B. 预注册阈值准则（argmax F1 - 4*max(0,FPR-0.05)，t 网格 0.05..0.95，`>` 取第一个）在
     **oof 完全可分**（每个 t 都 F1 1.0）时的 tie-breaking 落在哪里？
     实测：落在间隙**左缘**（t = max_human + 0.01），留白仅 0.003–0.010。
     第三条候选规则（规则 3）：oof 间隙中点 (max_human_oof + min_ai_oof)/2；若 oof 有重叠
     → 不适用，回退规则 2（保持原判据不变）。
     规则 3 只用 oof、不看 test；两档（专用/通用）同规则、同一实现。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_threshold_gap_probe.py
输出: docs/p2_threshold_gap_probe.json
"""
import collections
import json
import os
import random
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import p2_second_specialist_preflight as P  # noqa: E402
import model_zoo  # noqa: E402

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(ROOT, "docs", "p2_threshold_gap_probe.json")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
SEED = 13
MIN_AI_FOR_CLAIM = 30


def load(n):
    p = os.path.join(D, n + ".jsonl")
    if not os.path.exists(p):
        raise SystemExit("缺数据: %s（设 GENRE_DIR_V8）" % p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def oof_scores(rows):
    texts = [r["text"] for r in rows]
    ys = np.array([r["is_ai"] for r in rows])
    oof = np.zeros(len(rows))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(texts, ys):
        oof[b] = P.fit_predict([texts[i] for i in a], ys[a], [texts[i] for i in b])
    return oof, ys


def source_grouped_folds(rows):
    """人类行按来源 gkey 整组进同一折；AI 行按种子均匀分到各折。"""
    human = [i for i, r in enumerate(rows) if r["is_ai"] == 0]
    ai = [i for i, r in enumerate(rows) if r["is_ai"] == 1]
    src = collections.OrderedDict()
    for i in human:
        src.setdefault(rows[i]["gkey"], []).append(i)
    groups = list(src.values())
    n = min(5, len(groups))
    order = sorted(range(len(groups)), key=lambda k: (-len(groups[k]), rows[groups[k][0]]["gkey"]))
    folds = [[] for _ in range(n)]
    for k in order:
        j = min(range(n), key=lambda t: len(folds[t]))
        folds[j].extend(groups[k])
    rng = random.Random(SEED)
    ai_sh = ai[:]
    rng.shuffle(ai_sh)
    for k, i in enumerate(ai_sh):
        folds[k % n].append(i)
    out = []
    for j in range(n):
        b = np.array(sorted(folds[j]))
        a = np.array(sorted(set(range(len(rows))) - set(b.tolist())))
        out.append((a, b))
    return out


def grouped_oof(rows):
    texts = [r["text"] for r in rows]
    ys = np.array([r["is_ai"] for r in rows])
    folds = source_grouped_folds(rows)
    oof = np.zeros(len(rows))
    for a, b in folds:
        oof[b] = P.fit_predict([texts[i] for i in a], ys[a], [texts[i] for i in b])
    return oof, ys, len(folds), len(folds)


def score_extremes(scores, ys):
    h = [float(s) for s, y in zip(scores, ys) if y == 0]
    a = [float(s) for s, y in zip(scores, ys) if y == 1]
    return dict(max_human=round(max(h), 4), min_ai=round(min(a), 4),
                gap=round(min(a) - max(h), 4), separated=bool(min(a) > max(h)))


def main():
    t0 = time.time()
    tr, va, te = load("train"), load("val"), load("test")
    clean = json.load(open(CLEAN, encoding="utf-8"))
    res = {
        "generated_from": "scripts/p2_threshold_gap_probe.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "data": D,
        "read_only": True,
        "purpose": "回答两件事：(A) CV 饱和是不是分折泄漏（人类来源整组留出后是否仍饱和）；"
                   "(B) 预注册阈值准则在 oof 完全可分时的 tie-breaking 落点，以及规则 3"
                   "（oof 间隙中点）在 test 上的账单。不替主人改规则，不改任何数据。",
        "rules": {
            "rule2_current": "train∪val 5-fold oof 上 argmax(F1 - 4*max(0, FPR-0.05))，t 网格 0.05..0.95，"
                             "`>` 严格大于 → 并列时取**第一个**（最低）阈值（= p2_clean_eval.pick_threshold）",
            "rule3_candidate": "若 oof 两类完全可分（min_ai > max_human）→ thr = (max_human + min_ai)/2；"
                               "若 oof 有重叠 → 规则 3 不适用，回退规则 2。只用 oof，不看 test；两档同规则。",
        },
        "controls_frozen": {},
        "cv_grouping": {},
        "threshold_gap": {},
        "claim_gate": {},
        "warnings": [],
    }

    for g in GENRES:
        fit = [r for r in tr if r["top"] == g] + [r for r in va if r["top"] == g]
        tg = [r for r in te if r["top"] == g]
        texts = [r["text"] for r in fit]
        ys = np.array([r["is_ai"] for r in fit])
        ytg = np.array([r["is_ai"] for r in tg])
        gen_fit = [float(model_zoo.pred_en(r["text"])) for r in fit]
        gen_test = [float(model_zoo.pred_en(r["text"])) for r in tg]

        oof, _ = oof_scores(fit)
        goof, _, gk, _ = grouped_oof(fit)
        sp_test = P.fit_predict(texts, ys, [r["text"] for r in tg])

        # ---- A. 分折泄漏假设 ----
        def cv_block(sc):
            thr = P.pick_threshold(list(zip([float(x) for x in sc], list(ys))))
            m = P.metrics(list(zip([float(x) for x in sc], list(ys))), thr)
            return dict(thr=round(thr, 2), f1=m["f1"], fpr=m["fpr"],
                        saturated=bool(m["f1"] >= 0.9999 and m["fpr"] <= 1e-9))

        rnd = cv_block(oof)
        grp = cv_block(goof)
        res["cv_grouping"][g] = dict(
            n_fit=len(fit), human_sources=dict(collections.Counter(
                r["gkey"] for r in fit if r["is_ai"] == 0)),
            n_human_groups=len(set(r["gkey"] for r in fit if r["is_ai"] == 0)),
            grouped_folds=gk,
            random_cv=rnd, source_grouped_cv=grp,
            saturation_survives_grouping=bool(grp["saturated"]),
        )

        # ---- B. 阈值规则 ----
        ext_spec = score_extremes(oof, ys)
        ext_gen = score_extremes(gen_fit, list(ys))
        thr2_spec = P.pick_threshold(list(zip([float(x) for x in oof], list(ys))))
        thr2_gen = P.pick_threshold(list(zip([float(x) for x in gen_fit], list(ys))))

        def rule3(ext, thr2):
            if ext["separated"]:
                return dict(applicable=True, thr=round((ext["max_human"] + ext["min_ai"]) / 2.0, 3),
                            fallback=False)
            return dict(applicable=False, thr=round(thr2, 3), fallback=True)

        r3_spec = rule3(ext_spec, thr2_spec)
        r3_gen = rule3(ext_gen, thr2_gen)

        sp2 = P.metrics(list(zip([float(x) for x in sp_test], list(ytg))), thr2_spec)
        gen2 = P.metrics(list(zip(gen_test, list(ytg))), thr2_gen)
        sp3 = P.metrics(list(zip([float(x) for x in sp_test], list(ytg))), r3_spec["thr"])
        gen3 = P.metrics(list(zip(gen_test, list(ytg))), r3_gen["thr"])

        # 规则 2 的 oof 留白：阈值离 oof 人类最高分多近
        slack2 = round(thr2_spec - ext_spec["max_human"], 4)
        slack3 = round(r3_spec["thr"] - ext_spec["max_human"], 4)

        def gates(spm, genm, seq):
            g1 = spm["f1"] >= genm["f1"] + 0.02
            g2 = spm["fpr"] <= genm["fpr"] + 1e-9
            n_ai_ok = spm["n_ai"] >= MIN_AI_FOR_CLAIM
            return dict(delta_f1=round(spm["f1"] - genm["f1"], 4),
                        delta_fpr=round(spm["fpr"] - genm["fpr"], 4),
                        gate_f1=g1, gate_fpr=g2, n_ai_ok=n_ai_ok)

        res["threshold_gap"][g] = dict(
            n_fit=len(fit), oof_extremes_spec=ext_spec, oof_extremes_gen=ext_gen,
            rule2=dict(spec_thr=round(thr2_spec, 2), gen_thr=round(thr2_gen, 2),
                       spec_test=sp2, gen_test=gen2, gates=gates(sp2, gen2, None),
                       slack_over_oof_max_human=slack2),
            rule3=dict(spec=r3_spec, gen=r3_gen, spec_test=sp3, gen_test=gen3,
                       gates=gates(sp3, gen3, None), slack_over_oof_max_human=slack3),
            n_ai_ok=bool(sp3["n_ai"] >= MIN_AI_FOR_CLAIM),
            n_human=sp3["n_human"],
            cv_saturated=bool(rnd["saturated"]),
        )
        # 对照：必须逐位复现冻结值（规则 2 下）
        fz = clean["sections"]["specialist"][g]
        res["controls_frozen"][g] = dict(
            thr=round(thr2_spec, 2), frozen_thr=fz["specialist_thr"],
            f1=sp2["f1"], frozen_f1=fz["specialist"]["f1"],
            fpr=sp2["fpr"], frozen_fpr=fz["specialist"]["fpr"],
            n_ai=sp2["n_ai"], frozen_n_ai=fz["n_ai"],
            reproduced=bool(abs(sp2["f1"] - fz["specialist"]["f1"]) < 0.0002
                            and abs(thr2_spec - fz["specialist_thr"]) < 0.011
                            and sp2["n_ai"] == fz["n_ai"]),
        )
        print(f"[{g}] A: random sat={rnd['saturated']} f1={rnd['f1']} / grouped(folds={gk}) "
              f"sat={grp['saturated']} f1={grp['f1']} fpr={grp['fpr']} thr={grp['thr']}")
        print(f"        B: oof ext spec maxH={ext_spec['max_human']} minAI={ext_spec['min_ai']} "
              f"gap={ext_spec['gap']} | rule2 thr {thr2_spec:.2f} slack {slack2} "
              f"test F1 {sp2['f1']:.4f} FPR {sp2['fpr']:.3f}")
        print(f"          rule3 {'appl' if r3_spec['applicable'] else 'N/A '} thr {r3_spec['thr']} slack {slack3} "
              f"test F1 {sp3['f1']:.4f} FPR {sp3['fpr']:.3f} (gen F1 {gen3['f1']:.4f} FPR {gen3['fpr']:.3f})")

    # ---- claim gate: 现行规则下仍只 descriptive ----
    tgs = res["threshold_gap"]
    rule3_would_pass = [g for g in GENRES
                        if tgs[g]["rule3"]["gates"]["gate_f1"] and tgs[g]["rule3"]["gates"]["gate_fpr"]
                        and tgs[g]["n_ai_ok"]]
    current = [g for g in GENRES if clean["sections"]["specialist"][g].get("claim_eligible")]
    res["claim_gate"] = dict(
        min_ai_for_claim=MIN_AI_FOR_CLAIM,
        current_rule_eligible=current,
        rule3_metric_gates_pass=rule3_would_pass,
        rule3_eligible_under_current_rules=current,
        note="规则 3 只是候选诊断：现行 §1.14 判例「CV 饱和 → 无选择信号 → 只记观察」未改，"
             "故 eligible 仍是 current_rule_eligible。是否接受规则 3 属主人拍板。",
    )
    res["warnings"] = [
        "规则 3 是在看到 formal 在规则 2 下差 0.0008 之后才提出的候选——属事后规则选择，"
        "有 multiple-testing 风险；引用时必须写明它仍不得 claim（CV 饱和判例未改）。",
        "本文件所有数字都是冻结 genre_v8 上的只读重算：未重训专用模型、未改阈值用于发布、未改任何数据。",
    ]
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", OUT, "in", res["elapsed_s"], "s")


if __name__ == "__main__":
    main()
