# -*- coding: utf-8 -*-
"""人类侧「留出来源」审计：专用检测器在**没见过的真人来源**上误报会变成多少（只读）

背景（回检#27，P2 准备）：
- 门禁 8 只约束了 **AI 侧** 的 provenance（「跨生成器召回」必须是真生成器名），
  并已实测 formal 100%(42) / descriptive 96%(75) / colloquial 80.3%(66)。
- **人类侧**没有对应的「留出来源」测试：formal 的 450 条真人只有 3 个 SE 站点
  （workplace/politics/writing 各 150）、instructional 4 个（cooking/stackoverflow/unix/superuser）、
  descriptive 3 个（travel/movies/photo）、colloquial 800 条来自 100 个 HC3 问题 id。
  §1.14 D / §1.28 D4 / §1.30 都把卡点归到「**人类侧多样性**」，但从没量过
  「换一个没见过的真人来源，误报会变成多少」——这正是 §7 门禁 2 在「新来源」上的泛化问题。

本脚本（**只读**：不改 genre_v8、不写数据、不落盘 ckpt、不重训路由器）：

A. 冻结对照：用 v8 的 train∪val 拟合专用模型、按 docs/p2_clean_eval.json 的冻结阈值在 test 上
   复算 → 必须逐位复现冻结值（否则口径漂了，后面数字不可比）。
B. 留出来源（LOSO）：每个真人来源（colloquial 是 100 个 HC3 题目 id → 5 折）整组拿掉，
   用**剩余** train∪val 拟合；在「该来源的全部真人行」上量误报（train∪val∪test 都没参与拟合
   → 全是未见样本）。三个阈值口径都给：
     - `frozen`：产品实际会用的阈值（docs/p2_clean_eval.json 的 5 折 oof 定出的那个）；
     - `oof`：按同一准则在**剩余**行上重定（pe.cv_threshold 同法：5 折 oof + 规则 2）；
     - `in_sample`：p2_clean_eval.cross_generator 那个口径（pick_threshold 打在拟合内样本预测上）
       —— **偏松**，留档只为证明「cross_generator 的阈值口径不能当发布阈值用」。
C. 见过来源对照：同一模型、同一口径，从 train∪val 的真人里随机留出 1/3（种子 0/1）→ 与 B 的差
   才是「来源泛化」的代价（留出条数同量级，不是样本量效应）。
D. 机读判读：门禁 2 的「误报不升 +0.5 点 / ≤5% 目标线」在哪个来源上被打破；descriptive 唯一
   已发布结论（1.69%）在未见来源上是多少。

不替主人改规则，不据此重训，不改任何发布数字。
"""
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import p2_clean_eval as pe  # noqa: E402

V8 = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FROZEN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
OUT = os.path.join(ROOT, "docs", "p2_human_source_holdout.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
MAX_UNITS_PER_SOURCE = 6      # 来源数 ≤6 → 逐个留出；>6（colloquial 100 个 HC3 题目 id）→ 5 折
N_FOLDS = 5
CONTROL_SEEDS = [0, 1]
CONTROL_FRAC = 1.0 / 3.0
FPR_BUDGET = 0.05             # §7 门禁 2 目标线（≤5%）
GATE2_SLACK = 0.005           # §7 门禁 2「误报上升 > 0.5 点 → 回滚」


def hsource(r):
    """真人来源键：gkey = H|se|<site>  /  H|hc3|<question_id>"""
    p = r["gkey"].split("|")
    return "%s:%s" % (p[1], p[-1])


def build_units(humans):
    """返回 ({组名: [unit,...]}, 口径说明)。来源少 → 逐个留出；多 → 5 折。"""
    units = sorted({hsource(r) for r in humans})
    if len(units) <= MAX_UNITS_PER_SOURCE:
        return {u: [u] for u in units}, "per_source"
    folds = collections.defaultdict(list)
    for i, u in enumerate(units):
        folds["fold%d" % (i % N_FOLDS)].append(u)
    return dict(folds), "fold%d_over_%d_units" % (N_FOLDS, len(units))


def pr_at(probs, ys, thr):
    fp = sum(1 for p, y in zip(probs, ys) if p >= thr and y == 0)
    n = sum(1 for y in ys if y == 0)
    return (fp / n if n else 0.0), fp, n


def rec_at(probs, ys, thr):
    tp = sum(1 for p, y in zip(probs, ys) if p >= thr and y == 1)
    n = sum(1 for y in ys if y == 1)
    return (tp / n if n else 0.0), tp, n


def _fit(texts, y):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                          min_df=2, max_features=150000)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced", solver="liblinear")
    clf.fit(X, y)
    return vec, clf


def oof_threshold(rows):
    """pe.cv_threshold 的同法：5 折 oof + 规则 2（pe.pick_threshold）。"""
    texts = [r["text"] for r in rows]
    ys = np.array([r["is_ai"] for r in rows])
    oof = np.zeros(len(rows))
    for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(texts, ys):
        vec, clf = _fit([texts[i] for i in tr_i], ys[tr_i])
        oof[te_i] = clf.predict_proba(vec.transform([texts[i] for i in te_i]))[:, 1]
    return pe.pick_threshold(list(zip(oof, ys)))


def holdout_probe(keep, eval_rows):
    """在 keep 上拟合一次 → 两个阈值（in_sample / oof）+ eval_rows 的概率。"""
    texts = [r["text"] for r in keep]
    ys = np.array([r["is_ai"] for r in keep])
    vec, clf = _fit(texts, ys)
    p_keep = [float(v) for v in clf.predict_proba(vec.transform(texts))[:, 1]]
    thr_in = pe.pick_threshold(list(zip(p_keep, [r["is_ai"] for r in keep])))
    p_eval = [float(v) for v in clf.predict_proba(vec.transform([r["text"] for r in eval_rows]))[:, 1]]
    return dict(in_sample_thr=round(thr_in, 3), oof_thr=round(oof_threshold(keep), 3), p_eval=p_eval)


def audit_genre(g, rows, frozen_entry):
    tr = [r for r in rows if r["top"] == g and r["_split"] == "train"]
    va = [r for r in rows if r["top"] == g and r["_split"] == "val"]
    te = [r for r in rows if r["top"] == g and r["_split"] == "test"]
    fit_rows = tr + va
    all_g = tr + va + te
    humans_all = [r for r in all_g if r["is_ai"] == 0]
    te_ai = [r for r in te if r["is_ai"] == 1]

    frozen_thr = float(frozen_entry["specialist_thr"])
    frozen_fpr = float(frozen_entry["specialist"]["fpr"])
    frozen_rec = float(frozen_entry["specialist"]["recall"])
    frozen_f1 = float(frozen_entry["specialist"]["f1"])

    # ---- A. 冻结对照复算 ----
    vec, clf = _fit([r["text"] for r in fit_rows], np.array([r["is_ai"] for r in fit_rows]))
    p_te = [float(v) for v in clf.predict_proba(vec.transform([r["text"] for r in te]))[:, 1]]
    m = pe.metrics(list(zip(p_te, [r["is_ai"] for r in te])), frozen_thr)
    reproduced = (abs(m["fpr"] - frozen_fpr) < 1e-9 and abs(m["recall"] - frozen_rec) < 1e-9
                  and abs(m["f1"] - frozen_f1) < 1e-9)

    # ---- B. 留出来源 ----
    groups, grouping = build_units(humans_all)
    loso = []
    for name, units in groups.items():
        uset = set(units)
        held = [r for r in humans_all if hsource(r) in uset]
        keep = [r for r in fit_rows if not (r["is_ai"] == 0 and hsource(r) in uset)]
        probe = holdout_probe(keep, held + te_ai)
        p_held_h, p_held_ai = probe["p_eval"][:len(held)], probe["p_eval"][len(held):]
        yh = [r["is_ai"] for r in held]
        yai = [r["is_ai"] for r in te_ai]
        fpr_frozen, fp_frozen, _ = pr_at(p_held_h, yh, frozen_thr)
        fpr_oof, fp_oof, _ = pr_at(p_held_h, yh, probe["oof_thr"])
        fpr_in, fp_in, _ = pr_at(p_held_h, yh, probe["in_sample_thr"])
        rec_ai, _, _ = rec_at(p_held_ai, yai, frozen_thr)
        loso.append(dict(
            held_out=units if len(units) <= 3 else units[:3] + ["…(%d units)" % len(units)],
            n_held_human=len(held),
            thr_frozen=frozen_thr,
            fpr_at_frozen_thr=round(fpr_frozen, 4), n_fp_at_frozen_thr=fp_frozen,
            thr_oof=probe["oof_thr"], fpr_at_oof_thr=round(fpr_oof, 4), n_fp_at_oof_thr=fp_oof,
            thr_in_sample=probe["in_sample_thr"], fpr_at_in_sample_thr=round(fpr_in, 4),
            n_fp_at_in_sample_thr=fp_in,
            median_p=round(float(np.median(p_held_h)), 4) if p_held_h else None,
            max_p=round(float(np.max(p_held_h)), 4) if p_held_h else None,
            ai_recall_test_at_frozen_thr=round(rec_ai, 4),
            fpr_exceeds_5pct=bool(fpr_frozen > FPR_BUDGET),
            fpr_rise_gt_0_5pt_vs_frozen=bool(fpr_frozen > frozen_fpr + GATE2_SLACK),
        ))
    pooled = {}
    for basis in ("frozen", "oof", "in_sample"):
        nf = sum(x["n_fp_at_%s_thr" % basis] for x in loso)
        nh = sum(x["n_held_human"] for x in loso)
        pooled[basis] = dict(n_human=nh, n_fp=nf, fpr=round(nf / nh, 4) if nh else 0.0,
                             max_fpr=round(float(max(x["fpr_at_%s_thr" % basis] for x in loso)), 4))
    pooled["thr_oof_range"] = [min(x["thr_oof"] for x in loso), max(x["thr_oof"] for x in loso)]
    pooled["thr_in_sample_range"] = [min(x["thr_in_sample"] for x in loso),
                                     max(x["thr_in_sample"] for x in loso)]

    # ---- C. 见过来源的随机留出对照（同口径） ----
    ctrl = []
    hu_idx = [i for i, r in enumerate(fit_rows) if r["is_ai"] == 0]
    for seed in CONTROL_SEEDS:
        rng = np.random.RandomState(seed)
        take = max(1, int(round(len(hu_idx) * CONTROL_FRAC)))
        picked = set(rng.choice(hu_idx, size=take, replace=False).tolist())
        held = [r for i, r in enumerate(fit_rows) if i in picked]
        keep = [r for i, r in enumerate(fit_rows) if i not in picked]
        probe = holdout_probe(keep, held)
        yh = [r["is_ai"] for r in held]
        fc, fpc, _ = pr_at(probe["p_eval"], yh, frozen_thr)
        fo, fpo, _ = pr_at(probe["p_eval"], yh, probe["oof_thr"])
        fi, fpi, _ = pr_at(probe["p_eval"], yh, probe["in_sample_thr"])
        ctrl.append(dict(seed=seed, n_held_human=len(held), thr_oof=probe["oof_thr"],
                         thr_in_sample=probe["in_sample_thr"],
                         fpr_at_frozen_thr=round(fc, 4), n_fp_at_frozen_thr=fpc,
                         fpr_at_oof_thr=round(fo, 4), n_fp_at_oof_thr=fpo,
                         fpr_at_in_sample_thr=round(fi, 4), n_fp_at_in_sample_thr=fpi))
    ctrl_agg = {k: round(float(np.mean([c["fpr_at_%s_thr" % k] for c in ctrl])), 4)
                for k in ("frozen", "oof", "in_sample")}

    return dict(
        n_human_all=len(humans_all), n_ai_all=sum(1 for r in all_g if r["is_ai"] == 1),
        n_human_fit=sum(1 for r in fit_rows if r["is_ai"] == 0),
        sources={k: sum(1 for r in humans_all if hsource(r) == k)
                 for k in sorted({hsource(r) for r in humans_all})},
        n_sources=len({hsource(r) for r in humans_all}),
        grouping=grouping, n_holdout_groups=len(groups),
        frozen_test=dict(thr=frozen_thr, n_ai=m["n_ai"], n_human=m["n_human"],
                         fpr=round(m["fpr"], 4), recall=round(m["recall"], 4),
                         f1=round(m["f1"], 4), reproduced=bool(reproduced)),
        loso=loso,
        loso_pooled=pooled,
        seen_source_control=dict(seeds=CONTROL_SEEDS, frac=round(CONTROL_FRAC, 3), runs=ctrl,
                                 mean_fpr=ctrl_agg),
        generalization_gap_frozen=round(pooled["frozen"]["fpr"] - ctrl_agg["frozen"], 4),
        generalization_gap_oof=round(pooled["oof"]["fpr"] - ctrl_agg["oof"], 4),
        any_source_exceeds_5pct=bool(any(x["fpr_exceeds_5pct"] for x in loso)),
        any_source_rise_gt_0_5pt=bool(any(x["fpr_rise_gt_0_5pt_vs_frozen"] for x in loso)),
    )


def main():
    t0 = time.time()
    rows = []
    for split in ("train", "val", "test"):
        for r in pe.load(split):
            r["_split"] = split
            rows.append(r)
    frozen = json.load(open(FROZEN, encoding="utf-8"))["sections"]["specialist"]

    res = {
        "generated_from": "scripts/p2_human_source_holdout.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "data": V8, "read_only": True,
        "purpose": ("门禁 8 只管 AI 侧（跨生成器）；人类侧从没量过「换一个没见过的真人来源，误报变成多少」。"
                    "本报告用留出来源（LOSO）测它，并用「见过的来源里随机留出 1/3 真人」做对照。"
                    "不改数据、不改规则、不改任何发布数字。"),
        "protocol": {
            "fit_rows": "genre_v8 的 train∪val 该文体行（与 p2_clean_eval 一致）",
            "source_key": "gkey 的真人来源：H|se|<site> 或 H|hc3|<question_id>",
            "grouping_rule": ("来源数 ≤%d → 每个来源单独留出一组；>%d（colloquial 100 个 HC3 题目 id）→ 按排序"
                              "轮转分 %d 折，逐折留出" % (MAX_UNITS_PER_SOURCE, MAX_UNITS_PER_SOURCE, N_FOLDS)),
            "three_thresholds": {
                "frozen": "docs/p2_clean_eval.json 的 specialist_thr（发布口径，5 折 oof 定出）→ 产品实际会用的阈值",
                "oof": "在**剩余**行上按同一准则重定（pe.cv_threshold 同法：5 折 oof + 规则 2）",
                "in_sample": "p2_clean_eval.cross_generator 那个口径（pick_threshold 打在拟合内样本预测上）→ 偏松，仅留档",
            },
            "eval_set": ("留出来源的全部真人行（train∪val∪test 里都属于该来源、且都未参与拟合 → 全是未见样本）；"
                         "AI 侧不丢，另报冻结 test AI 行在冻结阈值下的召回"),
            "control": ("从 train∪val 的真人里随机留出 1/3（种子 %s）重拟合 → 与 LOSO 同期比较（留出条数同量级）"
                        % CONTROL_SEEDS),
        },
        "genres": {},
    }

    print("%-14s %-20s %s" % ("genre", "grouping", "LOSO pooled @frozen / @oof / @in_sample | frozen | ctrl"))
    for g in GENRES:
        gg = audit_genre(g, rows, frozen[g])
        res["genres"][g] = gg
        lp = gg["loso_pooled"]
        print("%-14s %-20s %.1f%% (%d/%d) | %.1f%% | %.1f%% | frozen %.2f%% | ctrl %.1f/%.1f/%.1f%%"
              % (g, gg["grouping"], lp["frozen"]["fpr"] * 100, lp["frozen"]["n_fp"], lp["frozen"]["n_human"],
                 lp["oof"]["fpr"] * 100, lp["in_sample"]["fpr"] * 100,
                 gg["frozen_test"]["fpr"] * 100,
                 gg["seen_source_control"]["mean_fpr"]["frozen"] * 100,
                 gg["seen_source_control"]["mean_fpr"]["oof"] * 100,
                 gg["seen_source_control"]["mean_fpr"]["in_sample"] * 100))
        for x in gg["loso"]:
            print("    held=%-28s n=%3d @frozen %.1f%% (%2d) | @oof thr=%.2f %.1f%% (%2d) | med=%.3f rep=%s"
                  % (str(x["held_out"])[:28], x["n_held_human"], x["fpr_at_frozen_thr"] * 100,
                     x["n_fp_at_frozen_thr"], x["thr_oof"], x["fpr_at_oof_thr"] * 100,
                     x["n_fp_at_oof_thr"], x["median_p"] or -1, gg["frozen_test"]["reproduced"]))
        sys.stdout.flush()

    gen = res["genres"]
    desc = gen["descriptive"]
    res["readout"] = {
        "descriptive_only_published_claim": {
            "frozen_fpr": desc["frozen_test"]["fpr"],
            "frozen_n_human": desc["frozen_test"]["n_human"],
            "loso_fpr_at_frozen_thr": desc["loso_pooled"]["frozen"]["fpr"],
            "loso_n_human": desc["loso_pooled"]["frozen"]["n_human"],
            "loso_fpr_at_oof_thr": desc["loso_pooled"]["oof"]["fpr"],
            "loso_max_fpr_at_frozen_thr": desc["loso_pooled"]["frozen"]["max_fpr"],
            "loso_worst_source": max(desc["loso"], key=lambda x: x["fpr_at_frozen_thr"])["held_out"],
            "any_source_exceeds_5pct": desc["any_source_exceeds_5pct"],
            "any_source_rise_gt_0_5pt": desc["any_source_rise_gt_0_5pt"],
            "seen_source_control_fpr": desc["seen_source_control"]["mean_fpr"]["frozen"],
            "note": ("已发布结论的 1.69% 误报是**见过来源**（SE travel/movies/photo 都在 train∪val 里）的数字；"
                     "留出来源后的数字看 loso_fpr_at_frozen_thr / loso_max_fpr_at_frozen_thr。"
                     "两个数字都真：对外引用哪一个必须写明口径。"),
        },
        "gate2_human_side_generalization": {
            g: {"frozen_fpr": gen[g]["frozen_test"]["fpr"],
                "loso_fpr_at_frozen_thr": gen[g]["loso_pooled"]["frozen"]["fpr"],
                "loso_max_fpr_at_frozen_thr": gen[g]["loso_pooled"]["frozen"]["max_fpr"],
                "loso_fpr_at_oof_thr": gen[g]["loso_pooled"]["oof"]["fpr"],
                "seen_source_control_fpr": gen[g]["seen_source_control"]["mean_fpr"]["frozen"],
                "gap_frozen": gen[g]["generalization_gap_frozen"],
                "any_source_exceeds_5pct": gen[g]["any_source_exceeds_5pct"],
                "any_source_rise_gt_0_5pt": gen[g]["any_source_rise_gt_0_5pt"]}
            for g in GENRES},
        "does_not_change": ("§1.14/§1.28/§1.30 的判定与 claim_gate 均未改；eligible 仍 ['descriptive']；"
                            "本报告是只读审计，不改 genre_v8、不重训、不改任何发布数字"),
        "warnings": [
            "同一来源内的题材是同质的（workplace/politics/writing 是三种题材），所以 LOSO 的差同时含「来源/语域」"
            "与「题材」两个因素 —— 这正是『留出来源』该测的东西，但不要把它说成单纯的模型退化",
            "留出来源的评估集来自 train∪val∪test 三处，与冻结 test 的口径与样本量不同，不能混用",
            "in_sample 阈值那一列系统性偏松（连见过来源的对照都有两位数误报），只用来证明"
            "p2_clean_eval.cross_generator 的阈值口径不能当发布阈值用；发布口径看 frozen 列",
        ],
    }
    res["elapsed_s"] = round(time.time() - t0, 1)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("\nwrote %s (%.0fs)" % (os.path.abspath(OUT), res["elapsed_s"]))


if __name__ == "__main__":
    main()
