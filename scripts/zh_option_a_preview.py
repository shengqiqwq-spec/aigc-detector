# -*- coding: utf-8 -*-
"""中文 A/B/C 决策预演：拿刚补齐的 150 条豆瓣短评 + 163 条通知去问冻结的中文模型（只读）

背景（回检#28，§1.34）：
- 中文两缺口（口语轴正样本 150 / formal 第二来源 163）**暂存已满**，但 §1.11 E 的
  A/B/C 架构决策一直没拍板 —— 拍板缺的不是条数，是「这批数据拿到手会买到什么」。
- §1.11 C 的旧证据是 v9 测试集里 24 条 colloquial 行（3 类域路由器 100% 塞进
  descriptive）。本轮的两批暂存行是**同一问题的真新数据**：豆瓣短评（28–196 字，
  社交短评体）与公文通知（402–7535 字，非 v2ex:jobs 的正式文）。

本脚本（**只读**：不改 genre_v9_zh / 不改暂存 / 不落盘 ckpt / 不训练任何模型到磁盘）：

A. 冻结 3 类域路由器（ckpt/genre_zh_3class，§1.10 的实验产物）对两批暂存行打分
   - 先复算 v9 3 类 test 的准确率/macro F1 → 必须复现 report.json（口径没漂）
   - 通知 163（label=formal）：域路由器有没有把它们认成 formal？→ 这是「formal 第二
     来源」到底是不是同一语域的直接检验
   - 豆瓣 150（label=colloquial）：域路由器把它们分到哪？→ §1.11「口语是按内容分到
     descriptive 的」在真新数据上复现没有
B. 选项 A 的核心组件「口语/书面 二分类头」可行性：用 150 条豆瓣做正类、553 条 v2ex
   人写书面文（formal+instructional+descriptive 的真人行）做负类，**分组 5 折 OOF**
   （正类按影片 id 19 组、负类按 v2ex 节点 11 组）→ AUC / 召回 / 误报
C. 必须一起报的捷径检验：豆瓣中位 30 字、负类中位 452 字 → **只用长度**能拿多少 AUC，
   以及在「长度配平子集（负类只留 ≤250 字，127 条）」上模型还剩多少 AUC。

不替主人选 A/B/C，不改任何规则 / 冻结切分 / 发布数字；结论只给「数据会买到什么」。
"""
import collections
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import genre_router as gr  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
V9 = os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh")
STAGE = os.environ.get("ZH_STAGE_DIR", r"D:/ai_train/data/zh_gap_candidates")
CKPT3 = os.path.join(ROOT, "ckpt", "genre_zh_3class", "genre.npz")
CKPT3_REPORT = os.path.join(ROOT, "ckpt", "genre_zh_3class", "report.json")
OUT = os.path.join(ROOT, "docs", "zh_option_a_preview.json")

CONF_THRESHOLD = 0.45          # 与 genre_router.CONF_THRESHOLD 同口径
N_FOLDS = 5
SEEDS = [0, 1, 2]              # 分组→折 的分配种子（只影响哪几组同折）
LEN_MATCH_MAX = 250            # 「长度配平子集」的负类上界
BINARY_GRID = dict(ngram=(2, 5), max_features=120000, min_df=2, C=10)
STAGE_FILES = {
    "notice": ("notice_formal.jsonl", "formal"),
    "douban": ("douban_short.jsonl", "colloquial"),
}


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def load_zh_npz(path):
    """按 export 口径读纯 numpy 中文路由器（与 genre_router._load 同结构）。"""
    z = np.load(path, allow_pickle=False)
    cfg = z["cfg"]
    m = dict(analyzer=int(cfg[0]), ng=(int(cfg[1]), int(cfg[2])),
             sublinear=bool(cfg[3]), use_idf=bool(cfg[4]),
             smooth_idf=bool(cfg[5]), lowercase=bool(cfg[6]),
             keys=[str(k) for k in z["keys"]], idf=z["idf"].astype(np.float64),
             classes=[str(c) for c in z["classes"]],
             coef=z["coef"].astype(np.float64), intercept=z["intercept"].astype(np.float64))
    m["keymap"] = {k: i for i, k in enumerate(m["keys"])}
    return m


def score_one(m, text):
    grams = gr._ngrams(text, m)
    tf = {}
    for g in grams:
        tf[g] = tf.get(g, 0) + 1
    vec = np.zeros(len(m["keys"]), dtype=np.float64)
    km = m["keymap"]
    for g, c in tf.items():
        j = km.get(g)
        if j is None:
            continue
        v = 1.0 + np.log(c) if m["sublinear"] else float(c)
        vec[j] = v * (m["idf"][j] if m["use_idf"] else 1.0)
    n = np.linalg.norm(vec)
    if n > 0:
        vec /= n
    s = m["coef"] @ vec + m["intercept"]
    e = np.exp(s - s.max())
    return e / e.sum()


def summarize_scores(m, rows, label):
    """对一个来源的打分汇总。"""
    preds, confs, probs = [], [], []
    for r in rows:
        p = score_one(m, r["text"])
        probs.append(p)
        k = int(p.argmax())
        preds.append(m["classes"][k])
        confs.append(float(p[k]))
    confs = np.array(confs)
    probs = np.array(probs)
    dist = collections.Counter(preds)
    n = len(rows)
    out = {
        "n": n,
        "label": label,
        "pred_dist": {k: {"n": int(dist.get(k, 0)), "share": round(dist.get(k, 0) / n, 4)}
                      for k in m["classes"]},
        "median_confidence": round(float(np.median(confs)), 4),
        "share_conf_ge_045": round(float((confs >= CONF_THRESHOLD).mean()), 4),
        # 3 类模型里没有 colloquial 类（§1.10 剔除了它）→ 该标签的概率无从给出，记 null
        "median_prob_of_label": (round(float(np.median(probs[:, m["classes"].index(label)])), 4)
                                 if label in m["classes"] else None),
    }
    return out, preds, confs, probs


def group_folds(groups, y, n_folds, seed):
    """整组进同一折（组不跨集）；组按大小降序贪心分配到当前最小的折。"""
    rng = random.Random(seed)
    g2 = collections.defaultdict(list)
    for i, g in enumerate(groups):
        g2[g].append(i)
    items = sorted(g2.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rng.shuffle(items)
    items.sort(key=lambda kv: -len(kv[1]))   # 稳定排序：大小降序、同大小按洗牌后顺序
    folds = [[] for _ in range(n_folds)]
    for g, idxs in items:
        k = min(range(n_folds), key=lambda j: (len(folds[j]), j))
        folds[k].extend(idxs)
    return folds


def oof_predict(xs, ys, groups, seed, row_idx=None):
    """分组 5 折 OOF。row_idx 给定时只在那批行上做（用于「只在 ≤250 字上试训」的对照）。"""
    idx = list(range(len(xs))) if row_idx is None else list(row_idx)
    sx = [xs[i] for i in idx]
    sy = [ys[i] for i in idx]
    sg = [groups[i] for i in idx]
    folds = group_folds(sg, sy, N_FOLDS, seed)
    oof = np.zeros(len(sx))
    for k in range(N_FOLDS):
        te = folds[k]
        tr = [i for j, f in enumerate(folds) if j != k for i in f]
        vec = TfidfVectorizer(analyzer="char", ngram_range=BINARY_GRID["ngram"],
                              sublinear_tf=True, max_features=BINARY_GRID["max_features"],
                              min_df=BINARY_GRID["min_df"])
        Xtr = vec.fit_transform([sx[i] for i in tr])
        clf = LogisticRegression(C=BINARY_GRID["C"], max_iter=2000, class_weight="balanced")
        clf.fit(Xtr, np.array([sy[i] for i in tr]))
        oof[te] = clf.predict_proba(vec.transform([sx[i] for i in te]))[:, 1]
    return oof, [len(f) for f in folds]


def best_cutoff_length_rule(lens, y):
    """只用长度的一条规则（短=口语）：在全体行上找最 F1 的截断。"""
    best = None
    for cut in range(int(lens.min()), int(lens.max()) + 1):
        hit = lens <= cut
        m = thr_metrics(y, hit.astype(float), 0.5)
        if best is None or m["f1"] > best[0]:
            best = (m["f1"], cut, m)
    return {"cutoff_len": best[1], **best[2]}


def thr_metrics(y, p, thr):
    y = np.asarray(y)
    hit = p >= thr
    tp = int((hit & (y == 1)).sum())
    fp = int((hit & (y == 0)).sum())
    fn = int((~hit & (y == 1)).sum())
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, int((y == 0).sum()))
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return {"recall": round(rec, 4), "fpr": round(fpr, 4), "precision": round(prec, 4),
            "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def main():
    t0 = time.time()
    rep3 = json.load(open(CKPT3_REPORT, encoding="utf-8"))
    m3 = load_zh_npz(CKPT3)
    v9 = []
    for name in ("train", "val", "test"):
        for r in load_jsonl(os.path.join(V9, name + ".jsonl")):
            r["_split"] = name
            v9.append(r)

    # ---------- A0. 冻结对照：3 类路由器在 v9 3 类 test 上必须复现 report.json ----------
    test3 = [r for r in v9 if r["_split"] == "test" and r["top"] in m3["classes"]]
    yt3 = [r["top"] for r in test3]
    pt3 = [m3["classes"][int(score_one(m3, r["text"]).argmax())] for r in test3]
    acc3 = sum(1 for a, b in zip(yt3, pt3) if a == b) / len(yt3)
    macro3 = float(np.mean([2 * (
        ((np.array(pt3) == c) & (np.array(yt3) == c)).sum() /
        max(1, ((np.array(pt3) == c).sum() + (np.array(yt3) == c).sum())))
        for c in m3["classes"]]))
    frozen_repro = abs(acc3 - rep3["accuracy"]) < 5e-4 and abs(macro3 - rep3["macro_f1"]) < 5e-4

    # ---------- A. 两批暂存行的域路由打分 ----------
    staged = {}
    for key, (fname, label) in STAGE_FILES.items():
        rows = load_jsonl(os.path.join(STAGE, fname))
        summ, preds, confs, probs = summarize_scores(m3, rows, label)
        summ["source_file"] = fname
        summ["len"] = {"min": min(len(r["text"]) for r in rows),
                       "median": int(np.median([len(r["text"]) for r in rows])),
                       "max": max(len(r["text"]) for r in rows)}
        if "site" in rows[0]:
            per = {}
            for site in sorted({r["site"] for r in rows}):
                sub = [r for r in rows if r["site"] == site]
                d = collections.Counter(
                    m3["classes"][int(score_one(m3, r["text"]).argmax())] for r in sub)
                per[site] = {"n": len(sub), "pred_dist": dict(d)}
            summ["per_site"] = per
            # 非 formal 的样例（≤3 条，每条只留 60 字）—— 只作口径证据，不进语料
            ex = []
            for r, pd, cf in zip(rows, preds, confs):
                if pd != label and len(ex) < 3:
                    ex.append({"site": r.get("site"), "len": len(r["text"]), "pred": pd,
                               "conf": round(float(cf), 4), "snippet": r["text"][:60]})
            summ["non_label_examples"] = ex
        if key == "douban":
            summ["n_groups"] = len({r["gkey"] for r in rows})
            summ["per_movie_top"] = dict(collections.Counter(
                r["gkey"] for r in rows if m3["classes"][int(score_one(m3, r["text"]).argmax())] == "descriptive"))
        staged[key] = summ

    # ---------- B. 「口语/书面」二分类头（选项 A 的核心组件） ----------
    pos = load_jsonl(os.path.join(STAGE, STAGE_FILES["douban"][0]))
    neg = [r for r in v9 if r["is_ai"] == 0 and r["top"] != "colloquial"]
    xs = [r["text"] for r in pos] + [r["text"] for r in neg]
    ys = [1] * len(pos) + [0] * len(neg)
    groups = [r["gkey"] for r in pos] + [r["gkey"] for r in neg]
    lens = np.array([len(t) for t in xs])
    is_pos = np.array(ys) == 1

    runs = []
    for seed in SEEDS:
        oof, fold_sizes = oof_predict(xs, ys, groups, seed)
        runs.append({
            "seed": seed,
            "fold_sizes": fold_sizes,
            "oof_auc": round(float(roc_auc_score(ys, oof)), 4),
            "at_0_5": thr_metrics(ys, oof, 0.5),
            "length_only_auc": round(float(roc_auc_score(ys, -lens)), 4),
        })
    oof0 = oof_predict(xs, ys, groups, SEEDS[0])[0]
    y = np.array(ys)
    # 最好 F1 的阈值（只在 oof 上选，报告用）
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best = max(((thr_metrics(ys, oof0, t)["f1"], float(t), thr_metrics(ys, oof0, t))
                for t in grid), key=lambda z: z[0])
    # 长度配平子集：负类只留 ≤LEN_MATCH_MAX 字
    lm = (~is_pos & (lens <= LEN_MATCH_MAX)) | is_pos
    lm_neg_n = int((~is_pos & (lens <= LEN_MATCH_MAX)).sum())
    length_matched = {
        "neg_max_len": LEN_MATCH_MAX, "n_pos": int(is_pos.sum()), "n_neg": lm_neg_n,
        "model_auc": round(float(roc_auc_score(y[lm], oof0[lm])), 4),
        "length_only_auc": round(float(roc_auc_score(y[lm], -lens[lm])), 4),
        "neg_median_len": int(np.median(lens[~is_pos & (lens <= LEN_MATCH_MAX)])),
    }
    lm_idx = [i for i in range(len(xs)) if lm[i]]
    oof_lm_tr, _ = oof_predict(xs, ys, groups, SEEDS[0], row_idx=lm_idx)
    y_lm = y[lm]
    oof_lm_tr_auc = round(float(roc_auc_score(y_lm, oof_lm_tr)), 4)
    band = (lens >= 150) & (lens <= LEN_MATCH_MAX)
    band_pos, band_neg = int((band & is_pos).sum()), int((band & ~is_pos).sum())
    binary = {
        "task": "口语（豆瓣短评 150）vs 书面（v2ex 真人 formal/instructional/descriptive 553）",
        "pos_n": len(pos), "pos_groups": len({r["gkey"] for r in pos}),
        "neg_n": len(neg), "neg_groups": len({r["gkey"] for r in neg}),
        "neg_group_detail": {k: int(v) for k, v in
                             sorted(collections.Counter(r["gkey"] for r in neg).items())},
        "features": {"analyzer": "char", "ngram": list(BINARY_GRID["ngram"]),
                     "max_features": BINARY_GRID["max_features"],
                     "min_df": BINARY_GRID["min_df"], "C": BINARY_GRID["C"],
                     "class_weight": "balanced"},
        "grouping": "整组进同一折：正类=影片 id（19 组），负类=v2ex 节点（11 组），5 折",
        "runs": runs,
        "mean_oof_auc": round(float(np.mean([r["oof_auc"] for r in runs])), 4),
        "median_oof_auc": round(float(np.median([r["oof_auc"] for r in runs])), 4),
        "best_thr_on_oof_seed0": {"thr": best[1], **best[2]},
        "length_only_auc_seed0": runs[0]["length_only_auc"],
        "length_matched_eval": length_matched,
        "length_rule_best": best_cutoff_length_rule(lens, y),
        "len_matched_trained_head": {
            "fit_on": "pos 150 + 负类仅 ≤%d 字（%d 条）" % (LEN_MATCH_MAX, lm_neg_n),
            "same_grouped_folds_seed0": True,
            "oof_auc": oof_lm_tr_auc,
            "length_only_auc_same_subset": length_matched["length_only_auc"],
            "note": ("只在短负类上试训的头，若 AUC 仍不高于长度基线 → 连「看过短书面文」也学不到"
                     "超出长度的内容信号"),
        },
        "overlap_band_150_250": {
            "n_pos": band_pos, "n_neg": band_neg,
            "note": "长度完全重叠的窄带（正类 150–196 字 / 负类 150–250 字）；样本少，只看方向",
            "model_auc_seed0": (round(float(roc_auc_score(y[band], oof0[band])), 4)
                                 if band_pos >= 5 and band_neg >= 5 else None),
            "length_only_auc": (round(float(roc_auc_score(y[band], -lens[band])), 4)
                                 if band_pos >= 5 and band_neg >= 5 else None),
        },
        "len_stats": {
            "pos_min": int(lens[is_pos].min()), "pos_median": int(np.median(lens[is_pos])),
            "pos_max": int(lens[is_pos].max()),
            "neg_min": int(lens[~is_pos].min()), "neg_median": int(np.median(lens[~is_pos])),
            "neg_max": int(lens[~is_pos].max()),
            "neg_share_le_250": round(float((~is_pos & (lens <= LEN_MATCH_MAX)).sum() / (~is_pos).sum()), 4),
        },
    }

    n3 = staged["notice"]
    dd = staged["douban"]
    notice_formal_share = n3["pred_dist"]["formal"]["share"]
    douban_desc_instr = dd["pred_dist"]["descriptive"]["share"] + dd["pred_dist"]["instructional"]["share"]

    res = {
        "generated_from": "scripts/zh_option_a_preview.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "read_only": True,
        "data": {"genre_v9_zh": V9, "staging": STAGE, "ckpt": "ckpt/genre_zh_3class/genre.npz"},
        "purpose": ("§1.11 E 的中文架构 A/B/C 还等主人拍板；§1.34 暂存的两批数据（豆瓣 150 / 通知 163）"
                    "已满但未并入。本报告拿冻结的 3 类域路由器给它们打分、并试训一个「口语/书面」"
                    "二分类头（分组 OOF），量出两批数据到底能买到什么。只读：不改 genre_v9_zh、"
                    "不改暂存、不落盘 ckpt、不改规则与任何发布数字。"),
        "frozen_control": {
            "ckpt": "ckpt/genre_zh_3class/genre.npz",
            "report_accuracy": rep3["accuracy"], "report_macro_f1": rep3["macro_f1"],
            "recomputed_accuracy": round(float(acc3), 4), "recomputed_macro_f1": round(float(macro3), 4),
            "n_test_3class": len(test3),
            "reproduced": bool(frozen_repro),
            "note": "复现 report.json 才说明打分口径没漂；不达标时下面数字不可比",
        },
        "A_domain_router_scores_on_staged": staged,
        "B_colloquial_axis_head": binary,
        "readout": {
            "notice_as_formal": {
                "n": n3["n"], "pred_formal_share": notice_formal_share,
                "median_confidence": n3["median_confidence"],
                "share_conf_ge_045": n3["share_conf_ge_045"],
                "median_prob_of_formal": n3["median_prob_of_label"],
                "per_site": n3.get("per_site"),
            },
            "douban_as_descriptive": {
                "n": dd["n"], "pred_descriptive_share": dd["pred_dist"]["descriptive"]["share"],
                "pred_instructional_share": dd["pred_dist"]["instructional"]["share"],
                "desc_plus_instr_share": round(douban_desc_instr, 4),
                "pred_formal_share": dd["pred_dist"]["formal"]["share"],
                "median_confidence": dd["median_confidence"],
                "share_conf_ge_045": dd["share_conf_ge_045"],
            },
            "colloquial_head": {
                "mean_oof_auc": binary["mean_oof_auc"],
                "length_only_auc": binary["length_only_auc_seed0"],
                "length_matched_model_auc": length_matched["model_auc"],
                "length_matched_length_only_auc": length_matched["length_only_auc"],
                "len_matched_trained_auc": oof_lm_tr_auc,
                "length_rule_best_f1": binary["length_rule_best"]["f1"],
                "length_rule_cutoff": binary["length_rule_best"]["cutoff_len"],
                "head_beats_length_baseline": bool(binary["mean_oof_auc"] > binary["length_only_auc_seed0"]),
            },
            "what_this_buys_for_the_decision": [
                ("「通知 = formal 第二来源」这一条：看 notice_as_formal —— 域路由器把多少比例的通知判成 formal、"
                 "置信度多高。比例高=新来源与 v9 的 formal 语域一致，并入能撑「留出来源」；"
                 "比例低=公文通知与 v2ex:jobs 不是同一语域，并入前要按站点分组重标/重算。"),
                ("「口语是属性不是类别」（选项 A/B 的前提）：看 douban_as_descriptive —— 150 条豆瓣短评被域路由器"
                 "分到 descriptive/instructional 的比例。若与 §1.11 C 的 24 条旧证据一致，则确认「口语」只能另起"
                 "一个二分类头，不能塞进同一个 softmax 当第 4 类。"),
                ("「二分类头能不能训出来」（选项 A 的缺件）：看 colloquial_head —— 分组 OOF AUC 与**只用长度**的"
                 "基线 AUC 必须一起读。模型 AUC 明显高于长度基线才算学到内容信号；若两者接近，说明这个头主要"
                 "在学「短=口语」，不得当能力宣称。"),
            ],
        },
        "does_not_change": ("不改 §1.11 E 的 A/B/C 决策状态、不改 §7 门禁、不改 claim_gate、不动 genre_v9_zh "
                            "与暂存、不落盘 ckpt、不接入 detect()；本报告只是把「数据会买到什么」量出来"),
        "caveats": [
            "暂存两批**未并入** genre_v9_zh：并入会作废其 1551 行冻结切分（§1.34），本报告不替主人做这个决定",
            "3 类域路由器（ckpt/genre_zh_3class）本身是**未过门禁的实验产物**（§1.10：文类外输入无法拒识 → 不接 detect），"
            "这里只是拿它当「题材/域判读器」，不代表它可发布",
            "豆瓣 150 中位 30 字、负类（v2ex 人写书面）中位 452 字 → 长度本身就是强特征；length_matched_eval "
            "只是把负类截到 ≤250 字，**不等于完全配平**，读数只能当方向性证据",
            "正类只有 19 个影片组、负类只有 11 个 v2ex 节点组 → 分组 OOF 的组数很少，AUC 的波动会比一般 5 折大",
            "length_rule_best 的截断是**在同一批 703 行上挑的**（in-sample 上限，不是 OOF）——它的用途只是"
            "「一眼看出长度这个捷径有多强」，不能当模型成绩",
            "正类（豆瓣）的采集判据本来就限 8–200 字 → 「口语=短」是这个数据集的构造属性，不是发现的规律；"
            "所以 §1.11 A 若要做二分类头，**正样本必须补入长口语**才可能证明学的是语域而不是长度",
            "本报告没有训任何新模型、没有用通知的正式数据做任何训练；B 只用了豆瓣作正类",
        ],
        "elapsed_s": None,
    }
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("frozen 3-class acc=%.4f macro=%.4f reproduced=%s" % (acc3, macro3, frozen_repro))
    print("notice  n=%d formal_share=%.3f med_conf=%.3f share>=.45=%.3f"
          % (n3["n"], notice_formal_share, n3["median_confidence"], n3["share_conf_ge_045"]))
    print("douban  n=%d descinstr_share=%.3f med_conf=%.3f share>=.45=%.3f"
          % (dd["n"], douban_desc_instr, dd["median_confidence"], dd["share_conf_ge_045"]))
    print("head    mean oof AUC=%.4f  length-only AUC=%.4f  len-matched model=%.4f len-only=%.4f"
          % (binary["mean_oof_auc"], binary["length_only_auc_seed0"],
             length_matched["model_auc"], length_matched["length_only_auc"]))
    print("wrote %s (%.1fs)" % (os.path.abspath(OUT), res["elapsed_s"]))


if __name__ == "__main__":
    main()
