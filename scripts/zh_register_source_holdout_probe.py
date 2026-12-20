# -*- coding: utf-8 -*-
"""口语/书面轴的「留出来源」迁移矩阵 + 同来源语域对的供给探测（只读，回检#35 / §1.41）

背景（§1.40 D，回检#34）：
- 多来源（维基 39 / 光明网 123 / 公文 122）下口语/书面头 AUC 仍高（H14b 0.9990 / H15 0.9852 /
  H16 1.0000 / H17 0.9912），长度基线塌到 0.506–0.510。但**不得宣称学到语域**：
  硬伤一是正类本身半书面，硬伤二是「头仍可能是来源/体裁判别」。
- §1.33 对 P2 专用检测器做过**人类侧留出来源**（LOSO），`descriptive 误报 1.69% → 5.09%`；
  口语/书面头从来没有过**同类**检验：现有的所有 arm 都是「同一批来源内分组 OOF」，
  拟合时**见过**负类那个来源。

本轮两件事（**只读**：不改 genre_v9_zh / 暂存 / 规则 / claim_gate / detect()；不落盘语料）：

A. **留出来源迁移矩阵**（比「同来源内 OOF」更严的一把尺子）：
   用一批书面来源拟合（正=81 条豆瓣长评，负=指定来源），去测**没见过的书面来源**：
   - 1 来源拟合 → 另 2 个来源分别测：`wiki→gmw`、`wiki→notice`、`gmw→wiki`、`gmw→notice`、
     `notice→wiki`、`notice→gmw`（6 对）
   - 2 来源拟合 → 第 3 个来源测：`wiki+gmw→notice`、`wiki+notice→gmw`、`gmw+notice→wiki`（3 对）
   每对报：pos 分组 5 折 OOF 概率 vs 未见来源负类概率的 AUC、未见来源负类
   `share(p≥0.5)` / mean / p90、长度基线 AUC。
   判读：若迁移后 AUC 仍高且未见来源 p 仍低 → 头学到跨来源共享的判别（仍不是语域证明，
   因为三个来源全是书面）；若迁移后 AUC 塌 / 未见来源被判成口语 → 头是**边界相对**的
   （只认得拟合时那个来源长什么样），之前的高 AUC 不能当「书面=一类」的证据。
   对照：H12b（0.9878）/ H14b（0.9990）/ H16（1.0000）必须逐位复现；另补两个 2 来源
   同来源内 OOF（wiki+notice、gmw+notice）作 2 来源拟合的参照。

B. **同来源语域对供给探测**（§1.40 D 说的「同来源、同长度、两种语域」的那条路）：
   中文维基**同片讨论页**（Talk:<title>，与 39 条百科条目同片同平台）——
   剥掉模板/注释/引用/链接后看剩多少字、是不是可观的口语体议论；并顺手用「正 vs 维基条目」
   拟合的头给讨论页打分：若讨论页（同来源）拿到高分而条目拿低分，才谈得上「同来源两语域」。
   n 不足 30 → 只记观察，不宣称。
"""
import argparse
import collections
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import zh_long_colloquial_probe as L  # noqa: E402
import zh_topic_written_neg_probe as T  # noqa: E402
import zh_topic_written_neg_supply as S  # noqa: E402
import zh_wiki_layout_norm_probe as W  # noqa: E402
import zh_multi_written_neg_probe as M  # noqa: E402

ROOT = L.ROOT
V9 = L.V9
STAGE = L.STAGE
OUT = os.path.join(ROOT, "docs", "zh_register_source_holdout_probe.json")
SUPPLY = os.path.join(ROOT, "docs", "zh_topic_written_neg_supply.json")

# ---------------- 同来源语域对：维基讨论页 ----------------
TALK_API = "https://zh.wikipedia.org/w/api.php"
TALK_MIN_LEN = 300
TALK_TRIED_CAP = 60


# ------------------------------------------------------------------ 模型/迁移
def _fit_texts(xs, ys):
    vec = TfidfVectorizer(analyzer="char", ngram_range=L.BINARY_GRID["ngram"],
                          sublinear_tf=True, max_features=L.BINARY_GRID["max_features"],
                          min_df=L.BINARY_GRID["min_df"])
    X = vec.fit_transform(xs)
    clf = LogisticRegression(C=L.BINARY_GRID["C"], max_iter=2000,
                             class_weight="balanced").fit(X, np.array(ys))
    return vec, clf


def _proba(vec, clf, xs):
    return clf.predict_proba(vec.transform(xs))[:, 1]


def _pstat(p):
    p = np.asarray(p, dtype=float)
    return {"n": int(p.size), "mean": round(float(p.mean()), 4),
            "p90": round(float(np.percentile(p, 90)), 4), "max": round(float(p.max()), 4),
            "share_ge_0.5": round(float((p >= 0.5).mean()), 4)}


def transfer_pair(name, pos_rows, fit_neg_rows, test_neg_rows, seeds=L.SEEDS):
    """拟合 = pos + fit_neg（见过）；评估 = pos 分组 OOF vs **未见来源** test_neg（全部行）。

    正类侧用分组 5 折 OOF（每折重拟合，neg_fit 始终在训练侧）；负类侧用全量拟合一次预测
    （test_neg 从未参与拟合，与折无关）。AUC = pos OOF 概率 vs test_neg 概率。
    """
    px = [r["text"] for r in pos_rows]
    pg = [r["gkey"] for r in pos_rows]
    fy = [r["text"] for r in fit_neg_rows]
    ty = [r["text"] for r in test_neg_rows]

    # 全量拟合：test_neg 概率（确定性、与 seed 无关）+ 对照（fit 负类 in-sample、pos in-sample）
    vec, clf = _fit_texts(fy + px, [0] * len(fy) + [1] * len(px))
    p_test = _proba(vec, clf, ty)
    p_fit_insample = _proba(vec, clf, fy)
    p_pos_insample = _proba(vec, clf, px)

    runs = []
    pos_oof_by_seed = {}
    for seed in seeds:
        folds = L.group_folds(pg, [1] * len(px), L.N_FOLDS, seed)
        oof = np.zeros(len(px))
        for k in range(L.N_FOLDS):
            te = folds[k]
            tr = [i for j, f in enumerate(folds) if j != k for i in f]
            v, c = _fit_texts(fy + [px[i] for i in tr], [0] * len(fy) + [1] * len(tr))
            oof[te] = _proba(v, c, [px[i] for i in te])
        pos_oof_by_seed[seed] = oof
        y = np.array([1] * len(px) + [0] * len(ty))
        p = np.concatenate([oof, p_test])
        lens = np.array([len(t) for t in px] + [len(t) for t in ty])
        runs.append({
            "seed": seed,
            "transfer_auc": round(float(roc_auc_score(y, p)), 4),
            "length_only_auc": round(float(roc_auc_score(y, -lens)), 4),
            "pos_oof_mean": round(float(oof.mean()), 4),
        })

    seen_auc = round(float(roc_auc_score(
        [1] * len(px) + [0] * len(fy),
        np.concatenate([pos_oof_by_seed[seeds[0]], p_fit_insample]))), 4)

    return {
        "pair": name,
        "pos_n": len(pos_rows), "pos_groups": len(set(pg)),
        "fit_neg_n": len(fit_neg_rows), "fit_neg_sources": sorted({r.get("source", "?") for r in fit_neg_rows}),
        "test_neg_n": len(test_neg_rows), "test_neg_sources": sorted({r.get("source", "?") for r in test_neg_rows}),
        "runs": runs,
        "transfer_auc_mean": round(float(np.mean([r["transfer_auc"] for r in runs])), 4),
        "transfer_auc_min": min(r["transfer_auc"] for r in runs),
        "length_only_auc_seed0": runs[0]["length_only_auc"],
        "length_beats_transfer": bool(runs[0]["length_only_auc"] >=
                                      float(np.mean([r["transfer_auc"] for r in runs]))),
        "test_neg": _pstat(p_test),
        "fit_neg_insample": _pstat(p_fit_insample),
        "pos_insample": _pstat(p_pos_insample),
        "pos_oof_seed0": _pstat(pos_oof_by_seed[seeds[0]]),
        # 「同来源内」参照：拟合见过该负类来源（fold 内 OOF，与 §1.40 的 arm 不同口径，仅作粗对照）
        "seen_source_auc_coarse": seen_auc,
        "test_neg_len": {"min": int(min(len(t) for t in ty)),
                         "median": int(np.median([len(t) for t in ty])),
                         "max": int(max(len(t) for t in ty))},
    }


# ------------------------------------------------------------------ 维基讨论页
def strip_talk_markup(raw):
    """剥讨论页的模板/注释/引用/链接/标题记号，只留可读的行文。"""
    out, i, n = [], 0, len(raw)
    while i < n:                                   # 嵌套 {{...}} 模板（含 WikiProject 横幅 / DYK 投票框）
        if raw.startswith("{{", i):
            depth, j = 0, i
            while j < n - 1:
                if raw.startswith("{{", j):
                    depth += 1
                    j += 2
                elif raw.startswith("}}", j):
                    depth -= 1
                    j += 2
                    if depth == 0:
                        break
                else:
                    j += 1
            i = j
            continue
        out.append(raw[i])
        i += 1
    t = "".join(out)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>]*>.*?</ref>", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>]*/>", " ", t)
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[\s*https?://\S+\s*\]", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"={2,}[^=\n]*={2,}", " ", t)       # == 标题 ==
    t = re.sub(r"'''?", "", t)
    return re.sub(r"\s+", " ", t).strip()


TALK_SIG_RE = re.compile(r"\d{4}年\d{1,2}月\d{1,2}日")
TALK_VOTE_MARKS = ("新條目推薦", "新条目推荐", "優良條目", "优良条目", "同行評審", "同行评审",
                   "特色條目", "特色条目", "典範條目", "典范条目")


def fetch_talk_pages(sess, titles, sleep=0.15, cap=TALK_TRIED_CAP):
    acc = {"titles": len(titles), "tried": 0, "missing": 0, "empty": 0, "non_empty": 0,
           "http_err": 0, "clean_ge_%d" % TALK_MIN_LEN: 0, "clean_ge_500": 0,
           "clean_ge_1000": 0}
    rows = []
    for title in titles[:cap]:
        acc["tried"] += 1
        params = {"action": "query", "titles": "Talk:" + title, "prop": "revisions",
                  "rvprop": "content", "rvslots": "main", "format": "json",
                  "formatversion": "2", "redirects": "1"}
        try:
            d = sess.get(TALK_API, params=params, timeout=20).json()
            pg = d["query"]["pages"][0]
        except Exception:  # noqa: BLE001
            acc["http_err"] += 1
            continue
        if pg.get("missing"):
            acc["missing"] += 1
            continue
        raw = pg.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("content", "")
        if not raw.strip():
            acc["empty"] += 1
            continue
        acc["non_empty"] += 1
        clean = strip_talk_markup(raw)
        n = len(clean)
        if n >= TALK_MIN_LEN:
            acc["clean_ge_%d" % TALK_MIN_LEN] += 1
        if n >= 500:
            acc["clean_ge_500"] += 1
        if n >= 1000:
            acc["clean_ge_1000"] += 1
        rows.append({"title": title, "raw": raw, "clean": clean, "len_raw": len(raw),
                     "len_clean": n, "gkey": "wiki_talk:%s" % title,
                     "has_sig": bool(TALK_SIG_RE.search(clean)),
                     "is_vote_page": any(m in raw for m in TALK_VOTE_MARKS)})
        time.sleep(sleep)
    acc["rows"] = len(rows)
    return rows, acc


def main():
    ap = argparse.ArgumentParser(
        description="口语/书面头的留出来源迁移矩阵 + 维基讨论页供给探测（只读）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--sleep", type=float, default=L.DETAIL_SLEEP)
    ap.add_argument("--gmw-sleep", type=float, default=0.15)
    ap.add_argument("--gmw-cap", type=int, default=240)
    ap.add_argument("--wiki-sleep", type=float, default=0.15)
    ap.add_argument("--talk-sleep", type=float, default=0.15)
    ap.add_argument("--smoke", type=int, default=0,
                    help=">0 只取前 N 个 review id / 只抓 N 篇光明网（不写正式报告用）")
    args = ap.parse_args()

    t0 = time.time()
    import requests

    sup = json.load(open(SUPPLY, encoding="utf-8"))
    rids = sup["A_supply"]["douban_long"]["review_ids"]
    if args.smoke:
        rids = rids[:args.smoke]
        args.gmw_cap = args.smoke

    # ---------------- 取数（与 §1.40 同一口径同一批冻结 id） ----------------
    sess_d = requests.Session()
    sess_d.headers.update({"User-Agent": L.UA, "Referer": L.REFERER})
    long_rows, db_acc = W.fetch_reviews_by_ids(sess_d, rids, args.sleep)
    subjects = sorted({(r["subject_id"], r["subject_title"]) for r in long_rows
                       if r["subject_title"]})

    sess_w = requests.Session()
    sess_w.headers.update({"User-Agent": T.UA_WIKI})
    if args.smoke:
        wiki_rows, wiki_acc = [], {"skipped": True, "accepted": 0}
    else:
        wiki_rows, wiki_acc = W.fetch_wiki_both(sess_w, subjects, args.wiki_sleep)

    sess_g = requests.Session()
    sess_g.headers.update({"User-Agent": T.UA_DESKTOP})
    gmw_items, gmw_list_acc = M.gmw_list_ids(sess_g)
    gmw_rows, gmw_acc = M.gmw_collect(sess_g, gmw_items, args.gmw_sleep, args.gmw_cap)

    notice_all = L.load_jsonl(os.path.join(STAGE, "notice_formal.jsonl"))
    notice_rows = [{"text": r["text"], "len": len(r["text"]), "source": "notice_gov",
                    "gkey": r.get("gkey") or ("notice:%s" % i)}
                   for i, r in enumerate(notice_all) if len(r["text"]) >= M.NOTICE_MIN_LEN]

    # ---------------- 文本版本：与 §1.40 同一条流水线（排版归一 H12b 口径） ----------------
    pos_b = [dict(r, text=W.prep_text(r["text"]), source="douban_long") for r in long_rows]
    wiki_b = [dict(r, text=W.prep_text(r["text_cut"]), source="wiki_film") for r in wiki_rows]
    gmw_b = [dict(r, text=W.prep_text(r["text"]), source="gmw_film") for r in gmw_rows]
    notice_b = [dict(r, text=W.prep_text(r["text"]), source="notice_gov") for r in notice_rows]

    SRC = collections.OrderedDict([("wiki", wiki_b), ("gmw", gmw_b), ("notice", notice_b)])

    # ---------------- A. 对照（必须逐位复现 §1.40） ----------------
    controls = {}
    if not args.smoke and all(len(v) for v in SRC.values()):
        controls["H12b_control_long_vs_wiki_layout"] = L.eval_arm(
            "H12b_control_long_vs_wiki_layout", pos_b, wiki_b)
        controls["H14b_control_long_vs_gmw_layout"] = L.eval_arm(
            "H14b_control_long_vs_gmw_layout", pos_b, gmw_b)
        controls["H16_control_long_vs_notice"] = L.eval_arm(
            "H16_control_long_vs_notice", pos_b, notice_b)
        # 2 来源的同来源内 OOF（2 来源拟合的参照；H15 已在上轮报告里）
        controls["H15b_seen_wiki_plus_notice"] = L.eval_arm(
            "H15b_seen_wiki_plus_notice", pos_b, wiki_b + notice_b)
        controls["H15c_seen_gmw_plus_notice"] = L.eval_arm(
            "H15c_seen_gmw_plus_notice", pos_b, gmw_b + notice_b)

    # ---------------- B. 留出来源迁移矩阵 ----------------
    transfer, transfer_err = {}, None
    if args.smoke or not all(len(v) for v in SRC.values()):
        transfer_err = "smoke run / missing sources → transfer skipped"
    else:
        names = list(SRC.keys())
        # 1 来源拟合 → 另 1 个来源测（6 对）
        for a in names:
            for b in names:
                if a == b:
                    continue
                key = "fit_%s__test_%s" % (a, b)
                transfer[key] = transfer_pair(key, pos_b, SRC[a], SRC[b])
        # 2 来源拟合 → 第 3 个来源测（3 对）
        for b in names:
            fit_names = [x for x in names if x != b]
            key = "fit_%s__test_%s" % ("_".join(fit_names), b)
            fit_rows = [r for x in fit_names for r in SRC[x]]
            transfer[key] = transfer_pair(key, pos_b, fit_rows, SRC[b])

    # ---------------- C. 同来源语域对：维基讨论页供给 + 诊断 ----------------
    talk_acc, talk_rows = {"skipped": True}, []
    talk_diag = {}
    if not args.smoke and wiki_rows:
        sess_t = requests.Session()
        sess_t.headers.update({"User-Agent": T.UA_WIKI})
        talk_rows, talk_acc = fetch_talk_pages(
            sess_t, [r["title"] for r in wiki_rows], args.talk_sleep)
        talk_clean = [r for r in talk_rows if r["len_clean"] >= TALK_MIN_LEN]
        talk_acc["vote_page_share"] = (round(sum(1 for r in talk_rows if r["is_vote_page"])
                                             / max(1, len(talk_rows)), 4))
        talk_acc["sig_share"] = (round(sum(1 for r in talk_rows if r["has_sig"])
                                       / max(1, len(talk_rows)), 4))
        talk_acc["len_clean"] = (T.len_bucket(
            [{"len": r["len_clean"]} for r in talk_rows]) if talk_rows else {})
        # 用「正 vs 维基条目」拟合的头（wiki_b）给：讨论页（同来源、不同页面类型）/ 条目 / 长评 打分
        if wiki_b and pos_b:
            vec, clf = _fit_texts([r["text"] for r in wiki_b] + [r["text"] for r in pos_b],
                                  [0] * len(wiki_b) + [1] * len(pos_b))
            talk_diag = {
                "fit_on": "pos_b + wiki_main(39)",
                "n_talk_ge_%d" % TALK_MIN_LEN: len(talk_clean),
                "talk_clean": _pstat(_proba(vec, clf, [r["clean"] for r in talk_clean]))
                if talk_clean else None,
                "talk_all": _pstat(_proba(vec, clf, [r["clean"] for r in talk_rows]))
                if talk_rows else None,
                "wiki_main_insample": _pstat(_proba(vec, clf, [r["text"] for r in wiki_b])),
                "pos_long_insample": _pstat(_proba(vec, clf, [r["text"] for r in pos_b])),
                "n_ok_for_claim": len(talk_clean) >= 30,
            }

    # ---------------- readout ----------------
    def ctrl(key, field="mean_oof_auc"):
        return controls.get(key, {}).get(field)

    ro = {
        "pos_n": len(pos_b),
        "neg_n": {k: len(v) for k, v in SRC.items()},
        "controls": {k: ctrl(k) for k in controls},
        "H12b_reproduced": ctrl("H12b_control_long_vs_wiki_layout") == 0.9878,
        "H14b_reproduced": ctrl("H14b_control_long_vs_gmw_layout") == 0.999,
        "H16_reproduced": ctrl("H16_control_long_vs_notice") == 1.0,
        "n_transfer_pairs": len(transfer),
        "transfer": {k: {
            "auc": v["transfer_auc_mean"], "auc_min": v["transfer_auc_min"],
            "len_auc": v["length_only_auc_seed0"],
            "test_share_ge_0.5": v["test_neg"]["share_ge_0.5"],
            "test_mean_p": v["test_neg"]["mean"],
            "fit_neg_insample_mean_p": v["fit_neg_insample"]["mean"],
        } for k, v in transfer.items()},
        "talk": {
            "non_empty": talk_acc.get("non_empty"),
            "clean_ge_%d" % TALK_MIN_LEN: talk_acc.get("clean_ge_%d" % TALK_MIN_LEN),
            "ge_30_after_clean": (talk_acc.get("clean_ge_%d" % TALK_MIN_LEN) or 0) >= 30,
            "vote_page_share": talk_acc.get("vote_page_share"),
            "diagnostic_talk_share_ge_0.5": (talk_diag.get("talk_clean") or {}).get("share_ge_0.5"),
            "diagnostic_talk_mean_p": (talk_diag.get("talk_clean") or {}).get("mean"),
        },
    }
    if transfer:
        aucs = [v["transfer_auc_mean"] for v in transfer.values()]
        ro["transfer_auc_min"] = min(aucs)
        ro["transfer_auc_max"] = max(aucs)
        ro["worst_pair"] = min(transfer, key=lambda k: transfer[k]["transfer_auc_mean"])
        ro["max_unseen_share_ge_0.5"] = max(v["test_neg"]["share_ge_0.5"]
                                            for v in transfer.values())
        ro["unseen_beats_length_all_pairs"] = all(
            v["transfer_auc_mean"] > v["length_only_auc_seed0"] for v in transfer.values())
        ro["transfer_collapsed"] = any(v["transfer_auc_mean"] < 0.90 for v in transfer.values())

    res = {
        "generated_from": "scripts/zh_register_source_holdout_probe.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "read_only": True,
        "collected_corpus": False,
        "data": {"genre_v9_zh": V9, "staging": STAGE,
                 "supply_report": "docs/zh_topic_written_neg_supply.json",
                 "prev_report": "docs/zh_multi_written_neg_probe.json"},
        "purpose": ("§1.40 D 的下一步之一：口语/书面头从未做过「留出来源」检验（现有 arm 全是同来源"
                    "内分组 OOF，拟合时见过负类来源）。本轮用一批来源拟合、去测**没见过的书面来源**"
                    "（9 对迁移），看 AUC 塌不塌、未见来源会不会被判成口语；另探同来源语域对："
                    "维基同片讨论页的供给与打分（n<30 只记观察）。只读，不落盘语料。"),
        "A_data": {"douban_long": db_acc, "wiki": wiki_acc, "gmw_listing": gmw_list_acc,
                   "gmw_fetch": gmw_acc,
                   "notice_kept_len_ge_%d" % M.NOTICE_MIN_LEN: len(notice_rows)},
        "B_controls": controls,
        "C_transfer": transfer,
        "transfer_error": transfer_err,
        "D_talk_supply": talk_acc,
        "E_talk_diagnostic": talk_diag,
        "readout": ro,
        "does_not_change": ("不改中文 A/B/C 决策、不改 §7 门禁、不改 claim_gate、不动 genre_v9_zh 与暂存、"
                            "不落盘语料、不落盘 ckpt、不接入 detect()"),
        "caveats": [
            "**只读**：四批文本（长评/维基/光明网/公文）与讨论页只在内存里；报告只留计数/分位/分数，不留正文",
            "**正类只有单一来源（81 条豆瓣长评，47 部片）** → 本轮只能测「负类侧跨来源迁移」，"
            "正类侧的跨来源泛化无从测（要另一来源的口语体长文）",
            "迁移矩阵的拟合**不重训、不调参**：同一 char(2,5) TF-IDF + LR(C=10,balanced)，"
            "只是把负类来源换掉 → 与 §1.40 的控制组可直接比",
            "迁移对的 `test_neg.share_ge_0.5` 是用 0.5 硬阈的口径，没有重新校准阈值；"
            "它不是「误报率」，只是「未见来源被当成口语的比例」",
            "**即使迁移后 AUC 仍高，也不得宣称学到语域**：三个负类来源全是书面体裁（百科/报刊/公文），"
            "正类本身半书面 —— 这轮只回答「头是不是只记住了拟合时那个来源的排版」",
            "**反之若迁移塌了/未见来源被判成口语**，说明之前的高 AUC 是边界相对的"
            "（「与训练里那批书面像不像」而不是「书面 vs 口语」），更要收回语域暗示",
            "维基讨论页供给：剥模板/注释/引用/链接后的干净行文长度记在 D_talk_supply；"
            "不足 30 条 → `n_ok_for_claim=false`，只记观察，且讨论页混着 DYK/GA 评选投票（半结构化）",
            "讨论页打分是「正 vs 维基条目」拟合的头在**未见页面类型**上的输出，"
            "讨论页里仍有签名/时间戳/投票记号等条目里没有的训练外痕迹 → 只能当线索",
            "长度规则 best_cutoff_length_rule 的截断在同一批样本上挑 → in-sample 上限，不是模型成绩",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("pos=%d | wiki=%d gmw=%d notice=%d"
          % (len(pos_b), len(wiki_b), len(gmw_b), len(notice_b)))
    print("controls: H12b=%.4f H14b=%.4f H16=%.4f H15b=%.4f H15c=%.4f"
          % (ctrl("H12b_control_long_vs_wiki_layout") or -1,
             ctrl("H14b_control_long_vs_gmw_layout") or -1,
             ctrl("H16_control_long_vs_notice") or -1,
             ctrl("H15b_seen_wiki_plus_notice") or -1,
             ctrl("H15c_seen_gmw_plus_notice") or -1))
    for k, v in transfer.items():
        print("%-34s auc=%.4f min=%.4f len_auc=%.4f unseen p>=0.5 %.3f mean %.3f"
              % (k, v["transfer_auc_mean"], v["transfer_auc_min"],
                 v["length_only_auc_seed0"], v["test_neg"]["share_ge_0.5"],
                 v["test_neg"]["mean"]))
    print("talk supply:", json.dumps(talk_acc, ensure_ascii=False))
    if talk_diag:
        print("talk diag:", json.dumps({k: v for k, v in talk_diag.items()},
                                       ensure_ascii=False))
    print("readout:", json.dumps({k: v for k, v in ro.items() if k != "transfer"},
                                 ensure_ascii=False))
    print("wrote %s (%.1fs)" % (os.path.abspath(args.out), res["elapsed_s"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
