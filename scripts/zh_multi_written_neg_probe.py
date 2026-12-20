# -*- coding: utf-8 -*-
"""多来源「同题材长书面负类」供给 + 口语/书面轴的多来源对照（只读，回检#34 / §1.40）

背景（§1.39 D/E，回检#33）：
- 维基排版归一后 AUC 0.9965→0.9878（−0.0087）、artifact grams 从 neg_top 清零，**没塌**。
- 但新 neg_top 变成「最佳/上映/执导/本片」= **百科条目体** → 头读的是「这是维基条目」，
  不是「书面 vs 口语」。§1.39 E 的下一步就一句：
  **要真证明「书面 vs 口语」需要多来源的书面负类** —— 同题材（电影）、长度与长评重叠
  （2000 字量级）、**≥2 个来源类型**（报刊影评 / 论文摘要 / 公文通知）。
  维基加多少条都解决不了「来源=百科体、语域=百科体」分不开。

本轮做两件事：
  A. **供给**：找「同题材（电影）+ 长 + 非维基」的书面来源。本轮找到光明网「光明观影团」节点
     （wenyi.gmw.cn/node_122725.htm，6 页共 362 篇影评，2019-07 → 2024-08），逐篇抽正文、
     剥掉分享控件/作者行/作者简介尾段，再按长度/汉字/电影核心词/去重判据收。
     另把盘上已暂存的 163 条公文通知（`zh_gap_candidates/notice_formal.jsonl`，跨题材）作第三来源类型。
  B. **头对照**：同一口径（char(2,5) TF-IDF + LR(C=10, balanced)、分组 5 折 OOF、种子 0/1/2）
     跑 H14（长评 vs 光明网）/ H14b（+排版归一）/ H15（长评 vs 维基+光明网 双来源）/
     H16（长评 vs 公文通知）/ H17（长评 vs 三来源），外加 H1 / H9c / H12b 三个**控制组**必须逐位复现。
     若 H15/H17 仍高，说明「跨来源也分得开」；若掉下来，说明此前的 AUC 有来源成分。
     无论哪种，只要负类仍集中在少数来源/语域，就**不得宣称学到语域**（把结论写在 caveats 里）。

只读纪律：不改 genre_v9_zh / 暂存 / 规则 / claim_gate / detect()；不落盘语料（报告只留计数/分位/特征表）。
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

import zh_long_colloquial_probe as L  # noqa: E402
import zh_topic_written_neg_probe as T  # noqa: E402
import zh_topic_written_neg_supply as S  # noqa: E402
import zh_wiki_layout_norm_probe as W  # noqa: E402

ROOT = L.ROOT
V9 = L.V9
STAGE = L.STAGE
OUT = os.path.join(ROOT, "docs", "zh_multi_written_neg_probe.json")
SUPPLY = os.path.join(ROOT, "docs", "zh_topic_written_neg_supply.json")

# ---------------- 光明网「光明观影团」节点（同题材长书面的第二个来源类型 = 报刊影评） ----------------
GMW_NODE = "https://wenyi.gmw.cn/node_122725.htm"
GMW_PAGE_FMT = "https://wenyi.gmw.cn/node_122725_%d.htm"
GMW_MAX_PAGES = 6                      # 实测 1..6 有货（80/80/80/80/42/38，共 362 唯一），7 起 404
GMW_LEN_MIN = 500
GMW_LEN_MAX = 8000
GMW_CJK_MIN = 200
# 「光明观影团」是一个**影评+剧评混编**的栏目（实测 20 篇里 12 篇是《庆余年2》《玫瑰的故事》
# 这类剧集评论，正文一个电影词都没有）→ 要「同题材（电影）」必须自己筛。
# 用**电影专有词**（排除泛用的「观影」「影评」），≥2 个才算影评。
GMW_FILM_STRICT = ("电影", "影片", "影院", "票房", "院线", "上映", "排片", "银幕")
GMW_FILM_MIN = 2
ART_RE = re.compile(r"https?://[a-z0-9.]*gmw\.cn/(\d{4}-\d{2}/\d{2})/content_(\d+)\.htm")
SHARE_MARKS = ("点击右上角", "点击浏览器下方", "请使用浏览器分享功能", "分享到", "朋友圈",
               "微信好友", "Safari浏览器")
GMW_STOP_RE = re.compile(r"^(（?\s*作者.*?[）)]?$|责任编辑|责编[:：]|编辑[:：]|来源[:：])")
GMW_ARTIFACT_MARKS = ("点击右上角", "点击浏览器下方", "请使用浏览器分享功能", "责任编辑",
                      "作者：", "理响中国", "微信好友")

# ---------------- 公文通知（第三来源类型，跨题材） ----------------
NOTICE_MIN_LEN = 800                   # 只要长稿（与长评 2000 字量级有重叠）
NOTICE_ARTIFACT_MARKS = ("Copyright", "ICP备", "版权所有", "京ICP")


# ------------------------------------------------------------------ 光明网抽取
def gmw_list_ids(sess, pages=GMW_MAX_PAGES, sleep=0.2):
    """节点页 → [(doc_id, date, url)]，逐页记账（重复 id 只留首次）。"""
    acc = {"pages": [], "requests": 0}
    seen, rows = set(), []
    for n in range(1, pages + 1):
        url = GMW_NODE if n == 1 else GMW_PAGE_FMT % n
        acc["requests"] += 1
        try:
            r = sess.get(url, timeout=15)
        except Exception as e:  # noqa: BLE001
            acc["pages"].append({"page": n, "status": "err:%s" % str(e)[:40],
                                 "ids": 0, "new": 0})
            break
        txt = r.content.decode("utf-8", "ignore")
        hits = ART_RE.findall(txt)
        new = 0
        for date, doc_id in hits:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rows.append({"doc_id": doc_id, "date": date,
                         "url": "https://wenyi.gmw.cn/%s/content_%s.htm" % (date, doc_id)})
            new += 1
        acc["pages"].append({"page": n, "status": r.status_code, "ids": len(hits), "new": new})
        time.sleep(sleep)
    acc["unique_ids"] = len(rows)
    return rows, acc


def gmw_article(html):
    """从光明网文章页抽正文。

    结构（2026-12-21 实测）：
      p0-p4 分享控件文案（`点击右上角微信好友` / `朋友圈` / `点击浏览器下方“”分享…` /
           `请使用浏览器分享功能进行分享`）
      p6    `作者：马恩扉页`
      p7…   正文段落（长、带句号）
      p14   `（作者马恩扉页系西南大学美学博士研究生）`
      p15+  相关推荐标题（含「理响中国」栏目名 —— 必须截掉，否则成为来源排版特征）
    做法：先按 `作者：` 行切头（没有该行时按分享文案切），再在「（作者…）/责任编辑/责编/来源」
    行切尾，正文只留 len>=40 且带 `。` 的段落（影评正文每段都带句号；图注/相关标题不带）。
    切头切尾都在**换行还在时**做（同 §1.39 的 stage-order 坑）。
    """
    ps = re.findall(r"<p[^>]*>(.*?)</p>", html, re.S)
    paras = []
    for p in ps:
        t = re.sub(r"<[^>]+>", "", p)
        paras.append(T.clean_text(t).strip())

    start = 0
    for i, t in enumerate(paras):
        if t.startswith("作者：") or t.startswith("作者:"):
            start = i + 1
            break
    else:
        while start < len(paras) and (not paras[start]
                                     or any(m in paras[start] for m in SHARE_MARKS)):
            start += 1

    body = []
    for t in paras[start:]:
        if GMW_STOP_RE.match(t):
            break
        if len(t) < 40 or "。" not in t:
            continue
        body.append(t)

    drop_head = sum(1 for t in paras[:start] if t)
    return "\n".join(body), {"paras": len(paras), "head_paras_dropped": drop_head,
                             "body_paras": len(body)}


def gmw_collect(sess, items, sleep=0.15, cap=240):
    acc = {"urls": len(items), "requests": 0, "http_ok": 0, "http_err": 0,
           "rejected": {}, "accepted": 0}
    rows, rejected, seen_text = [], collections.Counter(), set()
    for it in items[:cap]:
        acc["requests"] += 1
        try:
            r = sess.get(it["url"], timeout=20)
            if r.status_code != 200:
                acc["http_err"] += 1
                rejected["http_%s" % r.status_code] += 1
                continue
            html = r.content.decode("utf-8", "ignore")
        except Exception:  # noqa: BLE001
            acc["http_err"] += 1
            rejected["exc"] += 1
            continue
        acc["http_ok"] += 1
        text, diag = gmw_article(html)
        n = len(text)
        if n < GMW_LEN_MIN:
            rejected["too_short"] += 1
            continue
        if n > GMW_LEN_MAX:
            rejected["too_long"] += 1
            continue
        if L.cjk_n(text) < GMW_CJK_MIN:
            rejected["too_few_cjk"] += 1
            continue
        if sum(1 for w in GMW_FILM_STRICT if w in text) < GMW_FILM_MIN:
            rejected["not_film_topic"] += 1
            continue
        key = L.norm_ws(text)
        if key in seen_text:
            rejected["dup"] += 1
            continue
        seen_text.add(key)
        rows.append({"text": text, "len": n, "doc_id": it["doc_id"], "date": it["date"],
                     "source": "gmw_film", "gkey": "gmw:film:%s" % it["doc_id"],
                     "body_paras": diag["body_paras"], "head_paras_dropped":
                         diag["head_paras_dropped"]})
        time.sleep(sleep)
    acc["rejected"] = dict(rejected)
    acc["accepted"] = len(rows)
    acc["pass_rate"] = round(len(rows) / max(1, acc["requests"]), 4)
    return rows, acc


def share_with(rows, marks):
    if not rows:
        return 0.0
    return round(sum(1 for r in rows if any(m in r["text"] for m in marks)) / len(rows), 4)


def source_p_stats(pos_rows, neg_rows, seed=0):
    """合并头里按来源看 OOF 概率（p = 口语轴正类概率）。

    负类应得低分；若某一来源的负类 p 明显偏高 → 该来源被当成「口语」判错，
    说明头是靠来源排版而不是语域在分。
    """
    xs = [r["text"] for r in pos_rows] + [r["text"] for r in neg_rows]
    ys = [1] * len(pos_rows) + [0] * len(neg_rows)
    groups = [r["gkey"] for r in pos_rows] + [r["gkey"] for r in neg_rows]
    oof = L.oof_predict(xs, ys, groups, seed)
    out = {"pos_long": _pstat(oof[:len(pos_rows)])}
    by = collections.defaultdict(list)
    for i, r in enumerate(neg_rows):
        by[r.get("source", "?")].append(oof[len(pos_rows) + i])
    for k in sorted(by):
        out[k] = _pstat(np.array(by[k]))
    return out


def _pstat(p):
    p = np.asarray(p, dtype=float)
    return {"n": int(p.size), "mean": round(float(p.mean()), 4),
            "p90": round(float(np.percentile(p, 90)), 4),
            "max": round(float(p.max()), 4),
            "share_ge_0.5": round(float((p >= 0.5).mean()), 4)}


def main():
    ap = argparse.ArgumentParser(
        description="多来源同题材长书面负类供给 + 口语/书面轴的多来源对照（只读）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--sleep", type=float, default=L.DETAIL_SLEEP)
    ap.add_argument("--gmw-sleep", type=float, default=0.15)
    ap.add_argument("--gmw-cap", type=int, default=240)
    ap.add_argument("--wiki-sleep", type=float, default=0.15)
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

    pos_short = L.load_jsonl(os.path.join(STAGE, "douban_short.jsonl"))
    v9 = []
    for name in ("train", "val", "test"):
        v9 += L.load_jsonl(os.path.join(V9, name + ".jsonl"))
    v9_human = [r for r in v9 if r["is_ai"] == 0]
    neg = [r for r in v9_human if r["top"] != "colloquial"]          # 书面 553（H1 的负类）

    # 正类：按 §1.38 冻结的 review_ids 复取（不重跑列表页 → 不受豆瓣滚动影响）
    sess_d = requests.Session()
    sess_d.headers.update({"User-Agent": L.UA, "Referer": L.REFERER})
    long_rows, db_acc = W.fetch_reviews_by_ids(sess_d, rids, args.sleep)
    subjects = sorted({(r["subject_id"], r["subject_title"]) for r in long_rows
                       if r["subject_title"]})

    # 负类 1：维基（百科条目体，§1.38 判据 + §1.39 抬头截尾）
    sess_w = requests.Session()
    sess_w.headers.update({"User-Agent": T.UA_WIKI})
    if args.smoke:
        wiki_rows, wiki_acc = [], {"skipped": True, "accepted": 0}
    else:
        wiki_rows, wiki_acc = W.fetch_wiki_both(sess_w, subjects, args.wiki_sleep)

    # 负类 2：光明网观影团（报刊影评，本轮新增的同题材第二来源类型）
    sess_g = requests.Session()
    sess_g.headers.update({"User-Agent": T.UA_DESKTOP})
    gmw_items, gmw_list_acc = gmw_list_ids(sess_g)
    gmw_rows, gmw_acc = gmw_collect(sess_g, gmw_items, args.gmw_sleep, args.gmw_cap)

    # 负类 3：盘上暂存的公文通知（第三来源类型，跨题材）
    notice_all = L.load_jsonl(os.path.join(STAGE, "notice_formal.jsonl"))
    notice_rows = [{"text": r["text"], "len": len(r["text"]), "source": "notice_gov",
                    "gkey": r.get("gkey") or ("notice:%s" % i)}
                   for i, r in enumerate(notice_all) if len(r["text"]) >= NOTICE_MIN_LEN]

    # ---------------- 文本版本（两侧同一流水线） ----------------
    long_c = T.clean_rows(long_rows)
    wiki_old_c = T.clean_rows(wiki_rows)
    gmw_c = T.clean_rows(gmw_rows)
    notice_c = T.clean_rows(notice_rows)

    pos_b = [dict(r, text=W.prep_text(r["text"])) for r in long_rows]          # 排版归一（H12b 口径）
    wiki_b = [dict(r, text=W.prep_text(r["text_cut"]), source="wiki_film")
              for r in wiki_rows]
    gmw_b = [dict(r, text=W.prep_text(r["text"])) for r in gmw_rows]
    notice_b = [dict(r, text=W.prep_text(r["text"])) for r in notice_rows]

    arms, arm_err, feat = {}, None, {}
    if args.smoke or not (long_rows and gmw_rows and wiki_rows):
        arm_err = "smoke run / missing rows → arms skipped"
    else:
        # 控制组：必须逐位复现 §1.35 / §1.38 / §1.39
        arms["H1_control_short_vs_written"] = L.eval_arm(
            "H1_control_short_vs_written", pos_short, neg)
        arms["H9c_control_long_vs_wiki_cleaned"] = L.eval_arm(
            "H9c_control_long_vs_wiki_cleaned", long_c, wiki_old_c)
        arms["H12b_control_long_vs_wiki_layout"] = L.eval_arm(
            "H12b_control_long_vs_wiki_layout", pos_b, wiki_b)
        # 本轮：报刊影评（同题材、同长度量级、不同来源类型）
        arms["H14_long_vs_gmw_cleaned"] = L.eval_arm(
            "H14_long_vs_gmw_cleaned", long_c, gmw_c)
        arms["H14b_long_vs_gmw_layout"] = L.eval_arm(
            "H14b_long_vs_gmw_layout", pos_b, gmw_b)
        # 双来源：维基(百科) + 光明网(报刊)
        arms["H15_long_vs_wiki_plus_gmw"] = L.eval_arm(
            "H15_long_vs_wiki_plus_gmw", pos_b, wiki_b + gmw_b)
        # 第三来源类型：公文通知（跨题材）
        arms["H16_long_vs_notice"] = L.eval_arm(
            "H16_long_vs_notice", pos_b, notice_b)
        arms["H17_long_vs_three_sources"] = L.eval_arm(
            "H17_long_vs_three_sources", pos_b, wiki_b + gmw_b + notice_b)
        feat["H14b_long_vs_gmw_layout"] = L.top_features(pos_b, gmw_b)
        feat["H15_long_vs_wiki_plus_gmw"] = L.top_features(pos_b, wiki_b + gmw_b)
        feat["H17_long_vs_three_sources"] = L.top_features(pos_b, wiki_b + gmw_b + notice_b)

    # ---------------- 诊断：光明网抽取干净了吗 ----------------
    gmw_diag = {
        "rows": len(gmw_rows),
        "share_ui_share_after": share_with(gmw_c, SHARE_MARKS),
        "artifact_share_after": share_with(gmw_c, GMW_ARTIFACT_MARKS),
        "artifact_share_after_layout": share_with(gmw_b, GMW_ARTIFACT_MARKS),
        "notice_artifact_share": share_with(notice_c, NOTICE_ARTIFACT_MARKS),
        "head_paras_dropped_median": (int(np.median([r["head_paras_dropped"] for r in gmw_rows]))
                                      if gmw_rows else None),
        "body_paras_median": (int(np.median([r["body_paras"] for r in gmw_rows]))
                              if gmw_rows else None),
        "dates": {"min": min((r["date"] for r in gmw_rows), default=None),
                  "max": max((r["date"] for r in gmw_rows), default=None)},
    }

    per_source = {}
    if arms and not args.smoke:
        per_source["H15_wiki_plus_gmw"] = source_p_stats(pos_b, wiki_b + gmw_b)
        per_source["H17_three_sources"] = source_p_stats(pos_b, wiki_b + gmw_b + notice_b)

    def g(arm, key, default=None):
        return arms.get(arm, {}).get(key, default)

    readout = {
        "long_pos_n": len(long_rows), "long_films": len({r["subject_id"] for r in long_rows}),
        "wiki_neg_n": len(wiki_rows), "gmw_neg_n": len(gmw_rows),
        "notice_neg_n": len(notice_rows),
        "gmw_listing_unique_ids": gmw_list_acc.get("unique_ids"),
        "gmw_fetched": gmw_acc.get("requests"),
        "neg_n_ge_30_gmw": len(gmw_rows) >= 30,
        "n_source_types": (int(bool(wiki_rows)) + int(bool(gmw_rows)) + int(bool(notice_rows))),
        "H1_reproduced": g("H1_control_short_vs_written", "mean_oof_auc") == 0.9916,
        "H9c_reproduced": g("H9c_control_long_vs_wiki_cleaned", "mean_oof_auc") == 0.9965,
        "H12b_reproduced": g("H12b_control_long_vs_wiki_layout", "mean_oof_auc") == 0.9878,
        "H12b_prev_auc": 0.9878,
        "H14_auc": g("H14_long_vs_gmw_cleaned", "mean_oof_auc"),
        "H14_length_auc": g("H14_long_vs_gmw_cleaned", "length_only_auc_seed0"),
        "H14b_auc": g("H14b_long_vs_gmw_layout", "mean_oof_auc"),
        "H14b_length_auc": g("H14b_long_vs_gmw_layout", "length_only_auc_seed0"),
        "H15_auc": g("H15_long_vs_wiki_plus_gmw", "mean_oof_auc"),
        "H15_length_auc": g("H15_long_vs_wiki_plus_gmw", "length_only_auc_seed0"),
        "H16_auc": g("H16_long_vs_notice", "mean_oof_auc"),
        "H16_length_auc": g("H16_long_vs_notice", "length_only_auc_seed0"),
        "H17_auc": g("H17_long_vs_three_sources", "mean_oof_auc"),
        "H17_length_auc": g("H17_long_vs_three_sources", "length_only_auc_seed0"),
        "H15_gmw_only_auc": g("H14b_long_vs_gmw_layout", "mean_oof_auc"),
    }

    res = {
        "generated_from": "scripts/zh_multi_written_neg_probe.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "read_only": True,
        "collected_corpus": False,
        "data": {"genre_v9_zh": V9, "staging": STAGE,
                 "supply_report": "docs/zh_topic_written_neg_supply.json",
                 "prev_report": "docs/zh_wiki_layout_norm_probe.json"},
        "purpose": ("§1.39 E 的下一步：多来源「同题材长书面负类」——找非维基的书面来源（本轮：光明网"
                    "「光明观影团」362 篇影评清单 / 抽 240 篇；盘上 163 条公文通知作第三来源类型），"
                    "再跑口语/书面轴的多来源对照（H14/H14b/H15/H16/H17），看 AUC 掉不掉、"
                    "换来源后头是否还分得开。只读，不落盘语料。"),
        "A_supply": {
            "review_ids_frozen": len(rids), "douban_long": db_acc,
            "wiki": wiki_acc,
            "gmw_listing": gmw_list_acc, "gmw_fetch": gmw_acc,
            "notice": {"available": len(notice_all), "kept_len_ge_%d" % NOTICE_MIN_LEN:
                       len(notice_rows),
                       "len": T.len_bucket(notice_rows) if notice_rows else {}},
            "shared_films": len({r["subject_id"] for r in long_rows}
                                & {r["subject_id"] for r in wiki_rows}) if wiki_rows else None,
        },
        "B_len": {"long": T.len_bucket(long_rows), "wiki": T.len_bucket(wiki_rows),
                  "gmw": T.len_bucket(gmw_rows), "notice": T.len_bucket(notice_rows)},
        "C_arms": arms,
        "arms_error": arm_err,
        "D_feature_diagnostic": feat,
        "E_clean": gmw_diag,
        "F_source_breakdown": per_source,
        "readout": readout,
        "does_not_change": ("不改中文 A/B/C 决策、不改 §7 门禁、不改 claim_gate、不动 genre_v9_zh 与暂存、"
                            "不落盘语料、不落盘 ckpt、不接入 detect()"),
        "caveats": [
            "**本报告不落盘任何语料**：四批文本（长评/维基/光明网/通知）只在内存里用于统计与 OOF；"
            "报告只留计数/分位/特征表",
            "**正类仍是同一批 81 条豆瓣长评（46 部片，按 §1.38 冻结 review_ids 复取）** → 与 §1.36–§1.39 可比；"
            "负类换/加了来源，AUC 只能与**同口径控制组**（H9c 0.9965 / H12b 0.9878）比",
            "**光明网「光明观影团」是同一题材（电影）的报刊评论体**：与维基（百科条目体）互为不同来源类型，"
            "长度中位与长评同量级 → 这才是 §1.39 E 要的第 2 个来源类型；但它**仍是书面**，"
            "「报刊评论 vs 文献条目」的差别是**体裁**差别，不等于证明了「语域」",
            "**即使多来源 AUC 仍高也不能宣称学到语域**：负类三个来源全是「书面」的某一类体裁"
            "（百科 / 报刊评论 / 公文），AUC 高只说明这些体裁都和长评不同；真正的语域证明需要"
            "**同体裁内的口语 vs 书面对照**（同一来源里两种语域），当前语料做不到",
            "公文通知（163 条暂存，跨题材 教育/税务）只是第三来源类型，题材不同 → H16/H17 里的"
            "任何提升/下降都混着题材因子，不能当「语域」证据",
            "负类样本量：光明网走 §7 同一把尺子（≥30）；维基 39；通知按 ≥%d 字截取 %d 条"
            % (NOTICE_MIN_LEN, len(notice_rows)),
            "长度规则 best_cutoff_length_rule 的截断在同一批样本上挑 → in-sample 上限，不是模型成绩",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("long=%d (films %d) | wiki=%d | gmw=%d (listing %s, fetched %s) | notice=%d"
          % (len(long_rows), readout["long_films"], len(wiki_rows), len(gmw_rows),
             gmw_list_acc.get("unique_ids"), gmw_acc.get("requests"), len(notice_rows)))
    print("gmw clean: share_ui=%.3f artifact=%.3f (layout %.3f) dates %s..%s"
          % (gmw_diag["share_ui_share_after"], gmw_diag["artifact_share_after"],
             gmw_diag["artifact_share_after_layout"], gmw_diag["dates"]["min"],
             gmw_diag["dates"]["max"]))
    for k in ("H1_control_short_vs_written", "H9c_control_long_vs_wiki_cleaned",
              "H12b_control_long_vs_wiki_layout", "H14_long_vs_gmw_cleaned",
              "H14b_long_vs_gmw_layout", "H15_long_vs_wiki_plus_gmw",
              "H16_long_vs_notice", "H17_long_vs_three_sources"):
        if k in arms:
            a = arms[k]
            print("%-38s pos=%3d neg=%3d auc=%.4f len_auc=%.4f"
                  % (k, a["pos_n"], a["neg_n"], a["mean_oof_auc"], a["length_only_auc_seed0"]))
    for k in ("H14b_long_vs_gmw_layout", "H17_long_vs_three_sources"):
        if feat.get(k):
            print(k, "neg_top:", [x["g"] for x in feat[k]["neg_top"]][:10])
            print(k, "pos_top:", [x["g"] for x in feat[k]["pos_top"]][:10])
    if per_source.get("H17_three_sources"):
        print("per-source p:", json.dumps(per_source["H17_three_sources"], ensure_ascii=False))
    print("wrote %s (%.1fs)" % (os.path.abspath(args.out), res["elapsed_s"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
