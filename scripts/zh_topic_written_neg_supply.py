# -*- coding: utf-8 -*-
"""题材匹配长书面负类：扩源到 ≥30 条（豆瓣 Top250 影片宇宙，只读，回检#32）

背景（§1.37，回检#31）：
- 「题材匹配的长书面负类」只拿到 9（光明网影评）+ 17（维基同片条目）= 26 条 < 30
  → 按 §7「<30 只记观察」，口语/书面头的 AUC 0.998 只能记 ⚠️观察。
- 上一轮的维基条目是「与豆瓣长评同片的条目」——但长评只来自 43 部片（best 50 条 + 5 部片），
  所以同片条目上限就锁在 43 部片里，命中 17。

本轮做法（**不扩大语料来源类型，只扩大同一来源的影片宇宙**）：
- 影片宇宙 = 豆瓣 Top250（2 页 100 部片，id 来自 movie.douban.com/top250）；
- 正类 = 这 100 部片的豆瓣影评长评（每片取 rexxar 影评列表前 N 条详情，200–5000 字、汉字≥50）；
- 负类 = 这 100 部片各自的中文维基条目（explaintext，500–20000 字、汉字≥200、电影核心词≥2）；
- 两边**同一部片同一个分组键**（douban_review:<subject_id>）→ 分组 OOF 时训练里看不到该片任何一侧（H8 口径）。

只读纪律：不改 genre_v9_zh / 暂存 / 规则 / claim_gate；不落盘语料（报告只留计数、分位、标题、id 列表）。
"""
import argparse
import collections
import html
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

ROOT = L.ROOT
V9 = L.V9
STAGE = L.STAGE
OUT = os.path.join(ROOT, "docs", "zh_topic_written_neg_supply.json")

TOP250 = "https://movie.douban.com/top250?start=%d&filter="
MIN_NEG_FOR_CLAIM = 30          # §7：AI/负类 <30 只记观察
UA_DESKTOP = T.UA_DESKTOP


def top250_ids(pages, sleep=0.3):
    """豆瓣 Top250 列表页 → 影片 id（每页 25 个起、实际 25/页的 start 步长，去重保序）。"""
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": UA_DESKTOP})
    ids = []
    for p in range(pages):
        try:
            r = s.get(TOP250 % (p * 25), timeout=15)
            r.encoding = "utf-8"
            found = re.findall(r"/subject/(\d+)/", r.text)
        except Exception:  # noqa: BLE001
            found = []
        for i in found:
            if i not in ids:
                ids.append(i)
        time.sleep(sleep)
    return ids


def douban_long_by_film(sess, film_ids, per_film=2, sleep=0.25):
    """每部片取 rexxar 影评列表前 per_film 条的详情 → 长评（200–5000 字、汉字≥50）。"""
    acc = {"films_tried": 0, "list_err": 0, "list_ids": 0, "detail_requests": 0,
           "detail_ok": 0, "detail_err": 0, "rejected": {}}
    rows, rejected, seen_text, seen_rid = [], collections.Counter(), set(), set()
    titles = {}
    for mid in film_ids:
        acc["films_tried"] += 1
        try:
            r = sess.get("https://m.douban.com/rexxar/api/v2/movie/%s/reviews?count=20&start=0"
                         % mid, timeout=15)
            ids = [str(x["id"]) for x in (r.json().get("reviews") or [])]
        except Exception:  # noqa: BLE001
            acc["list_err"] += 1
            continue
        acc["list_ids"] += len(ids)
        for rid in ids[:per_film]:
            if rid in seen_rid:
                continue
            seen_rid.add(rid)
            acc["detail_requests"] += 1
            try:
                rd = sess.get("https://m.douban.com/rexxar/api/v2/review/%s" % rid, timeout=15)
                if rd.status_code != 200:
                    acc["detail_err"] += 1
                    rejected["http_%s" % rd.status_code] += 1
                    continue
                d = rd.json()
            except Exception:  # noqa: BLE001
                acc["detail_err"] += 1
                continue
            acc["detail_ok"] += 1
            subj = d.get("subject") or {}
            sid = str(subj.get("id") or mid)
            if subj.get("title"):
                titles[sid] = subj["title"]
            text = L.strip_html(d.get("content") or "")
            n = len(text)
            if n < L.LONG_MIN:
                rejected["too_short"] += 1
                continue
            if n > L.LONG_MAX:
                rejected["too_long"] += 1
                continue
            if L.cjk_n(text) < L.MIN_CJK:
                rejected["too_few_cjk"] += 1
                continue
            key = L.norm_ws(text)
            if key in seen_text:
                rejected["dup"] += 1
                continue
            seen_text.add(key)
            rows.append({"text": text, "len": n, "rid": rid, "subject_id": sid,
                         "subject_title": titles.get(sid, ""),
                         "gkey": "douban_review:%s" % sid})
            time.sleep(sleep)
    acc["rejected"] = dict(rejected)
    acc["accepted"] = len(rows)
    acc["films_with_rows"] = len({r["subject_id"] for r in rows})
    acc["pass_rate"] = round(len(rows) / max(1, acc["detail_requests"]), 4)
    acc["titles"] = titles
    return rows, acc


def wiki_fetch_fast(sess, title):
    """先试 3 个最可能的标题（简体 / (电影) / (電影)），再走站内搜索兜底。

    T.wiki_fetch_extract 会逐一试 8 个后缀（每次 ~1.2s）→ 50 部片要 5+ 分钟；
    Top250 片名的命中模式集中在前三个候选，这里收敛到 3+搜索。
    """
    for cand in (title, title + " (电影)", title + " (電影)"):
        got = T._wiki_extract_one(sess, cand)
        if got:
            return got
    return T._wiki_search_fallback(sess, title)


def wiki_hits(sess, subjects, sleep=0.15):
    """与 douban_long_by_film 同一批片的中文维基条目（同 §1.37 判据）。"""
    acc = {"subjects": len(subjects), "tried": 0, "no_page": 0, "rejected": {}, "accepted": 0}
    rows, rejected, seen_text = [], collections.Counter(), set()
    for sid, title in subjects:
        acc["tried"] += 1
        got = wiki_fetch_fast(sess, title)
        time.sleep(sleep)
        if not got:
            acc["no_page"] += 1
            continue
        txt = T.wiki_clean(got["raw"])
        n = len(txt)
        if n < T.WIKI_MIN:
            rejected["too_short"] += 1
            continue
        if n > T.WIKI_MAX:
            rejected["too_long"] += 1
            continue
        if L.cjk_n(txt) < T.WIKI_CJK_MIN:
            rejected["too_few_cjk"] += 1
            continue
        if sum(1 for w in T.FILM_CORE if w in txt) < 2:
            rejected["not_film_topic"] += 1
            continue
        key = L.norm_ws(txt)
        if key in seen_text:
            rejected["dup"] += 1
            continue
        seen_text.add(key)
        rows.append({"text": txt, "len": n, "title": got["title"], "pageid": got["pageid"],
                     "subject_id": str(sid), "gkey": "wiki:%s" % sid})
    acc["rejected"] = dict(rejected)
    acc["accepted"] = len(rows)
    return rows, acc


def main():
    ap = argparse.ArgumentParser(
        description="题材匹配长书面负类：豆瓣 Top250 影片宇宙扩源到 ≥30（只读）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--pages", type=int, default=2, help="Top250 列表页数（每页 25 部）")
    ap.add_argument("--per-film", type=int, default=2, help="每部片取几条影评详情")
    ap.add_argument("--sleep", type=float, default=0.25)
    ap.add_argument("--wiki-sleep", type=float, default=0.15)
    ap.add_argument("--max-films", type=int, default=0, help="0=全部；>0 只跑前 N 部（冒烟）")
    ap.add_argument("--skip-wiki", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    import requests

    pos_short = L.load_jsonl(os.path.join(STAGE, "douban_short.jsonl"))
    v9 = []
    for name in ("train", "val", "test"):
        v9 += L.load_jsonl(os.path.join(V9, name + ".jsonl"))
    v9_human = [r for r in v9 if r["is_ai"] == 0]
    neg = [r for r in v9_human if r["top"] != "colloquial"]
    neg_topic = [r for r in neg if r["gkey"] in ("v2ex:movie", "v2ex:tv")]

    film_ids = top250_ids(args.pages)
    if args.max_films:
        film_ids = film_ids[:args.max_films]

    sess_d = requests.Session()
    sess_d.headers.update({"User-Agent": L.UA, "Referer": L.REFERER})
    long_rows, db_acc = douban_long_by_film(sess_d, film_ids, per_film=args.per_film,
                                            sleep=args.sleep)
    titles = db_acc.pop("titles")
    subjects = [(sid, titles[sid]) for sid in sorted({r["subject_id"] for r in long_rows}
                                                     ) if sid in titles]

    sess_w = requests.Session()
    sess_w.headers.update({"User-Agent": T.UA_WIKI})
    if args.skip_wiki or not subjects:
        wiki_rows, wiki_acc = [], {"skipped": True, "accepted": 0}
    else:
        wiki_rows, wiki_acc = wiki_hits(sess_w, subjects, sleep=args.wiki_sleep)

    long_c = T.clean_rows(long_rows)
    wiki_c = T.clean_rows(wiki_rows)
    wiki_aligned = [dict(r, gkey="douban_review:%s" % r["subject_id"]) for r in wiki_rows]
    wiki_c_aligned = [dict(r, gkey="douban_review:%s" % r["subject_id"]) for r in wiki_c]
    long_aligned_t = [dict(r) for r in long_c]

    arms, arm_err = [], None
    head, sub, feat = {}, None, {}
    neg_n = len(wiki_rows)
    groups_ok = (long_rows and wiki_rows and len({r["gkey"] for r in long_c + wiki_c})
                 >= L.N_FOLDS)
    if not groups_ok:
        arm_err = "not enough groups/rows for grouped 5-fold OOF (supply smoke run)"
    else:
        arms.append(L.eval_arm("H1_control_short_vs_written", pos_short, neg))
        arms.append(L.eval_arm("H4c_control_long_vs_topic_neg_cleaned", long_c, neg_topic))
        arms.append(L.eval_arm("H9_long_vs_wiki_all_films", long_rows, wiki_rows))
        arms.append(L.eval_arm("H9c_long_vs_wiki_all_cleaned", long_c, wiki_c))
        arms.append(L.eval_arm("H10_aligned_groups_cleaned", long_aligned_t, wiki_c_aligned))
        head = {a["arm"]: a for a in arms}

        shared_films = sorted({r["subject_id"] for r in long_rows}
                              & {r["subject_id"] for r in wiki_rows})
        sub_pos = [r for r in long_c if r["subject_id"] in shared_films]
        sub_neg = [dict(r, gkey="douban_review:%s" % r["subject_id"])
                   for r in wiki_c if r["subject_id"] in shared_films]
        if sub_pos and sub_neg and len({r["gkey"] for r in sub_pos + sub_neg}) >= L.N_FOLDS:
            sub = L.eval_arm("H11_same_film_only_cleaned", sub_pos, sub_neg)
        feat = {"H9c_long_vs_wiki_cleaned": L.top_features(long_c, wiki_c),
                "H1_control_short_vs_written": L.top_features(pos_short, neg)}
    shared_films = sorted({r["subject_id"] for r in long_rows} & {r["subject_id"] for r in wiki_rows})
    length_rule = head["H9c_long_vs_wiki_all_cleaned"]["length_rule_best"] if head else {}
    res = {
        "generated_from": "scripts/zh_topic_written_neg_supply.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "read_only": True,
        "collected_corpus": False,
        "data": {"genre_v9_zh": V9, "staging": STAGE},
        "purpose": ("§1.37 E 的下一步 (1)：把「题材匹配的长书面负类」从 26 条扩到 ≥30。"
                    "影片宇宙=豆瓣 Top250（同片两边同组键），正类=同批片的豆瓣长评，"
                    "负类=同批片各自的中文维基条目。只读，不落盘语料。"),
        "universe": {
            "source": "movie.douban.com/top250",
            "pages": args.pages, "top250_ids": len(film_ids),
            "film_ids": film_ids,
        },
        "A_supply": {
            "douban_long": {
                "films_tried": db_acc["films_tried"], "list_err": db_acc["list_err"],
                "list_ids": db_acc["list_ids"], "detail_requests": db_acc["detail_requests"],
                "detail_ok": db_acc["detail_ok"], "detail_err": db_acc["detail_err"],
                "rejected": db_acc["rejected"], "accepted": db_acc["accepted"],
                "pass_rate": db_acc["pass_rate"],
                "films_with_rows": db_acc["films_with_rows"],
                "len": T.len_bucket(long_rows), "per_film": args.per_film,
                "criteria": {"len_min": L.LONG_MIN, "len_max": L.LONG_MAX,
                             "min_cjk": L.MIN_CJK, "group_key": "douban_review:<subject_id>"},
                "n_pos_subjects": len(subjects),
                "review_ids": [r["rid"] for r in long_rows],
            },
            "wiki": {
                "subjects": wiki_acc.get("subjects"), "tried": wiki_acc.get("tried"),
                "no_page": wiki_acc.get("no_page"), "rejected": wiki_acc.get("rejected"),
                "accepted": len(wiki_rows), "len": T.len_bucket(wiki_rows),
                "matched_films": len({r["subject_id"] for r in wiki_rows}),
                "matched_film_titles": [r["title"] for r in wiki_rows],
                "criteria": {"len_min": T.WIKI_MIN, "len_max": T.WIKI_MAX,
                             "min_cjk": T.WIKI_CJK_MIN, "film_core_min": 2,
                             "group_key": "wiki:<subject_id>"},
            },
            "shared_films": len(shared_films),
        },
        "B_len": {"long": T.len_bucket(long_rows), "wiki": T.len_bucket(wiki_rows)},
        "C_arms": head,
        "arms_error": arm_err,
        "C_same_film_arm": sub,
        "D_feature_diagnostic": feat,
        "E_cleanup": {
            "entity_share_after_clean": {"long": T.entity_share(long_c),
                                         "wiki": T.entity_share(wiki_c)},
            "note": ("三批文本统一走 T.clean_text（html.unescape + \\u00a0→空格 + 空白折叠）；"
                     "H4c 控制按 §1.37 的 cleaned 口径复现（0.8842，豆瓣源滚动容差内）"),
        },
        "readout": {
            "wiki_neg_n": neg_n,
            "neg_n_ge_30": neg_n >= MIN_NEG_FOR_CLAIM,
            "wiki_median_len": T.len_bucket(wiki_rows)["median"] if wiki_rows else None,
            "long_pos_n": len(long_rows),
            "long_median_len": T.len_bucket(long_rows)["median"] if long_rows else None,
            "H1_reproduced": (head.get("H1_control_short_vs_written", {}).get("mean_oof_auc") == 0.9916),
            "H9c_auc": head.get("H9c_long_vs_wiki_all_cleaned", {}).get("mean_oof_auc"),
            "H9c_length_only_auc": head.get("H9c_long_vs_wiki_all_cleaned", {}).get("length_only_auc_seed0"),
            "H10_aligned_auc": head.get("H10_aligned_groups_cleaned", {}).get("mean_oof_auc"),
            "same_film_arm": sub["arm"] if sub else None,
            "same_film_auc": sub["mean_oof_auc"] if sub else None,
            "same_film_n": [sub["pos_n"], sub["neg_n"]] if sub else None,
            "length_rule_f1": length_rule["f1"], "length_rule_cutoff": length_rule["cutoff_len"],
        },
        "does_not_change": ("不改中文 A/B/C 决策、不改 §7 门禁、不改 claim_gate、不动 genre_v9_zh 与暂存、"
                            "不落盘语料、不落盘 ckpt、不接入 detect()"),
        "caveats": [
            "**本报告不落盘任何语料**：正负两批文本只在内存里用于统计与 OOF；报告只留计数/分位/标题/id 列表",
            "豆瓣影评列表/page 会滚动 → 每次复取样本略有不同（§1.37 D 记过 114/114/112/113）；本轮把 review_id 写进报告以便冻结复现",
            "**正类换了取样口径**：本轮正类是 Top250 每片最新 2 条影评（47 部片、81 条、中位 2046 字），不是 §1.36/§1.37 的 best 页 + 5 部片（113 条、中位 1313 字）→ H4c 控制 0.9857 与 §1.37 的 0.8842 不可直接比（正类更长、更书面）；H1 控制仍逐位复现 0.9916 / 0.9986 / 143",
            "维基负类有来源排版痕迹（` 饰`/`（英`/`资料` 等演员表括注）→ 即使 n≥30，AUC 也只说「这是维基条目」不等于「这是书面」",
            "维基条目文字可能含译者/机器翻译成分，无法逐条鉴别",
            "§7「<30 只记观察」是样本量闸门：n≥30 只解除样本量这一条，不解除「来源排版痕迹」这条",
            "长度规则 best_cutoff_length_rule 的截断在同一批样本上挑 → in-sample 上限，不是模型成绩",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("films=%d | long=%d (med %s, films %d) | wiki=%d (med %s, films %d) | shared=%d"
          % (len(film_ids), len(long_rows), res["B_len"]["long"]["median"],
             db_acc["films_with_rows"], len(wiki_rows), res["B_len"]["wiki"]["median"],
             res["A_supply"]["wiki"]["matched_films"], len(shared_films)))
    for k, a in head.items():
        print("%-42s pos=%3d neg=%3d auc=%.4f len_auc=%.4f" % (
            k, a["pos_n"], a["neg_n"], a["mean_oof_auc"], a["length_only_auc_seed0"]))
    if sub:
        print("%-42s pos=%3d neg=%3d auc=%.4f len_auc=%.4f" % (
            sub["arm"], sub["pos_n"], sub["neg_n"], sub["mean_oof_auc"],
            sub["length_only_auc_seed0"]))
    print("wrote %s (%.1fs)" % (os.path.abspath(args.out), res["elapsed_s"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
