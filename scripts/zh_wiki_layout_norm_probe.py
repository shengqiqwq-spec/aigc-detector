# -*- coding: utf-8 -*-
"""题材匹配长书面负类的「维基排版归一」重测（只读，回检#33 / §1.39）

背景（§1.38，回检#32）：
- 负类（题材匹配的长书面）= 39 条中文维基同片条目 ≥30 → 样本量闸门解除。
- 但 cleaned 特征表**负侧 top 仍是维基排版**：`》的资料`、`（英`、`文）`、`上《`、`的资料（`
  → AUC 0.9965 只能说「这是维基条目」，不能宣称头学到了「语域」。
- §1.38 D 的下一步就一句：**维基排版归一后重测**（去《》引用、括注、参见/参考资料句）——
  可逆、只读、不用再扩源。

本轮只做这一件事，并把它拆成可归因的三步（每步只加一种归一）：
  H12a = 章节抬头识别 → 截掉「参考资料/外部链接」尾段（旧 wiki_clean 只认 plain 行前缀，
         抬头 `== 参考资料 ==` 被当短行跳过 → 尾部外链行整段留在正文里，`》的资料` 就来自这里）
  H12b = H12a + 去括注（（…）/(…)，两侧同一函数）+ 去书名号（《》〈〉，保留内文）
  H12c = H12b + 去引注标记（［1］/[1]）+ 去演员表行（`某某 饰 某某`）
         （演员表行必须在**换行还在**的时候剥：`clean_text` 会把换行折成空格，
           `^` 行首锚点会失效 → 那一步会变成静默 no-op，第 1 版就是这么废掉的）

正负两侧**同一条流水线**（clean_text → 各步同一函数），阈值/网格/折法与 §1.35–§1.38 完全一致
（char(2,5) TF-IDF + LR(C=10, balanced)、分组 5 折 OOF、种子 0/1/2）。
正类用 §1.38 报告里**冻结的 review_ids** 按 id 复取（不重跑列表页 → 不受豆瓣滚动影响），
负类维基条目按 §1.38 同判据复取 → 这样 H9c 控制组应能逐位复现 0.9965（口径自检）。

只读纪律：不改 genre_v9_zh / 暂存 / 规则 / claim_gate；不落盘语料（报告只留计数/分位/特征表）。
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

ROOT = L.ROOT
V9 = L.V9
STAGE = L.STAGE
OUT = os.path.join(ROOT, "docs", "zh_wiki_layout_norm_probe.json")
SUPPLY = os.path.join(ROOT, "docs", "zh_topic_written_neg_supply.json")

# 章节抬头（去 = 与空格后）命中即从该处截尾（覆盖简繁）
WIKI_SECTION_STOPS = ("参考", "參考", "注释", "註釋", "注釋", "外部链接", "外部連結",
                      "参见", "參見", "延伸阅读", "延伸閱讀", "相关条目", "相關條目",
                      "引用", "脚注", "腳註")
# 旧 wiki_clean 的「plain 行以停用词开头就截尾」语义（保留，保证 new ⊆ old）
WIKI_PLAIN_STOPS = T.WIKI_STOP_PREFIXES

PAREN_FULL_RE = re.compile(r"（[^（）]*）")
PAREN_HALF_RE = re.compile(r"\([^()]*\)")
BIB_RE = re.compile(r"[《》〈〉]")
CITE_RE = re.compile(r"［\d+］|\[\d+\]")
CAST_LINE_RE = re.compile(r"(?m)^\S{1,12}\s+饰\s+\S.*$")
HEAD_RE = re.compile(r"^=+\s*(.+?)\s*=+$")
ARTIFACT_MARKERS = ("的资料", "（英", "文）", "上《", "的资料（", "IMDb", "boxofficemojo")


# ------------------------------------------------------------------ 归一函数
def cut_wiki_tail(raw):
    """识别章节抬头并截尾（修 wiki_clean 只看 plain 行前缀的缺陷）。

    返回 (text, cut_at)。cut_at 是触发截尾的抬头/行（没截到 = None）。
    除新增的「抬头识别」外，其余过滤规则与 T.wiki_clean 逐条相同 → new ⊆ old。
    """
    keep, cut = [], None
    for ln in (x.strip() for x in raw.split("\n")):
        m = HEAD_RE.match(ln)
        if m:
            title = m.group(1)
            if any(title.startswith(p) for p in WIKI_SECTION_STOPS):
                cut = "==%s==" % title
                break
            continue
        if any(ln.startswith(p) for p in WIKI_PLAIN_STOPS):
            cut = ln[:16]
            break
        keep.append(ln)
    out = [ln for ln in keep if ln and (len(ln) >= 15 or re.search(r"[。，；]", ln))]
    return "\n".join(out).strip(), cut


def strip_paren(t):
    for _ in range(3):
        prev = t
        t = PAREN_FULL_RE.sub("", t)
        t = PAREN_HALF_RE.sub("", t)
        if t == prev:
            break
    return t


def strip_bib(t):
    return BIB_RE.sub("", t)


def strip_cite(t):
    return CITE_RE.sub("", t)


def strip_cast_lines(t):
    return CAST_LINE_RE.sub("", t)


def layout_norm(t, cite=False, cast=False):
    """H12b 基准：去括注 + 去书名号；H12c 再加去引注/演员表行。"""
    t = strip_bib(strip_paren(t))
    if cite:
        t = strip_cite(t)
    if cast:
        t = strip_cast_lines(t)
    t = L.norm_ws(t)
    return t.strip()


def prep_text(raw, cite=False, cast=False):
    """统一流水线：可选去演员表行（需换行还在）→ clean_text（实体还原+空白折叠）→ 去括注/书名号。"""
    if cast:
        raw = strip_cast_lines(raw)
    t = T.clean_text(raw)
    return layout_norm(t, cite=cite, cast=False)


# ------------------------------------------------------------------ 复取（冻结 id）
def fetch_reviews_by_ids(sess, rids, sleep):
    acc = {"ids": len(rids), "detail_requests": 0, "detail_ok": 0, "detail_err": 0,
           "rejected": {}, "accepted": 0}
    rows, rejected, seen_text = [], collections.Counter(), set()
    for rid in rids:
        acc["detail_requests"] += 1
        try:
            r = sess.get("https://m.douban.com/rexxar/api/v2/review/%s" % rid, timeout=15)
            if r.status_code != 200:
                acc["detail_err"] += 1
                rejected["http_%s" % r.status_code] += 1
                continue
            d = r.json()
        except Exception:  # noqa: BLE001
            acc["detail_err"] += 1
            rejected["exc"] += 1
            continue
        acc["detail_ok"] += 1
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
        subj = d.get("subject") or {}
        sid = str(subj.get("id") or "unknown")
        rows.append({"text": text, "len": n, "rid": rid, "subject_id": sid,
                     "subject_title": subj.get("title") or "",
                     "gkey": "douban_review:%s" % sid})
        time.sleep(sleep)
    acc["rejected"] = dict(rejected)
    acc["accepted"] = len(rows)
    return rows, acc


def fetch_wiki_both(sess, subjects, sleep):
    """同 §1.38 判据复取维基条目，同时产出旧/新两种清理版。"""
    acc = {"subjects": len(subjects), "tried": 0, "no_page": 0, "rejected": {},
           "accepted": 0, "cut_triggered": 0, "cut_heads": {}}
    rows, rejected, seen_text = [], collections.Counter(), set()
    for sid, title in subjects:
        acc["tried"] += 1
        got = S.wiki_fetch_fast(sess, title)
        time.sleep(sleep)
        if not got:
            acc["no_page"] += 1
            continue
        raw = got["raw"]
        old = T.wiki_clean(raw)
        new, cut = cut_wiki_tail(raw)
        n = len(old)
        if n < T.WIKI_MIN:
            rejected["too_short"] += 1
            continue
        if n > T.WIKI_MAX:
            rejected["too_long"] += 1
            continue
        if L.cjk_n(old) < T.WIKI_CJK_MIN:
            rejected["too_few_cjk"] += 1
            continue
        if sum(1 for w in T.FILM_CORE if w in old) < 2:
            rejected["not_film_topic"] += 1
            continue
        key = L.norm_ws(old)
        if key in seen_text:
            rejected["dup"] += 1
            continue
        seen_text.add(key)
        if cut:
            acc["cut_triggered"] += 1
            acc["cut_heads"][cut] = acc["cut_heads"].get(cut, 0) + 1
        rows.append({"text": old, "text_cut": new, "len": n, "len_cut": len(new),
                     "cut_at": cut, "title": got["title"], "pageid": got.get("pageid"),
                     "subject_id": str(sid), "gkey": "wiki:%s" % sid})
    acc["rejected"] = dict(rejected)
    acc["accepted"] = len(rows)
    return rows, acc


def share_matching(rows, markers):
    if not rows:
        return 0.0
    hit = sum(1 for r in rows if any(m in r["text"] for m in markers))
    return round(hit / len(rows), 4)


def main():
    ap = argparse.ArgumentParser(
        description="题材匹配长书面负类的「维基排版归一」重测（只读）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--sleep", type=float, default=L.DETAIL_SLEEP)
    ap.add_argument("--wiki-sleep", type=float, default=0.15)
    ap.add_argument("--smoke", type=int, default=0,
                    help=">0 只取前 N 条 review id 且跳过维基（冒烟，不写正式报告用）")
    args = ap.parse_args()

    t0 = time.time()
    import requests

    sup = json.load(open(SUPPLY, encoding="utf-8"))
    rids = sup["A_supply"]["douban_long"]["review_ids"]
    sup_wiki_n = sup["A_supply"]["wiki"]["accepted"]
    sup_wiki_titles = sup["A_supply"]["wiki"]["matched_film_titles"]
    sup_h9c = sup["C_arms"]["H9c_long_vs_wiki_all_cleaned"]["mean_oof_auc"]
    if args.smoke:
        rids = rids[:args.smoke]

    pos_short = L.load_jsonl(os.path.join(STAGE, "douban_short.jsonl"))
    v9 = []
    for name in ("train", "val", "test"):
        v9 += L.load_jsonl(os.path.join(V9, name + ".jsonl"))
    v9_human = [r for r in v9 if r["is_ai"] == 0]
    neg = [r for r in v9_human if r["top"] != "colloquial"]
    neg_topic = [r for r in neg if r["gkey"] in ("v2ex:movie", "v2ex:tv")]

    sess_d = requests.Session()
    sess_d.headers.update({"User-Agent": L.UA, "Referer": L.REFERER})
    long_rows, db_acc = fetch_reviews_by_ids(sess_d, rids, args.sleep)

    subjects = sorted({(r["subject_id"], r["subject_title"]) for r in long_rows
                       if r["subject_title"]})

    sess_w = requests.Session()
    sess_w.headers.update({"User-Agent": T.UA_WIKI})
    if args.smoke:
        wiki_rows, wiki_acc = [], {"skipped": True, "accepted": 0}
    else:
        wiki_rows, wiki_acc = fetch_wiki_both(sess_w, subjects, args.wiki_sleep)

    # ---------------- 文本版本 ----------------
    long_c = T.clean_rows(long_rows)
    wiki_old_c = T.clean_rows(wiki_rows)
    wiki_cut_c = [dict(r, text=T.clean_text(r["text_cut"]), len=len(T.clean_text(r["text_cut"])))
                  for r in wiki_rows]

    pos_b = [dict(r, text=prep_text(r["text"])) for r in long_rows]
    neg_b = [dict(r, text=prep_text(r["text_cut"])) for r in wiki_rows]
    pos_c = [dict(r, text=prep_text(r["text"], cite=True, cast=True)) for r in long_rows]
    neg_c = [dict(r, text=prep_text(r["text_cut"], cite=True, cast=True)) for r in wiki_rows]

    neg_b_aligned = [dict(r, gkey="douban_review:%s" % r["subject_id"]) for r in neg_b]
    pos_b_aligned = [dict(r) for r in pos_b]

    arms, arm_err, feat = {}, None, {}
    if args.smoke or not (long_rows and wiki_rows):
        arm_err = "smoke run / no rows → arms skipped"
    else:
        arms["H1_control_short_vs_written"] = L.eval_arm(
            "H1_control_short_vs_written", pos_short, neg)
        arms["H9c_control_long_vs_wiki_cleaned"] = L.eval_arm(
            "H9c_control_long_vs_wiki_cleaned", long_c, wiki_old_c)
        arms["H12a_after_tail_cut"] = L.eval_arm(
            "H12a_after_tail_cut", long_c, wiki_cut_c)
        arms["H12b_after_layout_norm"] = L.eval_arm(
            "H12b_after_layout_norm", pos_b, neg_b)
        arms["H12c_after_layout_cite_cast"] = L.eval_arm(
            "H12c_after_layout_cite_cast", pos_c, neg_c)
        arms["H13_aligned_groups_layout_norm"] = L.eval_arm(
            "H13_aligned_groups_layout_norm", pos_b_aligned, neg_b_aligned)
        feat["H9c_control_long_vs_wiki_cleaned"] = L.top_features(long_c, wiki_old_c)
        feat["H12b_after_layout_norm"] = L.top_features(pos_b, neg_b)

    # ---------------- 诊断：归一到底动了什么 ----------------
    def artifact_share(rows):
        if not rows:
            return 0.0
        hit = sum(1 for r in rows if any(m in r["text"] for m in ARTIFACT_MARKERS))
        return round(hit / len(rows), 4)

    cut_changed = [r for r in wiki_rows if r["text_cut"].strip() != r["text"].strip()]
    removed = sorted(r["len"] - r["len_cut"] for r in wiki_rows) if wiki_rows else []
    cut_diag = {
        "rows": len(wiki_rows),
        "rows_changed": len(cut_changed),
        "chars_removed_median": int(np.median(removed)) if removed else 0,
        "chars_removed_max": int(max(removed)) if removed else 0,
        "artifact_share_before": artifact_share(wiki_old_c),
        "artifact_share_after": artifact_share(wiki_cut_c),
        "post_cut_len_below_WIKI_MIN": sum(1 for r in wiki_rows if r["len_cut"] < T.WIKI_MIN),
        "post_cut_len_median": int(np.median([r["len_cut"] for r in wiki_rows])) if wiki_rows else 0,
    }
    layout_diag = {
        "wiki_paren_share_before": share_matching(wiki_cut_c, ("（", "(")),
        "wiki_paren_share_after": share_matching(neg_b, ("（", "(")),
        "wiki_bib_share_before": share_matching(wiki_cut_c, ("《", "》")),
        "wiki_bib_share_after": share_matching(neg_b, ("《", "》")),
        "wiki_cast_line_share_before": round(sum(
            1 for r in wiki_rows if CAST_LINE_RE.search(r["text_cut"])) / max(1, len(wiki_rows)), 4),
        "wiki_cast_line_share_after": round(sum(
            1 for r in wiki_rows if CAST_LINE_RE.search(strip_cast_lines(r["text_cut"])))
            / max(1, len(wiki_rows)), 4),
        "long_paren_share_before": share_matching(long_c, ("（", "(")),
        "long_paren_share_after": share_matching(pos_b, ("（", "(")),
        "long_bib_share_before": share_matching(long_c, ("《", "》")),
        "long_bib_share_after": share_matching(pos_b, ("《", "》")),
        "long_cite_share_before": share_matching(long_c, ("［", "[")),
        "long_cite_share_after": share_matching(pos_c, ("［", "[")),
        "long_cast_line_rows": sum(1 for r in long_rows if CAST_LINE_RE.search(r["text"])),
    }

    if feat.get("H12b_after_layout_norm"):
        neg_top = [x["g"] for x in feat["H12b_after_layout_norm"]["neg_top"]]
        layout_diag["artifact_grams_left_in_neg_top"] = [
            g for g in neg_top if any(m in g for m in ARTIFACT_MARKERS)]
        layout_diag["neg_top_after"] = feat["H12b_after_layout_norm"]["neg_top"]
        layout_diag["pos_top_after"] = feat["H12b_after_layout_norm"]["pos_top"]

    def g(arm, key, default=None):
        return arms.get(arm, {}).get(key, default)

    readout = {
        "long_pos_n": len(long_rows),
        "long_films": len({r["subject_id"] for r in long_rows}),
        "wiki_neg_n": len(wiki_rows),
        "wiki_films": len({r["subject_id"] for r in wiki_rows}),
        "neg_n_ge_30": len(wiki_rows) >= 30,
        "review_ids_frozen": len(rids),
        "supply_wiki_n_prev": sup_wiki_n,
        "supply_wiki_titles_prev": len(sup_wiki_titles),
        "H1_reproduced": g("H1_control_short_vs_written", "mean_oof_auc") == 0.9916,
        "H9c_control_auc": g("H9c_control_long_vs_wiki_cleaned", "mean_oof_auc"),
        "H9c_prev_auc": sup_h9c,
        "H12a_auc": g("H12a_after_tail_cut", "mean_oof_auc"),
        "H12a_length_auc": g("H12a_after_tail_cut", "length_only_auc_seed0"),
        "H12b_auc": g("H12b_after_layout_norm", "mean_oof_auc"),
        "H12b_length_auc": g("H12b_after_layout_norm", "length_only_auc_seed0"),
        "H12c_auc": g("H12c_after_layout_cite_cast", "mean_oof_auc"),
        "H12c_length_auc": g("H12c_after_layout_cite_cast", "length_only_auc_seed0"),
        "H13_aligned_auc": g("H13_aligned_groups_layout_norm", "mean_oof_auc"),
        "delta_H12b_vs_H9c": (round(g("H12b_after_layout_norm", "mean_oof_auc")
                                    - g("H9c_control_long_vs_wiki_cleaned", "mean_oof_auc"), 4)
                              if arms else None),
    }

    res = {
        "generated_from": "scripts/zh_wiki_layout_norm_probe.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "read_only": True,
        "collected_corpus": False,
        "data": {"genre_v9_zh": V9, "staging": STAGE,
                 "supply_report": "docs/zh_topic_written_neg_supply.json"},
        "purpose": ("§1.38 D 的下一步：维基排版归一后重测（H12a 截参考资料/外部链接尾段 → "
                    "H12b 去括注+书名号 → H12c 去引注/演员表行），看 AUC 掉不掉、"
                    "剩下的 top 特征还是不是维基排版。正类按 §1.38 冻结的 review_ids 复取，"
                    "负类同 §1.38 判据复取。只读，不落盘语料。"),
        "A_supply": {
            "review_ids_frozen": len(rids),
            "douban_long": db_acc,
            "wiki": wiki_acc,
            "shared_films": len({r["subject_id"] for r in long_rows}
                                & {r["subject_id"] for r in wiki_rows}) if wiki_rows else None,
        },
        "B_len": {"long": T.len_bucket(long_rows),
                  "wiki_old": T.len_bucket([dict(r, text=r["text"]) for r in wiki_old_c]),
                  "wiki_cut": T.len_bucket([dict(r, text=r["text_cut"], len=r["len_cut"])
                                            for r in wiki_rows]) if wiki_rows else {}},
        "C_arms": arms,
        "arms_error": arm_err,
        "D_feature_diagnostic": feat,
        "E_normalization": {"tail_cut": cut_diag, "layout": layout_diag},
        "readout": readout,
        "does_not_change": ("不改中文 A/B/C 决策、不改 §7 门禁、不改 claim_gate、不动 genre_v9_zh 与暂存、"
                            "不落盘语料、不落盘 ckpt、不接入 detect()"),
        "caveats": [
            "**本报告不落盘任何语料**：正负两批文本只在内存里用于统计与 OOF；报告只留计数/分位/特征表",
            "**正类按 §1.38 冻结的 review_ids 复取**（不重跑列表页）→ 不受豆瓣影评滚动影响；负类维基条目稳定可复取",
            "排版归一的三步是同一条流水线两侧一起做（正类也去括注/书名号）→ 归一只移除排版线索，不引入单侧优势",
            "**即使归一后 AUC 仍高，也不等于学到了语域**：负类只有一个来源类型（百科条目体），"
            "头随时可能读的是「百科体 vs 影评体」；要证明「书面 vs 口语」需**多来源**的书面负类"
            "（报刊评论 / 论文 / 公文）且同题材",
            "负类 n=39 刚过 §7 负类样本量线（≥30），按同一把尺子只解除样本量闸门，不解除来源单一这条",
            "长度规则 best_cutoff_length_rule 的截断在同一批样本上挑 → in-sample 上限，不是模型成绩",
            "§7「<30 只记观察」写的是 AI 测试样本；本报告沿用同一精神守负类样本量",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("reviews=%d (films %d) | wiki=%d (films %d) | cut_changed=%d artifact %.3f→%.3f"
          % (len(long_rows), readout["long_films"], len(wiki_rows), readout["wiki_films"],
             cut_diag["rows_changed"], cut_diag["artifact_share_before"],
             cut_diag["artifact_share_after"]))
    for k in ("H1_control_short_vs_written", "H9c_control_long_vs_wiki_cleaned",
              "H12a_after_tail_cut", "H12b_after_layout_norm",
              "H12c_after_layout_cite_cast", "H13_aligned_groups_layout_norm"):
        if k in arms:
            a = arms[k]
            print("%-38s pos=%3d neg=%3d auc=%.4f len_auc=%.4f"
                  % (k, a["pos_n"], a["neg_n"], a["mean_oof_auc"], a["length_only_auc_seed0"]))
    if feat.get("H12b_after_layout_norm"):
        print("H12b neg_top:", [x["g"] for x in feat["H12b_after_layout_norm"]["neg_top"]])
        print("H12b pos_top:", [x["g"] for x in feat["H12b_after_layout_norm"]["pos_top"]])
    print("wrote %s (%.1fs)" % (os.path.abspath(args.out), res["elapsed_s"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
