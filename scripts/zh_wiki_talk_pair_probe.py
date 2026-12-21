# -*- coding: utf-8 -*-
"""同来源语域对（维基条目 vs 同片讨论页）供给扩到 n>=30 + 长度匹配对照（只读，回检#36 / §1.42）

背景（§1.41，回检#35）：
- 口语/书面头的**留出来源迁移矩阵**塌了（9 对 AUC 0.7747–0.9812，未见来源最高 100% 被判成口语）
  → 头是「边界相对」的（拿训练里那批像不像比），不能当「书面=一类」。
- 同来源语域对只试了一个候选：**同片维基讨论页**。39 片 → 38 非空 → 剥模板后 ≥300 字仅
  **19**（<30）→ `n_ok_for_claim=false`，只记观察；打分 mean 0.5651 / 78.9% ≥0.5（条目侧
  in-sample 0.1023）→ 线索是「同来源、只换页面类型就被判口语」，但 n<30 + 长度差（330 vs 3469）。

本轮就做 §1.41 D 留下的那句「供给 19 < 30 不算解决」：把**同来源语域对**的供给扩到 ≥30，并补两条
decisive 对照（**只读**：不改 genre_v9_zh / 暂存 / 规则 / claim_gate / detect()；不落盘语料）：

A. 供给扩源：标题来自 zh.wikipedia `Category:華語電影`（每页 500 个，可翻页），批量取 `Talk:<title>`
   正文 → 用与 §1.41 **同一个** `strip_talk_markup` 剥模板/注释/引用/链接/标题记号 → ≥300 字才算。
   同一批片再取主条目（extracts explaintext）→ 用与 §1.38 **同一** 判据（500–20000 字 + 汉字≥200 +
   电影核心词≥2）→ 得到 「同片：条目 ↔ 讨论页」配对。报 tried / missing / empty / clean≥300 / 配对成功数。
   同一轮把 §1.41 的 39 片讨论页**批量复取**一次，断言仍是 19 ≥300（口径自检）。

B. 头对照（同来源 zh.wikipedia、同一部片、两种页面类型）：
   - W1 讨论页 vs 条目（full）—— 分组键 = **影片**（同片的条目/讨论页同一折，防泄漏）
   - W2 **长度匹配**：条目截到与同片讨论页**等长**（前缀 len(talk)）→ 长度基线必须 ≈0.5，
     这一步才排除「讨论页短是唯一原因」
   - W1s 讨论页去签名/时间戳后 vs 条目（防「签名戳 = 口语」的假信号）
   报 AUC、长度基线、长度规则 F1、特征表（正面/负面 top15）、口语特征密度。

C. 交叉诊断（§1.41 E 的 hint 现在 n≥30）：
   用「长评 81 vs 旧维基条目 39」拟合的头（与 §1.41 **同口径，不重训不调参**）给新讨论页打分 → 若
   n≥30 且仍 ≥0.5，那就把「同来源换页面类型 = 判口语」从 hint 升级成有样本量的观察；同时给
   新条目（未见过）打分，看未见过的**书面**来源是不是也被判成高（边界相对的直接复现）。
   另：用「长评 81 vs 新条目」拟合的头给新讨论页打分（同一来源内负类见过 → 应是高）。
   对照：§1.41 旧讨论页 19 条的 mean 0.5651 / 78.9% 必须逐位复现。

判读纪律：讨论页是**讨论体/半口语**，不是豆瓣短评那种口语；「同来源条↔讨论页」分得开只能说
「同一来源内、同片、换页面类型」可判，仍**不得**宣称「学到了口语 vs 书面的语域轴」
（正类那侧是维基讨论而不是真口语）。而且 W2 若掉下来，说明分得开只是长度。
"""
import argparse
import collections
import html as html_mod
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
import zh_wiki_layout_norm_probe as W  # noqa: E402
import zh_register_source_holdout_probe as H  # noqa: E402

ROOT = L.ROOT
V9 = L.V9
STAGE = L.STAGE
OUT = os.path.join(ROOT, "docs", "zh_wiki_talk_pair_probe.json")
SUPPLY = os.path.join(ROOT, "docs", "zh_topic_written_neg_supply.json")
PREV = os.path.join(ROOT, "docs", "zh_register_source_holdout_probe.json")

API = "https://zh.wikipedia.org/w/api.php"
CAT = "Category:華語電影"
TALK_MIN_LEN = 300                 # 与 §1.41 同判据
PAIR_MIN = 30                      # §7 的样本量精神：<30 只记观察
TALK_BATCH = 20
EXTRACT_BATCH = 20
CAT_PAGE_SIZE = 1000

SIG_TS_RE = re.compile(r"\d{4}年\d{1,2}月\d{1,2}日 ?(?:\([^)]{1,6}\))? ?\d{1,2}:\d{2} ?(?:\(UTC\))?")
SIG_TALK_RE = re.compile(r"（[^（）]{0,16}(?:留言|讨论|討論|對話|对话)[^（）]{0,16}）")
SIG_TILDES_RE = re.compile(r"-{0,2}~{3,}")


# ------------------------------------------------------------------ 维基取数
def cat_titles(sess, cat=CAT, cap=CAT_PAGE_SIZE, sleep=0.4):
    """categorymembers（cmtype=page）→ 标题列表；支持 cmcontinue 翻页。"""
    titles, cont, pages = [], None, 0
    while len(titles) < cap:
        params = {"action": "query", "list": "categorymembers", "cmtitle": cat,
                  "cmlimit": "500", "cmtype": "page", "format": "json", "formatversion": "2"}
        if cont:
            params["cmcontinue"] = cont
        r = sess.get(API, params=params, timeout=25)
        pages += 1
        d = r.json()
        for m in (d.get("query") or {}).get("categorymembers", []):
            if m["title"] not in titles:
                titles.append(m["title"])
        cont = d.get("continue", {}).get("cmcontinue")
        time.sleep(sleep)
        if not cont:
            break
    return titles[:cap], {"requests": pages, "has_continue": bool(cont)}


def batch_talk_revisions(sess, titles, prefix="Talk:", batch=TALK_BATCH, sleep=0.25):
    """批量取讨论页 wikitext（revisions，一个请求 20 个标题）。"""
    acc = {"requested": 0, "requests": 0, "http_err": 0, "missing": 0,
           "empty": 0, "non_empty": 0}
    raw_by_title = {}
    for i in range(0, len(titles), batch):
        chunk = titles[i:i + batch]
        acc["requested"] += len(chunk)
        params = {"action": "query", "titles": "|".join(prefix + t for t in chunk),
                  "prop": "revisions", "rvprop": "content", "rvslots": "main",
                  "format": "json", "formatversion": "2", "redirects": "1"}
        acc["requests"] += 1
        try:
            d = sess.get(API, params=params, timeout=30).json()
        except Exception:  # noqa: BLE001
            acc["http_err"] += len(chunk)
            continue
        by_norm = {}
        q = d.get("query") or {}
        # 解析 normalized / redirects 链：原始题 → 最终题（否则重定向的讨论页会被记成 missing）
        remap = {}
        for m in q.get("normalized", []) or []:
            remap[m["from"]] = m["to"]
        for m in q.get("redirects", []) or []:
            remap[m["from"]] = m["to"]
        for pg in q.get("pages", []):
            t = pg.get("title", "")
            t = re.sub(r"^Talk:", "", t)
            by_norm[t] = pg
        for k in list(remap):
            if k.startswith("Talk:"):
                remap[re.sub(r"^Talk:", "", k)] = re.sub(r"^Talk:", "", remap[k])
        for t in chunk:
            pg = by_norm.get(remap.get(t, t))
            if pg is None:
                acc["missing"] += 1
                continue
            if pg.get("missing"):
                acc["missing"] += 1
                continue
            raw = (pg.get("revisions", [{}])[0].get("slots", {}).get("main", {})
                   .get("content", "")) if pg.get("revisions") else ""
            if not raw.strip():
                acc["empty"] += 1
                continue
            acc["non_empty"] += 1
            raw_by_title[t] = raw
        time.sleep(sleep)
    return raw_by_title, acc


def batch_extracts(sess, titles, sleep=0.25, variant=False):
    """逐题取主条目纯文本（extracts/explaintext）。

    坑 1：TextExtracts 的 `exlimit` 在**没有 `exintro`** 时被硬压到 1 —— 多题一个请求只会
    返回第一个题目的正文（首版 `batch=20` 时 39 条旧条目只拿到 2 条）。所以这里一题一请求。
    坑 2：`variant` 不是可有可无：§1.38/§1.41 的条目走 `converttitles=1&variant=zh-cn`
    （**简体**），本轮新条目默认**不转换**（繁体，与维基讨论页 raw wikitext 同脚本）。
    两种都取：复现 §1.41 的诊断要用简体版，同脚本对照要用繁体版。
    """
    acc = {"requested": 0, "requests": 0, "http_err": 0, "missing": 0, "got": 0,
           "variant": bool(variant)}
    txt_by_title = {}
    for t in titles:
        acc["requested"] += 1
        acc["requests"] += 1
        params = {"action": "query", "prop": "extracts", "explaintext": 1,
                  "titles": t, "format": "json", "formatversion": "2",
                  "redirects": "1", "exlimit": "1"}
        if variant:
            params.update({"converttitles": "1", "variant": "zh-cn"})
        try:
            d = sess.get(API, params=params, timeout=40).json()
        except Exception:  # noqa: BLE001
            acc["http_err"] += 1
            time.sleep(sleep)
            continue
        pages = (d.get("query") or {}).get("pages", [])
        pg = pages[0] if pages else {}
        if not pg or "missing" in pg or not (pg.get("extract") or "").strip():
            acc["missing"] += 1
            time.sleep(sleep)
            continue
        acc["got"] += 1
        txt_by_title[t] = pg["extract"]
        time.sleep(sleep)
    return txt_by_title, acc


TALK_URL_RE = re.compile(r"https?://\S+|www\.\S+")
TRAD_MARKS = "個這為說時與對會發經們來後並於稱華國點戲劇樂學體現"
SIMP_MARKS = "个这为说时与对会发经们来后并于称华国点戏剧乐学体现"
FILM_CORE_TRAD = list(dict.fromkeys(T.FILM_CORE + ["電影", "影評", "觀影", "院線", "銀幕"]))


def strip_sig(t):
    """去讨论页签名/时间戳/URL（W1s 用）：只动噪声记号，不动正文。

    首轮 W1（不去噪）的正面 top15 全是 `http` / `://` / `utc)` —— 讨论页里带原始链接与
    签名时间戳，头读的是这些记号而不是文体；所以 W1s 必须把 URL 也一起去掉再判。
    """
    t = TALK_URL_RE.sub(" ", t)
    t = SIG_TS_RE.sub(" ", t)
    t = SIG_TALK_RE.sub(" ", t)
    t = SIG_TILDES_RE.sub(" ", t)
    t = re.sub(r"-{2,}", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def to_simplified(sess, texts, sleep=0.2):
    """把文本转成简体：`action=parse&text=...&variant=zh-cn` → 剥 HTML。

    为什么要这一步：zh.wikipedia 的讨论页 raw wikitext 大多是**简体**（实测 80%），而
    extracts 的 `variant` 只能给条目用；`extracts` 打讨论页返回的是 wikitext 原文（带 `==` 记号），
    不能用。`action=parse` 是唯一能按 variant 转换任意文本的接口 —— 转完两侧（讨论页/条目）
    都在简体，简繁就不再是隐藏变量。
    """
    out, fallback = [], 0
    for t in texts:
        plain = None
        try:
            r = sess.post(API, data={"action": "parse", "text": t, "variant": "zh-cn",
                                     "prop": "text", "contentmodel": "wikitext",
                                     "format": "json", "formatversion": "2"}, timeout=30)
            html_txt = ((r.json().get("parse") or {}).get("text") or "")
            html_txt = re.sub(r"<!--.*?-->", " ", html_txt, flags=re.S)
            # 必须 unescape：render 出来的 HTML 里 &nbsp; 是 `&#160;`，只剥标签会留下实体碎片
            # （W1sim_nonoise 的正面 top 全是 `&#160`/`0;` 就是这么来的）
            plain = L.norm_ws(html_mod.unescape(L.strip_html(html_txt)))
            if not plain.strip():
                plain = None
        except Exception:  # noqa: BLE001
            plain = None
        if plain is None:
            fallback += 1
            plain = t
        out.append(plain)
        time.sleep(sleep)
    return out, {"n": len(texts), "fallback": fallback}


def script_profile(texts):
    """简繁画像：有多少条文本更像繁体 / 更像简体（看简繁是不是这轮对照的隐藏变量）。"""
    if not texts:
        return None
    trad = simp = mix = 0
    for t in texts:
        a = sum(t.count(ch) for ch in TRAD_MARKS)
        b = sum(t.count(ch) for ch in SIMP_MARKS)
        if a > b:
            trad += 1
        elif b > a:
            simp += 1
        else:
            mix += 1
    n = len(texts)
    return {"n": n, "trad_more": round(trad / n, 4), "simp_more": round(simp / n, 4),
            "tie": round(mix / n, 4)}


# ------------------------------------------------------------------ 头（与 §1.41 同口径）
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


def main():
    ap = argparse.ArgumentParser(
        description="同来源语域对（维基条目 vs 讨论页）供给扩到 n>=30 + 长度匹配对照（只读）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--sleep", type=float, default=L.DETAIL_SLEEP)
    ap.add_argument("--wiki-sleep", type=float, default=0.25)
    ap.add_argument("--talk-titles", type=int, default=400,
                    help="从 Category:華語電影 取多少个标题试讨论页（上限）")
    ap.add_argument("--smoke", type=int, default=0,
                    help=">0 只试前 N 个标题且跳过旧控制（冒烟，不写正式报告用）")
    args = ap.parse_args()

    t0 = time.time()
    import requests

    sup = json.load(open(SUPPLY, encoding="utf-8"))
    prev = json.load(open(PREV, encoding="utf-8"))
    rids = sup["A_supply"]["douban_long"]["review_ids"]
    old_titles = sup["A_supply"]["wiki"]["matched_film_titles"]
    old_talk_expected = prev["D_talk_supply"]

    sess_d = requests.Session()
    sess_d.headers.update({"User-Agent": L.UA, "Referer": L.REFERER})
    sess_w = requests.Session()
    sess_w.headers.update({"User-Agent": T.UA_WIKI})

    # ---------- A. 正类：冻结 81 条长评（与 §1.40/§1.41 同一批） ----------
    long_rows, db_acc = W.fetch_reviews_by_ids(sess_d, rids, args.sleep)
    pos_b = [dict(r, text=W.prep_text(r["text"]), source="douban_long") for r in long_rows]

    # ---------- B. 旧维基条目 39（extracts，**简体** variant=zh-cn 复现 §1.41 口径） ----------
    old_ent_txt, old_ent_acc = batch_extracts(sess_w, old_titles, sleep=args.wiki_sleep,
                                              variant=True)
    old_wiki_b, ent_rej = [], collections.Counter()
    for t in old_titles:
        raw = old_ent_txt.get(t)
        if not raw:
            ent_rej["missing"] += 1
            continue
        old_txt = T.wiki_clean(raw)
        n = len(old_txt)
        if n < T.WIKI_MIN:
            ent_rej["too_short"] += 1
            continue
        if n > T.WIKI_MAX:
            ent_rej["too_long"] += 1
            continue
        if L.cjk_n(old_txt) < T.WIKI_CJK_MIN:
            ent_rej["too_few_cjk"] += 1
            continue
        if sum(1 for w in T.FILM_CORE if w in old_txt) < 2:
            ent_rej["not_film_topic"] += 1
            continue
        new_txt, _cut = W.cut_wiki_tail(raw)
        old_wiki_b.append({"text": W.prep_text(new_txt), "gkey": "wiki:%s" % t,
                           "title": t, "source": "wiki_film"})

    old_talk_raw, old_talk_acc = batch_talk_revisions(sess_w, old_titles, sleep=args.wiki_sleep)
    old_talk_rows = []
    for t, raw in old_talk_raw.items():
        clean = H.strip_talk_markup(raw)
        old_talk_rows.append({"title": t, "raw": raw, "clean": clean, "len_clean": len(clean),
                              "gkey": "wiki_talk:%s" % t,
                              "has_sig": bool(H.TALK_SIG_RE.search(clean)),
                              "is_vote_page": any(m in raw for m in H.TALK_VOTE_MARKS)})
    old_talk_clean19 = [r for r in old_talk_rows if r["len_clean"] >= TALK_MIN_LEN]

    # ---------- C. 新供给：Category:華語電影 → 讨论页 -------------------
    titles, cat_acc = cat_titles(sess_w, CAT, cap=CAT_PAGE_SIZE, sleep=args.wiki_sleep)
    tried_titles = titles[:args.talk_titles] if args.smoke == 0 else titles[:args.smoke]
    new_talk_raw, new_talk_acc = batch_talk_revisions(sess_w, tried_titles,
                                                      sleep=args.wiki_sleep)
    new_talk_all, seen_talk = [], set()
    for t, raw in new_talk_raw.items():
        clean = H.strip_talk_markup(raw)
        key = L.norm_ws(clean)
        dup = key in seen_talk
        if dup:
            continue
        seen_talk.add(key)
        new_talk_all.append({
            "title": t, "raw": raw, "clean": clean, "len_clean": len(clean),
            "gkey": "wikifilm:%s" % t, "has_sig": bool(H.TALK_SIG_RE.search(clean)),
            "is_vote_page": any(m in raw for m in H.TALK_VOTE_MARKS),
            "clean_nosig": strip_sig(clean)})
    new_talk_ge = [r for r in new_talk_all if r["len_clean"] >= TALK_MIN_LEN]

    # 配对：同片主条目（繁体、不转换 → 与讨论页 raw wikitext 同脚本）
    cand_titles = [r["title"] for r in new_talk_ge]
    new_ent_txt, new_ent_acc = batch_extracts(sess_w, cand_titles, sleep=args.wiki_sleep)
    pairs = []
    pair_rej = collections.Counter()
    seen_ent = set()
    for r in new_talk_ge:
        raw = new_ent_txt.get(r["title"])
        if not raw:
            pair_rej["no_entry"] += 1
            continue
        old_txt = T.wiki_clean(raw)
        n = len(old_txt)
        if n < T.WIKI_MIN:
            pair_rej["entry_too_short"] += 1
            continue
        if n > T.WIKI_MAX:
            pair_rej["entry_too_long"] += 1
            continue
        if L.cjk_n(old_txt) < T.WIKI_CJK_MIN:
            pair_rej["entry_too_few_cjk"] += 1
            continue
        # 繁体条目的核心词也要认（電影/影評…），否则「活着」这种只写 電影 的会被误拒
        if sum(1 for w in FILM_CORE_TRAD if w in old_txt) < 2:
            pair_rej["entry_not_film_topic"] += 1
            continue
        k = L.norm_ws(old_txt)
        if k in seen_ent:
            pair_rej["entry_dup"] += 1
            continue
        seen_ent.add(k)
        cut_txt, _c = W.cut_wiki_tail(raw)
        pairs.append({
            "title": r["title"], "gkey": r["gkey"],
            "talk": r["clean"], "talk_nosig": r["clean_nosig"],
            "entry": W.prep_text(cut_txt), "entry_full": W.prep_text(old_txt),
            "len_talk": r["len_clean"], "len_entry": n,
            "has_sig": r["has_sig"], "is_vote_page": r["is_vote_page"]})

    # 同一批新条目的**简体**版（只用于诊断：把「简繁差」和「页面体裁差」拆开）
    pair_titles = [p["title"] for p in pairs]
    new_ent_simp_txt, new_ent_simp_acc = batch_extracts(
        sess_w, pair_titles, sleep=args.wiki_sleep, variant=True)
    new_ent_simp = {}
    for t, raw in new_ent_simp_txt.items():
        cut_txt, _c = W.cut_wiki_tail(raw)
        new_ent_simp[t] = W.prep_text(cut_txt)

    # 长度匹配：条目截到同片讨论页长度（前缀）
    for p in pairs:
        p["entry_trunc"] = p["entry"][:p["len_talk"]]

    # 简体化（两侧都转）：讨论页 raw 多为简体、条目 extracts 默认返回繁体 → 必须统一，
    # 否则 W1 的头可以靠「简 vs 繁」拿满分（§1.41 的 hint 就带这个混淆）
    talk_simp_list, simp_acc = to_simplified(sess_w, [p["talk"] for p in pairs],
                                             sleep=args.wiki_sleep)
    for i, p in enumerate(pairs):
        p["talk_simp"] = talk_simp_list[i]
        p["talk_simp_nonoise"] = strip_sig(talk_simp_list[i])
        p["entry_simp"] = new_ent_simp.get(p["title"], p["entry"])
    for p in pairs:
        p["entry_simp_trunc"] = p["entry_simp"][:len(p["talk_simp"])]

    talk_rows = [{"text": p["talk"], "gkey": p["gkey"]} for p in pairs]
    talk_nosig_rows = [{"text": p["talk_nosig"], "gkey": p["gkey"]} for p in pairs]
    entry_rows = [{"text": p["entry"], "gkey": p["gkey"]} for p in pairs]
    trunc_rows = [{"text": p["entry_trunc"], "gkey": p["gkey"]} for p in pairs]
    talk_s_rows = [{"text": p["talk_simp"], "gkey": p["gkey"]} for p in pairs]
    talk_sn_rows = [{"text": p["talk_simp_nonoise"], "gkey": p["gkey"]} for p in pairs]
    entry_s_rows = [{"text": p["entry_simp"], "gkey": p["gkey"]} for p in pairs]
    trunc_s_rows = [{"text": p["entry_simp_trunc"], "gkey": p["gkey"]} for p in pairs]

    # ---------- D. 头对照（同来源、同片、**同简体脚本** = 主口径；繁体混合版留作稳健性） ----------
    arms = {}
    if len(pairs) >= 10:
        arms["W1sim_talk_vs_entry"] = L.eval_arm("W1sim_talk_vs_entry", talk_s_rows, entry_s_rows)
        arms["W2sim_length_matched"] = L.eval_arm(
            "W2sim_length_matched", talk_s_rows, trunc_s_rows)
        arms["W1sim_nonoise_talk_vs_entry"] = L.eval_arm(
            "W1sim_nonoise_talk_vs_entry", talk_sn_rows, entry_s_rows)
        arms["W1raw_talk_vs_entry"] = L.eval_arm("W1raw_talk_vs_entry", talk_rows, entry_rows)
        arms["W2raw_length_matched"] = L.eval_arm(
            "W2raw_length_matched", talk_rows, trunc_rows)
        arms["W1raw_nonoise_talk_vs_entry"] = L.eval_arm(
            "W1raw_nonoise_talk_vs_entry", talk_nosig_rows, entry_rows)
        feat = {"W1sim_raw": L.top_features(talk_s_rows, entry_s_rows),
                "W1sim_nonoise": L.top_features(talk_sn_rows, entry_s_rows),
                "W1raw_raw": L.top_features(talk_rows, entry_rows)}
    else:
        feat = {}

    # ---------- E. 交叉诊断（§1.41 E 的 hint，n>=30） ----------
    diag = {}
    if pos_b and old_wiki_b and old_talk_clean19:
        vec, clf = _fit_texts([r["text"] for r in old_wiki_b] + [r["text"] for r in pos_b],
                              [0] * len(old_wiki_b) + [1] * len(pos_b))
        diag["old_head_fit"] = "pos 81 + old_wiki_main 39（简体 variant=zh-cn，与 §1.41 同口径）"
        diag["old_talk19"] = H._pstat(_proba(vec, clf, [r["clean"] for r in old_talk_clean19]))
        diag["old_wiki_main_insample"] = H._pstat(_proba(vec, clf, [r["text"] for r in old_wiki_b]))
        diag["pos_long_insample"] = H._pstat(_proba(vec, clf, [r["text"] for r in pos_b]))
        if pairs:
            diag["new_talk_on_old_head"] = H._pstat(_proba(vec, clf, [p["talk"] for p in pairs]))
            diag["new_talk_simp_on_old_head"] = H._pstat(
                _proba(vec, clf, [p["talk_simp"] for p in pairs]))
            diag["new_talk_simp_nonoise_on_old_head"] = H._pstat(
                _proba(vec, clf, [p["talk_simp_nonoise"] for p in pairs]))
            diag["new_talk_nonoise_on_old_head"] = H._pstat(
                _proba(vec, clf, [p["talk_nosig"] for p in pairs]))
            diag["new_entry_trad_on_old_head"] = H._pstat(
                _proba(vec, clf, [p["entry"] for p in pairs]))
            if new_ent_simp:
                diag["new_entry_simp_on_old_head"] = H._pstat(
                    _proba(vec, clf, [p["entry_simp"] for p in pairs]))
    if pos_b and entry_rows:
        vec2, clf2 = _fit_texts([r["text"] for r in entry_rows] + [r["text"] for r in pos_b],
                                [0] * len(entry_rows) + [1] * len(pos_b))
        diag["new_head_fit"] = ("pos 81（**简体**）+ new wiki entries %d（**繁体**）→ 简繁本身是变量，"
                                "只作参考" % len(entry_rows))
        diag["new_talk_on_new_head"] = H._pstat(_proba(vec2, clf2, [r["text"] for r in talk_rows]))
        diag["new_entry_insample"] = H._pstat(_proba(vec2, clf2, [r["text"] for r in entry_rows]))
        if old_talk_clean19:
            diag["old_talk19_on_new_head"] = H._pstat(
                _proba(vec2, clf2, [r["clean"] for r in old_talk_clean19]))

    # ---------- F. 口语特征密度 + 简繁画像 ----------
    profiles = {
        "talk_new_simp": L.summarize_profiles([p["talk_simp"] for p in pairs]) if pairs else None,
        "entry_new_simp": L.summarize_profiles([p["entry_simp"] for p in pairs]) if pairs else None,
        "talk_new_raw": L.summarize_profiles([p["talk"] for p in pairs]) if pairs else None,
        "entry_new_trad": L.summarize_profiles([p["entry"] for p in pairs]) if pairs else None,
    }
    scripts = {
        "pos_long_81": script_profile([r["text"] for r in pos_b]),
        "old_wiki_simp": script_profile([r["text"] for r in old_wiki_b]),
        "old_talk19": script_profile([r["clean"] for r in old_talk_clean19]),
        "new_talk_raw": script_profile([p["talk"] for p in pairs]) if pairs else None,
        "new_talk_simp": script_profile([p["talk_simp"] for p in pairs]) if pairs else None,
        "new_entry_trad": script_profile([p["entry"] for p in pairs]) if pairs else None,
        "new_entry_simp": script_profile([p["entry_simp"] for p in pairs]) if pairs else None,
    }

    # ---------- readout ----------
    def arm_field(name, field):
        return (arms.get(name) or {}).get(field)

    pair_n = len(pairs)
    diag_ = lambda k, f: (diag.get(k) or {}).get(f)  # noqa: E731
    f_sim = feat.get("W1sim_raw", {})
    pos_top_sim = [g["g"] for g in f_sim.get("pos_top", [])]
    ro = {
        "pos_n": len(pos_b),
        "old_wiki_n": len(old_wiki_b),
        "old_wiki_expected": 39,
        "old_talk_ge300_reproduced": len(old_talk_clean19),
        "old_talk_ge300_expected": old_talk_expected.get("clean_ge_300"),
        "titles_available": len(titles),
        "titles_tried": len(tried_titles),
        "talk_non_empty": new_talk_acc.get("non_empty"),
        "talk_clean_ge300": len(new_talk_ge),
        "pairs_n": pair_n,
        "pair_ge_30": pair_n >= PAIR_MIN,
        "W1sim_auc": arm_field("W1sim_talk_vs_entry", "mean_oof_auc"),
        "W1sim_len_auc": arm_field("W1sim_talk_vs_entry", "length_only_auc_seed0"),
        "W1sim_beats_length": arm_field("W1sim_talk_vs_entry", "head_beats_length_baseline"),
        "W2sim_auc": arm_field("W2sim_length_matched", "mean_oof_auc"),
        "W2sim_len_auc": arm_field("W2sim_length_matched", "length_only_auc_seed0"),
        "W1sim_nonoise_auc": arm_field("W1sim_nonoise_talk_vs_entry", "mean_oof_auc"),
        "W1sim_nonoise_len_auc": arm_field("W1sim_nonoise_talk_vs_entry",
                                           "length_only_auc_seed0"),
        "W1raw_auc": arm_field("W1raw_talk_vs_entry", "mean_oof_auc"),
        "W2raw_auc": arm_field("W2raw_length_matched", "mean_oof_auc"),
        "W1raw_nonoise_auc": arm_field("W1raw_nonoise_talk_vs_entry", "mean_oof_auc"),
        "W1sim_pos_top_artifact_grams": sum(
            1 for g in pos_top_sim if any(x in g.lower() for x in ("http", "://", "utc", "tp"))),
        "diag_old_talk19_mean": diag_("old_talk19", "mean"),
        "diag_old_talk19_share_ge_0.5": diag_("old_talk19", "share_ge_0.5"),
        "diag_new_talk_raw_mean": diag_("new_talk_on_old_head", "mean"),
        "diag_new_talk_raw_share_ge_0.5": diag_("new_talk_on_old_head", "share_ge_0.5"),
        "diag_new_talk_simp_mean": diag_("new_talk_simp_on_old_head", "mean"),
        "diag_new_talk_simp_share_ge_0.5": diag_("new_talk_simp_on_old_head", "share_ge_0.5"),
        "diag_new_talk_simp_nonoise_mean": diag_("new_talk_simp_nonoise_on_old_head", "mean"),
        "diag_new_talk_simp_nonoise_share_ge_0.5": diag_(
            "new_talk_simp_nonoise_on_old_head", "share_ge_0.5"),
        "diag_new_entry_trad_mean": diag_("new_entry_trad_on_old_head", "mean"),
        "diag_new_entry_trad_share_ge_0.5": diag_("new_entry_trad_on_old_head", "share_ge_0.5"),
        "diag_new_entry_simp_mean": diag_("new_entry_simp_on_old_head", "mean"),
        "diag_new_entry_simp_share_ge_0.5": diag_("new_entry_simp_on_old_head", "share_ge_0.5"),
        "sig_share_pairs": (round(sum(1 for p in pairs if p["has_sig"]) / max(1, pair_n), 4)
                            if pairs else None),
        "vote_share_pairs": (round(sum(1 for p in pairs if p["is_vote_page"]) / max(1, pair_n), 4)
                             if pairs else None),
        "talk_len_median": int(np.median([p["len_talk"] for p in pairs])) if pairs else None,
        "talk_simp_len_median": (int(np.median([len(p["talk_simp"]) for p in pairs]))
                                 if pairs else None),
        "entry_len_median": int(np.median([p["len_entry"] for p in pairs])) if pairs else None,
    }

    supply = {
        "category": CAT, "category_pages": cat_acc,
        "talk_titles_tried": len(tried_titles), "talk_batch": TALK_BATCH,
        "talk_fetch": new_talk_acc, "clean_ge_%d" % TALK_MIN_LEN: len(new_talk_ge),
        "talk_all_n": len(new_talk_all),
        "vote_page_share_all": (round(sum(1 for r in new_talk_all if r["is_vote_page"])
                                      / max(1, len(new_talk_all)), 4) if new_talk_all else None),
        "sig_share_all": (round(sum(1 for r in new_talk_all if r["has_sig"])
                                / max(1, len(new_talk_all)), 4) if new_talk_all else None),
        "len_clean_all": T.len_bucket([{"len": r["len_clean"]} for r in new_talk_all])
        if new_talk_all else {},
        "entry_fetch": new_ent_acc, "entry_criteria_rejected": dict(pair_rej),
        "talk_to_simplified": simp_acc,
        "pairs": pair_n, "per_title_requests": TALK_BATCH,
    }

    res = {
        "generated_from": "scripts/zh_wiki_talk_pair_probe.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "read_only": True,
        "collected_corpus": False,
        "data": {"genre_v9_zh": V9, "staging": STAGE,
                 "supply_report": "docs/zh_topic_written_neg_supply.json",
                 "prev_report": "docs/zh_register_source_holdout_probe.json"},
        "purpose": ("§1.41 D 留下的「同来源语域对供给 19<30 不算解决」：用 zh.wikipedia "
                    "Category:華語電影 把『同片：条目 ↔ 讨论页』配对扩到 n>=30，并补长度匹配"
                    "（条目截到同片讨论页长度）与去签名对照；再用 §1.41 同口径的头给新讨论页"
                    "打分（hint → 有样本量的观察）。只读，不落盘语料。"),
        "A_data": {"douban_long": db_acc, "old_wiki_entries": old_ent_acc,
                   "old_wiki_entries_rejected": dict(ent_rej),
                   "old_talk_fetch": old_talk_acc,
                   "new_entries_trad": new_ent_acc,
                   "new_entries_simp_for_diag": new_ent_simp_acc},
        "B_old_control": {
            "expected_from_1_41": {"non_empty": old_talk_expected.get("non_empty"),
                                   "clean_ge_300": old_talk_expected.get("clean_ge_300"),
                                   "sig_share": old_talk_expected.get("sig_share"),
                                   "vote_page_share": old_talk_expected.get("vote_page_share")},
            "reproduced": {"non_empty": old_talk_acc.get("non_empty"),
                           "clean_ge_300": len(old_talk_clean19),
                           "sig_share": (round(sum(1 for r in old_talk_rows if r["has_sig"])
                                               / max(1, len(old_talk_rows)), 4)
                                         if old_talk_rows else None),
                           "vote_page_share": (round(sum(1 for r in old_talk_rows
                                                         if r["is_vote_page"])
                                                     / max(1, len(old_talk_rows)), 4)
                                               if old_talk_rows else None)},
        },
        "C_new_supply": supply,
        "D_arms": arms,
        "E_diag": diag,
        "F_features": feat,
        "G_profiles": profiles,
        "H_scripts": scripts,
        "readout": ro,
        "does_not_change": ("不改中文 A/B/C 决策、不改 §7 门禁、不改 claim_gate、不动 genre_v9_zh 与暂存、"
                            "不落盘语料、不落盘 ckpt、不接入 detect()"),
        "caveats": [
            "**只读**：长评/维基条目/讨论页只在内存里；报告只留计数/分位/分数/特征片段，不留正文",
            "**讨论页是「讨论体/半口语」不是豆瓣短评那种口语** → 这一对只能证明"
            "『同一来源 zh.wikipedia、同片、只换页面类型』可判，**仍不得宣称学到了口语 vs 书面的语域轴**",
            "负类只有**一个来源类型**（维基条目，百科体）→ 「同来源」成立但「多来源书面」不成立；"
            "§1.41 的迁移矩阵已经说明头是边界相对的（拿训练那批像不像比）",
            "W2 长度匹配是**条目取前缀**（`entry[:len(talk)]`），不是排版对等；它只回答"
            "『长度是不是唯一解释』，不是第二种评估",
            "**W1 的正面 top15 全是 `http`/`://`/`utc)` 这类噪声**（讨论页里的原始链接 + 签名时间戳）"
            "→ W1 的 AUC 有 URL/时间戳成分；W1s 把 URL/时间戳/签名记号一起去掉后才是文体信号",
            "**简繁是隐藏变量**：§1.38–§1.41 的维基条目走 `variant=zh-cn`（简体）而讨论页是 raw "
            "wikitext，而 extracts 不传 variant 时默认返回**繁体**（实测：讨论页 80% 简体、"
            "不转换条目 80% 繁体）→ 旧轮的讨论页打分 hint（mean 0.5651）里混了简繁差。"
            "本轮主口径（W1sim/W2sim/W1sim_nonoise）两侧都用 `action=parse variant=zh-cn` 转简体；"
            "`W1raw*` 是未统一的稳健性对照",
            "W1sim 的正面特征表也要读：若不干净（`--`/`（`/`条目` 之类记号），AUC 只是把这堆记号"
            "当文体了 —— 所以一定要和 W1sim_nonoise（去 URL/时间戳/签名记号）一起看",
            "把讨论页用 `action=parse` 转简体是**内容改写**（转换器会改个别词形），只影响讨论页侧的"
            "文本形态，不影响结论方向；转换失败/degenerate 的条数记在 C_new_supply.talk_to_simplified",
            "讨论页混 DYK/GA 评选投票页与签名时间戳（比例见 readout）→ W1s 去签名对照必须同读；"
            "签名/投票残留若仍在，只能当文体线索",
            "§1.41 旧讨论页 19 条的供给数字必须逐位复现（38 非空 / 19 ≥300 / sig 0.6316 / vote 0.1842）；"
            "诊断分数（0.5651）是否逐位复现随条目是否是简体版而变 —— 两版都记在 E_diag 里",
            "特征表只说明『头读的是什么词』，不构成语域证据；长度规则 F1 是 in-sample 上限",
            "样本量：<30 只记观察（§7 精神）；达到 30 也只是把 §1.41 的 hint 升为观察，不是立项依据",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("pos=%d old_wiki=%d old_talk_ge300=%d (expect %s)"
          % (len(pos_b), len(old_wiki_b), len(old_talk_clean19),
             old_talk_expected.get("clean_ge_300")))
    print("cat titles=%d tried=%d talk non_empty=%d clean>=300=%d pairs=%d rej=%s"
          % (len(titles), len(tried_titles), new_talk_acc.get("non_empty"),
             len(new_talk_ge), pair_n, dict(pair_rej)))
    for k, v in arms.items():
        print("%-32s auc=%.4f len_auc=%.4f beats_len=%s"
              % (k, v["mean_oof_auc"], v["length_only_auc_seed0"],
                 v["head_beats_length_baseline"]))
    print("diag:", json.dumps(diag, ensure_ascii=False)[:1800])
    print("scripts:", json.dumps(scripts, ensure_ascii=False))
    print("profiles:", json.dumps(profiles, ensure_ascii=False))
    print("readout:", json.dumps(ro, ensure_ascii=False))
    print("wrote %s (%.1fs)" % (os.path.abspath(args.out), res["elapsed_s"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
