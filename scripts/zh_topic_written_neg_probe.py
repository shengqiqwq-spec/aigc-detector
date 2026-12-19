# -*- coding: utf-8 -*-
"""题材匹配的「长书面」负类：供给审计 + 口语/书面二分类头对照（只读，回检#31）

背景（回检#30，§1.36）：
- 上轮把「长口语正样本」缺口解决了（豆瓣影评长评 114 条，中位 1313 字、43 部片）：
  长度混淆解除（length-only AUC 0.9986 → 0.6546 / 0.2021），
  但**题材匹配负类**（v2ex movie/tv 105 条）把 AUC 从 0.9857 打到 **0.8962**（−9 点），
  且正面权重里有 `监狱`（肖申克）→ 题材泄漏真实存在。
- §1.36 D 记的新缺口：**题材匹配的长书面负类**（同题材、书面体、长文）—— 盘上没有。

本轮只读回答两件事：
A. 供给：盘上有多少？网上能不能拿到「同题材 + 书面 + 够长」的中文电影批评/条目？
   - 盘上：genre_v9_zh 的 v2ex:movie / v2ex:tv 人类行按长度分桶（≥500 / ≥800）
   - 网 1：光明网 文艺评论/文化/新闻 三个频道首页 → 文章正文 → 电影题材 + 长 + 书面
   - 网 2：中文维基百科 —— 与豆瓣长评**同一部片**的条目正文（同片对照，题材完全匹配）
B. 头对照（char(2,5) TF-IDF + LR(C=10, balanced)、分组 5 折 OOF、种子 0/1/2，口径同 §1.35/§1.36）：
   - H1 控制 = §1.35 现状（短评 150 vs 书面 553）→ 必须逐位复现 0.9916 / 0.9986 / 143
   - H4 控制 = §1.36 题材匹配（长评 114 vs v2ex movie/tv 105）→ 复现 0.8962
   - H6 = 长评 vs 光明网影评（书面影评，同题材）
   - H7 = 长评 vs 维基同片条目（书面百科，同片）
   - H8 = 同 H7，但**分组键对齐到影片**（正负同一部片同一折）→ 训练时看不到该片任何一侧

只给数字，不替主人拍板中文 A/B/C；不改冻结切分 / 规则 / claim_gate / detect()；不落盘语料。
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

import zh_long_colloquial_probe as L  # noqa: E402  （复用 §1.35/§1.36 同口径的评估器）

ROOT = L.ROOT
V9 = L.V9
STAGE = L.STAGE
OUT = os.path.join(ROOT, "docs", "zh_topic_written_neg_probe.json")

UA_DESKTOP = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
UA_WIKI = "aigc-detector-probe/1.0 (research; contact: 2046568808@qq.com)"

# ---- 供给判据 ----
FILM_CORE = ["电影", "影片", "影评", "票房", "观影", "院线", "银幕", "影院", "上映", "排片"]
GMW_FILM_CORE_MIN = 3          # 正文里至少出现 3 个不同的「电影核心词」才算影评（挡掉戏剧/舞台稿）
GMW_CHANNELS = [
    ("wenyi", "https://wenyi.gmw.cn/"),
    ("culture", "https://culture.gmw.cn/"),
    ("news", "https://news.gmw.cn/"),
]
DOC_MIN, DOC_MAX = 500, 8000   # 「长」：≥500 字；>8000 多为专题/公报
MIN_CJK = 200
WIKI_MIN, WIKI_MAX = 500, 20000   # 8000 会砍掉一半成片条目（肖申克 18347 字）→ 提高上限
WIKI_CJK_MIN = 200
WIKI_TITLE_SUFFIXES = ["", " (电影)", " (電影)", " (影片)", " (纪录片)", " (紀錄片)",
                       " (中国大陆电影)", " (香港电影)"]
WIKI_STOP_PREFIXES = ("参考", "注释", "外部链接", "参考文献", "参见", "注释与参考", "註釋", "參考")
WIKI_DISAMBIG_HINTS = ("可以指", "可能指", "消歧義", "消歧义")
GMW_CHANNEL_GROUP = "gmw:film"  # 分组键 = gmw:film:<doc_id % 10>


def disk_supply(v9_human):
    """盘上「题材匹配的人类行」按长度分桶（§1.36 的负类就是 v2ex:movie / v2ex:tv）。"""
    topic = [r for r in v9_human if r["gkey"] in ("v2ex:movie", "v2ex:tv")]
    lens = sorted(len(r["text"]) for r in topic)
    out = {
        "source": "genre_v9_zh 人类行 gkey in (v2ex:movie, v2ex:tv)",
        "n": len(lens),
        "median": int(np.median(lens)) if lens else 0,
        "min": lens[0] if lens else 0,
        "max": lens[-1] if lens else 0,
        "ge_500": sum(1 for x in lens if x >= 500),
        "ge_800": sum(1 for x in lens if x >= 800),
        "ge_1000": sum(1 for x in lens if x >= 1000),
    }
    out["enough_for_arm"] = out["ge_800"] >= 30
    out["note"] = ("盘上同题材人类行只有 %d 条 ≥800 字（§1.36 的 neg 105 条中位 258）→ "
                   "造不出 ≥30 条的「同题材长书面」负类，必须走网上供给" % out["ge_800"])
    return out


# ---------------------------------------------------------------- 光明网供给
def gmw_collect(sess, sleep=0.1):
    """三个频道首页 → content 链 → 抽正文 <p> → 电影题材 + 长 + 汉字够 → 收。"""
    import requests  # noqa: F401

    acc = {"channels": [], "links": 0, "fetched": 0, "fetch_err": 0,
           "rejected": {}, "accepted": 0}
    links = {}
    for name, url in GMW_CHANNELS:
        try:
            r = sess.get(url, timeout=15)
            r.encoding = "utf-8"
            found = 0
            for href, ti in re.findall(
                    r'<a[^>]+href=["\']([^"\']*content_\d+\.htm)["\'][^>]*>(.*?)</a>',
                    r.text, re.S):
                ti = re.sub(r"<[^>]+>", "", ti).strip()
                if len(ti) < 4:
                    continue
                if href.startswith("//"):
                    href = "https:" + href
                elif href.startswith("/"):
                    href = "https://www.gmw.cn" + href
                elif not href.startswith("http"):
                    href = url.rstrip("/") + "/" + href
                if href not in links:
                    links[href] = (ti, name)
                    found += 1
            acc["channels"].append({"name": name, "url": url, "status": r.status_code,
                                    "new_links": found})
        except Exception as e:  # noqa: BLE001
            acc["channels"].append({"name": name, "url": url, "status": None,
                                    "new_links": 0,
                                    "err": "%s: %s" % (type(e).__name__, e)})
        time.sleep(sleep)

    acc["links"] = len(links)
    rows, rejected, seen_text = [], collections.Counter(), set()
    film_topic = 0
    for url, (title, channel) in links.items():
        try:
            r = sess.get(url, timeout=12)
            r.encoding = "utf-8"
            acc["fetched"] += 1
        except Exception:  # noqa: BLE001
            acc["fetch_err"] += 1
            continue
        ps = re.findall(r"<p[^>]*>(.*?)</p>", r.text, re.S)
        ps = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", p)).strip() for p in ps]
        ps = [p for p in ps if len(p) >= 15 and "分享微信好友" not in p]
        text = "\n".join(ps)
        n = len(text)
        core_hits = sum(1 for w in FILM_CORE if w in text)
        if core_hits < GMW_FILM_CORE_MIN:
            rejected["not_film_topic"] += 1
            continue
        film_topic += 1
        if n < DOC_MIN:
            rejected["too_short"] += 1
            continue
        if n > DOC_MAX:
            rejected["too_long"] += 1
            continue
        if L.cjk_n(text) < MIN_CJK:
            rejected["too_few_cjk"] += 1
            continue
        key = L.norm_ws(text)
        if key in seen_text:
            rejected["dup"] += 1
            continue
        seen_text.add(key)
        m_id = re.search(r"content_(\d+)", url)
        doc_id = m_id.group(1) if m_id else str(len(rows) + 1)
        rows.append({
            "text": text, "len": n, "title": title, "channel": channel,
            "doc_id": doc_id, "url": url, "film_core_hits": core_hits,
            "gkey": "%s:%d" % (GMW_CHANNEL_GROUP, int(doc_id) % 10),
        })
        time.sleep(sleep)

    acc["film_topic_articles"] = film_topic
    acc["rejected"] = dict(rejected)
    acc["accepted"] = len(rows)
    return rows, acc


# ---------------------------------------------------------------- 维基同片条目
def _wiki_extract_one(sess, cand):
    """单个候选标题 → 纯文本 extract；不存在 / 消歧义 / 拿不到正文 → None。

    必须带 converttitles=1 + variant=zh-cn：豆瓣标题是简体，中文维基的影片条目
    大量是繁体（`霸王別姬 (電影)`），只按简体字面匹配会漏掉一半以上（首跑 43 部片只命中 6 部）。
    """
    base = "https://zh.wikipedia.org/w/api.php"
    try:
        r = sess.get(base, timeout=15, params={
            "action": "query", "prop": "extracts", "explaintext": 1, "titles": cand,
            "format": "json", "redirects": 1, "exlimit": 1,
            "converttitles": 1, "variant": "zh-cn"})
        pages = (r.json().get("query") or {}).get("pages") or {}
        pg = list(pages.values())[0] if pages else {}
        if "missing" in pg:
            return None
        real = pg.get("title") or cand
        txt = pg.get("extract") or ""
        if not txt:
            return None
        if any(h in txt[:400] for h in WIKI_DISAMBIG_HINTS) or "消歧" in real:
            return None
        return {"pageid": pg.get("pageid"), "title": real, "raw": txt}
    except Exception:  # noqa: BLE001
        return None


def _wiki_search_fallback(sess, title):
    """后缀候选都没命中时用站内搜索兜底（例：`美丽人生` → `美麗人生 (意大利電影)`）。"""
    base = "https://zh.wikipedia.org/w/api.php"
    try:
        r = sess.get(base, timeout=15, params={
            "action": "query", "list": "search", "srsearch": title + " 电影",
            "srlimit": 3, "format": "json"})
        hits = [x["title"] for x in ((r.json().get("query") or {}).get("search") or [])]
    except Exception:  # noqa: BLE001
        return None
    for t in hits:
        if len(set(t) & set(title)) < 2:
            continue                    # 标题不沾边（同名人物/电视台）→ 跳过
        got = _wiki_extract_one(sess, t)
        if got:
            return got
    return None


def wiki_fetch_extract(sess, title):
    """取一个维基条目的纯文本；不存在/消歧义/过短 → None。"""
    for cand in [title] + [title + s for s in WIKI_TITLE_SUFFIXES if s]:
        got = _wiki_extract_one(sess, cand)
        if got:
            return got
    return _wiki_search_fallback(sess, title)


def wiki_clean(raw):
    """去掉章节标题行与「参考/外部链接」之后的尾巴 —— 只留正文段落。"""
    lines = [x.strip() for x in raw.split("\n")]
    keep = []
    for ln in lines:
        if any(ln.startswith(p) for p in WIKI_STOP_PREFIXES):
            break
        if len(ln) < 15 and not re.search(r"[。，；]", ln):
            continue            # 章节标题 / 空行 / 列表项
        if re.match(r"^==+.*==+$", ln):
            continue
        keep.append(ln)
    return "\n".join(keep).strip()


def wiki_collect(sess, subjects, sleep=0.15):
    """subjects: [(subject_id, subject_title)] → 与豆瓣长评同片的维基条目。"""
    acc = {"subjects": len(subjects), "tried": 0, "no_page": 0, "err": 0,
           "rejected": {}, "accepted": 0}
    rows, rejected, seen_text = [], collections.Counter(), set()
    for sid, title in subjects:
        acc["tried"] += 1
        got = wiki_fetch_extract(sess, title)
        time.sleep(sleep)
        if not got:
            acc["no_page"] += 1
            continue
        txt = wiki_clean(got["raw"])
        n = len(txt)
        if n < WIKI_MIN:
            rejected["too_short"] += 1
            continue
        if n > WIKI_MAX:
            rejected["too_long"] += 1
            continue
        if L.cjk_n(txt) < WIKI_CJK_MIN:
            rejected["too_few_cjk"] += 1
            continue
        if sum(1 for w in FILM_CORE if w in txt) < 2:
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


# ---------------------------------------------------------------- 豆瓣长评复取（与 §1.36 同口径 + 记片名）
def probe_douban_long(sess, sleep, max_detail):
    acc = {"list_requests": [], "detail_requests": 0, "detail_ok": 0, "detail_err": 0,
           "errors": [], "rejected": {}}

    def list_page(url, label):
        try:
            r = sess.get(url, timeout=15)
            if "rexxar" in url:
                try:
                    ids = [str(x["id"]) for x in (r.json().get("reviews") or [])]
                except Exception:  # noqa: BLE001
                    ids = []
            else:
                ids = re.findall(r"/review/(\d+)/", r.text)
            acc["list_requests"].append({"label": label, "status": r.status_code,
                                         "ids": len(set(ids))})
            return list(set(ids))
        except Exception as e:  # noqa: BLE001
            acc["list_requests"].append({"label": label, "status": None, "ids": 0})
            acc["errors"].append({"label": label, "err": "%s: %s" % (type(e).__name__, e)})
            return []

    ids_all = []
    for start in L.BEST_PAGES:
        ids_all += list_page("https://movie.douban.com/review/best/?start=%d" % start,
                             "best:%d" % start)
    for mid in L.BEST_MOVIES:
        ids_all += list_page(
            "https://m.douban.com/rexxar/api/v2/movie/%s/reviews?count=%d&start=0"
            % (mid, L.MOVIE_REVIEWS_COUNT), "movie:%s" % mid)
    seen_ids, ids = set(), []
    for i in ids_all:
        if i not in seen_ids:
            seen_ids.add(i)
            ids.append(i)

    rows, rejected, seen_text = [], collections.Counter(), set()
    for rid in ids[:max_detail]:
        acc["detail_requests"] += 1
        try:
            r = sess.get("https://m.douban.com/rexxar/api/v2/review/%s" % rid, timeout=15)
            if r.status_code != 200:
                acc["detail_err"] += 1
                rejected["http_%s" % r.status_code] += 1
                continue
            d = r.json()
        except Exception as e:  # noqa: BLE001
            acc["detail_err"] += 1
            acc["errors"].append({"review": rid, "err": "%s: %s" % (type(e).__name__, e)})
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
        rows.append({
            "text": text, "len": n, "rid": rid,
            "subject_id": str(subj.get("id") or "unknown"),
            "subject_title": subj.get("title") or "",
            "gkey": "douban_review:%s" % (subj.get("id") or "unknown"),
        })
        time.sleep(sleep)
    acc["rejected"] = dict(rejected)
    acc["accepted"] = len(rows)
    acc["pass_rate"] = round(len(rows) / max(1, acc["detail_requests"]), 4)
    acc["ids_unique"] = len(ids)
    return rows, acc


def len_bucket(rows):
    lens = np.array([r["len"] for r in rows]) if rows else np.array([0])
    return {"n": len(rows), "min": int(lens.min()), "median": int(np.median(lens)),
            "max": int(lens.max())}


def clean_text(t):
    """HTML 实体还原 + 全空白折叠成单空格。

    **必须做**：豆瓣长评 `content` 字段里带 `&nbsp;` 等实体，旧的 strip_html 只剥标签、
    不还原实体 → 特征表正面 top15 出现 `p;&nb` / `nbsp` / `&n`，头学的是实体残留
    （见 E_cleanup_defect），不是语域。三批文本用**同一个** clean_text 才可比。
    """
    return L.norm_ws(html.unescape(t).replace("\u00a0", " "))


def clean_rows(rows):
    return [dict(r, text=clean_text(r["text"]), len=len(clean_text(r["text"]))) for r in rows]


def entity_share(rows):
    """样本里带 HTML 实体 / 不换行空格的比例（缺陷规模）。"""
    if not rows:
        return 0.0
    hit = sum(1 for r in rows
              if re.search(r"&[a-zA-Z#]+;", r["text"]) or "\u00a0" in r["text"])
    return round(hit / len(rows), 4)


def main():
    ap = argparse.ArgumentParser(
        description="题材匹配长书面负类的供给审计 + 口语/书面头对照（只读）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--sleep", type=float, default=L.DETAIL_SLEEP)
    ap.add_argument("--max-detail", type=int, default=130)
    ap.add_argument("--skip-wiki", action="store_true")
    ap.add_argument("--skip-gmw", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    import requests

    # ---------- 盘上基准（与 §1.35/§1.36 同口径） ----------
    pos_short = L.load_jsonl(os.path.join(STAGE, "douban_short.jsonl"))
    v9 = []
    for name in ("train", "val", "test"):
        for r in L.load_jsonl(os.path.join(V9, name + ".jsonl")):
            r["_split"] = name
            v9.append(r)
    v9_human = [r for r in v9 if r["is_ai"] == 0]
    neg = [r for r in v9_human if r["top"] != "colloquial"]       # 书面 553
    neg_topic = [r for r in neg if r["gkey"] in ("v2ex:movie", "v2ex:tv")]  # 105
    disk = disk_supply(v9_human)

    # ---------- 豆瓣长评复取（正类，必须与 §1.36 可比） ----------
    sess_d = requests.Session()
    sess_d.headers.update({"User-Agent": L.UA, "Referer": L.REFERER})
    long_rows, db_acc = probe_douban_long(sess_d, sleep=args.sleep,
                                          max_detail=args.max_detail)
    subjects, seen_s = [], set()
    for r in long_rows:
        if r["subject_id"] not in seen_s and r["subject_title"]:
            seen_s.add(r["subject_id"])
            subjects.append((r["subject_id"], r["subject_title"]))

    # ---------- 光明网：同题材（电影）长书面影评 ----------
    sess_g = requests.Session()
    sess_g.headers.update({"User-Agent": UA_DESKTOP})
    if args.skip_gmw:
        gmw_rows, gmw_acc = [], {"skipped": True, "accepted": 0}
    else:
        gmw_rows, gmw_acc = gmw_collect(sess_g)

    # ---------- 维基百科：与豆瓣长评同片的条目 ----------
    sess_w = requests.Session()
    sess_w.headers.update({"User-Agent": UA_WIKI})
    if args.skip_wiki or not subjects:
        wiki_rows, wiki_acc = [], {"skipped": True, "accepted": 0}
    else:
        wiki_rows, wiki_acc = wiki_collect(sess_w, subjects)

    # ---------- 特征对照（口语标记密度） ----------
    markers = {
        "douban_short_150": L.summarize_profiles([r["text"] for r in pos_short]),
        "douban_long": L.summarize_profiles([r["text"] for r in long_rows]),
        "v2ex_written_553": L.summarize_profiles([r["text"] for r in neg]),
        "gmw_film_criticism": (L.summarize_profiles([r["text"] for r in gmw_rows])
                               if gmw_rows else None),
        "wiki_film_entries": (L.summarize_profiles([r["text"] for r in wiki_rows])
                              if wiki_rows else None),
    }

    # ---------- 头对照（raw = 照 §1.36 口径不清洗；*c = HTML 实体还原 + 空白折叠后） ----------
    long_c = clean_rows(long_rows)
    gmw_c = clean_rows(gmw_rows)
    wiki_c = clean_rows(wiki_rows)
    arms = []
    arms.append(L.eval_arm("H1_short_only", pos_short, neg))            # §1.35 控制
    arms.append(L.eval_arm("H4_long_vs_topic_matched_neg", long_rows, neg_topic))  # §1.36 控制
    arms.append(L.eval_arm("H4c_long_vs_topic_neg_cleaned", long_c, neg_topic))
    if gmw_rows:
        arms.append(L.eval_arm("H6_long_vs_gmw_film_criticism", long_rows, gmw_rows))
        arms.append(L.eval_arm("H6c_long_vs_gmw_cleaned", long_c, gmw_c))
    if wiki_rows:
        arms.append(L.eval_arm("H7_long_vs_wiki_same_film", long_rows, wiki_rows))
        # H8：分组键对齐到影片 —— 同一部片的「豆瓣长评 + 维基条目」同在一折
        wiki_aligned = [dict(r, gkey="douban_review:%s" % r["subject_id"]) for r in wiki_rows]
        arms.append(L.eval_arm("H8_long_vs_wiki_film_aligned_groups", long_rows, wiki_aligned))
        arms.append(L.eval_arm("H7c_long_vs_wiki_cleaned", long_c, wiki_c))
        wiki_aligned_c = [dict(r, gkey="douban_review:%s" % r["subject_id"]) for r in wiki_c]
        arms.append(L.eval_arm("H8c_long_vs_wiki_aligned_cleaned", long_c, wiki_aligned_c))
    head = {a["arm"]: a for a in arms}

    feat = {}
    if gmw_rows:
        feat["H6_long_vs_gmw_film_criticism"] = L.top_features(long_rows, gmw_rows)
        feat["H6c_long_vs_gmw_cleaned"] = L.top_features(long_c, gmw_c)
    if wiki_rows:
        feat["H7_long_vs_wiki_same_film"] = L.top_features(long_rows, wiki_rows)
        feat["H7c_long_vs_wiki_cleaned"] = L.top_features(long_c, wiki_c)

    # ---------- E. HTML 实体缺陷（§1.36 的口径里没还原实体） ----------
    empty_feat = {"pos_top": [], "neg_top": []}
    h6_raw_feat = feat.get("H6_long_vs_gmw_film_criticism", empty_feat)
    h7_raw_feat = feat.get("H7_long_vs_wiki_same_film", empty_feat)
    h6_c_feat = feat.get("H6c_long_vs_gmw_cleaned", empty_feat)
    h7_c_feat = feat.get("H7c_long_vs_wiki_cleaned", empty_feat)

    def _entity_grams(f):
        grams = [x["g"] for x in f["pos_top"]]
        return [g for g in grams if re.search(r"&[a-zA-Z#]*|nbsp|sp;", g)]

    cleanup = {
        "finding": ("豆瓣长评 content 里的 `&nbsp;` 实体没被还原（L.strip_html 只剥标签）→ "
                    "raw 臂的特征表正面 top15 直接是实体残留 → 高 AUC 里有【排版】成分，不能读成语域"),
        "entity_share": {"douban_long_raw": entity_share(long_rows),
                         "gmw_raw": entity_share(gmw_rows),
                         "wiki_raw": entity_share(wiki_rows)},
        "raw_pos_top_entity_grams": {
            "H6": _entity_grams(h6_raw_feat), "H7": _entity_grams(h7_raw_feat)},
        "cleaned_pos_top_entity_grams": {
            "H6": _entity_grams(h6_c_feat), "H7": _entity_grams(h7_c_feat)},
        "fix": "clean_text = html.unescape + \\u00a0→空格 + 空白折叠成单空格，三批文本同一个函数",
        "note": ("§1.36 的 H2–H5 也没还原实体（同一采集路径）→ 其数字同样带这层污染；"
                 "本轮只对 §1.36 的 H4 控制做了 raw vs cleaned 双跑来量化"),
    }

    h1 = head["H1_short_only"]
    h4 = head["H4_long_vs_topic_matched_neg"]
    h6 = head.get("H6_long_vs_gmw_film_criticism")
    h7 = head.get("H7_long_vs_wiki_same_film")
    h8 = head.get("H8_long_vs_wiki_film_aligned_groups")
    h4c = head["H4c_long_vs_topic_neg_cleaned"]
    h6c = head.get("H6c_long_vs_gmw_cleaned")
    h7c = head.get("H7c_long_vs_wiki_cleaned")
    h8c = head.get("H8c_long_vs_wiki_aligned_cleaned")

    res = {
        "generated_from": "scripts/zh_topic_written_neg_probe.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "read_only": True,
        "collected_corpus": False,
        "data": {"genre_v9_zh": V9, "staging": STAGE},
        "purpose": ("§1.36 记的新缺口：题材匹配的**长书面负类**（同题材、书面体、长文）。"
                    "本报告量：① 盘上/网上供给；② 同题材长书面负类进来后，口语/书面头"
                    "能否在「题材 + 长度」都匹配时仍分开两类。只读，不落盘语料。"),
        "control_vs_1_35": {
            "expected_from_1_35": {"mean_oof_auc": 0.9916, "length_only_auc": 0.9986,
                                   "length_rule_f1": 0.9899, "length_rule_cutoff": 143},
            "measured_H1": {"mean_oof_auc": h1["mean_oof_auc"],
                            "length_only_auc": h1["length_only_auc_seed0"],
                            "length_rule_f1": h1["length_rule_best"]["f1"],
                            "length_rule_cutoff": h1["length_rule_best"]["cutoff_len"]},
        },
        "control_vs_1_36": {
            "expected_from_1_36": {"H4_mean_oof_auc": 0.8962, "H4_length_only_auc": 0.073,
                                   "long_n": 114, "H4_neg_n": 105},
            "measured": {"long_n": len(long_rows),
                         "H4_mean_oof_auc": h4["mean_oof_auc"],
                         "H4_length_only_auc": h4["length_only_auc_seed0"],
                         "H4_neg_n": h4["neg_n"]},
        },
        "A_supply": {
            "disk": disk,
            "douban_long_refetch": {"accepted": db_acc["accepted"],
                                    "detail_requests": db_acc["detail_requests"],
                                    "detail_err": db_acc["detail_err"],
                                    "pass_rate": db_acc["pass_rate"]},
            "gmw": {
                "source": "光明网 文艺评论/文化/新闻 频道首页 → 文章 <p> 正文",
                "channels": gmw_acc.get("channels"),
                "links": gmw_acc.get("links"), "fetched": gmw_acc.get("fetched"),
                "fetch_err": gmw_acc.get("fetch_err"),
                "film_topic_articles": gmw_acc.get("film_topic_articles"),
                "criteria": {"film_core_min": GMW_FILM_CORE_MIN, "len_min": DOC_MIN,
                             "len_max": DOC_MAX, "min_cjk": MIN_CJK,
                             "group_key": GMW_CHANNEL_GROUP + ":<doc_id % 10>"},
                "rejected": gmw_acc.get("rejected"),
                "accepted": len(gmw_rows),
                "len": len_bucket(gmw_rows),
                "channels_kept": dict(collections.Counter(r["channel"] for r in gmw_rows)),
            },
            "wiki": {
                "source": "中文维基百科（与豆瓣长评同片的条目，explaintext 纯文本）",
                "subjects": wiki_acc.get("subjects"), "tried": wiki_acc.get("tried"),
                "no_page": wiki_acc.get("no_page"), "rejected": wiki_acc.get("rejected"),
                "criteria": {"len_min": WIKI_MIN, "len_max": WIKI_MAX,
                             "min_cjk": WIKI_CJK_MIN, "disambig_skipped": True,
                             "group_key": "wiki:<subject_id>"},
                "accepted": len(wiki_rows), "len": len_bucket(wiki_rows),
                "matched_films": len({r["subject_id"] for r in wiki_rows}),
                "matched_film_titles": [r["title"] for r in wiki_rows],
            },
        },
        "B_markers": markers,
        "C_head_arms": head,
        "D_feature_diagnostic": feat,
        "E_cleanup_defect": cleanup,
        "readout": {
            "disk_topic_long_written_n": disk["ge_800"],
            "disk_enough_for_arm": disk["enough_for_arm"],
            "gmw_film_n": len(gmw_rows),
            "gmw_median_len": gmw_acc.get("accepted") and len_bucket(gmw_rows)["median"],
            "wiki_film_n": len(wiki_rows),
            "wiki_median_len": wiki_acc.get("accepted") and len_bucket(wiki_rows)["median"],
            "H1_reproduced": (
                h1["mean_oof_auc"] == 0.9916 and h1["length_only_auc_seed0"] == 0.9986
                and h1["length_rule_best"]["cutoff_len"] == 143),
            "H4_reproduced": (h4["mean_oof_auc"] == 0.8962),
            "H4_mean_auc": h4["mean_oof_auc"],
            "H4c_cleaned_auc": h4c["mean_oof_auc"],
            "H6_auc": h6["mean_oof_auc"] if h6 else None,
            "H6_length_auc": h6["length_only_auc_seed0"] if h6 else None,
            "H6_neg_n": h6["neg_n"] if h6 else None,
            "H6c_cleaned_auc": h6c["mean_oof_auc"] if h6c else None,
            "H7_auc": h7["mean_oof_auc"] if h7 else None,
            "H7_length_auc": h7["length_only_auc_seed0"] if h7 else None,
            "H7_neg_n": h7["neg_n"] if h7 else None,
            "H7c_cleaned_auc": h7c["mean_oof_auc"] if h7c else None,
            "H8_aligned_auc": h8["mean_oof_auc"] if h8 else None,
            "H8_length_auc": h8["length_only_auc_seed0"] if h8 else None,
            "H8c_aligned_cleaned_auc": h8c["mean_oof_auc"] if h8c else None,
            "raw_pos_top_entity_gram_counts": {
                "H6": len(cleanup["raw_pos_top_entity_grams"]["H6"]),
                "H7": len(cleanup["raw_pos_top_entity_grams"]["H7"])},
            "cleaned_pos_top_entity_gram_counts": {
                "H6": len(cleanup["cleaned_pos_top_entity_grams"]["H6"]),
                "H7": len(cleanup["cleaned_pos_top_entity_grams"]["H7"])},
        },
        "does_not_change": ("不改 §1.11 E 的 A/B/C 决策状态、不改 §7 门禁、不改 claim_gate、"
                            "不动 genre_v9_zh 与暂存、不落盘语料、不落盘 ckpt、不接入 detect()"),
        "caveats": [
            "**本报告不落盘任何语料**：三批文本只在内存里用于统计与 OOF；报告只留计数/分位/特征密度/标题",
            "评分口径同 §1.35/§1.36（char(2,5) TF-IDF + LR(C=10, balanced)、分组 5 折 OOF、种子 0/1/2）；"
            "H1 逐位复现 0.9916 / 0.9986 / 143；H4 不是逐位复现——豆瓣长评源会滚动（见下）",
            "**H4 控制复现只有容差**：豆瓣长评是每次现取的，同一 130 个详情请求三次复取得到 114/114/112 条"
            "→ H4 0.8962 → 0.8954–0.8986（±0.003 漂移）→ 要正式并入必须落盘冻结 id 列表",
            "**raw 臂有排版污染**：豆瓣长评 content 里的 `&nbsp;` 没还原 → raw 特征表正面 top15 是 `p;&nb` 等实体残留；"
            "必须读 *c 臂（clean_text 后），raw 臂只用来显示缺陷规模",
            "光明网影评是**报刊体影评**（书面、第三人称、评论体），维基条目是**百科体**（书面、说明文）—— "
            "两者都是「书面」，但都不是豆瓣长评那种「个人影评」写法；语域轴的负类只能是「书面」，不能当成「另一种影评」",
            "维基条目里可能有译者/机器翻译成分（无法逐条鉴别）→ wiki 负类要按「来源单一 + 无人工复核」读",
            "光明网负类只有**一个站点**（3 个频道）、分组键是 doc_id 的 10 分片（不是自然分组）→ "
            "分组 OOF 只防同文档泄漏，不测跨来源泛化",
            "负类条数 n=9（光明网）/ 17（维基）都 <30 → 只能记 ⚠️观察，不得据此说「头学会了语域」",
            "长度规则 best_cutoff_length_rule 的截断是在同一批样本上挑的 → in-sample 上限，不是模型成绩",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("disk topic long(>=800)=%d | gmw=%d(med %s) | wiki=%d(med %s) | long=%d"
          % (disk["ge_800"], len(gmw_rows),
             res["A_supply"]["gmw"]["len"]["median"] if gmw_rows else "-",
             len(wiki_rows),
             res["A_supply"]["wiki"]["len"]["median"] if wiki_rows else "-",
             len(long_rows)))
    for k, a in head.items():
        print("%-36s n_pos=%3d neg=%3d auc=%.4f len_auc=%.4f gap=%+.4f"
              % (k, a["pos_n"], a["neg_n"], a["mean_oof_auc"],
                 a["length_only_auc_seed0"], a["auc_gap_vs_length"]))
    print("wrote %s (%.1fs)" % (os.path.abspath(args.out), res["elapsed_s"]))


if __name__ == "__main__":
    main()
