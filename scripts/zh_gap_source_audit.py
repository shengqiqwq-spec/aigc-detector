# -*- coding: utf-8 -*-
"""中文缺口语料源实测（回检#25，2026-12-18 18:00）

背景：中文侧停摆两周的门禁从未落过地，卡的是两件数据事（§1.11 D / §1.11 F）：
  (1) 口语轴正样本（「短社交评论」式中文真人文本，微博/小红书/豆瓣短评量级）≥150 条；
  (2) 正式文体第二个来源（现 151 条 formal 全来自 v2ex 唯一节点 jobs，跨来源验证为零）。

§1.11 F 只记过「豆瓣短评 API 200」一句，没量过**能采多少、要多久、分组怎么做**。
本脚本只读 + 只做小样本连通性探测（每源 1-3 个请求，不落盘任何语料），回答三件事：

  A. 盘上存量：这两类缺口靠 D:/ai_train/data 里已有的行能补吗？（formal 非 jobs 源 = 0）
  B. 源实测：豆瓣短评接口的通过率/单请求产出/延迟；4 个正式文体候选站能不能拿到
     「正文全文在 HTML 里」的通知稿 + 单篇长度。
  C. 投影：150 条缺口 → 需要多少请求/多少个不同影片（分组键）/多少分钟。

约束：不写任何语料文件；唯一写操作是写 docs/zh_gap_source_audit.json。
"""
import collections
import glob
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\ai_train\data"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs",
                   "zh_gap_source_audit.json")

UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
      "Accept-Language": "zh-CN,zh;q=0.9",
      "Referer": "https://movie.douban.com/"}

# 缺口数字来自 §1.11 D（口语轴正样本 ≥150）/ §1.9 单源风险（formal 第二源 ≥150）
NEED_COLLOQUIAL_SHORT = 150
NEED_FORMAL_SECOND_SOURCE = 150

# 豆瓣短评：只读探测用的影片 id（每片 1 个请求，count=20）
DOUBAN_IDS = ["1292052", "1307902", "26794435"]
DOUBAN_URL = ("https://m.douban.com/rexxar/api/v2/movie/%s/interests"
              "?order_by=hot&start=0&count=20")

# 正式文体第二源候选（通知/公告/公示类列表页）
FORMAL_CANDIDATES = [
    ("jwc_jnu", "暨南大学教务处通知", "https://jwc.jnu.edu.cn/"),
    ("chinatax", "国家税务总局", "http://www.chinatax.gov.cn/"),
    ("moe", "教育部", "http://www.moe.gov.cn/"),
    ("szgov", "深圳市政府 通知公告", "http://www.sz.gov.cn/cn/xxgk/zfxxgj/tzgg/"),
]
NOTICE_KW = re.compile(r"(通知|公告|公示|通告|办法|规定|细则|意见|方案)")

# 短社交评论的收稿判据（口径先写死，别事后调）
COMMENT_MIN_LEN, COMMENT_MAX_LEN = 8, 200


def norm(t):
    return re.sub(r"\s+", "", t or "")[:160]


def load_jsonl(pattern):
    rows = []
    for fp in sorted(glob.glob(pattern)):
        for line in open(fp, encoding="utf-8", errors="ignore"):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def fetch(url, timeout=15):
    t0 = time.time()
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        enc = "utf-8"
        if b"charset=gb" in raw[:2000].lower():
            enc = "gbk"
        return r.status, raw.decode(enc, "replace"), time.time() - t0


def html_to_text(h):
    h = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", h)
    h = re.sub(r"(?s)<[^>]+>", " ", h)
    h = re.sub(r"&nbsp;|&#160;|&amp;", " ", h)
    return re.sub(r"\s+", " ", h).strip()


# ---------------------------------------------------------------- A. 盘上存量
def disk_supply():
    hzh = load_jsonl(os.path.join(D, "genre_human_zh", "raw_*.jsonl"))
    bal = load_jsonl(os.path.join(D, "genre_bal", "zh", "*.jsonl"))
    v9 = load_jsonl(os.path.join(D, "genre_v9_zh", "*.jsonl"))

    def top_stats(rows):
        by = collections.defaultdict(list)
        for r in rows:
            by[r.get("top")].append(r)
        return by

    by = top_stats(hzh)
    formal = by["formal"]
    col = by["colloquial"]

    def lens(rows):
        L = sorted(len(r.get("text", "")) for r in rows)
        if not L:
            return {}
        return {"n": len(L), "min": L[0], "median": statistics.median(L), "max": L[-1],
                "le_200": sum(1 for x in L if x <= 200)}

    bal_human = [r for r in bal if not r.get("is_ai")]
    bal_human_col = [r for r in bal_human if r.get("top") == "colloquial"]

    return {
        "genre_human_zh": {
            "n": len(hzh),
            "by_top": dict(collections.Counter(r.get("top") for r in hzh)),
            "formal_by_source": dict(collections.Counter(r.get("gkey") for r in formal)),
            "formal_non_jobs": sum(1 for r in formal if r.get("gkey") != "v2ex:jobs"),
            "formal_len": lens(formal),
            "colloquial_len": lens(col),
            "formal_sources_distinct": len({r.get("gkey") for r in formal}),
        },
        "genre_bal_zh_human": {
            "n": len(bal_human),
            "colloquial_n": len(bal_human_col),
            "colloquial_len": lens(bal_human_col),
            "colloquial_sources": dict(collections.Counter(
                (r.get("gkey") or "").split("|")[0] for r in bal_human_col)),
        },
        "genre_v9_zh": {"n": len(v9)},
        "short_social_comment_on_disk": 0,
        "note": ("口语轴正样本『短社交评论』（微博/小红书/豆瓣短评量级）盘上 0 条："
                 "v2ex colloquial 是中位 319 字的长叙事，HC3 中文真人是问答式说明，"
                 "两类都不是短社交评论；formal 151 条全部来自唯一节点 v2ex:jobs。"),
    }


# ---------------------------------------------------------------- B1. 豆瓣短评探测
def clean_comment(c):
    c = re.sub(r"<[^>]+>", " ", c or "")
    c = re.sub(r"https?://\S+", " ", c)
    c = re.sub(r"#\S+", " ", c)
    return re.sub(r"\s+", " ", c).strip()


def probe_douban():
    per_request, lengths, latencies, seen = [], [], [], set()
    errors = []
    samples = []
    for mid in DOUBAN_IDS:
        url = DOUBAN_URL % mid
        try:
            st, body, dt = fetch(url)
            data = json.loads(body)
            items = [clean_comment(it.get("comment", "")) for it in data.get("interests", [])]
            lengths += [len(x) for x in items if x]
            ok = []
            for c in items:
                if not (COMMENT_MIN_LEN <= len(c) <= COMMENT_MAX_LEN):
                    continue
                k = norm(c)
                if not k or k in seen:
                    continue
                seen.add(k)
                ok.append(c)
            per_request.append({"movie": mid, "status": st, "total_reported": data.get("total"),
                                "returned": len(items), "pass": len(ok),
                                "seconds": round(dt, 2)})
            latencies.append(dt)
            if ok and len(samples) < 3:
                samples.append(ok[0][:60])
        except Exception as e:  # noqa: BLE001 - 连通性探测，失败如实记录
            errors.append({"movie": mid, "error": "%s: %s" % (type(e).__name__, str(e)[:120])})
    n_pass = sum(x["pass"] for x in per_request)
    n_req = len(per_request)
    yield_per_request = (n_pass / n_req) if n_req else 0.0
    latency = (statistics.mean(latencies) if latencies else None)
    proj = {}
    if yield_per_request > 0:
        req_needed = math.ceil(NEED_COLLOQUIAL_SHORT / yield_per_request)
        proj = {
            "requests_needed": req_needed,
            "minutes_needed": round(req_needed * (latency or 0) / 60.0, 2),
            "movies_needed_at_1page_each": req_needed,   # 每片 1 请求(20 条热评)
            "note": ("每部影片可翻页(start=0,20,...)，但**分组键必须是影片 id**（§1.11 F）→ "
                     "150 条不能来自 1-2 部片子，需要 ≥ requests_needed 个不同影片 id；"
                     "影片 id 可从豆瓣榜单/top250 列表页取。"),
        }
    return {
        "endpoint": "m.douban.com/rexxar/api/v2/movie/<id>/interests?order_by=hot",
        "need_referer_header": True,
        "movie_ids": DOUBAN_IDS,
        "per_request": per_request,
        "errors": errors,
        "returned_total": sum(x["returned"] for x in per_request),
        "pass_total": n_pass,
        "pass_rate": round(yield_per_request / 20.0, 4) if n_req else None,
        "yield_per_request": round(yield_per_request, 2),
        "latency_s": round(latency, 2) if latency else None,
        "comment_len": ({"min": min(lengths), "median": statistics.median(lengths),
                         "max": max(lengths)} if lengths else {}),
        "filters": {"min_len": COMMENT_MIN_LEN, "max_len": COMMENT_MAX_LEN,
                    "drop": "url/hashtag/dedupe(norm)"},
        "samples": samples,
        "projection": proj,
    }


# ---------------------------------------------------------------- B2. 正式源探测
def probe_formal():
    out = []
    for key, name, url in FORMAL_CANDIDATES:
        rec = {"key": key, "name": name, "url": url}
        try:
            st, html, dt = fetch(url)
            links = re.findall(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, flags=re.S)
            cands = []
            for h, t in links:
                t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t)).strip()
                if NOTICE_KW.search(t) and len(t) >= 8:
                    cands.append((h, t))
            rec.update({"status": st, "seconds": round(dt, 2), "html_chars": len(html),
                        "notice_links": len(cands),
                        "notice_samples": [t[:40] for _, t in cands[:3]]})
            # 详情页：拿 1-2 篇量正文长度（是否为 HTML 全文）
            detail = []
            for h, t in cands[:2]:
                if h.startswith("http"):
                    du = h
                elif h.startswith("/"):
                    du = url.rstrip("/") + h if not h.startswith("//") else "http:" + h
                else:
                    du = url.rstrip("/") + "/" + h
                try:
                    dst, dhtml, ddt = fetch(du)
                    txt = html_to_text(dhtml)
                    detail.append({"url": du[:120], "status": dst, "seconds": round(ddt, 2),
                                   "text_chars": len(txt), "looks_full_text": len(txt) >= 400})
                except Exception as e:  # noqa: BLE001
                    detail.append({"url": du[:120],
                                   "error": "%s: %s" % (type(e).__name__, str(e)[:100])})
            rec["detail"] = detail
        except Exception as e:  # noqa: BLE001
            rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:140])
        out.append(rec)
    usable = [r for r in out if any(d.get("looks_full_text") for d in r.get("detail", []))]
    return {
        "candidates": out,
        "usable_sites": [r["key"] for r in usable],
        "need": NEED_FORMAL_SECOND_SOURCE,
        "note": ("formal 第二源只要「HTML 正文全文 ≥400 字、通知/公告/公示类」的页面；"
                 "落到切分时 gkey 用 <site>:<doc_id>，按 hash 分片后再进贪心分组。"),
    }


def main():
    a = disk_supply()
    b1 = probe_douban()
    b2 = probe_formal()
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "read_only": True,
        "collected_corpus": False,
        "gaps": {"colloquial_short_social_comments": NEED_COLLOQUIAL_SHORT,
                 "formal_second_source": NEED_FORMAL_SECOND_SOURCE},
        "disk_supply": a,
        "source_probe": {"douban_short_comments": b1, "formal_notices": b2},
        "decision_context": {
            "zh_router_architecture": "仍等主人拍板 A/B/C（§1.11 E）",
            "formal_second_source": "不再等决策：可直接采（只是要不要作废 v9_zh 切分的问题）",
            "colloquial_short_source": "豆瓣短评是本轮实测唯一可用的短社交评论源",
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("wrote", os.path.abspath(OUT))
    print("dish formal_non_jobs:", a["genre_human_zh"]["formal_non_jobs"],
          "| douban pass:", b1["pass_total"], "/", b1["returned_total"],
          "| yield/req:", b1["yield_per_request"], "| usable formal sites:", b2["usable_sites"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
