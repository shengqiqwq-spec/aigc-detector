# -*- coding: utf-8 -*-
"""
P0 决策A: 采集真人多文体语料 (StackExchange 公开 API)
- 真人回答 + 站点(文体)标签 + score(质量), 按站点分组防泄漏
- 只取纯文本(去HTML/代码块), 过滤太短/太长, 限速+配额控制
- 输出 data/genre_human/{en,zh}/raw_{site}.jsonl, 可断点续传
"""
import os, re, html, json, time, urllib.request, urllib.error, sys

OUT = r"D:\ai_train\data\genre_human"
UA = {"User-Agent": "AIGC-detector-genre-research/1.0 (academic data collection)"}

# 站点 -> 顶层文体 (人类语料天然文体)
SITE2GENRE = {
    "cooking": "instructional", "photo": "descriptive", "travel": "descriptive",
    "movies": "descriptive", "music": "descriptive", "books": "descriptive",
    "money": "formal", "academia": "academic", "english": "academic",
    "writing": "formal", "workplace": "formal", "politics": "formal",
    "skeptics": "academic", "math": "academic", "mathoverflow.net": "academic",
    "stackoverflow": "instructional", "superuser": "instructional",
    "serverfault": "instructional", "unix": "instructional",
    "askubuntu": "instructional", "softwareengineering": "formal",
    "mathematica": "instructional",
}
MIN_LEN, MAX_LEN, MIN_SCORE = 120, 4000, 2

def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:
            if i == tries - 1: raise
            time.sleep(2 * (i + 1))

def strip_html(h):
    h = re.sub(r"<pre[^>]*>.*?</pre>", " ", h, flags=re.S | re.I)
    h = re.sub(r"<code[^>]*>.*?</code>", " ", h, flags=re.S | re.I)
    h = re.sub(r"<blockquote[^>]*>.*?</blockquote>", " ", h, flags=re.S | re.I)
    h = re.sub(r"<[^>]+>", " ", h)
    h = html.unescape(h)
    h = re.sub(r"https?://\S+", " ", h)
    return re.sub(r"\s+", " ", h).strip()

def collect_site(site, max_q):
    fp = os.path.join(OUT, "en", "raw_%s.jsonl" % site.replace(".", "_"))
    if os.path.exists(fp) and sum(1 for _ in open(fp, encoding="utf-8")) >= 20:
        print("  %-20s 已存在, 跳过" % site); return 0
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    got = 0; page = 1; quota = 999
    with open(fp, "a", encoding="utf-8") as f:
        while got < max_q and quota > 30:
            url = ("https://api.stackexchange.com/2.3/questions?order=desc&sort=votes"
                   "&site=%s&pagesize=30&page=%d&filter=withbody" % (site, page))
            try: d = get(url)
            except Exception as e:
                print("  %s Q失败 p%d: %s" % (site, page, str(e)[:50])); break
            quota = d.get("quota_remaining", 0)
            qs = d.get("items", [])
            if not qs: break
            qids = ";".join(str(q["question_id"]) for q in qs)
            aurl = ("https://api.stackexchange.com/2.3/questions/%s/answers"
                    "?order=desc&sort=votes&site=%s&pagesize=30&filter=withbody" % (qids, site))
            try: ad = get(aurl)
            except Exception as e:
                print("  %s A失败 p%d: %s" % (site, page, str(e)[:50])); break
            quota = min(quota, ad.get("quota_remaining", quota))
            for a in ad.get("items", []):
                if a.get("score", 0) < MIN_SCORE: continue
                t = strip_html(a.get("body", ""))
                if not (MIN_LEN <= len(t) <= MAX_LEN): continue
                rec = dict(text=t, lang="en", top=SITE2GENRE[site], fine=site,
                           source="stackexchange:%s" % site, model="human",
                           is_ai=0, score=a["score"])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); got += 1
                if got >= max_q: break
            if not d.get("has_more"): break
            page += 1; time.sleep(0.6)
    print("  %-20s +%d 条 (quota剩%d)" % (site, got, quota))
    return got

if __name__ == "__main__":
    max_q = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    sites = sys.argv[2:] if len(sys.argv) > 2 else list(SITE2GENRE)
    print("采集 %d 站点, 每站目标 %d 条" % (len(sites), max_q))
    total = 0
    for site in sites:
        if site not in SITE2GENRE:
            print("  未知站点", site); continue
        total += collect_site(site, max_q)
        time.sleep(0.8)
    print("本轮合计 +%d 条" % total)
