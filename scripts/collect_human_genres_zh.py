# -*- coding: utf-8 -*-
"""P0 中文补采 + 中文缺口两源(§1.31): V2EX 真人多文体语料 (2026-12-13)

2026-12-19 回检#26 追加两个源（§1.31 实测的「点头即可跑」）：
  --source douban  豆瓣短评（口语轴正样本：8-200 字短社交评论）
                   端点 m.douban.com/rexxar/api/v2/movie/<id>/interests?order_by=hot
                   **必须带 Referer: https://movie.douban.com/**（不带返回 400）
                   影片 id 取自 https://movie.douban.com/top250?start=N（每页 50 个）
                   **分组键 = 影片 id**（gkey=douban:<movie_id>，防同片话题词泄漏）
  --source notice  正式文体第二来源（现 151 条 formal 全来自 v2ex:jobs 单源）
                   3 站：暨南大学教务处 / 教育部 / 国家税务总局
                   列表页找「通知|公告|公示|通告」链接 → 详情页抽正文（<p> 块拼接，
                   <p> 不足时退回全页文本），正文 ≥400 字才收
                   gkey=<site>:<doc_id>
两源的产出**只写暂存目录** D:/ai_train/data/zh_gap_candidates/（默认 --out），
**不写 genre_human_zh / genre_v9_zh**（并入 = 作废 v9_zh 冻结切分，属主人决策点）。

背景: §1.7 记录知乎 401 / v2ex 超时, 中文真人多文体语料缺口(4 个文体各需 >=150 条真人)
一直卡住中文路由器。2026-12-13 06:00 回检复测: v2ex API 与站点均恢复 200,
`x-rate-limit-limit=600/h`。

两条取数路径(实测差异):
- `--source api` : `/api/topics/show.json?node_name=X` 只返回**最新 10 条**, `p` 参数被忽略
                   (p=1/2/3 返回同一批 id), 单节点产出上限 ~7 条(去短/去重后)。
- `--source html`: `/go/<node>?p=N` 可翻页, 每页约 20 个 topic id; 正文再用
                   `/api/topics/show.json?id=<id>` 逐条取。产出不受"最新 10 条"限制,
                   是补到 150 条/文体的可行路径(约 1 列表请求/20 条 + 1 API 请求/条)。

节点只是**候选文体**, 必须做文本二次校验(§1.7 "site!=genre" 教训):
`scripts/p0_zh_genre_probe.py` 抽样目检 + 文体特征命中率, 未过检的节点不得并入训练集。

输出 D:/ai_train/data/genre_human_zh/raw_<node>.jsonl, 可断点续传。
字段与 genre/zh/*.jsonl 对齐: text/top/fine/lang/source/model/is_ai/gkey
(is_ai=0, model="human" 以兼容旧脚本)

用法:
    python scripts/collect_human_genres_zh.py --source html --limit 40
    python scripts/collect_human_genres_zh.py --source html --limit 60 jobs career
    python scripts/collect_human_genres_zh.py --source douban --limit 150 --pages 3
    python scripts/collect_human_genres_zh.py --source notice --limit 50
"""
import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

OUT = r"D:\ai_train\data\genre_human_zh"
UA = {"User-Agent": "AIGC-detector-genre-research/1.0 (academic data collection)"}
API_NODE = "https://www.v2ex.com/api/topics/show.json?node_name=%s"
API_ID = "https://www.v2ex.com/api/topics/show.json?id=%s"
HTML_NODE = "https://www.v2ex.com/go/%s?p=%d"
MIN_LEN, MAX_LEN = 150, 4000

# 文体 -> 候选节点。2026-12-13 06:00 抽样目检后修正过一次(教训: 节点自带的语义
# 常有偏差, 必须逐节点读样本):
#   career(职场求助)/edu(教育话题)/car(车险咨询、事故叙述) 实为口语求教, 从 formal/
#   descriptive 移出; programmer 多为观点与经历帖, 不是操作教程; jobs 是唯一纯正式源
#   (招聘启事). music 里含营销/推广体, 归 descriptive(§3.1 "产品介绍/营销")
GENRE_NODES = {
    "formal": ["jobs"],
    "instructional": ["create", "linux", "python", "nas", "android"],
    "descriptive": ["movie", "tv", "travel", "games", "music"],
    "colloquial": ["life", "ideas", "share", "qna", "career", "edu", "car", "programmer"],
}
NODE2GENRE = {n: g for g, ns in GENRE_NODES.items() for n in ns}

# ---------------------------------------------------------------- 中文缺口两源 (回检#26)
# 产出只写这个暂存目录。**不得指向 genre_human_zh / genre_v9_zh**：
# 并入 = 重切 genre_v9_zh(1551 行冻结切分) + 全量重测，属主人决策点(§1.31)。
GAP_OUT = r"D:\ai_train\data\zh_gap_candidates"
PROTECTED_DIRS = ("genre_human_zh", "genre_v9_zh", "genre_v8", "genre_bal")

# 豆瓣：Referer 必带（不带 400，§1.31 实测）。UA 用 Chrome 串（audit 的实测口径）。
DOUBAN_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "https://movie.douban.com/",
}
DOUBAN_TOP250 = "https://movie.douban.com/top250?start=%d&filter="
DOUBAN_INTERESTS = ("https://m.douban.com/rexxar/api/v2/movie/%s/interests"
                    "?order_by=hot&start=%d&count=20")
COMMENT_MIN_LEN, COMMENT_MAX_LEN = 8, 200     # §1.31 实测口径：3 片 60 条过 44 = 73.3%
DOUBAN_SLEEP = 0.35

# 正式文体第二源（§1.31 实测：3 站 HTML 全文 ≥400 字；szgov 详情页 TLS 不通，未收）
NOTICE_SITES = [
    ("jwc_jnu", "暨南大学教务处", "https://jwc.jnu.edu.cn/"),
    ("moe", "教育部", "http://www.moe.gov.cn/"),
    ("chinatax", "国家税务总局", "http://www.chinatax.gov.cn/"),
]
NOTICE_KW = re.compile(r"(通知|公告|公示|通告)")
NOTICE_MIN_LEN = 400
NOTICE_MAX_LEN = 8000
# 低于这个长度说明页面没有可用 <p> 段落（div 排版）才退回全页文本；
# 全页文本含导航（smoke 实测 jwc 某篇 p-joined 393 字、退回后混进 200 字导航）。
FALLBACK_BELOW = 200
NOTICE_SLEEP = 0.4


BROWSER_UA = DOUBAN_HEADERS["User-Agent"]   # 新两源走浏览器串（gov/豆瓣 站会拦研究 UA）


def _headers(user_agent=None, referer=None):
    h = {"User-Agent": user_agent or BROWSER_UA, "Accept-Language": "zh-CN,zh;q=0.9"}
    if referer:
        h["Referer"] = referer
    return h


def http_get(url, headers=None, timeout=20, tries=2):
    """返回 (status, text)。4xx 直接返回 (code, '')，不重试（§1.9 的 v2ex 教训）。
    网络层异常重试一次后抛。"""
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers or UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            enc = "gbk" if b"charset=gb" in raw[:2000].lower() else "utf-8"
            return getattr(r, "status", 200), raw.decode(enc, "replace")
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                return e.code, ""
            last = e
        except Exception as e:  # noqa: BLE001
            last = e
            if i == tries - 1:
                raise
            time.sleep(1.5)
    raise RuntimeError(last)  # pragma: no cover


# ---------------------------------------------------------------- 豆瓣短评
def clean_comment(c):
    """去 HTML 标签 / URL / #话题#，折叠空白（与 §1.31 audit 同口径）。"""
    c = re.sub(r"<[^>]+>", " ", c or "")
    c = re.sub(r"https?://\S+", " ", c)
    c = re.sub(r"#\S+", " ", c)
    return re.sub(r"\s+", " ", c).strip()


CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def is_chinese_comment(c, min_cjk=4):
    """口语文体必须真的是中文（smoke 实测：20 条热评里混了一条纯英文
    'Fear Can Hold You Prisoner, Hope Can Set You Free' → 不能进中文语料）。"""
    return len(CJK_RE.findall(c or "")) >= min_cjk


def looks_like_article(url):
    """只收「文章页」。smoke 实测 moe 列表页里 `./jyb_sjzl/sjzl_jfzxgg/` 这种
    栏目页也带「公告」字样 → 抓回来是整页导航(951 字)，不是通知正文。"""
    path = (url or "").split("?")[0].split("#")[0].rstrip("/")
    last = path.rsplit("/", 1)[-1].lower()
    return any(last.endswith(ext) for ext in (".html", ".htm", ".shtml"))


FOOTER_RE = re.compile(r"(Copyright|版权所有|\bICP|ICP备|公网安备|网站标识码|网站声明|"
                       r"网站地图|联系我们|运行维护单位|All rights reserved|中文域名|邮编：\d+)")
META_LINE_RE = re.compile(r"^(更新时间|发布时间|阅读[：:]|访问量[：:]|来源[：:]|【字体|打印\s|分享到[：:])")


def drop_footer(text):
    """<p> 块里也带页脚（jwc 的 'Copyright © 暨南大学本科生院'、moe 的
    '版权所有：中华人民共和国教育部…'）→ 按行丢掉。
    整页回落文本是**一整行**，直接丢行会把正文一起丢 → 长行从页脚处截断。"""
    out = []
    for l in (text or "").split("\n"):
        l = l.strip()
        if not l:
            continue
        m = FOOTER_RE.search(l)
        if m:
            if len(l) > 200:
                l = l[:m.start()].strip()
                if l:
                    out.append(l)
            continue
        if META_LINE_RE.match(l):
            continue
        out.append(l)
    return "\n".join(out).strip()


def movie_ids_from_top250(pages=1):
    """从豆瓣 Top250 列表页取影片 id（每页 50 个，按出现顺序去重）。"""
    ids = []
    for p in range(pages):
        st, h = http_get(DOUBAN_TOP250 % (p * 25), headers=_headers())
        if st != 200 or not h:
            continue
        for i in re.findall(r"/subject/(\d+)/", h):
            if i not in ids:
                ids.append(i)
        time.sleep(0.3)
    return ids


def _douban_write(f, seen, mid, comment):
    c = clean_comment(comment)
    if not (COMMENT_MIN_LEN <= len(c) <= COMMENT_MAX_LEN):
        return 0
    if not is_chinese_comment(c):
        return 0
    k = norm(c)
    if not k or k in seen:
        return 0
    seen.add(k)
    rec = dict(text=c, top="colloquial", fine="short_comment", lang="zh",
               source="douban:%s" % mid, model="human", is_ai=0,
               gkey="douban:%s" % mid, movie_id=mid)   # 分组键 = 影片 id
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 1


def collect_douban(limit, movie_ids, seen, f, pages_per_movie=1, per_movie_cap=0):
    """豆瓣短评 → colloquial 暂存。返回 (added, stats)。
    per_movie_cap>0 时单部影片本轮最多收 N 条（回检#28：分组键=影片 id，
    不封顶时 limit 140 会挤在 9 部片上 → 分组太少，后续留出评估没法按组切）。"""
    added, reqs, returned, stats = 0, 0, 0, []
    for mid in movie_ids:
        if added >= limit:
            break
        got_movie = 0
        for page in range(pages_per_movie):
            st, body = http_get(DOUBAN_INTERESTS % (mid, page * 20), headers=DOUBAN_HEADERS)
            reqs += 1
            if st != 200 or not body:
                stats.append({"movie": mid, "page": page, "status": st, "returned": 0, "pass": 0})
                break
            try:
                items = json.loads(body).get("interests", [])
            except Exception:  # noqa: BLE001
                items = []
            returned += len(items)
            got = 0
            for it in items:
                if added >= limit:      # 页内也要停在 limit 上（smoke 实测超发 18/12）
                    break
                if per_movie_cap and got_movie >= per_movie_cap:
                    break
                n = _douban_write(f, seen, mid, it.get("comment", ""))
                got += n
                got_movie += n
                added += n
            stats.append({"movie": mid, "page": page, "status": st,
                          "returned": len(items), "pass": got})
            time.sleep(DOUBAN_SLEEP)
            if added >= limit or not items:
                break
            if per_movie_cap and got_movie >= per_movie_cap:
                break
    return added, {"requests": reqs, "returned": returned, "per_request": stats}


# ---------------------------------------------------------------- 正式通知
def abs_url(base, href):
    """按 RFC 3986 解析相对链接（回检#28 修：旧实现把根绝对路径 `href="/2026/..."`
    拼成 `<base>/2026/...`，只在 base 是站点首页时碰巧正确 —— 一旦 base 是栏目列表页
    `jwc.jnu.edu.cn/6765/list.htm`，所有链接都变成 `.../list.htm/2026/...` 404）。"""
    href = (href or "").strip()
    if not href:
        return ""
    return urllib.parse.urljoin(base, href)


# 栏目列表页（回检#28：pages=1 仍只用站点首页，保持旧行为；pages≥2 才追加栏目页）
#   jwc_jnu : 通知公告栏目 114 页（每页 12 条，实测 200）
#   moe     : 信息公开-政策文件栏目 index_1..24（每页约 6 条）
NOTICE_COLUMN_PAGES = {
    "jwc_jnu": lambda n: ["https://jwc.jnu.edu.cn/6765/list.htm"]
                          + ["https://jwc.jnu.edu.cn/6765/list%d.htm" % i for i in range(2, n + 1)],
    "moe": lambda n: ["http://www.moe.gov.cn/jyb_xxgk/moe_1777/moe_1778/index_%d.html" % i
                      for i in range(1, n + 1)],
}


def notice_list_pages(key, home, pages):
    """该站这一轮要抓的列表页：首页 + (pages-1) 页栏目分页。"""
    urls = [home]
    if pages is None or pages < 2:
        return urls
    fn = NOTICE_COLUMN_PAGES.get(key)
    if not fn:
        return urls
    extra = fn(pages - 1)
    return urls + [u for u in extra if u != home]


def notice_doc_id(url):
    """<site>:<doc_id> 的 doc_id：URL 里**最后一段** ≥5 位的数字
    （moe t20261210_1461869 → 1461869，不能取最长：20261210 有 8 位会把日期当 id）；
    拿不到数字就退 hash，保证同一条通知的 id 稳定。"""
    nums = re.findall(r"\d{5,}", url or "")
    if nums:
        return nums[-1]
    return hashlib.sha1((url or "").encode("utf-8")).hexdigest()[:10]


def notice_links(list_html, base):
    """从列表页抽「通知/公告/公示/通告」链接 → [(绝对URL, 标题)]，按 URL 去重。"""
    out, seen = [], set()
    for href, t in re.findall(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', list_html or "", flags=re.S):
        title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t)).strip()
        if len(title) < 8 or not NOTICE_KW.search(title):
            continue
        u = abs_url(base, href)
        if u in seen or u.rstrip("/") == base.rstrip("/"):
            continue
        if not looks_like_article(u):
            continue
        seen.add(u)
        out.append((u, title))
    return out


def notice_text(detail_html):
    """正文：<p> 块拼接（≥15 字的段落）+ 去页脚；<p> 太少就退回去标签全页文本。
    全页文本含导航（实测 moe 1465 字里约 600 是导航），所以优先用 <p>。"""
    ps = re.findall(r"<p[^>]*>(.*?)</p>", detail_html or "", flags=re.S | re.I)
    pts = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", p))).strip() for p in ps]
    pts = [p for p in pts if len(p) >= 15]
    joined = drop_footer("\n".join(pts))
    if len(joined) >= FALLBACK_BELOW:
        return joined          # 有可用 <p> 段落就用它；不够 400 的由 _notice_write 判掉
    h = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", detail_html or "")
    h = re.sub(r"(?s)<[^>]+>", " ", h)
    h = re.sub(r"&nbsp;|&#160;", " ", h)
    return drop_footer(re.sub(r"\s+", " ", html.unescape(h)).strip())


def _notice_write(f, seen, site, doc_id, title, text):
    if not (NOTICE_MIN_LEN <= len(text) <= NOTICE_MAX_LEN):
        return 0
    k = norm(text)
    if not k or k in seen:
        return 0
    seen.add(k)
    rec = dict(text=text, top="formal", fine="notice", lang="zh",
               source="%s:notice" % site, model="human", is_ai=0,
               gkey="%s:%s" % (site, doc_id), site=site, doc_id=doc_id, title=title[:120])
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 1


def collect_notice(limit_per_site, seen, f, sites=None, pages=1):
    """3 站通知稿 → formal 暂存。返回 (added, stats)。
    pages≥2 时追加栏目分页（回检#28 实测：只抓首页 → 3 站 33 个链接试完仅 +4 条）。"""
    added, stats = 0, []
    for key, name, url in (sites or NOTICE_SITES):
        got_site, tried, list_ok, url_seen = 0, 0, 0, set()
        cands = []
        for lu in notice_list_pages(key, url, pages):
            try:
                st, body = http_get(lu, headers=_headers())
            except Exception:  # noqa: BLE001 - 单页失败不影响整站
                continue
            if st != 200 or not body:
                continue
            list_ok += 1
            for u, title in notice_links(body, lu):
                if u in url_seen:
                    continue
                url_seen.add(u)
                cands.append((u, title))
        for u, title in cands:
            if got_site >= limit_per_site:
                break
            tried += 1
            try:
                dst, dhtml = http_get(u, headers=_headers())
            except Exception:  # noqa: BLE001 - 单篇失败不影响整站
                continue
            if dst != 200 or not dhtml:
                continue
            txt = notice_text(dhtml)
            got_site += _notice_write(f, seen, key, notice_doc_id(u), title, txt)
            time.sleep(NOTICE_SLEEP)
        added += got_site
        stats.append({"site": key, "name": name, "list_status": 200 if list_ok else None,
                      "list_pages": list_ok, "notice_links": len(cands),
                      "tried": tried, "added": got_site})
    return added, {"sites": stats}


# ---------------------------------------------------------------- 暂存目录保护
def assert_not_protected(out_dir):
    """把 --out 指向已冻结的数据目录（genre_human_zh / genre_v9_zh / genre_v8 / genre_bal）
    等于静默作废冻结切分 —— 直接拒绝。"""
    normp = os.path.normpath(os.path.abspath(out_dir)).replace("\\", "/").lower()
    for p in PROTECTED_DIRS:
        if ("/" + p + "/") in (normp + "/") or normp.endswith("/" + p):
            raise SystemExit("拒绝写入受保护目录 %s（并入冻结数据集=作废切分，属主人决策点）" % out_dir)


class Skipped(Exception):
    """4xx(资源不存在/无权限): 不重试, 直接跳过。v2ex 对旧 topic 的 API 直接返 403。"""


def get(url, tries=3):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise Skipped(str(e))  # 不重试: 403/404 是资源问题, 重试只会烧时间
            last = e
        except Exception as e:  # noqa: BLE001 - 网络层异常统一重试
            last = e
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError(last)  # pragma: no cover


def get_text(url, tries=3):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise Skipped(str(e))
            last = e
        except Exception as e:  # noqa: BLE001
            last = e
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError(last)  # pragma: no cover


def strip_md(t):
    """去 markdown 链接/图片/代码块/裸 URL, 与英文采集器同一清洗口径。"""
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = html.unescape(t)
    return re.sub(r"\s+", " ", t).strip()


def norm(t):
    return re.sub(r"\s+", "", t)[:160]


def _load_seen(fp):
    seen = set()
    if os.path.exists(fp):
        for line in open(fp, encoding="utf-8"):
            if line.strip():
                try:
                    seen.add(norm(json.loads(line)["text"]))
                except Exception:  # noqa: BLE001 - 坏行不影响续采
                    pass
    return seen


def _write_row(f, seen, it, node, top):
    t = strip_md(it.get("content") or "")
    if not (MIN_LEN <= len(t) <= MAX_LEN):
        return 0
    k = norm(t)
    if k in seen:
        return 0
    seen.add(k)
    rec = dict(text=t, top=top, fine=node, lang="zh",
               source="v2ex:%s" % node, model="human", is_ai=0,
               gkey="v2ex:%s" % node, url=it.get("url", ""),
               replies=it.get("replies", 0), tid=it.get("id"))
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 1


def collect_node_api(node, max_n, seen, f):
    got = 0
    try:
        items = get(API_NODE % node)
    except Exception as e:  # noqa: BLE001
        print("  %-12s api 失败: %s" % (node, str(e)[:60]))
        return 0
    for it in items:
        got += _write_row(f, seen, it, node, NODE2GENRE[node])
        if got >= max_n:
            break
    return got


def _fetch_topic_html(tid):
    """旧 topic 的 API 返回 403 -> 退回解析 /t/<id> 的 topic_content 正文。"""
    try:
        h = get_text("https://www.v2ex.com/t/%s" % tid)
    except Exception:  # noqa: BLE001 - 单条失败不影响整页
        return None
    m = re.search(r'<div class="topic_content"[^>]*>(.*?)</div>\s*<div', h, re.S)
    if not m:
        return None
    return {"content": m.group(1), "url": "https://www.v2ex.com/t/%s" % tid,
            "id": int(tid), "replies": 0}


def collect_node_html(node, max_n, seen, f, max_pages=25):
    """列表页翻页拿 topic id -> 逐条 API 取正文。"""
    got = 0
    page = 1
    while got < max_n and page <= max_pages:
        try:
            h = get_text(HTML_NODE % (node, page))
        except Exception as e:  # noqa: BLE001
            print("  %-12s html p%d 失败: %s" % (node, page, str(e)[:60]))
            break
        ids = [i for i in dict.fromkeys(re.findall(r"/t/(\d+)", h)) if i != "1234"]
        if not ids:
            break
        for tid in ids:
            if got >= max_n:
                break
            # 实测: 只有第 1 页的 topic 能走 API(id) 取正文, 更深的旧 topic 一律 403
            # (重试纯烧时间: 一条 403 + 3 次退避 ≈ 40s)。第 2 页起直接走 /t/<id> 正文页。
            it = None
            if page == 1:
                try:
                    d = get(API_ID % tid)
                    if d:
                        it = d[0]
                except Skipped:
                    it = _fetch_topic_html(tid)
                except Exception as e:  # noqa: BLE001
                    print("  %-12s id %s 失败: %s" % (node, tid, str(e)[:50]))
                    continue
            if not it:
                it = _fetch_topic_html(tid)
                time.sleep(0.15)
            if not it:
                continue
            got += _write_row(f, seen, it, node, NODE2GENRE[node])
            time.sleep(0.2)
        page += 1
        time.sleep(0.3)
    return got


def collect_node(node, max_n, source):
    top = NODE2GENRE[node]
    os.makedirs(OUT, exist_ok=True)
    fp = os.path.join(OUT, "raw_%s.jsonl" % node)
    seen = _load_seen(fp)
    with open(fp, "a", encoding="utf-8") as f:
        if source == "html":
            got = collect_node_html(node, max_n, seen, f)
        else:
            got = collect_node_api(node, max_n, seen, f)
    print("  %-12s +%d 条 -> %s" % (node, got, top))
    return got


def _gap_file(out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fp = os.path.join(out_dir, name)
    return fp, _load_seen(fp)


def run_douban(a):
    out_dir = a.out or GAP_OUT
    assert_not_protected(out_dir)
    ids = [x.strip() for x in (a.movie_ids or "").split(",") if x.strip()]
    if not ids:
        ids = movie_ids_from_top250(a.pages)
    print("豆瓣短评: 每片 %d 页, 影片数 %d (top250 pages=%d), 目标 %d 条 (单片上限 %s) -> %s"
          % (a.pages_per_movie, len(ids), a.pages, a.limit, a.per_movie_cap or "∞", out_dir))
    fp, seen = _gap_file(out_dir, "douban_short.jsonl")
    with open(fp, "a", encoding="utf-8") as f:
        added, st = collect_douban(a.limit, ids, seen, f,
                                   pages_per_movie=a.pages_per_movie,
                                   per_movie_cap=a.per_movie_cap)
    print("  +%d 条 (请求 %d, 返回 %d 条)" % (added, st["requests"], st["returned"]))
    return {"source": "douban", "added": added, "out": fp, "movies": len(ids),
            "ids_used": ids[:50], **st}


def run_notice(a):
    out_dir = a.out or GAP_OUT
    assert_not_protected(out_dir)
    print("正式通知: 每站上限 %d 条, %d 站, 每站列表页 %d -> %s"
          % (a.limit, len(NOTICE_SITES), a.pages, out_dir))
    fp, seen = _gap_file(out_dir, "notice_formal.jsonl")
    with open(fp, "a", encoding="utf-8") as f:
        added, st = collect_notice(a.limit, seen, f, pages=a.pages)
    print("  +%d 条" % added)
    for s in st["sites"]:
        print("   %-9s list=%s pages=%s links=%s tried=%s added=%s"
              % (s.get("site"), s.get("list_status"), s.get("list_pages"),
                 s.get("notice_links"), s.get("tried"), s.get("added")))
    return {"source": "notice", "added": added, "out": fp, **st}


def main():
    ap = argparse.ArgumentParser(description="中文真人多文体语料采集（v2ex / 豆瓣短评 / 正式通知）")
    ap.add_argument("--limit", type=int, default=30,
                    help="每节点(v2ex) / 每站(notice) / 总量(douban) 最多新增条数")
    ap.add_argument("--source", choices=["api", "html", "douban", "notice"], default="html")
    ap.add_argument("--out", default=None,
                    help="暂存目录（douban/notice 默认 %s；不得指向 genre_human_zh/genre_v9_zh）" % GAP_OUT)
    ap.add_argument("--pages", type=int, default=1,
                    help="douban: 豆瓣 Top250 列表页数（每页 50 个影片 id）; notice: 每站列表页数（≥2 时追加栏目分页）")
    ap.add_argument("--pages-per-movie", type=int, default=1, help="douban: 每部影片翻几页（每页 20 条热评）")
    ap.add_argument("--movie-ids", default="", help="douban: 逗号分隔影片 id（留空则从 Top250 取）")
    ap.add_argument("--per-movie-cap", type=int, default=0,
                    help="douban: 单部影片本轮最多收几条（0=不封顶；分组键=影片 id，封顶才能摊到更多组）")
    ap.add_argument("--json", action="store_true", help="douban/notice: 把本次统计打印成一行 JSON（供回检报告用）")
    ap.add_argument("nodes", nargs="*", default=None)
    a = ap.parse_args()

    if a.source in ("douban", "notice"):
        res = run_douban(a) if a.source == "douban" else run_notice(a)
        if a.json:
            print("STATS " + json.dumps(res, ensure_ascii=False))
        return

    nodes = a.nodes or list(NODE2GENRE)
    bad = [n for n in nodes if n not in NODE2GENRE]
    if bad:
        sys.exit("未知节点: %s" % bad)
    print("采集 %d 个节点, 每节点目标 %d 条, 源=%s" % (len(nodes), a.limit, a.source))
    total = sum(collect_node(n, a.limit, a.source) for n in nodes)
    print("本轮合计 +%d 条" % total)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    main()
