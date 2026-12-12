# -*- coding: utf-8 -*-
"""P0 中文补采: V2EX 真人多文体语料 (2026-12-13)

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
"""
import argparse
import html
import json
import os
import re
import sys
import time
import urllib.error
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30, help="每个节点最多新增条数")
    ap.add_argument("--source", choices=["api", "html"], default="html")
    ap.add_argument("nodes", nargs="*", default=None)
    a = ap.parse_args()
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
