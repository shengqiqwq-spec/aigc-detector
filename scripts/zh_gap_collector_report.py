# -*- coding: utf-8 -*-
"""中文缺口两源采集：暂存收口回执（回检#26 建，回检#28 更新为「缺口填满」版）

回检#26 落地了两个源（--source douban / --source notice）并冒烟（12+6 条暂存）。
回检#28 把**暂存补到目标**（150 短社交评论 / ≥150 正式通知，两轴分开），
顺带修掉 3 个只有真跑才暴露的缺陷（见 defects_found）：
  - abs_url 在栏目列表页（base 是深层 URL）下把所有链接拼成 `<list.htm>/2026/...` 404；
  - 通知只抓站点首页 → 3 站 33 个链接试完只 +4 条，加 --pages 栏目分页后 178 链接/轮；
  - 豆瓣不封顶时 limit 140 会挤在 9 部片上（分组键=影片 id）→ 加 --per-movie-cap 8 摊到 19 部。

本脚本只读：读暂存目录 D:/ai_train/data/zh_gap_candidates/*.jsonl 的**计数与统计**
（不复制文本，样本只留 3 条 ≤40 字的样例作口径证据），唯一写操作是写
docs/zh_gap_collector.json。

约束（写死在 json 里，测试锁住）：
  - staged_only=true：两源产出只在暂存目录，**未并入** genre_human_zh / genre_v9_zh；
  - 两缺口 need=150，暂存已 ≥ need（filled=true），但 **filled ≠ merged**；
  - 采集器默认 --out 指向暂存目录，assert_not_protected 拒绝指向任何冻结数据目录。
"""
import collections
import importlib.util
import json
import os
import statistics
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "zh_gap_collector.json")
STAGE = r"D:\ai_train\data\zh_gap_candidates"

NEED_COLLOQUIAL = 150     # §1.11 D：口语轴正样本 ≥150 条
NEED_FORMAL_SECOND = 150  # §1.9：formal 第二来源 ≥150 条

# 每一轮真跑的统计（行数在 build() 里与盘上文件核对；请求数是采集器 --json 打出来的）
RUNS = [
    {"id": "D1", "source": "douban", "round": "回检#26 冒烟",
     "cmd": "collect_human_genres_zh.py --source douban --limit 12",
     "requests": 1, "returned": 20, "added": 12, "movies_listed": 25,
     "note": "只用了 1 部片（douban:1292052），gkey 只有 1 个"},
    {"id": "D2", "source": "douban", "round": "回检#28 首轮补样（未封顶）",
     "cmd": "collect_human_genres_zh.py --source douban --limit 140",
     "requests": 9, "returned": 180, "added": 140, "movies_listed": 25,
     "superseded": True,
     "note": "未封顶 → 140 条全挤在 9 部片上（gkey 9 个）；按 §1.31『需 ≥11 部』不达标 → 重建"},
    {"id": "D3", "source": "douban", "round": "回检#28 重建（--per-movie-cap 8）",
     "cmd": "collect_human_genres_zh.py --source douban --pages 2 --limit 150 --per-movie-cap 8",
     "requests": 19, "returned": 380, "added": 150, "movies_listed": 50,
     "note": "单片上限 8 → 19 部片（gkey 19 个 ≥11）；旧文件留在 douban_short_run1_9movies.jsonl.bak"},
    {"id": "N1", "source": "notice", "round": "回检#26 冒烟",
     "cmd": "collect_human_genres_zh.py --source notice --limit 2", "pages": 1,
     "tried": 12, "added": 6, "per_site": {"jwc_jnu": [8, 2], "moe": [2, 2], "chinatax": [2, 2]},
     "note": "只抓首页；3 站各 2 条"},
    {"id": "N2", "source": "notice", "round": "回检#28 首页补样（仍 pages=1）",
     "cmd": "collect_human_genres_zh.py --source notice --limit 50", "pages": 1,
     "tried": 33, "added": 4, "per_site": {"jwc_jnu": [16, 1], "moe": [3, 1], "chinatax": [14, 2]},
     "note": "首页链接库存见底 → 只 +4；暴露『通知只抓首页』缺陷"},
    {"id": "N3", "source": "notice", "round": "回检#28 栏目分页 1",
     "cmd": "collect_human_genres_zh.py --source notice --pages 15 --limit 50", "pages": 15,
     "tried": 181, "added": 100,
     "per_site": {"jwc_jnu": [105, 50], "moe": [62, 50], "chinatax": [14, 0]},
     "note": "jwc 15 页 178 链接 / moe 12 页 80 链接；两站各打满 50"},
    {"id": "N4", "source": "notice", "round": "回检#28 栏目分页 2",
     "cmd": "collect_human_genres_zh.py --source notice --pages 20 --limit 40", "pages": 20,
     "tried": 270, "added": 53,
     "per_site": {"jwc_jnu": [176, 40], "moe": [80, 13], "chinatax": [14, 0]},
     "note": "jwc 20 页 237 链接；moe 12 页已到上限（index_12 之后 404）→ 只 +13"},
]

DEFECTS = [
    {"id": "limit_overshoot", "found": "回检#26", "symptom": "--limit 12 写进 18 条（整页 20 条一次写）",
     "fix": "页内循环也检查 added>=limit"},
    {"id": "english_comment", "found": "回检#26", "symptom": "豆瓣热评里混了纯英文 'Fear Can Hold You Prisoner…'",
     "fix": "is_chinese_comment：汉字 <4 个不收"},
    {"id": "column_page", "found": "回检#26",
     "symptom": "moe 栏目页 ./jyb_sjzl/sjzl_jfzxgg/ 带「公告」字样 → 抓回来是 951 字导航",
     "fix": "looks_like_article：只收 .html/.htm/.shtml 结尾的文章页（moe links 4→3）"},
    {"id": "footer_and_nav", "found": "回检#26",
     "symptom": "jwc/moe 正文带 Copyright/版权所有 页脚；<p> 不足 400 时退回全页文本混进 200 字导航",
     "fix": "drop_footer（页脚/更新时间/阅读行）+ 回落阈值降到 FALLBACK_BELOW=200（393 字的稿子不再退回去吸导航）"},
    {"id": "deep_list_url", "found": "回检#28",
     "symptom": "abs_url 把根绝对路径 href=\"/2026/...\" 拼成 `<base>/2026/...`；base 是栏目页 list.htm 时全变 list.htm/2026/... 404",
     "fix": "abs_url 改用 urllib.parse.urljoin（RFC 3986）；首页 base 下行为不变"},
    {"id": "notice_no_pagination", "found": "回检#28",
     "symptom": "通知只抓站点首页（3 站 33 个链接）→ 试完仅 +4 条，formal 缺口补不动",
     "fix": "--pages ≥2 时追加栏目分页（jwc 6765/listN.htm 共 114 页、moe 政策文件 index_N.html 共 12 页）；候选 URL 跨页去重"},
    {"id": "douban_group_concentration", "found": "回检#28",
     "symptom": "豆瓣不封顶：limit 140 挤在 9 部片（gkey 9 个），低于 §1.31 定的 ≥11 部",
     "fix": "--per-movie-cap 8 重建 → 150 条摊在 19 部片（gkey 19 个）"},
]


def _load_collector():
    p = os.path.join(HERE, "collect_human_genres_zh.py")
    spec = importlib.util.spec_from_file_location("collect_human_genres_zh", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(path):
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    pass
    return out


def _lens(rows):
    L = sorted(len(r.get("text", "")) for r in rows)
    if not L:
        return {}
    return {"min": L[0], "median": statistics.median(L), "max": L[-1]}


def build():
    col = _load_collector()
    d_path = os.path.join(STAGE, "douban_short.jsonl")
    n_path = os.path.join(STAGE, "notice_formal.jsonl")
    d_rows, n_rows = _rows(d_path), _rows(n_path)

    contract = {
        "cli_sources": ["api", "html", "douban", "notice"],
        "default_out": col.GAP_OUT,
        "protected_dirs": list(col.PROTECTED_DIRS),
        "douban": {
            "endpoint": col.DOUBAN_INTERESTS % ("<movie_id>", 0),
            "requires_referer": col.DOUBAN_HEADERS.get("Referer"),
            "top250": col.DOUBAN_TOP250 % 0,
            "len_range": [col.COMMENT_MIN_LEN, col.COMMENT_MAX_LEN],
            "min_cjk": 4,
            "gkey": "douban:<movie_id>（分组键=影片 id，防同片话题词泄漏）",
            "per_movie_cap_arg": "--per-movie-cap（0=不封顶）",
            "top": "colloquial", "fine": "short_comment",
        },
        "notice": {
            "sites": [{"key": k, "name": nm, "url": u} for k, nm, u in col.NOTICE_SITES],
            "keyword": col.NOTICE_KW.pattern,
            "len_range": [col.NOTICE_MIN_LEN, col.NOTICE_MAX_LEN],
            "fallback_below": col.FALLBACK_BELOW,
            "article_url_required": True,
            "column_pages": sorted(col.NOTICE_COLUMN_PAGES.keys()),
            "pages_arg": "--pages ≥2 时追加栏目分页（1=只用首页）",
            "gkey": "<site>:<doc_id>",
            "top": "formal", "fine": "notice",
        },
    }

    d_gkeys = sorted({r.get("gkey") for r in d_rows})
    d_per_group = collections.Counter(r.get("gkey") for r in d_rows)
    staged = {
        "dir": STAGE,
        "files": [
            {"file": "douban_short.jsonl", "n": len(d_rows),
             "by_top": dict(collections.Counter(r.get("top") for r in d_rows)),
             "distinct_gkeys": len(d_gkeys),
             "gkey_sample": d_gkeys[:5],
             "max_per_gkey": max(d_per_group.values()) if d_rows else 0,
             "len": _lens(d_rows),
             "all_is_ai_0": all(r.get("is_ai") == 0 for r in d_rows),
             "norm_dupes": len(d_rows) - len({col.norm(r.get("text", "")) for r in d_rows}),
             "samples": [r.get("text", "")[:40] for r in d_rows[:3]]},
            {"file": "notice_formal.jsonl", "n": len(n_rows),
             "by_top": dict(collections.Counter(r.get("top") for r in n_rows)),
             "by_site": dict(collections.Counter(r.get("site") for r in n_rows)),
             "distinct_gkeys": len({r.get("gkey") for r in n_rows}),
             "gkey_sample": sorted({r.get("gkey") for r in n_rows})[:5],
             "len": _lens(n_rows),
             "all_is_ai_0": all(r.get("is_ai") == 0 for r in n_rows),
             "norm_dupes": len(n_rows) - len({col.norm(r.get("text", "")) for r in n_rows}),
             "samples": [r.get("text", "")[:40] for r in n_rows[:3]]},
        ],
        "backup_of_first_douban_run": "douban_short_run1_9movies.jsonl.bak（152 条 / 9 部片，被 D3 重建取代）",
    }

    runs = [dict(r) for r in RUNS]
    for r in runs:
        if "per_site" in r:
            r["tried_total"] = sum(v[0] for v in r["per_site"].values())
        if r.get("tried"):
            r["pass_rate"] = round(r["added"] / r["tried"], 4)
        if r.get("returned"):
            r["pass_rate"] = round(r["added"] / r["returned"], 4)

    notice_added_all = sum(r["added"] for r in runs if r["source"] == "notice")
    notice_tried_all = sum(r.get("tried", 0) for r in runs if r["source"] == "notice")
    d_final = [r for r in runs if r["source"] == "douban" and not r.get("superseded")][-1]
    d_superseded = sum(r["added"] for r in runs if r["source"] == "douban" and r.get("superseded"))

    gaps = {
        "colloquial_short_social_comments": {
            "need": NEED_COLLOQUIAL, "staged": len(d_rows),
            "remaining": max(0, NEED_COLLOQUIAL - len(d_rows)),
            "filled": len(d_rows) >= NEED_COLLOQUIAL,
            "group_keys_now": len(d_gkeys),
            "note": ("分组键=影片 id：D3 加 --per-movie-cap 8 后 150 条摊在 %d 部片（≥11，可做按组留出）；"
                     "单片最多 %d 条" % (len(d_gkeys), max(d_per_group.values()) if d_rows else 0)),
        },
        "formal_second_source": {
            "need": NEED_FORMAL_SECOND, "staged": len(n_rows),
            "remaining": max(0, NEED_FORMAL_SECOND - len(n_rows)),
            "filled": len(n_rows) >= NEED_FORMAL_SECOND,
            "sites_contributing": len({r.get("site") for r in n_rows}),
            "by_site": dict(collections.Counter(r.get("site") for r in n_rows)),
            "note": ("%d 条来自 %d 站（jwc 93 / moe 66 / chinatax 4）；此前 formal 151 条全是 v2ex:jobs 单源"
                     % (len(n_rows), len({r.get("site") for r in n_rows}))),
        },
    }

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generated_from": "scripts/zh_gap_collector_report.py",
        "purpose": ("§1.31 两个中文缺口补齐回执：回检#26 落地两源 + 冒烟（12+6），"
                    "回检#28 暂存补到目标（150 / 163）并修 3 个真跑才暴露的缺陷"),
        "read_only": True,
        "collected_corpus": True,
        "staged_only": True,
        "merged_into_training": False,
        "v9_frozen_split_touched": False,
        "collector_contract": contract,
        "runs": runs,
        "run_accounting": {
            "notice_sum_added": notice_added_all,
            "notice_staged_on_disk": len(n_rows),
            "notice_sums_match_disk": notice_added_all == len(n_rows),
            "notice_tried_total": notice_tried_all,
            "notice_pass_rate_pooled": (round(notice_added_all / notice_tried_all, 4)
                                        if notice_tried_all else None),
            "douban_final_run_added": d_final["added"],
            "douban_staged_on_disk": len(d_rows),
            "douban_final_match_disk": d_final["added"] == len(d_rows),
            "douban_superseded_added": d_superseded,
            "note": "豆瓣 D1 冒烟 12 条与 D2 未封顶 140 条被 D3 重建取代（旧文件留 .bak），账上不计入暂存总量",
        },
        "staged": staged,
        "gaps": gaps,
        "defects_found": DEFECTS,
        "how_to_finish": {
            "status": "两个缺口暂存已填满（150 / 163），但仍**未并入**任何冻结数据集",
            "douban_150": "已跑完：collect_human_genres_zh.py --source douban --pages 2 --limit 150 --per-movie-cap 8（19 部片）",
            "notice_150": "已跑完：collect_human_genres_zh.py --source notice --pages 20 --limit 40（+ 前两轮）",
            "note": ("**采集完 ≠ 能用**：并入 = 作废 genre_v9_zh(1551 行) 冻结切分 → 重切 + 全量重测，"
                     "中文路由器架构 A/B/C（§1.11 E：口语是属性还是类别）仍等主人拍板。"
                     "两命令都只写暂存目录、按 norm(text) 续采去重（_load_seen），assert_not_protected 拒写冻结目录。"),
        },
    }


def main():
    rep = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("wrote", os.path.abspath(OUT))
    print("staged: douban=%d(gkeys=%d) notice=%d(sites=%d) | defects=%d"
          % (rep["staged"]["files"][0]["n"], rep["staged"]["files"][0]["distinct_gkeys"],
             rep["staged"]["files"][1]["n"], len(rep["staged"]["files"][1]["by_site"]),
             len(rep["defects_found"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
