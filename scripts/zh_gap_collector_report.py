# -*- coding: utf-8 -*-
"""中文缺口两源采集器：冒烟回执（回检#26，2026-12-19 00:00）

§1.31 把两个中文缺口的**数据源**实测完了（豆瓣短评 11 请求 / 3 站通知全文），
留的一句是「点头即可跑：collect_human_genres_zh.py 加 --source douban / --source notice」。
本轮把那两个源**写进采集器并真跑了一次小样本冒烟**（不是采集 150 条，只是证明
「点头 = 一条命令」这句话是真的），顺手撞出 4 个缺陷并修掉（见 json 的
defects_found_in_smoke）。

本脚本只读：读暂存目录 D:/ai_train/data/zh_gap_candidates/*.jsonl 的**计数与统计**
（不复制文本，样本只留 3 条 ≤40 字的样例作口径证据），唯一写操作是写
docs/zh_gap_collector.json。

约束（写死在 json 里，测试锁住）：
  - staged_only=true：两源产出只在暂存目录，**未并入** genre_human_zh / genre_v9_zh；
  - 口语轴正样本 needed 150 / formal 第二源 needed 150，冒烟只填了 12 / 6；
  - 采集器默认 --out 指向暂存目录，assert_not_protected 拒绝指向任何冻结数据目录。
"""
import collections
import importlib.util
import json
import os
import re
import statistics
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "zh_gap_collector.json")
STAGE = r"D:\ai_train\data\zh_gap_candidates"

NEED_COLLOQUIAL = 150     # §1.11 D：口语轴正样本 ≥150 条
NEED_FORMAL_SECOND = 150  # §1.9：formal 第二来源 ≥150 条

# 冒烟那两次调用的真实统计（行数在 build() 里与盘上文件核对；请求数只能记在这里）
SMOKE_RUNS = {
    "douban": {"cmd": "collect_human_genres_zh.py --source douban --limit 12",
               "requests": 1, "returned": 20, "added": 12,
               "movies_listed": 25, "movie_id_used": "1292052", "pages_per_movie": 1},
    "notice": {"cmd": "collect_human_genres_zh.py --source notice --limit 2",
               "per_site": {"jwc_jnu": {"links": 16, "tried": 8, "added": 2},
                            "moe": {"links": 3, "tried": 2, "added": 2},
                            "chinatax": {"links": 14, "tried": 2, "added": 2}},
               "added": 6},
}

DEFECTS = [
    {"id": "limit_overshoot", "symptom": "--limit 12 写进 18 条（整页 20 条一次写）",
     "fix": "页内循环也检查 added>=limit"},
    {"id": "english_comment", "symptom": "豆瓣热评里混了纯英文 'Fear Can Hold You Prisoner…'",
     "fix": "is_chinese_comment：汉字 <4 个不收"},
    {"id": "column_page", "symptom": "moe 栏目页 ./jyb_sjzl/sjzl_jfzxgg/ 带「公告」字样 → 抓回来是 951 字导航",
     "fix": "looks_like_article：只收 .html/.htm/.shtml 结尾的文章页（moe links 4→3）"},
    {"id": "footer_and_nav", "symptom": "jwc/moe 正文带 Copyright/版权所有 页脚；<p> 不足 400 时退回全页文本混进 200 字导航",
     "fix": "drop_footer（页脚/更新时间/阅读行）+ 回落阈值降到 FALLBACK_BELOW=200（393 字的稿子不再退回去吸导航）"},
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

    # 采集器声明（与脚本常量保持一致；测试会核对）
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
            "top": "colloquial", "fine": "short_comment",
        },
        "notice": {
            "sites": [{"key": k, "name": nm, "url": u} for k, nm, u in col.NOTICE_SITES],
            "keyword": col.NOTICE_KW.pattern,
            "len_range": [col.NOTICE_MIN_LEN, col.NOTICE_MAX_LEN],
            "fallback_below": col.FALLBACK_BELOW,
            "article_url_required": True,
            "gkey": "<site>:<doc_id>",
            "top": "formal", "fine": "notice",
        },
    }

    staged = {
        "dir": STAGE,
        "files": [
            {"file": "douban_short.jsonl", "n": len(d_rows),
             "by_top": dict(collections.Counter(r.get("top") for r in d_rows)),
             "by_source": dict(collections.Counter(r.get("source") for r in d_rows)),
             "distinct_gkeys": len({r.get("gkey") for r in d_rows}),
             "gkey_sample": sorted({r.get("gkey") for r in d_rows})[:5],
             "len": _lens(d_rows),
             "all_is_ai_0": all(r.get("is_ai") == 0 for r in d_rows),
             "max_len": max((len(r.get("text", "")) for r in d_rows), default=0),
             "samples": [r.get("text", "")[:40] for r in d_rows[:3]]},
            {"file": "notice_formal.jsonl", "n": len(n_rows),
             "by_top": dict(collections.Counter(r.get("top") for r in n_rows)),
             "by_site": dict(collections.Counter(r.get("site") for r in n_rows)),
             "distinct_gkeys": len({r.get("gkey") for r in n_rows}),
             "gkey_sample": sorted({r.get("gkey") for r in n_rows})[:5],
             "len": _lens(n_rows),
             "all_is_ai_0": all(r.get("is_ai") == 0 for r in n_rows),
             "samples": [r.get("text", "")[:40] for r in n_rows[:3]]},
        ],
    }

    smoke = dict(SMOKE_RUNS)
    smoke["douban"] = dict(smoke["douban"])
    smoke["douban"]["pass_rate"] = round(smoke["douban"]["added"] / smoke["douban"]["returned"], 4)
    smoke["douban"]["rows_on_disk_match"] = (smoke["douban"]["added"] == len(d_rows))
    smoke["notice"] = dict(smoke["notice"])
    smoke["notice"]["rows_on_disk_match"] = (smoke["notice"]["added"] == len(n_rows))
    smoke["notice"]["tried_total"] = sum(v["tried"] for v in smoke["notice"]["per_site"].values())

    gaps = {
        "colloquial_short_social_comments": {
            "need": NEED_COLLOQUIAL, "staged": len(d_rows),
            "remaining": NEED_COLLOQUIAL - len(d_rows),
            "group_keys_now": len({r.get("gkey") for r in d_rows}),
            "note": ("分组键=影片 id：按 §1.31 实测 73%%/60%% 通过率，每片 1 请求≈12-15 条 → "
                     "剩余 %d 条需 ≥%d 部不同影片（Top250 一页就 50 个 id）"
                     % (NEED_COLLOQUIAL - len(d_rows),
                        math_ceil((NEED_COLLOQUIAL - len(d_rows)) / 12))),
        },
        "formal_second_source": {
            "need": NEED_FORMAL_SECOND, "staged": len(n_rows),
            "remaining": NEED_FORMAL_SECOND - len(n_rows),
            "sites_contributing": len({r.get("site") for r in n_rows}),
            "note": ("formal 第二源要的是「跨来源」不是条数：现有 151 条全 v2ex:jobs，"
                     "暂存这 %d 条来自 %d 站 → 第一次有了非 jobs 的 formal 真人文本"
                     % (len(n_rows), len({r.get("site") for r in n_rows}))),
        },
    }

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generated_from": "scripts/zh_gap_collector_report.py",
        "purpose": ("§1.31 留的『点头即可跑』落地：--source douban / --source notice 写进采集器 + "
                    "小样本冒烟（12+6 条暂存），并修掉冒烟撞出的 4 个缺陷"),
        "read_only": True,
        "collected_corpus": True,
        "staged_only": True,
        "merged_into_training": False,
        "v9_frozen_split_touched": False,
        "collector_contract": contract,
        "smoke_runs": smoke,
        "staged": staged,
        "gaps": gaps,
        "defects_found_in_smoke": DEFECTS,
        "how_to_finish": {
            "douban_150": "python scripts/collect_human_genres_zh.py --source douban --limit 138",
            "notice_150": "python scripts/collect_human_genres_zh.py --source notice --limit 50",
            "note": ("两条命令都默认写暂存目录、按 norm(text) 续采去重（_load_seen）；"
                     "**采集完后仍要主人拍板才并入**：并入 = genre_v9_zh 重切 + 重测。"
                     "中文路由器架构 A/B/C（§1.11 E）未拍板，数据到手也进不了训练。"),
        },
    }


def math_ceil(x):
    return int(-(-x // 1))


def main():
    rep = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("wrote", os.path.abspath(OUT))
    print("staged: douban=%d notice=%d | defects=%d"
          % (rep["staged"]["files"][0]["n"], rep["staged"]["files"][1]["n"],
             len(rep["defects_found_in_smoke"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
