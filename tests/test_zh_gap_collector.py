# -*- coding: utf-8 -*-
"""中文缺口两源采集器（--source douban / --source notice）的守卫（回检#26）

锁死六件事:
1. 采集器声明：--source 有 douban/notice；默认 --out 是暂存目录；
   assert_not_protected 必须拒写冻结数据目录（genre_human_zh / genre_v9_zh / genre_v8 / genre_bal）。
2. 豆瓣短评判据：clean_comment 去 URL/#话题#/标签；纯英文热评不收（冒烟真撞到一条）；
   长度 8-200；gkey=douban:<movie_id>（分组键=影片 id）。
3. 正式通知判据：栏目页（以 / 结尾）不是文章页 → 不收；页脚/更新时间行丢掉；
   有 <p> 段落时不退回全页文本（退回会带 200 字导航）。
4. 报告自洽：staged 行数 == 冒烟 added；remaining == need - staged；pass_rate 算术；
   staged_only=true / merged_into_training=false（没并入冻结数据集）。
5. 报告脚本只读：只写自己的 JSON，不落 jsonl/npz。
6. CLI --help 退出 0 且不采集（不会因为加了新 source 就把 --help 变成一次抓取）。
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPTS = os.path.join(ROOT, "scripts")
SUP = os.path.join(ROOT, "docs", "zh_gap_collector.json")
STAGE = r"D:\ai_train\data\zh_gap_candidates"


def _load(mod_name, fname):
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(SCRIPTS, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


col = _load("collect_human_genres_zh", "collect_human_genres_zh.py")


class TestCollectorContract:
    def test_cli_offers_both_new_sources(self):
        src = open(os.path.join(SCRIPTS, "collect_human_genres_zh.py"), encoding="utf-8").read()
        assert '"douban"' in src and '"notice"' in src
        for flag in ("--out", "--pages-per-movie", "--movie-ids", "--pages", "--per-movie-cap"):
            assert flag in src, f"缺参数 {flag}"

    def test_default_out_is_staging_not_frozen(self):
        assert "zh_gap_candidates" in col.GAP_OUT
        col.assert_not_protected(col.GAP_OUT)      # 暂存目录允许

    @pytest.mark.parametrize("bad", [
        r"D:\ai_train\data\genre_human_zh",
        r"D:\ai_train\data\genre_v9_zh",
        r"D:\ai_train\data\genre_v8",
        r"D:\ai_train\data\genre_bal",
        r"D:\ai_train\data\genre_human_zh\raw_jobs.jsonl",
    ])
    def test_refuses_frozen_dataset_dirs(self, bad):
        with pytest.raises(SystemExit):
            col.assert_not_protected(bad)

    def test_help_exits_zero_without_collecting(self, tmp_path):
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "collect_human_genres_zh.py"),
                            "--help"], capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        assert r.returncode == 0
        assert "douban" in r.stdout and "notice" in r.stdout
        assert "STATS" not in r.stdout and "条" not in r.stdout.split("options")[0], \
            "--help 不得触发采集"


class TestDoubanFilters:
    def test_clean_comment_strips_noise(self):
        out = col.clean_comment("好片！https://x.y/z #话题# <b>加粗</b>\n第二行")
        assert "http" not in out and "#" not in out and "<" not in out
        assert "好片" in out and "第二行" in out

    def test_english_comment_rejected(self, tmp_path):
        fp = tmp_path / "d.jsonl"
        seen = set()
        with open(fp, "a", encoding="utf-8") as f:
            assert col._douban_write(f, seen, "1", "Fear Can Hold You Prisoner, Hope Can Set You Free") == 0
            assert col._douban_write(f, seen, "1", "too short") == 0
            assert col._douban_write(f, seen, "1", "超级喜欢超级喜欢,不看的话人生不圆满.") == 1
            assert col._douban_write(f, seen, "1", "超级喜欢超级喜欢,不看的话人生不圆满.") == 0, "同文必须去重"
        rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        assert len(rows) == 1
        assert rows[0]["gkey"] == "douban:1" and rows[0]["movie_id"] == "1"
        assert rows[0]["top"] == "colloquial" and rows[0]["is_ai"] == 0

    def test_len_bounds_are_8_200(self):
        assert (col.COMMENT_MIN_LEN, col.COMMENT_MAX_LEN) == (8, 200)

    def test_referer_header_present(self):
        assert col.DOUBAN_HEADERS.get("Referer") == "https://movie.douban.com/"


class TestNoticeFilters:
    def test_column_page_is_not_article(self):
        assert col.looks_like_article("http://www.moe.gov.cn/jyb_sjzl/sjzl_jfzxgg/") is False
        assert col.looks_like_article("https://jwc.jnu.edu.cn/2026/1204/c6765a868511/page.htm") is True
        assert col.looks_like_article("http://www.moe.gov.cn/srcsite/A05/s3040/202612/t20261210_1461869.html") is True
        assert col.looks_like_article("https://www.chinatax.gov.cn/zcfgk/c100012/c5254274/content.html") is True

    def test_notice_links_absolutize_and_filter(self):
        html = ('<a href="/a/c1/page.htm">关于开展2026年本科课程评估的通知</a>'
                '<a href="./jyb_sjzl/sjzl_jfzxgg/">教育经费执行公告</a>'
                '<a href="/b/t2.html">首页</a>'
                '<a href="http://x.cn/t20261210_1.html">关于做好毕业生就业工作的通知</a>')
        links = col.notice_links(html, "https://jwc.jnu.edu.cn/")
        urls = [u for u, _ in links]
        assert any(u.endswith("/a/c1/page.htm") for u in urls)
        assert all("jyb_sjzl" not in u for u in urls), "栏目页不得进候选"
        assert all(len(t) >= 8 for _, t in links)
        assert len(urls) == len(set(urls))

    def test_doc_id_stable(self):
        a = col.notice_doc_id("http://www.moe.gov.cn/srcsite/x/t20261210_1461869.html")
        assert a == "1461869"
        assert col.notice_doc_id("https://example.cn/abc/") == col.notice_doc_id("https://example.cn/abc/")
        assert len(col.notice_doc_id("https://example.cn/abc/")) == 10

    def test_footer_and_meta_lines_dropped(self):
        t = ("各教学单位：\n正文第一段。\nCopyright © 暨南大学本科生院 All rights reserved.\n"
             "更新时间：2026-12-4 14:52:05\n阅读：12次\n地址：广州市 暨南大学教务处（邮编：510632）\n末段。")
        out = col.drop_footer(t)
        for bad in ("Copyright", "ICP", "更新时间", "阅读：", "邮编"):
            assert bad not in out, f"未去掉 {bad}: {out!r}"
        assert "各教学单位" in out and "末段" in out

    def test_notice_text_prefers_p_and_does_not_fall_back_to_nav(self):
        body = "".join("<p>%s</p>" % ("这是一段足够长的通知正文内容。" * 6) for _ in range(6))
        t = col.notice_text("<html><body>首页 资讯中心 通知 关于 学院 登录" + body + "</body></html>")
        assert "首页 资讯中心" not in t
        assert len(t) >= col.NOTICE_MIN_LEN
        # <p> 段落只有 393 字（<400 但 >=200）时不得退回全页文本吸导航
        short = "<div>首页 资讯中心 通知</div>" + "".join("<p>%s</p>" % "短正文一段。" for _ in range(1)) \
                + "<p>%s</p>" % ("通知正文。" * 78)
        t2 = col.notice_text(short)
        assert "资讯中心" not in t2
        assert col.FALLBACK_BELOW < len(t2) < col.NOTICE_MIN_LEN


class TestPaginationAndCaps:
    """回检#28 的三个新行为（离线，不联网）。"""

    def test_abs_url_root_absolute_on_deep_base(self):
        base = "https://jwc.jnu.edu.cn/6765/list.htm"
        assert col.abs_url(base, "/2026/1209/c6765a868734/page.htm") == \
            "https://jwc.jnu.edu.cn/2026/1209/c6765a868734/page.htm"
        assert col.abs_url(base, "https://x.cn/a.html") == "https://x.cn/a.html"
        # 旧实现在这里会拼成 list.htm/2026/... → 404
        assert "list.htm/" not in col.abs_url(base, "/2026/1209/c6765a868734/page.htm")

    def test_notice_list_pages_expand_only_when_pages_gt_1(self):
        home = "https://jwc.jnu.edu.cn/"
        assert col.notice_list_pages("jwc_jnu", home, 1) == [home]
        p = col.notice_list_pages("jwc_jnu", home, 5)
        assert len(p) == 5 and p[0] == home and any(u.endswith("list2.htm") for u in p)
        m = col.notice_list_pages("moe", "http://www.moe.gov.cn/", 4)
        assert len(m) == 4 and any("index_1.html" in u for u in m)
        assert col.notice_list_pages("chinatax", "http://www.chinatax.gov.cn/", 4) == \
            ["http://www.chinatax.gov.cn/"]

    def test_douban_per_movie_cap_enforced(self, tmp_path, monkeypatch):
        def fake_get(url, headers=None, timeout=20, tries=2):
            mid = url.split("/movie/")[1].split("/")[0]
            items = [{"comment": "第%s部影片的第%d条中文短评内容凑字数" % (mid, i)} for i in range(12)]
            return 200, json.dumps({"interests": items})

        monkeypatch.setattr(col, "http_get", fake_get)
        monkeypatch.setattr(col.time, "sleep", lambda *_: None)
        fp = tmp_path / "d.jsonl"
        seen = set()
        with open(fp, "a", encoding="utf-8") as f:
            added, st = col.collect_douban(20, ["1", "2", "3"], seen, f, per_movie_cap=4)
        rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        assert added == len(rows) == 12, "3 部片 × 上限 4 = 12（limit 20 不该被单片吃满）"
        assert len({r["gkey"] for r in rows}) == 3
        assert max(__import__("collections").Counter(r["gkey"] for r in rows).values()) == 4
        assert st["requests"] == 3


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(SUP):
        pytest.skip("zh_gap_collector.json 未生成")
    return json.load(open(SUP, encoding="utf-8"))

@pytest.mark.skipif(not os.path.exists(SUP), reason="zh_gap_collector.json 未生成")
class TestReport:
    def test_staged_only_not_merged(self, rep):
        assert rep["staged_only"] is True
        assert rep["merged_into_training"] is False
        assert rep["v9_frozen_split_touched"] is False

    def test_staged_counts_match_runs(self, rep):
        f = {x["file"]: x for x in rep["staged"]["files"]}
        runs = rep["runs"]
        d_runs = [r for r in runs if r["source"] == "douban"]
        d_final = [r for r in d_runs if not r.get("superseded")][-1]
        assert f["douban_short.jsonl"]["n"] == d_final["added"] == 150
        assert sum(r["added"] for r in runs if r["source"] == "notice") == \
            f["notice_formal.jsonl"]["n"] == 163
        acc = rep["run_accounting"]
        assert acc["notice_sums_match_disk"] is True
        assert acc["douban_final_match_disk"] is True

    def test_pass_rate_and_gap_arithmetic(self, rep):
        runs = rep["runs"]
        n_runs = [r for r in runs if r["source"] == "notice"]
        tried = sum(r["tried"] for r in n_runs)
        added = sum(r["added"] for r in n_runs)
        assert rep["run_accounting"]["notice_tried_total"] == tried
        assert rep["run_accounting"]["notice_pass_rate_pooled"] == round(added / tried, 4)
        for key in ("colloquial_short_social_comments", "formal_second_source"):
            g = rep["gaps"][key]
            assert g["need"] == 150
            assert g["remaining"] == max(0, g["need"] - g["staged"])
            assert g["staged"] >= g["need"] and g["filled"] is True
            assert g["remaining"] == 0

    def test_contract_matches_module(self, rep):
        c = rep["collector_contract"]
        assert c["cli_sources"] == ["api", "html", "douban", "notice"]
        assert [s["key"] for s in c["notice"]["sites"]] == [k for k, _, _ in col.NOTICE_SITES]
        assert c["notice"]["len_range"] == [col.NOTICE_MIN_LEN, col.NOTICE_MAX_LEN]
        assert c["douban"]["len_range"] == [col.COMMENT_MIN_LEN, col.COMMENT_MAX_LEN]
        assert c["douban"]["requires_referer"] == "https://movie.douban.com/"
        assert c["notice"]["column_pages"] == sorted(col.NOTICE_COLUMN_PAGES.keys())

    def test_defects_recorded(self, rep):
        ids = {d["id"] for d in rep["defects_found"]}
        assert {"limit_overshoot", "english_comment", "column_page", "footer_and_nav"} <= ids
        assert {"deep_list_url", "notice_no_pagination", "douban_group_concentration"} <= ids

    def test_how_to_finish_mentions_need_for_decision(self, rep):
        h = rep["how_to_finish"]
        assert "拍板" in h["note"] and "重切" in h["note"]
        assert "--source douban" in h["douban_150"]
        assert "--source notice" in h["notice_150"]
        assert "已跑完" in h["douban_150"]
        assert rep["merged_into_training"] is False

    def test_douban_groups_are_not_concentrated(self, rep):
        """§1.31 要求 ≥11 部不同影片；D3 加 --per-movie-cap 后必须达标。"""
        f = rep["staged"]["files"][0]
        assert f["distinct_gkeys"] >= 11
        assert f["max_per_gkey"] <= 8
        assert rep["gaps"]["colloquial_short_social_comments"]["group_keys_now"] == f["distinct_gkeys"]
        assert f["norm_dupes"] == 0

    def test_notice_spans_three_sites(self, rep):
        f = rep["staged"]["files"][1]
        assert set(f["by_site"]) == {"jwc_jnu", "moe", "chinatax"}
        assert f["distinct_gkeys"] == f["n"], "doc_id 应彼此不同"
        assert f["norm_dupes"] == 0


    def test_report_script_is_read_only(self):
        src = open(os.path.join(SCRIPTS, "zh_gap_collector_report.py"), encoding="utf-8").read()
        assert "np.save" not in src and "pickle" not in src and "joblib" not in src
        assert '"a"' not in src and "'a'" not in src, "报告脚本不得以追加模式写文件"


@pytest.mark.skipif(not os.path.isdir(STAGE), reason="暂存目录不在本地")
class TestStagedRowsOnDisk:
    def test_douban_rows_conform(self):
        fp = os.path.join(STAGE, "douban_short.jsonl")
        if not os.path.exists(fp):
            pytest.skip("douban 暂存未落盘")
        rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        assert rows
        for r in rows:
            assert r["top"] == "colloquial" and r["is_ai"] == 0
            assert r["gkey"].startswith("douban:") and r["gkey"] == "douban:%s" % r["movie_id"]
            assert 8 <= len(r["text"]) <= 200
            assert len(col.CJK_RE.findall(r["text"])) >= 4
        assert len({r["movie_id"] for r in rows}) >= 11, "分组键=影片 id，必须 ≥11 部片"

    def test_notice_rows_conform(self):
        fp = os.path.join(STAGE, "notice_formal.jsonl")
        if not os.path.exists(fp):
            pytest.skip("notice 暂存未落盘")
        rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        assert rows
        for r in rows:
            assert r["top"] == "formal" and r["is_ai"] == 0
            assert r["gkey"] == "%s:%s" % (r["site"], r["doc_id"])
            assert col.NOTICE_MIN_LEN <= len(r["text"]) <= col.NOTICE_MAX_LEN
            assert "Copyright" not in r["text"] and "ICP备" not in r["text"]

    def test_staged_does_not_touch_frozen_v9(self):
        """暂存行不得出现在 genre_v9_zh 的冻结切分里（未合并）。"""
        v9 = r"D:\ai_train\data\genre_v9_zh\test.jsonl"
        if not os.path.exists(v9):
            pytest.skip("genre_v9_zh 不在本地")
        frozen = set()
        for split in ("train", "val", "test"):
            p = os.path.join(os.path.dirname(v9), split + ".jsonl")
            if os.path.exists(p):
                for l in open(p, encoding="utf-8"):
                    if l.strip():
                        frozen.add(col.norm(json.loads(l)["text"]))
        for fn in ("douban_short.jsonl", "notice_formal.jsonl"):
            p = os.path.join(STAGE, fn)
            if not os.path.exists(p):
                continue
            for l in open(p, encoding="utf-8"):
                if l.strip():
                    assert col.norm(json.loads(l)["text"]) not in frozen
