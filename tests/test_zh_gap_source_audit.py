# -*- coding: utf-8 -*-
"""中文缺口语料源实测的守卫（scripts/zh_gap_source_audit.py → docs/zh_gap_source_audit.json）

回检#25: 中文侧卡了两周的两个数据缺口（§1.11 D / §1.11 F）第一次有「盘上存量 + 源实测」
数字。守六件事:
1. 盘上存量：formal 151 条只有唯一来源 v2ex:jobs（跨来源验证为零），非 jobs 源 = 0；
   口语轴要的「短社交评论」盘上 0 条（v2ex 是中位 319 字长叙事，HC3 中文真人是问答体）。
2. 豆瓣短评接口实测可用：3 请求 60 条里 44 条过稿（73%），中位 48 字 → 短社交评论供给存在。
3. 投影算术自洽：requests_needed == ceil(150 / yield_per_request)，且因分组键必须是影片 id，
   不同影片数 ≥ requests_needed（不许出现「一两部片子凑 150 条」的写法）。
4. 正式第二源：≥2 个候选站能拿到 HTML 全文（≥400 字）的通知稿；失败的候选项必须
   留下 error（不许静默丢站）。
5. 本脚本只做连通性探测，不采集语料：报告里 collected_corpus=false，样例 ≤3 条且 ≤60 字。
6. 脚本只读：唯一写操作是写自己的 JSON，无 jsonl 落盘、无 npz/joblib。
"""
import json
import math
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SUP = os.path.join(ROOT, "docs", "zh_gap_source_audit.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_gap_source_audit.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(SUP), reason="zh_gap_source_audit.json 未生成（需 D:/ai_train 与联网探测）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(SUP, encoding="utf-8"))


class TestZhDiskSupply:
    def test_report_is_disk_only_probe(self, rep):
        assert rep["read_only"] is True
        assert rep["collected_corpus"] is False
        assert rep["gaps"] == {"colloquial_short_social_comments": 150, "formal_second_source": 150}

    def test_formal_is_single_source(self, rep):
        g = rep["disk_supply"]["genre_human_zh"]
        assert g["n"] == 765
        assert g["formal_by_source"] == {"v2ex:jobs": 151}
        assert g["formal_non_jobs"] == 0
        assert g["formal_sources_distinct"] == 1
        # 151 条是中位 886 字的招聘贴，不是「通知/公告」体 —— 只是同一语域的近似物
        assert g["formal_len"]["median"] == 886

    def test_colloquial_on_disk_is_not_short_social(self, rep):
        g = rep["disk_supply"]["genre_human_zh"]
        assert g["colloquial_len"]["median"] == 319.0
        assert g["colloquial_len"]["le_200"] == 50
        b = rep["disk_supply"]["genre_bal_zh_human"]
        assert b["colloquial_n"] == 116 and b["colloquial_len"]["median"] == 108.0
        assert rep["disk_supply"]["short_social_comment_on_disk"] == 0
        assert "短社交评论" in rep["disk_supply"]["note"]


class TestDoubanShortComments:
    def test_probe_is_real_and_clean(self, rep):
        d = rep["source_probe"]["douban_short_comments"]
        assert d["need_referer_header"] is True
        assert [x["status"] for x in d["per_request"]] == [200, 200, 200]
        assert d["errors"] == []
        assert d["returned_total"] == 60 and d["pass_total"] == 44
        assert d["comment_len"]["median"] == 48
        assert 0.5 < d["pass_rate"] < 0.9

    def test_yield_matches_per_request(self, rep):
        d = rep["source_probe"]["douban_short_comments"]
        assert d["yield_per_request"] == round(d["pass_total"] / len(d["per_request"]), 2)
        assert d["pass_total"] == sum(x["pass"] for x in d["per_request"])

    def test_projection_arithmetic_and_group_key(self, rep):
        d = rep["source_probe"]["douban_short_comments"]
        need = rep["gaps"]["colloquial_short_social_comments"]
        proj = d["projection"]
        assert proj["requests_needed"] == math.ceil(need / d["yield_per_request"])
        assert proj["requests_needed"] == 11
        # 分组键 = 影片 id → 不能靠 1-2 部片翻页凑 150 条
        assert proj["movies_needed_at_1page_each"] == proj["requests_needed"]
        assert proj["movies_needed_at_1page_each"] > 2
        assert "影片 id" in proj["note"]
        assert proj["minutes_needed"] < 5  # 0.35s/请求 → 不到 1 分钟


class TestFormalSecondSource:
    def test_candidates_are_accounted_for(self, rep):
        f = rep["source_probe"]["formal_notices"]
        assert f["need"] == 150
        assert len(f["candidates"]) == 4
        for c in f["candidates"]:
            # 每个候选都要么有 detail 结果、要么有明确 error（不许静默丢站）
            assert c.get("detail") or c.get("error"), c["key"]

    def test_at_least_two_sites_yield_full_text_notices(self, rep):
        f = rep["source_probe"]["formal_notices"]
        assert len(f["usable_sites"]) >= 2
        assert "jwc_jnu" in f["usable_sites"]
        for c in f["candidates"]:
            if c["key"] in f["usable_sites"]:
                assert any(d.get("looks_full_text") for d in c["detail"]), c["key"]
                assert any(d.get("text_chars", 0) >= 400 for d in c["detail"]), c["key"]


class TestNoCorpusWasCollected:
    def test_samples_are_tiny(self, rep):
        d = rep["source_probe"]["douban_short_comments"]
        assert len(d["samples"]) <= 3
        assert all(len(s) <= 60 for s in d["samples"])

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(OUT, "w"' in src
        assert "np.savez" not in src and "joblib" not in src
        assert ".jsonl" not in writes[0]
        # 采集器必须能被认出来：本脚本只探测，不落语料
        assert "collected_corpus" in src
