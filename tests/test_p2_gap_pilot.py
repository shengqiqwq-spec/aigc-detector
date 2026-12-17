# -*- coding: utf-8 -*-
"""P2 缺口补样试产（scripts/p2_gap_pilot.py → docs/p2_gap_pilot.json）

回检#20：§1.17 定量出 P2 第二子项目缺口 = instructional 池 +79 AI / colloquial 池 +56 AI，
盘上余量 0；§1.25 恢复了生成器但「过滤丢弃率未测」。本组守卫锁八件事：
1. 缺口数字来自 p2_pool_supply_audit.json（79/56），不是手抄。
2. 试产记账自洽：accepted + sum(filtered) == attempts；pass_rate == accepted/attempts；
   raw_needed == ceil(need/pass_rate)；projected_minutes 对得上实测 sec_per_attempt。
3. 判据是「按池内 AI 行长度分位」定的：colloquial 下界 < 400（不再踩 gen_ai_text.bad_en 的 400 字坑），
   区间覆盖池内 AI 中位数，且两档都给 why。
4. 拒识判据覆盖了试产里真出现过的垃圾：refusal（"I'm sorry ... language model"）必须被 META_MARKERS
   拦下；emoji / hashtag / 标题行 各有独立原因。
5. 池内格式痕迹已被量出来（AI 有标题行、人类 0）→ 新候选在 clean 阶段剥标题行的依据。
6. 第二生成器角色不夸大：colloquial 是第二生成器（不是 VL-30B），instructional 只加条数。
7. 暂存候选（若在本地）字段/长度/清洁度合规，且**没有**任何一条进了 genre_v8。
8. 脚本只写暂存目录+自己的 JSON；暂存目录不能在 genre_v8 里；合并会作废冻结切分必须写明。
"""
import json
import math
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_gap_pilot.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_gap_pilot.py")
SUPPLY = os.path.join(ROOT, "docs", "p2_pool_supply_audit.json")
STAGE_DIR = r"D:/ai_train/data/p2_gap_candidates"
V8_DIR = r"D:/ai_train/data/genre_v8"

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="p2_gap_pilot.json 未生成")

_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D\u2190-\u21FF\u2700-\u27BF]")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(OUT, encoding="utf-8"))


@pytest.fixture(scope="module")
def script_src():
    return open(SCRIPT, encoding="utf-8").read()


class TestGapPilotReport:
    def test_gap_numbers_come_from_supply_audit(self, rep):
        gb = json.load(open(SUPPLY, encoding="utf-8"))["gap_budget"]
        assert rep["gap_source"]["need"]["instructional"] == gb["instructional_ai_test"]["need"] == 79
        assert rep["gap_source"]["need"]["colloquial"] == gb["colloquial_ai_test"]["need"] == 56

    def test_counts_and_arithmetic_are_consistent(self, rep):
        for g, p in rep["pilots"].items():
            assert set(p) >= {"attempts", "accepted", "pass_rate", "filtered", "sec_per_attempt",
                              "raw_needed_for_gap", "projected_minutes_for_gap"}
            assert p["accepted"] + sum(p["filtered"].values()) == p["attempts"], g
            assert p["attempts"] > 0
            assert abs(p["pass_rate"] - p["accepted"] / p["attempts"]) <= 1e-3, g
            need = rep["gap_source"]["need"][g]
            if p["pass_rate"] > 0:
                exp = math.ceil(need / p["pass_rate"])
                assert p["raw_needed_for_gap"] == exp, g
                minutes = exp * p["sec_per_attempt"] / 60
                assert abs(p["projected_minutes_for_gap"] - minutes) <= 0.2, g

    def test_accepted_rows_report_lengths(self, rep):
        for g, p in rep["pilots"].items():
            if p["accepted"]:
                assert p["chars_min"] <= p["chars_mean"] <= p["chars_max"], g
                assert p["samples"] and p["samples"][0]["text"]

    def test_rules_are_evidence_based_and_respect_the_400_char_trap(self, rep):
        rules = rep["rules"]
        assert rules["colloquial"]["min_chars"] < 400, "colloquial 不能踩 gen_ai_text.bad_en 的 400 字下界"
        assert "gen_ai_text.bad_en" in rules["colloquial"]["why"]
        for g, r in rules.items():
            assert r["min_chars"] < r["max_chars"]
            assert r["why"]
            stats = rep["pool_length_stats"][g]["ai"]
            assert r["min_chars"] <= stats["median"] <= r["max_chars"], g
        assert rep["rule_calibration_note"], "第一版判据被 8/8 拒掉这件事要留档"

    def test_rules_reject_refusal_emoji_hashtag_title(self, rep, script_src):
        for g in ("instructional", "colloquial"):
            assert rep["rules"][g]["emoji_max"] == 0
        # 试产里真出现过 "I'm sorry, but it seems I've misunderstood..." 的 refusal 行
        assert "i'm sorry" in script_src.lower()
        assert "language model" in script_src.lower()
        for reason in ("emoji", "hashtag", "meta_echo"):
            assert f'return "{reason}"' in script_src

    def test_pool_format_artifact_measured_and_title_stripped(self, rep, script_src):
        fa = rep["pool_format_artifacts"]
        for g in ("instructional", "colloquial"):
            assert fa[g]["human"]["share"] == 0.0, g
            assert fa[g]["ai"]["share"] > 0.2, g
        assert "_TITLE_LINE" in script_src

    def test_second_generator_role_not_overstated(self, rep):
        sg = rep["second_generator"]
        assert sg["colloquial"]["is_second_generator"] is True
        assert sg["colloquial"]["this_model"] not in sg["colloquial"]["pool_generators"]
        assert sg["colloquial"]["pool_generators"] == ["Qwen3-VL-30B-A3B"]
        assert sg["instructional"]["is_second_generator"] is False
        assert "只加条数" in sg["instructional"]["note"] or "只是加条数" in sg["instructional"]["note"]

    def test_staging_is_not_merged_and_frozen_split_caveat_present(self, rep):
        st = rep["staging"]
        assert st["merged_into_pool"] is False
        assert st["genre_v8_untouched"] is True
        assert st["frozen_split_invalidated_if_merged"] is True
        assert "拍板" in st["why_wait"] and "冻结切分作废" in st["why_wait"]
        assert rep["not_done"]


class TestGapPilotStaging:
    @pytest.mark.skipif(not os.path.isdir(STAGE_DIR), reason="暂存目录不在本地")
    def test_staged_rows_follow_the_rules(self, rep):
        meta = ["i'm sorry", "language model", "as an ai", "no hashtags", "ordinary person typing"]
        for g in ("instructional", "colloquial"):
            fp = os.path.join(STAGE_DIR, g + ".jsonl")
            if not os.path.isfile(fp):
                continue
            r = rep["rules"][g]
            rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
            assert rows, f"{g} 暂存文件为空"
            seen = set()
            for row in rows:
                t = row["text"]
                assert row["top"] == g and row["is_ai"] == 1
                assert row["gkey"].startswith("AI|p2_gap_pilot.jsonl|")
                assert "1.5B" in row["gkey"]
                assert r["min_chars"] <= len(t) <= r["max_chars"], (g, len(t))
                low = t.lower()[:200]
                for m in meta:
                    assert m not in low, (g, m, t[:80])
                assert not _EMOJI.search(t), (g, t[:80])
                assert "#" not in t, (g, t[:80])
                if g == "instructional":
                    assert len(re.findall(r"(?m)^\s*(?:\d+[.)]|step\s*\d+)", t)) >= 2
                assert not (len(t.split("\n")[0]) < 60 and t.split("\n")[1:2] == [""]), (g, "标题行没剥")
                k = re.sub(r"\s+", " ", t.strip().lower())
                assert k not in seen, "暂存内重复"
                seen.add(k)

    @pytest.mark.skipif(not os.path.isfile(os.path.join(V8_DIR, "test.jsonl")),
                        reason="genre_v8 不在本地")
    def test_staged_rows_not_merged_into_genre_v8(self, rep):
        v8 = set()
        for n in ("train", "val", "test"):
            for l in open(os.path.join(V8_DIR, n + ".jsonl"), encoding="utf-8"):
                if l.strip():
                    v8.add(re.sub(r"\s+", " ", json.loads(l)["text"].strip().lower()))
        leaked = 0
        for g in ("instructional", "colloquial"):
            fp = os.path.join(STAGE_DIR, g + ".jsonl")
            if not os.path.isfile(fp):
                continue
            for l in open(fp, encoding="utf-8"):
                if l.strip():
                    t = re.sub(r"\s+", " ", json.loads(l)["text"].strip().lower())
                    leaked += int(t in v8)
        assert leaked == 0, "试探产候选不应进 genre_v8（合并要等拍板）"


class TestGapPilotScriptSafety:
    def test_script_only_writes_staging_and_own_json(self, script_src):
        assert 'STAGE_DIR = r"D:/ai_train/data/p2_gap_candidates"' in script_src
        assert "refusing: staging dir is inside genre_v8" in script_src
        # 没有任何对 genre_v8 的写打开
        assert 'V8_DIR, "w"' not in script_src
        assert "V8_DIR" in script_src and "open(p, encoding=" in script_src
        assert script_src.count("json.dump(report") == 1
