# -*- coding: utf-8 -*-
"""`cross_generator` 的拟合侧 AI 条数（`n_keep_ai`）必须披露（回检#67，§1.57）

起因（§1.56 / 回检#66 只读投影）：`cross_generator` 是 leave-one-generator-out —— 把该文体
test 里最常见的生成器整批留出后，模型只在剩下的 AI 行上拟合。这格数字从 2026-12-14 起
对外写的就是 `formal 100%(42)` / `descriptive 96%(75)`，但**拟合侧有几条 AI 从没写过**：
formal 只剩 **36** 条（qwen15 17 + VL-30B 19，164 条 1.5b 全被留出）、descriptive 只剩
**27** 条（VL-30B）。读 recall 的人会默认那是「在大得多的 AI 训练集上学出来的能力」。

本文件锁死：
1. 有 cross_generator 的文体必须带 `n_keep` / `n_keep_ai` / `n_keep_human` /
   `n_keep_ai_by_gen`，且账目自洽（by_gen 之和 == n_keep_ai、AI+人类 == n_keep）；
2. 这两个数是**从行算出来的**：盘上有 genre_v8 时按同一规则重算必须逐位复现；
3. 这层披露**不许动指标**：recall / n / valid / 四文体 F1 / claim_gate 一个字都不许变；
4. 顶层 `cross_generator_fit_side_note` 必须带引用规则（引用 recall 要同写 n_keep_ai）；
5. 人读指标卡也要写出拟合侧规模（不能只有机读产物有）。
"""
import json
import os
import re

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
CARD = os.path.join(ROOT, "docs", "P2_DESCRIPTIVE_SPECIALIST.md")
SCRIPT = os.path.join(ROOT, "scripts", "p2_clean_eval.py")
DATA = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")

pytestmark = pytest.mark.skipif(not os.path.exists(CLEAN),
                                reason="p2_clean_eval.json 未生成")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def clean():
    return _load(CLEAN)


@pytest.fixture(scope="module")
def spec(clean):
    return clean["sections"]["specialist"]


@pytest.fixture(scope="module")
def card():
    with open(CARD, encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def src():
    with open(SCRIPT, encoding="utf-8") as f:
        return f.read()


class TestDisclosurePresent:
    @pytest.mark.parametrize("g", ["formal", "descriptive"])
    def test_fit_side_fields_present_and_consistent(self, spec, g):
        cg = spec[g]["cross_generator"]
        assert cg is not None
        for k in ("n_keep", "n_keep_ai", "n_keep_human", "n_keep_ai_by_gen"):
            assert k in cg, "cross_generator 缺披露字段 %s（§1.57）" % k
        assert sum(cg["n_keep_ai_by_gen"].values()) == cg["n_keep_ai"]
        assert cg["n_keep_ai"] + cg["n_keep_human"] == cg["n_keep"]
        # 留出生成器必须不在拟合侧 AI 的生成器分布里（真 leave-one-generator-out）
        assert cg["held_out_generator"] not in cg["n_keep_ai_by_gen"]

    def test_frozen_fit_side_numbers(self, spec):
        """§1.56 投影里的两个数：formal 36 / descriptive 27。"""
        assert spec["formal"]["cross_generator"]["n_keep_ai"] == 36
        assert spec["descriptive"]["cross_generator"]["n_keep_ai"] == 27
        assert spec["formal"]["cross_generator"]["n_keep_ai_by_gen"] == {
            "Qwen3-VL-30B-A3B": 19, "qwen15": 17}
        assert spec["descriptive"]["cross_generator"]["n_keep_ai_by_gen"] == {
            "Qwen3-VL-30B-A3B": 27}

    def test_top_level_note_states_the_rule(self, clean, spec):
        note = clean["cross_generator_fit_side_note"]
        assert "n_keep_ai" in note["rule"]
        assert "拟合" in note["rule"]
        for g in ("formal", "descriptive"):
            assert note["observed"][g]["n_keep_ai"] == spec[g]["cross_generator"]["n_keep_ai"]
            assert note["observed"][g]["n_keep"] == spec[g]["cross_generator"]["n_keep"]
        # 只披露, 不许顺手改判定
        assert "拍板" in note["decision_pending"]


class TestMetricsUntouched:
    def test_cross_generator_headline_numbers_unchanged(self, spec):
        f = spec["formal"]["cross_generator"]
        d = spec["descriptive"]["cross_generator"]
        assert (f["held_out_generator"], f["n"], f["recall"], f["valid"]) == \
               ("qwen2.5-1.5b", 42, 1.0, True)
        assert (d["held_out_generator"], d["n"], d["recall"], d["valid"]) == \
               ("Qwen2.5-1.5B-OV-GPU", 75, 0.96, True)
        assert spec["instructional"]["cross_generator"] is None
        assert spec["colloquial"]["cross_generator"] is None

    def test_claim_gate_and_frozen_metrics_unchanged(self, spec, clean):
        assert clean["claim_gate"]["eligible_genres"] == ["descriptive"]
        assert clean["claim_gate"]["observation_only"] == ["formal", "instructional", "colloquial"]
        assert "当前 1 个" in clean["claim_gate"]["p3_precondition"]
        assert round(spec["descriptive"]["specialist"]["f1"], 4) == 0.9878
        assert round(spec["descriptive"]["specialist"]["fpr"], 4) == 0.0169
        assert spec["descriptive"]["n_ai"] == 82
        assert spec["descriptive"]["verdict"] == "✅通过"


class TestComputedNotHardcoded:
    def test_script_derives_from_keep_rows(self, src):
        assert "n_keep_ai" in src
        assert "keep_ai" in src
        assert re.search(r"Counter\(\s*\n?\s*r\[\"gkey\"\]", src) or 'split("|")[-1]' in src
        # 不许把 36 / 27 抄成字面量
        assert not re.search(r"n_keep_ai\"?\s*[:=]\s*(36|27)\b", src)
        assert not re.search(r"\"n_keep_ai\"\s*:\s*\d+", src)

    @pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "train.jsonl")),
                        reason="genre_v8 冻结切分不在本机")
    def test_recompute_from_disk_matches(self, spec):
        import collections

        def load(n):
            with open(os.path.join(DATA, n + ".jsonl"), encoding="utf-8") as f:
                return [json.loads(l) for l in f if l.strip()]

        tr, va, te = load("train"), load("val"), load("test")
        for g in ("formal", "descriptive"):
            fit = [r for r in tr + va if r["top"] == g]
            ai_te = [r for r in te if r["top"] == g and r["is_ai"] == 1]
            held = collections.Counter(r["gkey"].split("|")[-1] for r in ai_te).most_common(1)[0][0]
            keep = [r for r in fit if not (r["is_ai"] == 1 and r["gkey"].endswith("|" + held))]
            keep_ai = [r for r in keep if r["is_ai"] == 1]
            cg = spec[g]["cross_generator"]
            assert cg["held_out_generator"] == held
            assert cg["n_keep"] == len(keep)
            assert cg["n_keep_ai"] == len(keep_ai)
            assert cg["n_keep_ai_by_gen"] == dict(sorted(
                collections.Counter(r["gkey"].split("|")[-1] for r in keep_ai).items()))


class TestCardAlsoDiscloses:
    def test_card_states_fit_side_size(self, card, spec):
        assert "拟合侧规模" in card
        assert "n_keep_ai" in card
        assert "27 条 AI 行" in card
        cg = spec["descriptive"]["cross_generator"]
        assert "拟合集共 %d 行" % cg["n_keep"] in card
        assert "人类 %d" % cg["n_keep_human"] in card
