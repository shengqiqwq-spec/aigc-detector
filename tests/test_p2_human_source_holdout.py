# -*- coding: utf-8 -*-
"""人类侧「留出来源」审计（回检#27, §1.33）守卫

scripts/p2_human_source_holdout.py → docs/p2_human_source_holdout.json

锁七件事：
1. 只读；冻结对照四类全部逐位复现（formal 0.22/3.30%、instructional 0.24/0.0%、
   descriptive 0.49/1.69%、colloquial 0.18/0.0%）→ 口径没漂。
2. 留出来源的结构：formal 3 个 SE 站点 / instructional 4 / descriptive 3 → 逐站留出；
   colloquial 100 个 HC3 题目 id → 5 折；账目自洽（pooled == 逐组之和）。
3. 核心发现：**人类侧「留出来源」的误报代价是真的**——
   descriptive 1.69% → **5.09%**（275 条未见真人；最坏 movies 7.4%）、
   formal 3.30% → **8.44%**（最坏 politics 15.3%）、instructional 0.0% → 0.94%、
   colloquial 0.0% → 0.0%（只跨题目、同平台，不算换来源）。
4. 同口径「见过来源随机留 1/3 真人」的对照远低于 LOSO（descriptive 1.39%、formal 0.42%）
   → 这个差是**来源泛化**的代价，不是样本量效应。
5. AI 侧不受影响：留出来源后冻结 test AI 在冻结阈值下召回 formal 1.0 / descriptive 0.9878。
6. **阈值口径坑**：p2_clean_eval.cross_generator 的 in_sample 阈值系统性偏松
   （连见过来源的对照都有两位数误报；formal 26.2% / descriptive 42.2%）→ 不可当发布阈值用。
7. 不改任何已发布结论 / claim_gate：eligible 仍 ['descriptive']，P3 前置 1/2。
"""
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_human_source_holdout.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_human_source_holdout.py")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="p2_human_source_holdout.json 未生成（需 genre_v8）")

EXPECT_SOURCES = {
    "formal": {"se:workplace": 150, "se:politics": 150, "se:writing": 150},
    "instructional": {"se:cooking": 150, "se:stackoverflow": 150, "se:unix": 120, "se:superuser": 111},
    "descriptive": {"se:travel": 99, "se:movies": 95, "se:photo": 81},
}


@pytest.fixture(scope="module")
def rep():
    return json.load(open(OUT, encoding="utf-8"))


@pytest.fixture(scope="module")
def clean():
    return json.load(open(CLEAN, encoding="utf-8"))


class TestFrozenControls:
    def test_read_only(self, rep):
        assert rep["read_only"] is True
        assert rep["data"].endswith("genre_v8")
        assert "不改任何发布数字" in rep["purpose"]

    def test_frozen_reproduced_for_all_four(self, rep, clean):
        sp = clean["sections"]["specialist"]
        for g, v in rep["genres"].items():
            ft = v["frozen_test"]
            assert ft["reproduced"] is True, g
            assert abs(ft["thr"] - sp[g]["specialist_thr"]) < 1e-9, g
            assert abs(ft["fpr"] - sp[g]["specialist"]["fpr"]) < 1e-4, g
            assert abs(ft["recall"] - sp[g]["specialist"]["recall"]) < 1e-4, g
            assert ft["n_ai"] == sp[g]["n_ai"] and ft["n_human"] == sp[g]["n_human"], g
        assert rep["genres"]["descriptive"]["frozen_test"]["fpr"] == 0.0169
        assert rep["genres"]["formal"]["frozen_test"]["fpr"] == 0.033


class TestLosoStructure:
    def test_sources_and_grouping(self, rep):
        for g, want in EXPECT_SOURCES.items():
            v = rep["genres"][g]
            assert v["sources"] == want, g
            assert v["grouping"] == "per_source" and v["n_holdout_groups"] == len(want), g
        c = rep["genres"]["colloquial"]
        assert c["n_sources"] == 100 and c["grouping"].startswith("fold5"), \
            "colloquial 只跨 HC3 题目 id（同平台），不是换来源"
        assert c["n_holdout_groups"] == 5

    def test_loso_arithmetic(self, rep):
        for g, v in rep["genres"].items():
            loso = v["loso"]
            assert len(loso) == v["n_holdout_groups"], g
            nh = sum(x["n_held_human"] for x in loso)
            assert nh == v["loso_pooled"]["frozen"]["n_human"] == v["n_human_all"], g
            for basis in ("frozen", "oof", "in_sample"):
                nf = sum(x["n_fp_at_%s_thr" % basis] for x in loso)
                p = v["loso_pooled"][basis]
                assert nf == p["n_fp"], (g, basis)
                assert abs(p["fpr"] - round(nf / nh, 4)) < 1e-9, (g, basis)
                assert p["max_fpr"] == max(x["fpr_at_%s_thr" % basis] for x in loso), (g, basis)

    def test_loso_held_sizes_match_source_counts(self, rep):
        # 留出来源的评估集 = 该来源全部真人行（train∪val∪test），例：formal 每站 150
        f = rep["genres"]["formal"]
        assert [x["n_held_human"] for x in f["loso"]] == [150, 150, 150]
        d = rep["genres"]["descriptive"]
        assert sorted(x["n_held_human"] for x in d["loso"]) == [81, 95, 99]


class TestGeneralizationFindings:
    def test_descriptive_published_claim_degrades_on_unseen_source(self, rep):
        d = rep["genres"]["descriptive"]
        assert d["loso_pooled"]["frozen"]["fpr"] == 0.0509, "1.69% → 5.09%（275 条未见真人）"
        assert d["loso_pooled"]["frozen"]["max_fpr"] == 0.0737, "最坏 movies 7.4%"
        assert d["any_source_exceeds_5pct"] is True, "冻结阈值下已越过 ≤5% 目标线"
        assert d["any_source_rise_gt_0_5pt"] is True
        r = rep["readout"]["descriptive_only_published_claim"]
        assert r["loso_worst_source"] == ["se:movies"]
        assert r["loso_n_human"] == 275 and r["frozen_n_human"] == 59

    def test_formal_degrades_most(self, rep):
        f = rep["genres"]["formal"]
        assert f["loso_pooled"]["frozen"]["fpr"] == 0.0844
        assert f["loso_pooled"]["frozen"]["max_fpr"] == 0.1533, "politics 15.3% 是最坏来源"
        worst = max(f["loso"], key=lambda x: x["fpr_at_frozen_thr"])
        assert worst["held_out"] == ["se:politics"]

    def test_small_genres_flat(self, rep):
        i = rep["genres"]["instructional"]
        assert i["loso_pooled"]["frozen"]["fpr"] == 0.0094
        c = rep["genres"]["colloquial"]
        assert c["loso_pooled"]["frozen"]["fpr"] == 0.0 and c["n_sources"] == 100
        assert c["any_source_exceeds_5pct"] is False

    def test_gap_is_source_generalization_not_sample_size(self, rep):
        for g in ("formal", "descriptive"):
            v = rep["genres"][g]
            ctrl = v["seen_source_control"]["mean_fpr"]["frozen"]
            assert ctrl < 0.02, (g, ctrl)
            assert v["loso_pooled"]["frozen"]["fpr"] - ctrl > 0.03, g
            assert v["generalization_gap_frozen"] > 0.03, g
        # colloquial 只跨题目（同平台）→ 没有 gap
        assert rep["genres"]["colloquial"]["generalization_gap_frozen"] < 0.01

    def test_ai_side_unaffected(self, rep):
        # 留出来源后 AI 侧召回不丢（冻结 test AI @ 冻结阈值）
        for x in rep["genres"]["formal"]["loso"]:
            assert x["ai_recall_test_at_frozen_thr"] == 1.0
        for x in rep["genres"]["descriptive"]["loso"]:
            assert abs(x["ai_recall_test_at_frozen_thr"] - 0.9878) < 0.002
        for x in rep["genres"]["instructional"]["loso"] + rep["genres"]["colloquial"]["loso"]:
            assert x["ai_recall_test_at_frozen_thr"] == 1.0


class TestThresholdConventionFinding:
    def test_cross_generator_in_sample_threshold_is_too_loose(self, rep):
        for g in ("formal", "descriptive"):
            v = rep["genres"][g]
            assert v["loso_pooled"]["in_sample"]["fpr"] > v["loso_pooled"]["frozen"]["fpr"] * 2, g
            assert v["seen_source_control"]["mean_fpr"]["in_sample"] > 0.05, \
                "%s: 见过来源的对照在 in_sample 阈值下也有两位数误报 → 该口径不能当发布阈值" % g
        assert rep["genres"]["formal"]["loso_pooled"]["in_sample"]["fpr"] == 0.2622
        assert rep["genres"]["descriptive"]["loso_pooled"]["in_sample"]["fpr"] == 0.4218
        assert any("cross_generator" in w for w in rep["readout"]["warnings"])

    def test_oof_retuned_threshold_sits_below_frozen_for_formal(self, rep):
        f = rep["genres"]["formal"]
        assert f["loso_pooled"]["oof"]["fpr"] < f["loso_pooled"]["frozen"]["fpr"]
        assert f["loso_pooled"]["thr_oof_range"][0] >= 0.2
        assert rep["genres"]["descriptive"]["loso_pooled"]["oof"]["fpr"] == 0.0473


class TestDoesNotChange:
    def test_claim_gate_untouched(self, rep, clean):
        cg = clean["claim_gate"]
        assert cg["eligible_genres"] == ["descriptive"]
        assert cg["p3_precondition"].endswith("当前 1 个")
        d = rep["readout"]["does_not_change"]
        assert "claim_gate" in d and "eligible" in d and "不改 genre_v8" in d

    def test_warnings_present(self, rep):
        w = rep["readout"]["warnings"]
        assert len(w) >= 3
        assert any("来源/语域" in x and "题材" in x for x in w)
        assert any("train∪val∪test" in x for x in w)


class TestScriptReadOnly:
    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        for bad in ("np.savez", "joblib", "pickle", "to_csv", "os.remove", "shutil."):
            assert bad not in src, bad
        assert 'OUT = os.path.join(ROOT, "docs", "p2_human_source_holdout.json")' in src
        assert src.count('open(OUT, "w"') == 1
        # 不改 genre_v8：没有对数据目录的写操作
        assert "genre_v8\"" not in src.replace('r"D:/ai_train/data/genre_v8', "")
        assert "open(V8" not in src
