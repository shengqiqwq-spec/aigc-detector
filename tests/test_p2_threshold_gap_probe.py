# -*- coding: utf-8 -*-
"""阈值规则探针（回检#23, §1.29）守卫

scripts/p2_threshold_gap_probe.py → docs/p2_threshold_gap_probe.json

锁六件事:
1. 对照逐位复现冻结值（规则 2 下 formal 0.22/0.9725/3.3%、descriptive 0.49/0.9878/1.7%）——
   口径没漂才可信。
2. 「CV 饱和 = 分折泄漏」的假设：grouped（人类来源整组留出）后 formal/colloquial 仍饱和 →
   假设对这两类被否证；instructional 则 grouped 后不再饱和（0.9892）→ 该类确实受分折泄漏影响。
3. 规则 2 在 oof 完全可分时的 tie-breaking 落在间隙**左缘**：slack = thr - max_human_oof 只有
   0.003–0.010，而间隙本身有 0.04–0.18 宽 → 这是缺陷，不是「数据迁移问题」。
4. 规则 3（oof 间隙中点）只用 oof、两档同规则：formal → thr 0.308、test F1 1.0000 / 误报 0、
   ΔF1 +0.0467 → 过门禁 1/2 且 n_ai 53≥30；descriptive（oof 有重叠）不适用 → 数字不动。
5. 但现行 §1.14「CV 饱和即只记观察」未改 → claim_gate.eligible 仍只有 descriptive（1/2），
   规则 3 只是候选诊断，且必须带 multiple-testing 警告在场。
6. 脚本只读（只写自己的 JSON）、不重训/不落盘 ckpt。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_threshold_gap_probe.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_threshold_gap_probe.py")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="p2_threshold_gap_probe.json 未生成（需 genre_v8）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(OUT, encoding="utf-8"))


class TestFrozenControls:
    def test_read_only_flag(self, rep):
        assert rep["read_only"] is True
        assert "不替主人改规则" in rep["purpose"]

    def test_rule2_reproduces_frozen_numbers(self, rep):
        clean = json.load(open(CLEAN, encoding="utf-8"))["sections"]["specialist"]
        for g, c in rep["controls_frozen"].items():
            assert c["reproduced"] is True, g
            assert abs(c["f1"] - c["frozen_f1"]) < 0.0002, g
            assert abs(c["thr"] - c["frozen_thr"]) < 0.011, g
            assert c["n_ai"] == c["frozen_n_ai"] == clean[g]["n_ai"], g
        assert rep["controls_frozen"]["formal"]["f1"] == 0.9725
        assert rep["controls_frozen"]["descriptive"]["f1"] == 0.9878


class TestCvGroupingHypothesis:
    def test_saturation_survives_grouping_for_formal_and_colloquial(self, rep):
        cg = rep["cv_grouping"]
        assert cg["formal"]["grouped_folds"] == 3      # 3 个 SE 站点 → 3 折
        assert cg["formal"]["random_cv"]["saturated"] is True
        assert cg["formal"]["saturation_survives_grouping"] is True
        assert cg["formal"]["source_grouped_cv"]["f1"] == 1.0
        assert cg["colloquial"]["grouped_folds"] == 5  # 100 个 HC3 问题 id → 5 折
        assert cg["colloquial"]["saturation_survives_grouping"] is True

    def test_instructional_saturation_does_not_survive_grouping(self, rep):
        c = rep["cv_grouping"]["instructional"]
        assert c["grouped_folds"] == 4
        assert c["random_cv"]["saturated"] is True
        assert c["saturation_survives_grouping"] is False
        assert c["source_grouped_cv"]["f1"] < 1.0
        assert c["source_grouped_cv"]["fpr"] == 0.0

    def test_descriptive_never_saturated(self, rep):
        c = rep["cv_grouping"]["descriptive"]
        assert c["random_cv"]["saturated"] is False
        assert c["source_grouped_cv"]["saturated"] is False
        assert c["source_grouped_cv"]["fpr"] > 0.0


class TestRule2LeftEdgeTieBreak:
    def test_rule2_sits_on_the_left_edge_of_the_oof_gap(self, rep):
        for g in ("formal", "instructional", "colloquial"):
            t = rep["threshold_gap"][g]
            ext = t["oof_extremes_spec"]
            assert ext["separated"] is True, g
            assert ext["gap"] > 0.03, g
            slack = t["rule2"]["slack_over_oof_max_human"]
            assert 0.0 < slack < 0.012, f"{g} 规则2 阈值应贴着 oof 人类最高分（左缘），实测 {slack}"
            assert slack < ext["gap"] * 0.25, f"{g} 左缘留白应远小于间隙本身"

    def test_formal_rule2_misses_gate_by_a_hair(self, rep):
        f = rep["threshold_gap"]["formal"]["rule2"]
        assert f["spec_test"]["f1"] == 0.9725 and f["spec_test"]["fpr"] == 0.033
        assert f["gates"]["gate_f1"] is False
        assert f["gates"]["delta_f1"] < 0.02 and f["gates"]["delta_f1"] > 0.018


class TestRule3Candidate:
    def test_rule3_is_gap_midpoint_and_only_uses_oof(self, rep):
        for g in ("formal", "instructional", "colloquial"):
            r = rep["threshold_gap"][g]["rule3"]
            ext = rep["threshold_gap"][g]["oof_extremes_spec"]
            assert r["spec"]["applicable"] is True, g
            assert r["spec"]["fallback"] is False
            mid = round((ext["max_human"] + ext["min_ai"]) / 2.0, 3)
            assert r["spec"]["thr"] == mid
            assert "只用 oof" in rep["rules"]["rule3_candidate"]

    def test_formal_rule3_clears_metric_gates(self, rep):
        r = rep["threshold_gap"]["formal"]["rule3"]
        assert r["spec"]["thr"] == 0.308
        assert r["spec_test"]["f1"] == 1.0 and r["spec_test"]["fpr"] == 0.0
        assert r["spec_test"]["n_ai"] == 53
        assert r["gates"]["gate_f1"] is True and r["gates"]["gate_fpr"] is True
        assert r["gates"]["n_ai_ok"] is True
        assert r["gates"]["delta_f1"] >= 0.04

    def test_descriptive_falls_back_so_published_number_unchanged(self, rep):
        t = rep["threshold_gap"]["descriptive"]
        assert t["rule3"]["spec"]["applicable"] is False
        assert t["rule3"]["spec"]["fallback"] is True
        assert t["rule3"]["spec"]["thr"] == t["rule2"]["spec_thr"] == 0.49
        assert t["rule3"]["spec_test"]["f1"] == 0.9878
        assert t["rule3"]["spec_test"]["fpr"] == 0.0169

    def test_general_tier_overlaps_so_rule3_falls_back(self, rep):
        for g in ("formal", "instructional", "descriptive", "colloquial"):
            t = rep["threshold_gap"][g]
            assert t["oof_extremes_gen"]["separated"] is False, g
            assert t["rule3"]["gen"]["fallback"] is True, g
            assert t["rule3"]["gen"]["thr"] == t["rule2"]["gen_thr"], g


class TestClaimGateUnchanged:
    def test_rule3_is_not_a_claim_under_current_rules(self, rep):
        cg = rep["claim_gate"]
        assert cg["current_rule_eligible"] == ["descriptive"]
        assert cg["rule3_eligible_under_current_rules"] == ["descriptive"]
        assert "formal" in cg["rule3_metric_gates_pass"]
        assert "1.14" in cg["note"] and "只记观察" in cg["note"]

    def test_multiple_testing_warning_present(self, rep):
        w = "".join(rep["warnings"]).replace(" ", "")
        assert "multiple-testing" in w or "多重" in w
        assert "不得claim" in w


class TestScriptReadOnly:
    def test_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(OUT, "w"' in src
        assert "np.savez" not in src and "joblib" not in src and "pickle" not in src
        assert "genre_v8" in src or "GENRE_DIR_V8" in src
