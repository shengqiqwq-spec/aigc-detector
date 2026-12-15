# -*- coding: utf-8 -*-
"""docs/p2_clean_eval.json 的「判定 / 立项资格」守卫

起因（2026-12-15 18:00 回检#13）: `p2_clean_eval.py` 原来的 verdict 只看门禁 1/2:
    verdict = "✅通过" if gate1 and gate2 else ...
于是 instructional(n_ai=13) 与 colloquial(n_ai=16) 在 JSON 里都是「✅通过」,
直接违反 §7 附加要求「AI 测试样本 <30 条只能记为观察, 不得据此立项或发布」。
更实际的风险: JSON 里看起来有 3 个达标子项目, 读这份 JSON 的人/脚本会以为
P3 的「≥2 个 P2 达标子项目」前置已经满足。文档正文写对了, 机读产物写错了。

守四件事:
1. verdict=✅通过 必须同时满足 gate_f1 + gate_fpr + n_ai>=30（样本量闸门不可省）
2. n_ai<30 的文体（instructional 13 / colloquial 16）只能记观察, 不得 claim_eligible
3. eligible_genres 恰好 1 个（descriptive）—— P3 前置仍未满足
4. descriptive 的冻结指标不能被这次改动带偏（n_ai 82 / F1 0.9878 / 误报 1.7%）
"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
MIN_AI = 30


def _doc():
    with open(CLEAN, encoding="utf-8") as f:
        return json.load(f)


class TestCleanEvalClaimGate:
    def test_verdict_requires_sample_size_gate(self):
        d = _doc()
        for g, v in d["sections"]["specialist"].items():
            assert v["n_ai_ok"] is (v["n_ai"] >= MIN_AI), "%s n_ai_ok 与 n_ai=%s 不一致" % (g, v["n_ai"])
            should_pass = bool(v["gate_f1"] and v["gate_fpr"] and v["n_ai"] >= MIN_AI)
            assert (v["verdict"] == "✅通过") is should_pass, \
                "%s verdict=%r 与 gate1=%s gate2=%s n_ai=%s 不自洽" % (
                    g, v["verdict"], v["gate_f1"], v["gate_fpr"], v["n_ai"])
            assert v["claim_eligible"] is should_pass
            if should_pass:
                assert v["claim_note"] is None
            else:
                assert v["claim_note"], "%s 不可立项却没有 claim_note 说明原因" % g

    def test_small_ai_genres_are_observation_only(self):
        sp = _doc()["sections"]["specialist"]
        for g, n in (("instructional", 13), ("colloquial", 16)):
            v = sp[g]
            assert v["n_ai"] == n, "%s AI 测试样本数变了: %s != %s" % (g, v["n_ai"], n)
            assert v["verdict"] != "✅通过", "%s n_ai=%d<30 竟然标成通过（§7 附加要求）" % (g, n)
            assert "观察" in v["verdict"]
            assert v["claim_eligible"] is False

    def test_only_one_eligible_genre_so_p3_precondition_unmet(self):
        d = _doc()
        cg = d["claim_gate"]
        assert cg["min_ai_for_claim"] == MIN_AI
        assert cg["eligible_genres"] == ["descriptive"], cg["eligible_genres"]
        assert "formal" in cg["observation_only"]          # 门禁 1 判死, 也不是 eligible
        assert len(cg["eligible_genres"]) < 2              # P3 前置 ≥2, 仍未满足
        assert "当前 1 个" in cg["p3_precondition"]

    def test_descriptive_frozen_numbers_unchanged(self):
        v = _doc()["sections"]["specialist"]["descriptive"]
        assert v["n_ai"] == 82 and v["n_human"] == 59
        assert abs(v["specialist"]["f1"] - 0.9878) < 5e-4
        assert abs(v["specialist"]["fpr"] - 0.017) < 2e-3
        assert v["gate_f1"] is True and v["gate_fpr"] is True
        assert v["claim_eligible"] is True
        assert v["cross_generator"]["valid"] is True and v["cross_generator"]["n"] == 75

    def test_formal_still_dead(self):
        v = _doc()["sections"]["specialist"]["formal"]
        assert v["verdict"] != "✅通过" and v["gate_f1"] is False
        assert v["claim_eligible"] is False
        assert v["cross_generator"]["valid"] is True and v["cross_generator"]["n"] == 42

    def test_threshold_budget_json_also_enforces_sample_gate(self):
        """p2_threshold_budget.json 同一个缺陷: instructional(13)/colloquial(16) 曾被写成「✅通过」。"""
        d = json.load(open(os.path.join(ROOT, "docs", "p2_threshold_budget.json"), encoding="utf-8"))
        assert d["claim_gate"]["min_ai_for_claim"] == MIN_AI
        assert d["claim_gate"]["eligible_genres"] == ["descriptive"]
        for g, v in d["genres"].items():
            assert v["n_ai_ok"] is (v["n_ai"] >= MIN_AI)
            should = bool(v["gate_f1"] and v["gate_fpr"] and v["n_ai"] >= MIN_AI)
            assert (v["verdict"] == "✅通过") is should, "%s verdict=%r 与门禁/样本量不自洽" % (g, v["verdict"])
            assert v["claim_eligible"] is should
