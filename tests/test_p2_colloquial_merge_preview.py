# -*- coding: utf-8 -*-
"""§1.27 暂存 66 条 colloquial AI（第二生成器 Qwen2.5-1.5B）**并入 + 重切分** 全量预览
（scripts/p2_colloquial_merge_preview.py → docs/p2_colloquial_merge_preview.json）

回检#22: 上一轮把 colloquial 缺口的候选凑齐了（66 ≥ 56），但「并进去之后 colloquial 能不能过门禁、
会不会把 descriptive 弄坏」没有任何数字。本测试锁七件事：

1. 只读、暂存 66 条全是 colloquial AI、生成器 = Qwen2.5-1.5B-instruct-int4-ov（VL-30B 之外第二生成器）、
   与冻结池 0 重复；扩池 2933、0 泄漏，切分 2052/294/587。
2. 跨生成器迁移（不重训）：冻结 v8 的 colloquial train∪val（48 AI 全 VL-30B）拟合 → 66 条 1.5B 样本
   recall 0.803（53/66, Wilson 下界 0.69），**不是 100%** —— 必须如实记录，不得写成一换生成器仍满分。
3. 路由器（不重训）在新切分上仍过门禁 3（gap 0.015）。
4. **合并 66 条换不到第二个达标子项目**：colloquial test AI 仅 25（<30）→ 观察；
   且 5 折 CV 已饱和（oof 1.0 / 0 误报）→ 即便补到 30 条，按 §1.14 判例仍不得记 ✅。
5. descriptive 在新考卷上仍 eligible（136 条 79/57、F1 0.9937、1.8% 误报、CV 未饱和）。
6. formal 点估计全过（ΔF1 +0.0800、n_ai 51）但 CV 饱和 → 不得 ✅（同一个 §1.14 陷阱）。
7. claim_gate 自洽（eligible == ['descriptive']、P3 前置仍 1/2）+ 脚本只读。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_colloquial_merge_preview.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_colloquial_merge_preview.py")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
SECOND_GEN = "Qwen2.5-1.5B-Instruct-int4-ov"
POOL_GEN = "Qwen3-VL-30B-A3B"

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="p2_colloquial_merge_preview.json 未生成（需 genre_v8 + 暂存候选）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(OUT, encoding="utf-8"))


class TestColloquialMergePreview:
    def test_read_only_and_staged_provenance(self, rep):
        assert rep["read_only"] is True
        st = rep["staged"]
        assert st["n"] == 66 and st["all_colloquial_ai"] is True
        assert st["generators"] == {SECOND_GEN: 66}, "必须全来自第二生成器（非 VL-30B）"
        assert st["second_generator"] != st["pool_colloquial_ai_generator"] == POOL_GEN
        assert st["overlap_with_frozen_pool"] == 0

    def test_split_and_leak(self, rep):
        s = rep["split"]
        assert s["pool"] == 2933 and s["added"] == 66
        assert s["sizes"] == {"train": 2052, "val": 294, "test": 587}
        assert s["leak_check"]["exact_dup_in_train_val"] == 0
        assert s["leak_check"]["test_rows"] == 587
        c = s["colloquial_test"]
        assert (c["n_ai"], c["n_human"]) == (25, 158)
        assert c["generators_in_test_ai"] == {POOL_GEN: 13, SECOND_GEN: 12}

    def test_cross_generator_transfer_is_valid_but_not_perfect(self, rep):
        xg = rep["cross_generator_transfer"]
        assert xg["valid"] is True
        assert xg["n"] == 66 and xg["hits"] == 53
        assert xg["recall"] == 0.803
        assert 0.6 < xg["recall"] < 0.95, "不得写成「换生成器仍满分」，也不得掉到随机"
        assert xg["recall_wilson95"][0] > 0.65
        assert xg["held_out_generator"] == SECOND_GEN
        assert xg["fit_generators"] == {POOL_GEN: 48}
        # 同池生成器上的参考数字是 100% —— 两个数必须同时在场，才看得出 0.803 是迁移代价
        ref = xg["reference_same_pool_generator"]
        assert ref["recall"] == 1.0 and ref["fpr"] == 0.0
        assert "caveat" in xg and "不等于" in xg["caveat"]

    def test_router_still_passes_gate3(self, rep):
        r = rep["router_new_split"]
        assert r["gap"] <= 0.15 and r["gate3_pass_gap_le_0.15"] is True
        assert r["acc_ai"] >= 0.95 and r["acc_human"] >= 0.90
        assert r["label_confound_genre_guesses_ai"] < 0.80

    def test_colloquial_still_cannot_be_claimed(self, rep):
        c = rep["specialists_new_split"]["colloquial"]
        assert (c["test_n"], c["n_ai"], c["n_human"]) == (183, 25, 158)
        assert c["n_ai"] < 30, "若 n_ai≥30 需重算门槛，本测试随前提失效"
        assert c["n_ai_ok"] is False
        assert c["gate_f1"] is True and c["gate_fpr"] is True  # 点估计是过的，卡的正是样本量 + CV 饱和
        assert c["cv_saturated"] is True
        assert c["verdict"] != "✅通过" and "观察" in c["verdict"]
        assert c["claim_eligible"] is False
        assert c["n_generators"] == 2
        # 排序完全可分（间距 +0.48）却仍拿不到立项 —— 卡的是 n_ai 与 CV 饱和，不是排序能力
        ss = c["score_spread"]
        assert ss["perfectly_ranked"] is True and ss["gap"] > 0.3
        assert ss["min_ai_p"] > 0.6 and ss["max_human_p"] < 0.3
        # 新切分上的跨生成器：留出 VL-30B（n=13）召回 0.6923 —— 又是一个 <1.0 的迁移数字
        assert c["cross_generator"]["valid"] is True
        assert c["cross_generator"]["held_out_generator"] == POOL_GEN
        assert c["cross_generator"]["recall"] < 0.95

    def test_descriptive_still_eligible_on_new_exam(self, rep):
        d = rep["specialists_new_split"]["descriptive"]
        assert (d["test_n"], d["n_ai"], d["n_human"]) == (136, 79, 57)
        assert d["specialist"]["f1"] >= 0.99
        assert d["specialist"]["fpr"] <= 0.02
        assert d["cv_saturated"] is False
        assert d["verdict"] == "✅通过" and d["claim_eligible"] is True

    def test_formal_point_estimates_pass_but_saturated_cv_blocks(self, rep):
        f = rep["specialists_new_split"]["formal"]
        assert f["delta_f1"] >= 0.02 and f["n_ai"] >= 30  # 点估计「全过」—— 陷阱所在
        assert f["cv_saturated"] is True
        assert f["verdict"] != "✅通过" and "CV饱和" in f["verdict"]
        assert f["claim_eligible"] is False

    def test_instructional_still_small(self, rep):
        i = rep["specialists_new_split"]["instructional"]
        assert i["n_ai"] < 30
        assert i["claim_eligible"] is False

    def test_claim_gate_self_consistent(self, rep):
        sp = rep["specialists_new_split"]
        cg = rep["claim_gate"]
        expect = [g for g, v in sp.items() if v["claim_eligible"]]
        assert cg["eligible_genres"] == expect == ["descriptive"]
        assert "1 个" in cg["p3_precondition"] or "当前 1" in cg["p3_precondition"]
        assert set(cg["cv_saturated_genres"]) == {"formal", "instructional", "colloquial"}
        assert cg["min_ai_for_claim"] == 30
        for g, v in sp.items():
            assert v["claim_eligible"] == (v["verdict"] == "✅通过"), g

    def test_warning_and_frozen_reference_untouched(self, rep):
        assert "新考卷" in rep["warning"]
        clean = json.load(open(CLEAN, encoding="utf-8"))
        ref = rep["frozen_v8_reference"]
        for g in ("formal", "instructional", "descriptive", "colloquial"):
            c = clean["sections"]["specialist"][g]
            assert ref[g]["f1"] == round(c["specialist"]["f1"], 4)
            assert ref[g]["n_ai"] == c["n_ai"]
            assert ref[g]["verdict"] == c["verdict"]

    def test_script_is_read_only(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(OUT, "w"' in src
        assert "np.savez" not in src and "joblib" not in src
        assert "assert leak == 0" in src
        assert 'open(os.path.join(V8' not in src
