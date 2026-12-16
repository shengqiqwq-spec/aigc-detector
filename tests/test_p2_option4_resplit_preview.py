# -*- coding: utf-8 -*-
"""§1.22 选项④（145 条 descriptive 真人入池 + 重切分）的全量预览
（scripts/p2_option4_resplit_preview.py → docs/p2_option4_resplit_preview.json）

回检#17: §1.22 只在新切分上重测了 descriptive，但同节 §C 明写「四个文体的冻结切分全部重排，
router 门禁3 / p2_clean_eval 四个文体都要在新切分上重测」。本测试锁七件事:

1. 只读、扩池 3012、0 泄漏；切分构成与 §1.22 一致（train 2108 / val 302 / test 602）。
2. 路由器在新切分上（不重训）仍过门禁 3（|AI acc − 人类 acc| ≤ 0.15）、标签混淆 <80%。
3. descriptive 在新切分上仍达标（182 条 91/91，F1 1.0 / 0 误报 / Wilson 上界 ≤5%）且 CV 未饱和。
4. **formal 的陷阱被挡住**：新切分上 formal 点估计门禁 1/2/n_ai 全过（ΔF1 +0.0325、n_ai 45），
   但 5 折 CV 已饱和（oof F1 1.0 / 误报 0）→ 按 §1.14 判例是阈值抽奖，verdict 不得写 ✅通过、
   claim_eligible 必须 False。若哪天有人把这条降级成 ✅，本测试必须红。
5. instructional / colloquial：AI 测试样本 9 / 13 < 30 且 ΔF1=0 → 不得 eligible。
6. claim_gate 自洽：eligible 恰好 ['descriptive']，P3 前置仍 1/2，cv_saturated_genres 记录三类。
7. 脚本只读（唯一写操作 = 自己的 JSON）+ 泄漏自检带 assert。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_option4_resplit_preview.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_option4_resplit_preview.py")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="p2_option4_resplit_preview.json 未生成（需 genre_v8 + 本地候选池）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(OUT, encoding="utf-8"))


class TestOption4ResplitPreview:
    def test_read_only_and_split_matches_option4(self, rep):
        assert rep["read_only"] is True
        assert rep["added_humans"] == 145
        assert sum(rep["added_by_site"].values()) == 145
        s = rep["split"]
        assert s["pool"] == 3012
        assert s["sizes"] == {"train": 2108, "val": 302, "test": 602}
        assert s["leak_check"]["exact_dup_in_train_val"] == 0
        assert s["leak_check"]["test_rows"] == 602

    def test_router_still_passes_gate3_on_new_split(self, rep):
        r = rep["router_new_split"]
        assert r["gap"] <= 0.15, "门禁 3: 人类 vs AI 准确率差 >0.15"
        assert r["gate3_pass_gap_le_0.15"] is True
        assert r["acc_ai"] >= 0.95 and r["acc_human"] >= 0.90
        assert r["label_confound_genre_guesses_ai"] < 0.80, "文体猜 AI 指标不得回到门禁前水平"
        assert set(r["per_class"]) == {"formal", "instructional", "descriptive", "colloquial"}

    def test_descriptive_still_eligible_and_not_saturated(self, rep):
        d = rep["specialists_new_split"]["descriptive"]
        assert (d["test_n"], d["n_ai"], d["n_human"]) == (182, 91, 91)
        assert d["specialist"]["f1"] == 1.0 and d["specialist"]["fpr"] == 0.0
        assert d["cv_saturated"] is False
        assert d["oof_f1"] < 1.0 or d["oof_fpr"] > 0.0
        assert d["fpr_wilson95"][1] <= 0.05
        assert d["verdict"] == "✅通过" and d["claim_eligible"] is True
        assert d["cross_generator"]["valid"] is True
        assert d["cross_generator"]["recall"] > 0.85

    def test_formal_passes_point_estimates_but_saturated_cv_blocks_claim(self, rep):
        f = rep["specialists_new_split"]["formal"]
        # 点估计确实「全过」—— 这正是陷阱所在，必须如实保留这些数字
        assert f["gate_f1"] is True and f["gate_fpr"] is True and f["n_ai_ok"] is True
        assert f["n_ai"] >= 30 and f["delta_f1"] > 0.02
        # 但 CV 饱和 → 无选择信号（§1.14 判例）→ 不得宣称通过
        assert f["cv_saturated"] is True and f["oof_saturated"] is True
        assert f["verdict"] != "✅通过"
        assert "CV饱和" in f["verdict"]
        assert f["claim_eligible"] is False
        assert "§1.14" in rep["claim_gate"]["rule"]

    def test_small_ai_genres_cannot_be_claimed(self, rep):
        for g in ("instructional", "colloquial"):
            v = rep["specialists_new_split"][g]
            assert v["n_ai"] < 30, "若 n_ai≥30 需重算门槛，本测试随前提失效"
            assert v["verdict"] != "✅通过"
            assert v["claim_eligible"] is False

    def test_claim_gate_self_consistent(self, rep):
        sp = rep["specialists_new_split"]
        cg = rep["claim_gate"]
        expect = [g for g, v in sp.items() if v["claim_eligible"]]
        assert cg["eligible_genres"] == expect == ["descriptive"]
        assert "1 个" in cg["p3_precondition"] or "当前 1" in cg["p3_precondition"]
        assert set(cg["cv_saturated_genres"]) == {"formal", "instructional", "colloquial"}
        assert cg["min_ai_for_claim"] == 30
        # verdict 与 claim_eligible 必须自洽
        for g, v in sp.items():
            assert v["claim_eligible"] == (v["verdict"] == "✅通过"), g

    def test_frozen_reference_is_read_not_mutated(self, rep):
        clean = json.load(open(CLEAN, encoding="utf-8"))
        ref = rep["frozen_v8_reference"]
        for g in ("formal", "instructional", "descriptive", "colloquial"):
            c = clean["sections"]["specialist"][g]
            assert ref[g]["f1"] == round(c["specialist"]["f1"], 4)
            assert ref[g]["n_ai"] == c["n_ai"]
            assert ref[g]["verdict"] == c["verdict"]
        assert "新考卷" in rep["warning"]

    def test_script_is_read_only(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(OUT, "w"' in src
        assert "np.savez" not in src and "joblib" not in src
        assert "assert leak == 0" in src
        # 不得触碰 genre_v8 数据文件（写形式）
        assert 'open(os.path.join(V8' not in src
