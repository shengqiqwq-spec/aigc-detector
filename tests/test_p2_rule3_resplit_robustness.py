# -*- coding: utf-8 -*-
"""规则 3 分切分种子稳健性（回检#24, §1.30）守卫

scripts/p2_rule3_resplit_robustness.py → docs/p2_rule3_resplit_robustness.json

锁七件事:
1. 种子列表在跑之前写死（7 个），种子 23 逐行复现冻结切分且逐位复现冻结值
   （formal 0.22/0.9725、descriptive 0.49/0.9878）—— 口径没漂。
2. 7 个种子 0 泄漏、切分规模 2006/287/574。
3. formal：规则 3 在 7/7 种子可用、CV 饱和 7/7；**规则 2 只在冻结种子 23 上失败**
   （6/7 个种子 ΔF1≥0.02 且误报不升、n_ai≥30）→「formal 差 0.0008 被判死」是单切分噪声，
   不是稳定属性；规则 3 在 7/7 种子 F1=1.0 / 0 误报。
4. descriptive：规则 3 在 7/7 种子不适用（oof 重叠 → 回退），发布数字口径未被动；
   规则 2/3 指标门禁 6/7 过，唯一失败是种子 101 的**门禁 2 比较**（通用模型恰好 0 误报、
   专用 1 误报）→ 门禁 2 在人类样本小的时候是脆的，不是专用模型退化。
5. instructional/colloquial：n_ai 在 7 个种子上全部 <30 → 7/7 只能记观察（不得 ✅）。
6. claim_gate 仍只 descriptive（§1.14 未改）；multiple-testing 警告必须在场。
7. 脚本只读（只写自己的 JSON）、不落盘 ckpt。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_rule3_resplit_robustness.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_rule3_resplit_robustness.py")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
SEEDS = ["23", "101", "202", "303", "404", "505", "606"]

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="p2_rule3_resplit_robustness.json 未生成（需 genre_v8）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(OUT, encoding="utf-8"))


class TestControls:
    def test_seeds_pre_registered_in_file(self, rep):
        assert rep["pre_registered"]["seeds"] == [23, 101, 202, 303, 404, 505, 606]
        assert sorted(rep["per_seed"].keys()) == sorted(SEEDS)
        assert rep["read_only"] is True

    def test_seed23_replays_frozen_split_exactly(self, rep):
        m = rep["seed23_split_matches_frozen"]
        for n, want in (("train", 2006), ("val", 287), ("test", 574)):
            assert m[n]["exact"] is True, n
            assert m[n]["rebuilt"] == want and m[n]["frozen"] == want, n
            assert m[n]["symdiff"] == 0, n
        assert rep["per_seed"]["23"]["split_source"] == "frozen_genre_v8_files"

    def test_seed23_reproduces_frozen_metrics(self, rep):
        c = rep["controls_frozen_seed23"]
        assert c["formal"]["reproduced"] is True
        assert c["formal"]["thr"] == 0.22 and c["formal"]["f1"] == 0.9725
        assert c["descriptive"]["reproduced"] is True
        assert c["descriptive"]["thr"] == 0.49 and c["descriptive"]["f1"] == 0.9878
        clean = json.load(open(CLEAN, encoding="utf-8"))["sections"]["specialist"]
        assert abs(clean["formal"]["specialist"]["f1"] - 0.9725) < 0.0002
        assert abs(clean["descriptive"]["specialist"]["f1"] - 0.9878) < 0.0002

    def test_all_seeds_clean_split(self, rep):
        for s in SEEDS:
            ps = rep["per_seed"][s]
            assert ps["leak"] == 0, s
            assert ps["splits"] == {"train": 2006, "val": 287, "test": 574}, s


class TestFormalIsNotRobustlyDead:
    def test_rule2_fails_only_on_the_frozen_seed(self, rep):
        s = rep["summary"]["formal"]
        assert s["rule2_pass_seeds"] == 6
        assert s["per_seed_pass_rule2"] == [False, True, True, True, True, True, True]
        # 冻结种子上的失败值逐位等于 §1.29 记录的 +0.0192
        f23 = rep["per_seed"]["23"]["genres"]["formal"]["rule2"]
        assert f23["gates"]["delta_f1"] == 0.0192
        assert f23["gates"]["gate_f1"] is False
        # 其余种子规则 2 的 ΔF1 最小值也在门禁线上
        assert s["rule2_delta_f1"]["min"] == 0.0192
        assert s["rule2_delta_f1"]["max"] >= 0.08

    def test_rule3_passes_all_seven_seeds(self, rep):
        s = rep["summary"]["formal"]
        assert s["rule3_spec_applicable_seeds"] == 7
        assert s["rule3_pass_seeds"] == 7
        assert s["rule3_flips_fail_to_pass"] == 1   # 只在种子 23 翻盘
        assert s["rule3_f1"] == {"min": 1.0, "max": 1.0}
        assert s["rule3_fpr"] == [0.0] * 7

    def test_formal_cv_is_saturated_in_every_seed(self, rep):
        # 这才是现行规则下 formal 仍不得 claim 的唯一原因
        assert rep["summary"]["formal"]["cv_saturated_seeds"] == 7
        assert rep["claim_gate"]["current_rule_eligible"] == ["descriptive"]


class TestDescriptiveUnaffected:
    def test_rule3_never_applies_to_descriptive(self, rep):
        s = rep["summary"]["descriptive"]
        assert s["rule3_spec_applicable_seeds"] == 0
        assert s["cv_saturated_seeds"] == 0
        for seed in SEEDS:
            g = rep["per_seed"][seed]["genres"]["descriptive"]
            assert g["rule3"]["spec"]["applicable"] is False, seed
            assert g["rule3"]["spec"]["fallback"] is True, seed
            assert g["rule3"]["spec"]["thr"] == g["rule2"]["spec_thr"], seed

    def test_descriptive_gate2_is_brittle_when_general_gets_zero_fp(self, rep):
        s = rep["summary"]["descriptive"]
        assert s["rule2_pass_seeds"] == 6
        assert s["per_seed_pass_rule2"] == [True, False, True, True, True, True, True]
        g = rep["per_seed"]["101"]["genres"]["descriptive"]["rule2"]
        assert g["gen_test"]["fpr"] == 0.0
        assert g["spec_test"]["fpr"] == 0.0179
        assert g["gates"]["gate_f1"] is True and g["gates"]["gate_fpr"] is False

    def test_descriptive_f1_floor_across_resplits(self, rep):
        s = rep["summary"]["descriptive"]
        assert s["rule2_f1"]["min"] >= 0.98
        assert max(s["rule2_fpr"]) <= 0.05


class TestSmallSampleGenresStayObservationOnly:
    def test_instructional_n_ai_below_30_in_all_seeds(self, rep):
        s = rep["summary"]["instructional"]
        assert max(s["n_ai_per_seed"]) < 30
        assert s["rule2_pass_seeds"] == 0 and s["rule3_pass_seeds"] == 0

    def test_colloquial_n_ai_below_30_in_all_seeds(self, rep):
        s = rep["summary"]["colloquial"]
        assert max(s["n_ai_per_seed"]) < 30
        assert s["rule2_pass_seeds"] == 0 and s["rule3_pass_seeds"] == 0

    def test_rule3_is_symmetric_general_tier_separated_on_two_colloquial_seeds(self, rep):
        assert rep["summary"]["colloquial"]["rule3_gen_applicable_seeds"] == 2
        s = rep["per_seed"]["303"]["genres"]["colloquial"]
        assert s["oof_gen"]["separated"] is True
        assert s["rule3"]["gen"]["thr"] != s["rule2"]["gen_thr"]


class TestClaimGateAndWarnings:
    def test_claim_gate_unchanged(self, rep):
        cg = rep["claim_gate"]
        assert cg["current_rule_eligible"] == ["descriptive"]
        assert cg["min_ai_for_claim"] == 30
        assert "1.14" in cg["note"] and "只记观察" in cg["note"]

    def test_multiple_testing_warning_present(self, rep):
        w = "".join(rep["warnings"]).replace(" ", "")
        assert "multiple-testing" in w
        assert "事后规则选择" in w


class TestScriptReadOnly:
    def test_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(OUT, "w"' in src
        assert "np.savez" not in src and "joblib" not in src and "pickle" not in src
        assert "GENRE_DIR_V8" in src
