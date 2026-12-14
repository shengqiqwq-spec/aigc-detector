# -*- coding: utf-8 -*-
"""P2 第二子项目可行性预检（scripts/p2_second_specialist_preflight.py → docs/p2_second_specialist_preflight.json）

回检#11 的只读预检: instructional / colloquial 两个候选在补数据前该知道的三件事。
守五件事:
1. 对照组必须复现冻结值（descriptive 0.49/0.9878、formal 0.22/0.9725）——口径没漂。
2. AI test <30 的文体不得给出可立项结论（§7）。
3. 池子缺口算术自洽（needed_pool / additional_ai_needed 与 test 占比一致）。
4. colloquial 全池单一生成器 → 必须补第二生成器（门禁 8）。
5. 预检脚本只读：唯一写操作是写自己的 docs/*.json。
"""
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PF = os.path.join(ROOT, "docs", "p2_second_specialist_preflight.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_second_specialist_preflight.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(PF), reason="p2_second_specialist_preflight.json 未生成（需 genre_v8 数据）")


@pytest.fixture(scope="module")
def pf():
    return json.load(open(PF, encoding="utf-8"))


class TestSecondSpecialistPreflight:
    def test_controls_reproduce_frozen_numbers(self, pf):
        assert pf["controls_all_reproduced"] is True
        assert pf["controls"]["descriptive"]["reproduced"] is True
        assert pf["controls"]["descriptive"]["thr"] == 0.49
        assert pf["controls"]["formal"]["thr"] == 0.22
        assert pf["genres"]["descriptive"]["test"]["f1"] == pytest.approx(0.9878, abs=1e-4)

    def test_small_ai_candidates_stay_unclaimed(self, pf):
        ins = pf["genres"]["instructional"]
        col = pf["genres"]["colloquial"]
        assert ins["n_ai"] == 13 and col["n_ai"] == 16
        for g in (ins, col):
            assert g["claim_allowed"] is False
            assert g["claim_blocker"] and "30" in g["claim_blocker"]
            # 小 n 下 recall 的 Wilson 下界很宽 —— 不允许把 1.0000 当能力
            lo, hi = g["recall_wilson_95"]
            assert lo < 0.85 and hi == 1.0, (lo, hi)

    def test_pool_gap_arithmetic(self, pf):
        assert pf["pre_registered"]["min_test_ai"] == 30
        for g in ("instructional", "colloquial"):
            p = pf["genres"][g]["pool"]
            assert p["ai_by_split"]["test"] == pf["genres"][g]["n_ai"]
            assert p["test_ai_share"] == pytest.approx(
                p["ai_by_split"]["test"] / p["ai_total"], abs=1e-4)
            assert p["needed_pool_ai_for_30_test_ai"] >= 30 / p["test_ai_share"] - 1
            assert p["additional_ai_needed"] == p["needed_pool_ai_for_30_test_ai"] - p["ai_total"]
        assert pf["genres"]["instructional"]["pool"]["additional_ai_needed"] == 79
        assert pf["genres"]["colloquial"]["pool"]["additional_ai_needed"] == 56

    def test_generator_gap(self, pf):
        col = pf["genres"]["colloquial"]["generators"]
        assert col["distinct_pool"] == 1
        assert list(col["pool"]) == ["Qwen3-VL-30B-A3B"]
        assert col["second_generator_needed"] is True
        ins = pf["genres"]["instructional"]["generators"]
        assert ins["distinct_pool"] == 3
        assert ins["second_generator_needed"] is False

    def test_cv_saturation_and_margin_recorded(self, pf):
        """formal/instructional/colloquial 的 CV 都饱和（无选择信号）；
        descriptive 的 test 间距为负（它确实有 1 条人类误报）——对照防止间距字段恒为正的假象。"""
        for g in ("formal", "instructional", "colloquial"):
            assert pf["genres"][g]["cv_saturated"] is True
            assert pf["genres"][g]["score_spread"]["margin_min_ai_minus_max_human"] > 0
        assert pf["genres"]["descriptive"]["cv_saturated"] is False
        assert pf["genres"]["descriptive"]["score_spread"]["margin_min_ai_minus_max_human"] < 0

    def test_script_is_read_only(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert src.count('"w"') == 1, "预检脚本只允许一处写文件(输出 JSON): %d 处" % src.count('"w"')
        assert 'open(OUT, "w"' in src
        for bad in ("os.remove", "shutil.move", "os.rename"):
            assert bad not in src
