# -*- coding: utf-8 -*-
"""盘上 145 条未用 descriptive 真人「真加进去 + 重切分」的只读推演
（scripts/p2_descriptive_human_sim.py → docs/p2_descriptive_human_sim.json）

回检#16: §1.21 只做了计数投影（test 人类 59→88），没量过真加进去会怎样。
本测试锁六件事:
1. 对照必须逐位复现冻结值（0.9878 / 1.7% / thr 0.49 / 82 / 59）—— 口径没漂，新数字才可比。
2. 确实加的是 145 条（movies 55 / photo 39 / travel 51），扩池 2867→3012，泄漏仍 0。
3. **代价被写进 JSON**：旧 test 574 行里 460 行(80%) 换了集 —— 「加 145 条」不是只多 29 条
   test 行，而是四个文体的冻结切分全部重排，旧数字可比性失效。
4. 新切分上的 1.0000 不是阈值碰巧：oof 未饱和（F1<1 或误报>0）、test 分数间距为正。
5. 分解实验：冻结模型测新 145 条真人 0 误报、中位分与旧 59 条几乎一样（0.064 vs 0.0644）
   → 新人类不是「更简单的一批」，是同样难度；204 条合起来 1 误报 → Wilson 上界 2.7%<5%，
   这才是 §1.20 要的「统计上能说误报≤5%」的那条线。
6. 脚本只读（唯一写操作 = 自己的 JSON），且失败时不得静默当成功。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SIM = os.path.join(ROOT, "docs", "p2_descriptive_human_sim.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_descriptive_human_sim.py")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")

pytestmark = pytest.mark.skipif(
    not os.path.exists(SIM), reason="p2_descriptive_human_sim.json 未生成（需 genre_v8 + 本地候选池）")


@pytest.fixture(scope="module")
def sim():
    return json.load(open(SIM, encoding="utf-8"))


class TestDescriptiveHumanSim:
    def test_control_reproduces_frozen_numbers(self, sim):
        c = sim["control"]
        assert c["frozen_v8_reproduced_from_json"] is True
        clean = json.load(open(CLEAN, encoding="utf-8"))["sections"]["specialist"]["descriptive"]
        m = c["measured_now"]
        assert m["f1"] == round(clean["specialist"]["f1"], 4) == 0.9878
        assert m["fpr"] == round(clean["specialist"]["fpr"], 4) == 0.0169
        assert m["recall"] == round(clean["specialist"]["recall"], 4)
        assert m["thr"] == clean["specialist_thr"] == 0.49
        assert m["n_ai"] == clean["n_ai"] == 82 and m["n_human"] == clean["n_human"] == 59

    def test_added_rows_are_the_145_unused_humans(self, sim):
        assert sim["read_only"] is True
        assert sim["added_humans"] == 145
        assert sim["added_by_site"] == {"movies": 55, "photo": 39, "travel": 51}
        assert sum(sim["added_by_site"].values()) == 145

    def test_new_split_is_clean_and_grew(self, sim):
        s = sim["split"]
        assert s["pool"] == 2867 + 145 == 3012
        assert sum(s["sizes"].values()) == s["pool"]
        assert s["leak_check"]["exact_dup_in_train_val"] == 0, "重切分泄漏 -> 推演无效"
        assert s["leak_check"]["test_rows"] == s["sizes"]["test"]
        # descriptive test: 182 行 = AI 91 / 人 91，其中 30 条来自新加的 145
        aug = sim["descriptive_augmented_split"]
        assert aug["test_n"] == 182 and aug["n_ai"] == 91 and aug["n_human"] == 91
        assert aug["test_humans_from_newly_added"] == 30

    def test_cost_of_adding_rows_is_encoded(self, sim):
        c = sim["cost"]
        assert c["old_test_rows"] == 574
        assert c["old_test_rows_moved_out"] == 460
        assert c["share_moved"] == round(460 / 574, 4) and c["share_moved"] > 0.5
        assert "冻结切分" in c["what_it_costs"]
        # 四个文体都要重测：不是「只多 29 条 test 行」这么便宜
        assert "四个文体" in c["what_it_costs"]

    def test_perfect_score_is_not_threshold_luck(self, sim):
        a = sim["descriptive_augmented_split"]
        assert a["recall"] == 1.0 and a["fpr"] == 0.0 and a["f1"] == 1.0
        assert a["n_ai"] >= 30 and a["n_human"] >= 90          # 样本量闸门
        assert a["oof_saturated"] is False, "oof 饱和 -> 无选择信号, 1.0000 只能当观察"
        assert a["oof_f1"] < 1.0 or a["oof_fpr"] > 0.0
        assert a["test_score_gap"] is not None and a["test_score_gap"] > 0.0
        assert a["test_min_ai_p"] > a["test_max_human_p"]

    def test_gate_flags_and_wilson_on_new_split(self, sim):
        a = sim["descriptive_augmented_split"]
        v = sim["verdict_vs_gate"]
        assert a["gate_f1_plus2"] is True and a["gate_fpr_not_up"] is True and a["n_ai_ok"] is True
        assert v["fpr_upper_under_5pct"] is True
        assert a["fpr_wilson95"][1] <= 0.05, "0/91 的 Wilson 上界应当压到 5% 以下"
        # 对照：冻结口径 1/59 的上界仍然 >5%（§1.20 的原判没有被这轮推翻）
        assert sim["descriptive_frozen_split"]["fpr_wilson95"][1] > 0.05

    def test_extra_humans_probe_shows_same_difficulty_not_easier(self, sim):
        p = sim["extra_humans_probe"]
        assert p["old_test_humans"]["n"] == 59 and p["old_test_humans"]["fp"] == 1
        n5 = p["new_145_humans"]
        assert n5["n"] == 145 and n5["fp"] == 0 and n5["fpr"] == 0.0
        # 门禁: 新人类的中位分必须和旧 59 条同量级 —— 否则「0 误报」只是这批人更好分
        assert abs(n5["median_p"] - p["old_test_humans"]["median_p"]) < 0.01
        assert sum(v["n"] for v in n5["by_site"].values()) == 145
        assert sum(v["fp"] for v in n5["by_site"].values()) == 0
        pooled = p["pooled"]
        assert pooled["n"] == 204 and pooled["fp"] == 1
        assert pooled["wilson95_upper"] < 0.05, "204 条 1 误报 应当让误报≤5% 成为统计结论"
        assert p["old_test_humans"]["wilson95_upper"] > 0.05

    def test_gain_is_reported_as_split_change_too(self, sim):
        # 不许把 0.9878 -> 1.0000 说成纯能力提升：分母 test 换了抽签
        assert sim["split"]["old_test_rows_moved_out"] > 0
        assert "不是只多 29 条" in sim["cost"]["what_it_costs"]
        assert "重测" in sim["cost"]["what_it_costs"]

    def test_script_is_read_only(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(OUT, "w"' in src
        assert "np.savez" not in src and "joblib" not in src
        assert "genre_v8" not in re.findall(r'open\([^)]*"w"[^)]*', src)[0]
        # 泄漏自检必须带 assert: 泄漏时不得静默把坏切分当结论
        assert "assert leak == 0" in src
