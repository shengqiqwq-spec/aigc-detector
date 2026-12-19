# -*- coding: utf-8 -*-
"""中文 A/B/C 决策预演（scripts/zh_option_a_preview.py → docs/zh_option_a_preview.json）

回检#29: §1.34 暂存的 150 条豆瓣短评 + 163 条通知已满，但「这批数据会买到什么」没人量过。
守五件事:
1. 冻结 3 类域路由器必须先复现 report.json（acc/macro 0.9157）→ 口径没漂才可比。
2. 通知 163 的 formal 占比、按站点分布、非 formal 样例必须与 JSON 算术自洽；比例高才谈得上
   「formal 第二来源」。
3. 豆瓣 150 必须 100% 落 descriptive/instructional（§1.11「口语按内容分流」在真新数据上复现）。
4. **口语/书面二分类头不得写成能力**：mean OOF AUC 必须低于「只用长度」的 AUC，length_rule_best
   必须 ≥0.98 → 这个头现在与长度检测器分不开。若将来补了长口语让数字反转，本测试会红并提醒改文档。
5. 脚本只读：不写 npz/joblib/pickle、不写 genre_v9_zh/暂存、唯一写操作是自己的 JSON。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "zh_option_a_preview.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_option_a_preview.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="zh_option_a_preview.json 未生成（需 genre_v9_zh + 暂存 + ckpt）")


@pytest.fixture(scope="module")
def d():
    return json.load(open(OUT, encoding="utf-8"))


class TestFrozenControl:
    def test_frozen_3class_router_reproduced(self, d):
        fc = d["frozen_control"]
        assert fc["reproduced"] is True
        assert fc["n_test_3class"] == 261
        assert fc["report_accuracy"] == 0.9157 and fc["report_macro_f1"] == 0.9157
        assert fc["recomputed_accuracy"] == fc["report_accuracy"]
        assert fc["recomputed_macro_f1"] == fc["report_macro_f1"]
        assert "口径没漂" in fc["note"]


class TestNoticeAsFormal:
    def test_notice_formal_numbers_self_consistent(self, d):
        n = d["A_domain_router_scores_on_staged"]["notice"]
        assert n["n"] == 163 and n["label"] == "formal"
        dist = n["pred_dist"]
        assert set(dist) == {"descriptive", "formal", "instructional"}
        assert sum(v["n"] for v in dist.values()) == 163
        assert dist["formal"]["n"] == 146
        assert dist["formal"]["share"] == round(146 / 163, 4) == 0.8957
        for v in dist.values():
            assert v["share"] == round(v["n"] / 163, 4)
        # out-of-label 的条数与 formal 互补
        other = 163 - dist["formal"]["n"]
        assert other == 17
        assert len(n["non_label_examples"]) == 3
        for ex in n["non_label_examples"]:
            assert ex["pred"] != "formal" and len(ex["snippet"]) <= 60

    def test_notice_per_site_sums_to_total(self, d):
        n = d["A_domain_router_scores_on_staged"]["notice"]
        per = n["per_site"]
        assert set(per) == {"jwc_jnu", "moe", "chinatax"}
        assert sum(v["n"] for v in per.values()) == 163
        assert per["jwc_jnu"]["n"] == 93 and per["moe"]["n"] == 66 and per["chinatax"]["n"] == 4
        assert per["chinatax"]["pred_dist"] == {"formal": 4}
        assert per["jwc_jnu"]["pred_dist"]["formal"] == 78
        assert per["moe"]["pred_dist"]["formal"] == 64

    def test_notice_formal_share_is_high_enough_to_call_second_source(self, d):
        ro = d["readout"]["notice_as_formal"]
        assert ro["pred_formal_share"] >= 0.80, "formal 占比跌破 80% 就不能叫「同一语域的第二来源」"
        assert ro["median_confidence"] > 0.5
        assert ro["share_conf_ge_045"] == ro["pred_formal_share"]
        # 但仍不是全中：10% 被读成 instructional —— 结论必须带这个尾巴
        assert ro["pred_formal_share"] < 1.0


class TestDoubanAsDescriptive:
    def test_douban_all_fall_on_domain_axis(self, d):
        dd = d["A_domain_router_scores_on_staged"]["douban"]
        assert dd["n"] == 150 and dd["label"] == "colloquial"
        assert dd["pred_dist"]["descriptive"]["n"] == 150
        assert dd["pred_dist"]["formal"]["n"] == 0 and dd["pred_dist"]["instructional"]["n"] == 0
        assert dd["median_prob_of_label"] is None      # 3 类模型里没有 colloquial
        ro = d["readout"]["douban_as_descriptive"]
        assert ro["desc_plus_instr_share"] == 1.0
        assert ro["share_conf_ge_045"] == 1.0
        assert dd["median_confidence"] > 0.8

    def test_douban_groups_reconcile(self, d):
        dd = d["A_domain_router_scores_on_staged"]["douban"]
        assert dd["n_groups"] == 19
        assert sum(dd["per_movie_top"].values()) == 150
        assert max(dd["per_movie_top"].values()) <= 8


class TestColloquialHeadIsNotAClaim:
    def test_counts_and_runs(self, d):
        b = d["B_colloquial_axis_head"]
        assert b["pos_n"] == 150 and b["pos_groups"] == 19
        assert b["neg_n"] == 553 and b["neg_groups"] == 11
        assert sum(b["neg_group_detail"].values()) == 553
        assert len(b["runs"]) == 3 and [r["seed"] for r in b["runs"]] == [0, 1, 2]
        for r in b["runs"]:
            assert 0.5 < r["oof_auc"] < 1.0
            assert sum(r["fold_sizes"]) == 703
            assert r["at_0_5"]["tp"] + r["at_0_5"]["fn"] == 150
        assert b["mean_oof_auc"] == round(
            sum(r["oof_auc"] for r in b["runs"]) / 3, 4)

    def test_head_does_not_beat_a_pure_length_baseline(self, d):
        """本轮最重要的诚实结论：AUC 高 ≠ 学到语域。只用长度的 AUC 更高。"""
        b = d["B_colloquial_axis_head"]
        assert b["length_only_auc_seed0"] > b["mean_oof_auc"], (
            "如果模型 AUC 超过长度基线，就说明这个头真的学到了内容信号 → 必须改写 §1.35 的结论")
        assert b["length_rule_best"]["f1"] >= 0.98
        assert b["length_rule_best"]["cutoff_len"] == 143
        assert b["length_rule_best"]["fpr"] == 0.0
        lm = b["length_matched_eval"]
        assert lm["n_neg"] == 127 and lm["neg_median_len"] == 192
        assert lm["length_only_auc"] > lm["model_auc"]
        assert b["len_matched_trained_head"]["oof_auc"] < lm["length_only_auc"], (
            "只在短负类上试训的头也打不过长度基线 —— 结论依赖这个")
        assert d["readout"]["colloquial_head"]["head_beats_length_baseline"] is False
        assert b["overlap_band_150_250"]["n_pos"] == 3
        assert b["overlap_band_150_250"]["model_auc_seed0"] is None   # 窄带正类太少，不给数

    def test_caveats_write_the_length_shortcut_down(self, d):
        cav = " ".join(d["caveats"])
        assert "长度" in cav and "捷径" in cav
        assert "in-sample" in cav
        assert "正样本必须补入长口语" in cav
        assert "未并入" in cav
        assert "实验产物" in cav or "未过门禁" in cav
        assert "组数很少" in cav


class TestReadOnlyAndScope:
    def test_does_not_change_anything(self, d):
        assert d["read_only"] is True
        assert "不改" in d["does_not_change"] and "claim_gate" in d["does_not_change"]
        assert "不接入 detect()" in d["does_not_change"]
        joined = json.dumps(d["readout"], ensure_ascii=False)
        for bad in ("✅", "已达标", "可接入", "建议立项", "已通过"):
            assert bad not in joined, "只读预演里不得出现立项/通过字样: %s" % bad

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert "np.save" not in src and "np.savez" not in src
        assert "np.savez_compressed" not in src
        for bad in ("joblib.dump", "pickle.dump", "joblib.load", "to_pickle"):
            assert bad not in src, "只读脚本不得落盘模型: %s" % bad
        assert len(re.findall(r'open\(\s*OUT\s*,\s*"w"', src)) == 1
        # 不触碰冻结数据集与暂存
        assert "zh_gap_candidates\").*\"w\"" not in src
        assert "genre_v9_zh\").*\"w\"" not in src
        assert ".write(" not in src
