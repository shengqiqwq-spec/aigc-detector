# -*- coding: utf-8 -*-
"""中文「长口语」正样本探测的守卫（scripts/zh_long_colloquial_probe.py → docs/zh_long_colloquial_probe.json）

回检#30 / §1.36。守这些事:

1. 供给数字自洽：豆瓣影评长评真的能采到（detail_ok == detail_requests、0 error），
   过稿 ≥100 条、全部 >200 字、分组键（影片 id）数量够；
   且 list 解析必须从 rexxar 的 JSON 里取 id（第一版用 HTML 正则 → 0 条，是缺陷）。
2. 控制组必须逐位复现 §1.35（0.9916 / 0.9986 / 143 / 0.9899）—— 否则口径漂了，
   下面 H2/H3 的 AUC 不能与上一轮比较。
3. 结论的形状：H1 头打不过长度（上一轮的现状）；长评入池后 H2/H3 打过长度；
   但题材匹配负类 H4 明显掉下来（题材泄漏，不得宣称「学到语域」）；
   排版归一 H5 几乎不变（排版不是驱动）—— 三条必须同时在，缺一条就说明报告被改写成了
   「长口语一加就过关」的过度宣称。
4. 只读：不落盘语料（报告里没有任何正文样例）、脚本唯一写操作是自己的 JSON、
   无 npz/joblib/pickle。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REP = os.path.join(ROOT, "docs", "zh_long_colloquial_probe.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_long_colloquial_probe.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(REP), reason="zh_long_colloquial_probe.json 未生成（需联网探测）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(REP, encoding="utf-8"))


class TestSupply:
    def test_report_is_read_only_probe(self, rep):
        assert rep["read_only"] is True
        assert rep["collected_corpus"] is False
        assert "长口语" in rep["purpose"]

    def test_long_reviews_really_fetched(self, rep):
        p = rep["A_supply"]["probe"]
        assert p["detail_requests"] == p["detail_ok"] > 100
        assert p["detail_err"] == 0 and p["errors"] == []
        assert p["accepted"] >= 100, "缺口是 ≥100 条长口语，供给必须 ≥100"
        assert p["pass_rate"] == round(p["accepted"] / p["detail_requests"], 4)
        assert rep["readout"]["supply_ok"] is True

    def test_list_endpoints_parsed(self, rep):
        """rexxar 的影片影评列表是 JSON —— 第一版用 HTML 正则去匹配，5 个影片全是 0 条。"""
        lr = rep["A_supply"]["probe"]["list_requests"]
        best = [x for x in lr if x["label"].startswith("best:")]
        movie = [x for x in lr if x["label"].startswith("movie:")]
        assert len(best) == 5 and all(x["status"] == 200 and x["ids"] > 0 for x in best)
        assert len(movie) >= 3
        assert all(x["status"] == 200 and x["ids"] > 0 for x in movie), \
            "movie 列表必须在 JSON 里解析 id（HTML 正则会得到 0）"

    def test_length_and_groups(self, rep):
        s = rep["A_supply"]
        assert s["criteria"]["len_min"] == 200
        assert s["accepted_len"]["min"] >= 200
        assert s["accepted_len"]["median"] > 200
        assert s["accepted_len"]["ge_200"] == s["probe"]["accepted"]
        # 分组键 = 影片 id：组数要够（一两条片子凑出来的组不能用来看 OOF）
        assert s["n_distinct_subjects"] >= 20
        assert s["n_distinct_subjects"] == rep["C_head_arms"]["H3_long_only"]["pos_groups"]


class TestControlReproduces135:
    def test_h1_matches_section_1_35(self, rep):
        c = rep["control_vs_1_35"]
        assert c["measured_H1"] == c["expected_from_1_35"]
        assert c["measured_H1"]["mean_oof_auc"] == 0.9916
        assert c["measured_H1"]["length_only_auc"] == 0.9986
        assert c["measured_H1"]["length_rule_cutoff"] == 143
        assert c["measured_H1"]["length_rule_f1"] == 0.9899


class TestHeadArms:
    def test_h1_still_loses_to_length(self, rep):
        a = rep["C_head_arms"]["H1_short_only"]
        assert a["head_beats_length_baseline"] is False
        assert a["auc_gap_vs_length"] < 0

    def test_long_positives_break_the_length_confound(self, rep):
        for k in ("H2_short_plus_long", "H3_long_only"):
            a = rep["C_head_arms"][k]
            assert a["head_beats_length_baseline"] is True, k
            assert a["auc_gap_vs_length"] > 0.1, k
        # 长评入池后「短=口语」的长度规则反向失效（长度 AUC 掉到 0.5 以下）
        assert rep["C_head_arms"]["H3_long_only"]["length_only_auc_seed0"] < 0.5
        assert rep["readout"]["H3_length_auc"] < 0.5

    def test_topic_matched_control_drops(self, rep):
        """题材匹配负类（v2ex movie/tv）→ AUC 明显掉：高 AUC 里有题材成分，不得宣称学到语域。"""
        h3 = rep["C_head_arms"]["H3_long_only"]["mean_oof_auc"]
        h4 = rep["C_head_arms"]["H4_long_vs_topic_matched_neg"]["mean_oof_auc"]
        assert rep["C_head_arms"]["H4_long_vs_topic_matched_neg"]["neg_n"] == 105
        assert h4 < h3 - 0.05, "题材匹配后必须掉下来，否则说明没有题材泄漏"
        assert rep["readout"]["H4_topic_matched_mean_auc"] == h4

    def test_punct_norm_does_not_explain_it(self, rep):
        """抹掉 ASCII 字母数字/空白（v2ex 的「。 」「 1」「： 」）后 AUC 基本不变 → 排版不是驱动。"""
        h3 = rep["C_head_arms"]["H3_long_only"]["mean_oof_auc"]
        h5 = rep["C_head_arms"]["H5_long_vs_neg_punct_norm"]["mean_oof_auc"]
        assert abs(h5 - h3) < 0.02

    def test_feature_tables_are_recorded(self, rep):
        d = rep["D_feature_diagnostic"]["H3_long_only"]
        assert len(d["pos_top"]) == 15 and len(d["neg_top"]) == 15
        assert all("g" in x and "w" in x for x in d["pos_top"])
        # 负类侧是 v2ex 的排版痕迹（。 + 空格 / 编号 / 英文词），这一点写在报告里
        neg_grams = [x["g"] for x in d["neg_top"]]
        assert any(" " in g for g in neg_grams)

    def test_topic_leak_shows_in_the_feature_table(self, rep):
        """固定题材词表命中 0 是**词表窄**，不是没有题材信号：表里实际有「监狱」（肖申克）。"""
        d = rep["D_feature_diagnostic"]["H3_long_only"]
        grams = [x["g"] for x in d["pos_top"]]
        assert any("监狱" in g for g in grams), "H3 正面权重里必须有影评题材词"
        # 该字段只统计固定词表，不能把 0 读成「没有题材泄漏」
        assert d["n_movie_topic_tokens_in_pos_top"] == len(d["movie_topic_words_in_pos_top"])


class TestColloquialMarkers:
    def test_long_reviews_are_only_semi_colloquial(self, rep):
        m = rep["B_colloquial_markers"]
        long_, short, written = m["douban_long"], m["douban_short_150"], m["v2ex_written_553"]
        assert long_["n"] == rep["readout"]["long_n"] == 114
        # 长评比书面负类略口语（第一人称 / 口语词 更高）
        assert long_["first_person_per_100"] > written["first_person_per_100"]
        assert long_["colloq_word_per_100"] > written["colloq_word_per_100"]
        # 但句长几乎等于书面（不是短评那种 19 字的短句）→ 只能算「半书面」
        assert long_["mean_sentence_cjk"] > 30
        assert abs(long_["mean_sentence_cjk"] - written["mean_sentence_cjk"]) < 8
        assert short["mean_sentence_cjk"] < 25


class TestNoCorpusPersisted:
    def test_report_has_no_text_samples(self, rep):
        blob = json.dumps(rep, ensure_ascii=False)
        assert '"text"' not in blob
        assert "samples" not in rep

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(args.out, "w"' in src
        assert "np.savez" not in src and "joblib" not in src and "pickle" not in src
        assert "argparse" in src          # 每个入口都要能 --help
        assert "collected_corpus" in src
