# -*- coding: utf-8 -*-
"""「题材匹配长书面负类」探测的守卫（scripts/zh_topic_written_neg_probe.py → docs/zh_topic_written_neg_probe.json）

回检#31 / §1.37。守这些事：

1. 供给审计自洽：盘上同题材人类行 ≥800 字只有 8 条（不能当负类用），网上三频道 210 篇里
   长篇电影批评 9 条、维基同片条目 17 条 —— 都 <30，**供给不足**这个结论不能被改成「够了」。
2. 控制组：H1 必须逐位复现 §1.35（0.9916 / 0.9986 / 143）；H4 只能按容差复现（豆瓣长评源
   会滚动，三次复取 114/114/112/113 条）。
3. **HTML 实体缺陷**：raw 臂正面 top15 必须是实体残留（`p;&nb` / `nbsp` …），clean_text 后归零；
   H4 控制 cleaned 后掉下来 → 证明 §1.36 的数字也带这层污染。
4. 清洗后的特征表反而露出**来源排版痕迹**（维基 ` 饰`/`（英`、光明网 `理响中国`）→
   AUC≈0.998 不能读成「学到了语域」，且负类 n<30 只能记 ⚠️观察。
5. 只读：不落盘语料（报告里没有正文样例）、脚本唯一写操作是自己的 JSON、无 npz/joblib/pickle。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REP = os.path.join(ROOT, "docs", "zh_topic_written_neg_probe.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_topic_written_neg_probe.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(REP), reason="zh_topic_written_neg_probe.json 未生成（需联网探测）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(REP, encoding="utf-8"))


class TestSupply:
    def test_report_is_read_only_probe(self, rep):
        assert rep["read_only"] is True
        assert rep["collected_corpus"] is False
        assert "长书面" in rep["purpose"]
        assert "claim_eligible" not in rep, "这是只读探测，不得带立项字段"

    def test_disk_supply_is_not_enough(self, rep):
        d = rep["A_supply"]["disk"]
        assert d["n"] == 105
        assert d["ge_800"] == 8 and d["ge_500"] == 15
        assert d["enough_for_arm"] is False
        assert rep["readout"]["disk_enough_for_arm"] is False

    def test_gmw_supply(self, rep):
        g = rep["A_supply"]["gmw"]
        assert g["links"] == 210 and g["fetched"] == 210 and g["fetch_err"] == 0
        assert [c["status"] for c in g["channels"]] == [200, 200, 200]
        assert g["film_topic_articles"] == 10
        assert g["accepted"] == 9, "3 频道首页 210 篇 → 长篇电影批评只有 9 条"
        assert g["len"]["min"] >= 500 and g["len"]["median"] == 2132
        assert g["rejected"]["not_film_topic"] == 200
        assert sum(g["channels_kept"].values()) == g["accepted"]

    def test_wiki_supply_needs_title_conversion(self, rep):
        """只用简体字面匹配只有 6 条；加 converttitles + 后缀 + 搜索兜底 + 上限 20000 才是 17。"""
        w = rep["A_supply"]["wiki"]
        assert w["subjects"] == 43 and w["tried"] == 43
        assert w["accepted"] == 17 and w["matched_films"] == 17
        assert w["no_page"] == 11
        assert w["criteria"]["len_max"] == 20000
        assert w["len"]["min"] >= 500 and w["len"]["median"] == 5214
        assert len(w["matched_film_titles"]) == w["matched_films"]
        # 肖申克 18347 字：上限 8000 时被 too_long 砍掉（首跑 3 轮只有 10 条）
        assert "肖申克的救赎" in w["matched_film_titles"]

    def test_both_neg_sources_below_30(self, rep):
        r = rep["readout"]
        assert r["gmw_film_n"] == 9 and r["wiki_film_n"] == 17
        assert r["gmw_film_n"] < 30 and r["wiki_film_n"] < 30


class TestControls:
    def test_h1_reproduces_1_35(self, rep):
        c = rep["control_vs_1_35"]
        assert c["measured_H1"] == c["expected_from_1_35"]
        assert c["measured_H1"]["mean_oof_auc"] == 0.9916
        assert rep["readout"]["H1_reproduced"] is True

    def test_h4_only_reproduces_within_tolerance(self, rep):
        """豆瓣长评每次现取会滚动（114/114/112/113）→ H4 不是逐位复现。"""
        c = rep["control_vs_1_36"]
        assert 100 <= c["measured"]["long_n"] <= 120
        assert c["measured"]["H4_neg_n"] == 105
        assert abs(c["measured"]["H4_mean_oof_auc"] - 0.8962) <= 0.02
        assert rep["readout"]["H4_reproduced"] is False
        assert rep["readout"]["H4_mean_auc"] == c["measured"]["H4_mean_oof_auc"]


class TestEntityDefect:
    def test_raw_feature_table_is_entity_residue(self, rep):
        e = rep["E_cleanup_defect"]
        assert e["raw_pos_top_entity_grams"]["H6"] and e["raw_pos_top_entity_grams"]["H7"]
        assert len(e["raw_pos_top_entity_grams"]["H7"]) >= 3
        grams = e["raw_pos_top_entity_grams"]["H7"]
        assert any("nb" in g or "sp;" in g for g in grams)
        # 实体在本批样本里的规模：长评 24.8%、光明网 11.1%、维基 0%
        assert e["entity_share"]["douban_long_raw"] > 0.2
        assert e["entity_share"]["gmw_raw"] > 0.0
        assert e["entity_share"]["wiki_raw"] == 0.0

    def test_cleaning_removes_entities(self, rep):
        e = rep["E_cleanup_defect"]
        assert e["cleaned_pos_top_entity_grams"] == {"H6": [], "H7": []}
        r = rep["readout"]
        assert r["cleaned_pos_top_entity_gram_counts"] == {"H6": 0, "H7": 0}

    def test_cleaning_moves_the_h4_control(self, rep):
        """§1.36 的 H2–H5 也没还原实体 → cleaned 后 H4 掉 0.0064 以上。"""
        r = rep["readout"]
        assert r["H4c_cleaned_auc"] <= r["H4_mean_auc"] - 0.003
        assert "H4c_long_vs_topic_neg_cleaned" in rep["C_head_arms"]


class TestHeadArms:
    def test_cleaned_arms_exist_with_numbers(self, rep):
        arms = rep["C_head_arms"]
        for k in ("H6c_long_vs_gmw_cleaned", "H7c_long_vs_wiki_cleaned",
                  "H8c_long_vs_wiki_aligned_cleaned"):
            assert k in arms, k
            a = arms[k]
            assert 0.9 <= a["mean_oof_auc"] <= 1.0, k
            assert a["pos_n"] >= 100, k

    def test_auc_beats_length_but_is_observation_only(self, rep):
        """题材+长度都匹配后 AUC≈0.998，但负类是 9/17 条（<30）+ 来源排版痕迹 → 不得宣称。"""
        arms = rep["C_head_arms"]
        for k in ("H6c_long_vs_gmw_cleaned", "H7c_long_vs_wiki_cleaned"):
            a = arms[k]
            assert a["neg_n"] < 30, k
            assert a["mean_oof_auc"] > a["length_only_auc_seed0"] + 0.1, k
        assert arms["H7c_long_vs_wiki_cleaned"]["length_only_auc_seed0"] > 0.8, \
            "维基条目中位 5214 字 vs 长评 1313 字 → 长度本身就有 ~0.83 判别力"
        assert rep["readout"]["H8c_aligned_cleaned_auc"] is not None

    def test_cleaned_features_still_show_source_artifacts(self, rep):
        f7 = rep["D_feature_diagnostic"]["H7c_long_vs_wiki_cleaned"]
        neg7 = [x["g"] for x in f7["neg_top"]]
        # 维基演员表的排版记号（` 饰` / `（英` / `的资料`）
        assert any("饰" in g or "（英" in g or "资料" in g for g in neg7), neg7
        f6 = rep["D_feature_diagnostic"]["H6c_long_vs_gmw_cleaned"]
        neg6 = [x["g"] for x in f6["neg_top"]]
        # 光明网栏目标识（理响中国·）—— 来源痕迹
        assert any("理响" in g for g in neg6), neg6
        # 清洗后正面侧是口语/思辨词（，我 / 就是 / 不是 / 什么）
        pos7 = [x["g"] for x in f7["pos_top"]]
        assert any(g in ("，我", "就是", "不是", "什么") for g in pos7), pos7

    def test_readout_matches_arms(self, rep):
        r = rep["readout"]
        a = rep["C_head_arms"]
        assert r["H6_auc"] == a["H6_long_vs_gmw_film_criticism"]["mean_oof_auc"]
        assert r["H7_auc"] == a["H7_long_vs_wiki_same_film"]["mean_oof_auc"]
        assert r["H6c_cleaned_auc"] == a["H6c_long_vs_gmw_cleaned"]["mean_oof_auc"]
        assert r["H7c_cleaned_auc"] == a["H7c_long_vs_wiki_cleaned"]["mean_oof_auc"]


class TestMarkers:
    def test_written_sources_have_no_first_person(self, rep):
        m = rep["B_markers"]
        long_ = m["douban_long"]
        gmw, wiki = m["gmw_film_criticism"], m["wiki_film_entries"]
        assert gmw["n"] == 9 and wiki["n"] == 17
        assert long_["first_person_per_100"] > 0.5
        assert gmw["first_person_per_100"] == 0.0
        assert wiki["first_person_per_100"] < 0.1
        # 句长三者接近（长评本来就是半书面）
        assert abs(long_["mean_sentence_cjk"] - gmw["mean_sentence_cjk"]) < 3
        assert abs(long_["mean_sentence_cjk"] - wiki["mean_sentence_cjk"]) < 6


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
        assert "argparse" in src
        assert "collected_corpus" in src
