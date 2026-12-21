# -*- coding: utf-8 -*-
"""「维基排版归一」重测的守卫（scripts/zh_wiki_layout_norm_probe.py → docs/zh_wiki_layout_norm_probe.json）

回检#33 / §1.39。守这些事：

1. 复现口径没漂：正类按 §1.38 冻结的 review_ids 复取 → 81 条/47 片；负类同 §1.38 判据复取 → 39 条/39 片；
   H1 0.9916 与 H9c 0.9965 **逐位复现**（否则下面的 H12 系列不可比）。
2. 归一真的动了东西：38/39 条被截尾（7 种抬头命中）、括注/书名号/演员表行占比归零（两侧同一流水线）。
3. AUC 掉了一点但没塌：0.9965 → 0.9878（−0.0087），仍打过长度基线（0.6893）→
   排版痕迹只是**一部分**，不是全部。
4. 但**仍不得宣称学到语域**：归一后 neg_top 变成『最佳/上映/中国大陆/执导/本片』——百科条目体，
   不是「书面」；缺的是**多来源**书面负类（报刊评论/论文/公文），不是条数。
5. 只读：不落盘语料、脚本唯一写操作是自己的 JSON、无 npz/joblib/pickle、`--help` 不联网。
6. 锁死第 1 版踩的坑：演员表行必须在 clean_text **之前**剥（换行还在），否则 `^` 失效静默 no-op。
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REP = os.path.join(ROOT, "docs", "zh_wiki_layout_norm_probe.json")
SUPPLY = os.path.join(ROOT, "docs", "zh_topic_written_neg_supply.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_wiki_layout_norm_probe.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(REP), reason="zh_wiki_layout_norm_probe.json 未生成（需联网复取）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(REP, encoding="utf-8"))


class TestSupplyReproduced:
    def test_reviews_refetched_from_frozen_ids(self, rep):
        d = rep["A_supply"]["douban_long"]
        assert rep["readout"]["review_ids_frozen"] == 81
        assert d["detail_requests"] == 81 and d["detail_err"] == 0
        assert d["accepted"] == 81 and d["rejected"] == {}
        assert rep["readout"]["long_pos_n"] == 81 and rep["readout"]["long_films"] == 47

    def test_wiki_negatives_reproduced_39(self, rep):
        w = rep["A_supply"]["wiki"]
        assert w["subjects"] == 47 and w["tried"] == 47 and w["no_page"] == 0
        assert w["rejected"] == {"too_short": 3, "not_film_topic": 4, "too_long": 1}
        assert w["accepted"] == 39 == rep["readout"]["wiki_neg_n"]
        assert rep["readout"]["wiki_films"] == 39
        assert rep["readout"]["supply_wiki_n_prev"] == 39
        assert rep["readout"]["neg_n_ge_30"] is True
        assert rep["A_supply"]["shared_films"] == 39

    def test_frozen_ids_match_supply_report(self, rep):
        sup = json.load(open(SUPPLY, encoding="utf-8"))
        assert rep["readout"]["review_ids_frozen"] == len(
            sup["A_supply"]["douban_long"]["review_ids"])


class TestControlsBitExact:
    def test_h1_short_vs_written(self, rep):
        a = rep["C_arms"]["H1_control_short_vs_written"]
        assert a["mean_oof_auc"] == 0.9916 and a["length_only_auc_seed0"] == 0.9986
        assert a["length_rule_best"]["cutoff_len"] == 143
        assert rep["readout"]["H1_reproduced"] is True

    def test_h9c_reproduces_1_38(self, rep):
        """冻结 review_ids 复取 → 应与 §1.38 的 H9c 逐位相同（0.9965）。"""
        a = rep["C_arms"]["H9c_control_long_vs_wiki_cleaned"]
        assert a["pos_n"] == 81 and a["neg_n"] == 39
        assert a["mean_oof_auc"] == 0.9965 == rep["readout"]["H9c_prev_auc"]


class TestNormalizationChangedText:
    def test_tail_cut_real(self, rep):
        tc = rep["E_normalization"]["tail_cut"]
        assert tc["rows"] == 39 and tc["rows_changed"] == 38
        assert tc["chars_removed_median"] == 173 and tc["chars_removed_max"] == 619
        assert tc["artifact_share_before"] > 0.9
        assert tc["artifact_share_after"] < tc["artifact_share_before"]
        # 抬头就是旧 wiki_clean 漏掉的那批（它只认 plain 行前缀）
        heads = rep["A_supply"]["wiki"]["cut_heads"]
        assert rep["A_supply"]["wiki"]["cut_triggered"] == 39
        assert len(heads) >= 6
        for h in ("==参考资料==", "==注释==", "==参考文献==", "==参见==", "==相关条目==", "==外部链接=="):
            assert h in heads, h

    def test_post_cut_caveat_is_recorded(self, rep):
        """截尾后有 2 条掉到 500 字以下（min 304）→ 必须写在报告里，不能装作没发生。"""
        tc = rep["E_normalization"]["tail_cut"]
        assert tc["post_cut_len_below_WIKI_MIN"] == 2
        assert tc["post_cut_len_median"] == 3309
        assert rep["B_len"]["wiki_cut"]["min"] == 304

    def test_layout_strips_both_sides(self, rep):
        L = rep["E_normalization"]["layout"]
        assert L["wiki_paren_share_before"] == 1.0 and L["wiki_paren_share_after"] <= 0.05
        assert L["wiki_bib_share_before"] == 1.0 and L["wiki_bib_share_after"] == 0.0
        assert L["wiki_cast_line_share_before"] == 0.0513
        assert L["wiki_cast_line_share_after"] == 0.0
        assert L["long_bib_share_before"] == 0.716 and L["long_bib_share_after"] == 0.0
        assert L["long_paren_share_before"] == 0.6173 and L["long_paren_share_after"] <= 0.05
        assert L["long_cast_line_rows"] == 0


class TestHeadSurvivesNormalization:
    def test_auc_drops_slightly_not_collapsed(self, rep):
        r = rep["readout"]
        assert r["H12a_auc"] == 0.9900
        assert r["H12b_auc"] == 0.9878
        assert r["H12c_auc"] == 0.9879
        assert r["delta_H12b_vs_H9c"] == -0.0087
        assert abs(r["delta_H12b_vs_H9c"]) < 0.02, "排版痕迹只是一部分，不是全部"
        assert r["H13_aligned_auc"] == 0.9907

    def test_every_arm_still_beats_length(self, rep):
        for k in ("H12a_after_tail_cut", "H12b_after_layout_norm",
                  "H12c_after_layout_cite_cast", "H13_aligned_groups_layout_norm"):
            a = rep["C_arms"][k]
            assert a["mean_oof_auc"] > a["length_only_auc_seed0"] + 0.25, k
            assert 0.6 <= a["length_only_auc_seed0"] <= 0.75, k
            assert a["length_rule_best"]["f1"] < a["mean_oof_auc"], k

    def test_aligned_groups_are_film_keys(self, rep):
        a = rep["C_arms"]["H13_aligned_groups_layout_norm"]
        assert a["pos_n"] == 81 and a["neg_n"] == 39
        assert a["pos_groups"] == 47 and a["neg_groups"] == 39

    def test_artifact_grams_gone_from_neg_top(self, rep):
        L = rep["E_normalization"]["layout"]
        assert L["artifact_grams_left_in_neg_top"] == []
        neg = [x["g"] for x in L["neg_top_after"]]
        hits = [w for w in ("最佳", "上映", "执导", "本片", "中国大陆", "200") if w in neg]
        assert len(hits) >= 3, neg
        pos = [x["g"] for x in L["pos_top_after"]]
        assert any(g in ("我们", "什么", "，我", "时候", "这个") for g in pos), pos


class TestStillNotRegisterClaim:
    def test_conclusion_stays_observation(self, rep):
        assert "claim_eligible" not in rep and "verdict" not in rep
        blob = json.dumps(rep["caveats"], ensure_ascii=False)
        assert "不等于学到了语域" in blob
        assert "多来源" in blob, "要证明语域需多来源书面负类，不是再加维基条数"
        assert "百科体" in blob or "百科条目体" in blob

    def test_script_records_the_same_caveat(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert "多来源" in src and "不等于学到了语域" in src


class TestReadOnly:
    def test_report_is_read_only_probe(self, rep):
        assert rep["read_only"] is True
        assert rep["collected_corpus"] is False

    def test_report_has_no_text_samples(self, rep):
        blob = json.dumps(rep, ensure_ascii=False)
        assert '"text"' not in blob
        assert "samples" not in rep

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(args.out, "w"' in src
        assert "np.savez" not in src and "joblib" not in src and "pickle" not in src
        assert "argparse" in src and "collected_corpus" in src
        assert "V9 = L.V9" in src and "STAGE = L.STAGE" in src

    def test_help_exits_without_network(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120, env=env)
        assert r.returncode == 0, r.stderr[-400:]
        assert "usage" in r.stdout.lower()


class TestStageOrderTrap:
    def test_cast_lines_stripped_before_whitespace_collapse(self):
        """第 1 版把去演员表行放在 clean_text 后面 → 换行已折叠成空格 → `^` 失效 → 静默 no-op。"""
        src = open(SCRIPT, encoding="utf-8").read()
        assert "def prep_text" in src
        m = re.search(r"def prep_text.*?return layout_norm\(t, cite=cite, cast=False\)", src, re.S)
        assert m, "prep_text 必须先 strip_cast_lines 再 clean_text"
        body = m.group(0)
        assert body.index("strip_cast_lines") < body.index("T.clean_text")
        assert "cast=False" in body
