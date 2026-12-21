# -*- coding: utf-8 -*-
"""多来源「同题材长书面负类」+ 口语/书面轴多来源对照的守卫
（scripts/zh_multi_written_neg_probe.py → docs/zh_multi_written_neg_probe.json）

回检#34 / §1.40。守这些事：

1. **供给**：光明网「光明观影团」节点 6 页 362 个唯一 id（2019-12→2024-08），抽 240 篇 → 收 123 篇
   （被拒 116 篇 not_film_topic = 栏目混编的剧集评论）→ 同题材（电影）长书面的**第二来源类型**到手；
   加上维基 39 条（百科）与盘上通知 122 条（公文，≥800 字）→ 三来源类型，各 ≥30。
2. **口径没漂**：H1 0.9916 / H9c 0.9965 / H12b 0.9878 三个控制组**逐位复现**。
3. **长度混淆彻底解除**：光明网长度中位 1965 vs 长评 2046 → 长度基线 AUC 0.506–0.510（此前 0.69–0.73）。
4. **多来源仍分得开**：H14b 0.9990（报刊）/ H15 0.9852（报刊+百科）/ H16 1.0000（公文）/ H17 0.9912（三来源），
   且每个来源的负类 OOF 概率都低（wiki 0.25 最高、gmw 0.16、notice 0.04）→ 不是某一个来源的排版。
5. **但不得宣称学到语域**：neg_top 是「影片/观众/叙事/呈现」= 报刊影评评论体词汇，正类是「时候/什么/我」；
   正类本身是半书面豆瓣长评（§1.36），且负类三个来源全是「书面体裁」，缺**同来源内**的语域对照。
6. 只读：不落盘语料、脚本唯一写操作是自己的 JSON、无 npz/joblib/pickle、`--help` 不联网。
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REP = os.path.join(ROOT, "docs", "zh_multi_written_neg_probe.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_multi_written_neg_probe.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(REP), reason="zh_multi_written_neg_probe.json 未生成（需联网复取）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(REP, encoding="utf-8"))


class TestSupply:
    def test_gmw_listing_362_unique_ids(self, rep):
        lst = rep["A_supply"]["gmw_listing"]
        assert lst["requests"] == 6
        assert [p["ids"] for p in lst["pages"]] == [80, 80, 80, 80, 42, 38]
        assert [p["new"] for p in lst["pages"]] == [80, 80, 80, 80, 42, 0]
        assert all(p["status"] == 200 for p in lst["pages"])
        assert lst["unique_ids"] == 362 == rep["readout"]["gmw_listing_unique_ids"]

    def test_gmw_fetch_and_rejections(self, rep):
        f = rep["A_supply"]["gmw_fetch"]
        assert f["requests"] == 240 and f["http_ok"] == 240 and f["http_err"] == 0
        assert f["accepted"] == 123 == rep["readout"]["gmw_neg_n"]
        assert f["rejected"] == {"not_film_topic": 116, "dup": 1}
        assert f["pass_rate"] == 0.5125
        assert rep["readout"]["neg_n_ge_30_gmw"] is True
        assert rep["readout"]["gmw_fetched"] == 240

    def test_column_is_a_mixed_film_and_tv_drama_column(self, rep):
        """116/240 是剧集评论（《庆余年2》《玫瑰的故事》这类，正文没有电影词）→ 必须自筛才是同题材。"""
        f = rep["A_supply"]["gmw_fetch"]
        assert f["rejected"]["not_film_topic"] == 116
        assert f["rejected"]["not_film_topic"] > f["accepted"] * 0.9
        src = open(SCRIPT, encoding="utf-8").read()
        assert "GMW_FILM_STRICT" in src and "观影" not in src.split("GMW_FILM_STRICT = ")[1][:120]

    def test_three_source_types_each_ge_30(self, rep):
        assert rep["A_supply"]["wiki"]["accepted"] == 39
        assert rep["A_supply"]["douban_long"]["accepted"] == 81
        assert rep["A_supply"]["notice"]["available"] == 163
        assert rep["A_supply"]["notice"]["kept_len_ge_800"] == 122
        r = rep["readout"]
        assert r["n_source_types"] == 3
        assert r["wiki_neg_n"] == 39 and r["gmw_neg_n"] == 123 and r["notice_neg_n"] == 122
        assert min(r["wiki_neg_n"], r["gmw_neg_n"], r["notice_neg_n"]) >= 30
        assert r["long_pos_n"] == 81 and r["long_films"] == 47


class TestClean:
    def test_boilerplate_gone(self, rep):
        c = rep["E_clean"]
        assert c["rows"] == 123
        assert c["share_ui_share_after"] == 0.0
        assert c["artifact_share_after"] == 0.0
        assert c["artifact_share_after_layout"] == 0.0
        assert c["notice_artifact_share"] == 0.0

    def test_head_and_tail_cut_happened(self, rep):
        c = rep["E_clean"]
        assert c["head_paras_dropped_median"] == 6
        assert c["body_paras_median"] == 9
        assert c["dates"] == {"min": "2019-12/06", "max": "2024-08/21"}

    def test_gmw_cut_on_paragraphs_not_after_collapse(self):
        """切头（作者：行）/切尾（（作者…）行）必须在段落层做 —— 折成空格后行首锚点会失效（§1.39 坑）。"""
        src = open(SCRIPT, encoding="utf-8").read()
        assert "def gmw_article" in src
        assert 't.startswith("作者：")' in src
        assert "GMW_STOP_RE.match(t)" in src
        assert 're.findall(r"<p[^>]*>(.*?)</p>"' in src

    def test_length_matches_long_reviews(self, rep):
        """同题材**同长度**：光明网 1965 vs 长评 2046（维基 3469 是另一量级）。"""
        b = rep["B_len"]
        assert b["gmw"]["median"] == 1965 and b["long"]["median"] == 2046
        assert abs(b["gmw"]["median"] - b["long"]["median"]) < 300
        assert b["wiki"]["median"] == 3469
        assert b["notice"]["median"] == 1968


class TestControlsBitExact:
    def test_h1_control(self, rep):
        a = rep["C_arms"]["H1_control_short_vs_written"]
        assert a["mean_oof_auc"] == 0.9916 and a["length_only_auc_seed0"] == 0.9986
        assert a["length_rule_best"]["cutoff_len"] == 143
        assert rep["readout"]["H1_reproduced"] is True

    def test_h9c_and_h12b_controls(self, rep):
        assert rep["C_arms"]["H9c_control_long_vs_wiki_cleaned"]["mean_oof_auc"] == 0.9965
        assert rep["C_arms"]["H12b_control_long_vs_wiki_layout"]["mean_oof_auc"] == 0.9878
        r = rep["readout"]
        assert r["H9c_reproduced"] is True and r["H12b_reproduced"] is True
        assert r["H12b_prev_auc"] == 0.9878


class TestMultiSourceArms:
    def test_arm_aucs(self, rep):
        r = rep["readout"]
        assert r["H14_auc"] == 0.9988 and r["H14b_auc"] == 0.9990
        assert r["H15_auc"] == 0.9852 and r["H16_auc"] == 1.0 and r["H17_auc"] == 0.9912
        a = rep["C_arms"]["H17_long_vs_three_sources"]
        assert a["pos_n"] == 81 and a["neg_n"] == 284
        assert a["pos_groups"] == 47 and a["neg_groups"] == 284

    def test_length_confound_is_gone(self, rep):
        """同题材同长度后长度基线塌到 ~0.5（此前 v2ex 负类 0.69–0.73）→ 长度不再是解释。"""
        for k in ("H14_long_vs_gmw_cleaned", "H14b_long_vs_gmw_layout",
                  "H15_long_vs_wiki_plus_gmw", "H16_long_vs_notice",
                  "H17_long_vs_three_sources"):
            a = rep["C_arms"][k]
            assert a["length_only_auc_seed0"] <= 0.56, k
            assert a["auc_gap_vs_length"] > 0.40, k
            assert a["length_rule_best"]["f1"] < a["mean_oof_auc"], k

    def test_three_seeds_agree(self, rep):
        for k, lo in (("H14b_long_vs_gmw_layout", 0.998), ("H15_long_vs_wiki_plus_gmw", 0.98),
                      ("H16_long_vs_notice", 1.0), ("H17_long_vs_three_sources", 0.99)):
            aucs = [r["oof_auc"] for r in rep["C_arms"][k]["runs"]]
            assert len(aucs) == 3 and min(aucs) >= lo, (k, aucs)

    def test_neg_counts_per_arm(self, rep):
        c = rep["C_arms"]
        assert c["H14b_long_vs_gmw_layout"]["neg_n"] == 123
        assert c["H15_long_vs_wiki_plus_gmw"]["neg_n"] == 162 == 39 + 123
        assert c["H16_long_vs_notice"]["neg_n"] == 122
        assert c["H17_long_vs_three_sources"]["neg_n"] == 284 == 39 + 123 + 122


class TestPerSourceBreakdown:
    def test_every_negative_source_scores_low(self, rep):
        s = rep["F_source_breakdown"]["H17_three_sources"]
        assert s["pos_long"]["mean"] == 0.7327
        assert s["gmw_film"]["mean"] == 0.1643
        assert s["notice_gov"]["mean"] == 0.0417
        assert s["wiki_film"]["mean"] == 0.2525
        assert s["pos_long"]["share_ge_0.5"] == 0.9012
        assert s["gmw_film"]["share_ge_0.5"] == 0.0081
        assert s["notice_gov"]["share_ge_0.5"] == 0.0

    def test_wiki_is_the_hardest_negative_source(self, rep):
        """三来源里维基最难分（7.7% 被判成口语）——与 §1.39「百科体最像书写」一致，不是「来源单一」问题。"""
        s = rep["F_source_breakdown"]["H17_three_sources"]
        assert s["wiki_film"]["share_ge_0.5"] == 0.0769
        assert s["wiki_film"]["mean"] == max(s[k]["mean"] for k in ("gmw_film", "notice_gov", "wiki_film"))
        assert s["wiki_film"]["max"] == 0.6958


class TestFeatureAndClaim:
    def test_neg_top_is_film_criticism_register_lexicon(self, rep):
        f = rep["D_feature_diagnostic"]["H14b_long_vs_gmw_layout"]
        neg = [x["g"] for x in f["neg_top"]]
        pos = [x["g"] for x in f["pos_top"]]
        assert "影片" in neg and "观众" in neg and "叙事" in neg, neg
        assert "呈现" in neg and "情感" in neg, neg
        assert "时候" in pos and "什么" in pos, pos
        assert f["n_movie_topic_tokens_in_pos_top"] == 0

    def test_cannot_claim_register_yet(self, rep):
        assert "claim_eligible" not in rep and "verdict" not in rep
        blob = json.dumps(rep["caveats"], ensure_ascii=False)
        assert "不能宣称学到语域" in blob or "不得宣称学到语域" in blob or "不能宣称" in blob
        assert "多来源" in blob
        assert "同体裁内" in blob, "真正的语域证明需要同体裁内的口语 vs 书面对照"
        assert "不落盘" in blob

    def test_script_records_same_caveat(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert "多来源" in src and "同体裁内" in src and "不落盘" in src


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
