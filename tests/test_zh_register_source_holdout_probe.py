# -*- coding: utf-8 -*-
"""口语/书面轴「留出来源」迁移矩阵 + 维基讨论页供给探测的守卫
（scripts/zh_register_source_holdout_probe.py → docs/zh_register_source_holdout_probe.json）

回检#35 / §1.41。守这些事：

1. **口径没漂**：H12b 0.9878 / H14b 0.9990 / H16 1.0000 三个对照逐位复现；另补两个 2 来源
   同来源内 OOF（H15b 0.9954 / H15c 0.9991）。
2. **迁移真的跑了 9 对**（6 个 1→1 + 3 个 2→1），每对 81 正 vs 一个**未见来源**，
   负类行数与冻结口径一致（wiki 39 / gmw 123 / notice 122）。
3. **结论是「边界相对」**：迁移 AUC 0.7747–0.9812（最低两对 <0.80），未见来源被当成口语的
   比例最高 **100%**（notice→wiki）、wiki→gmw 97.6% —— 同来源内 OOF 的 0.99+ 不能当
   「书面=一类」的证据；`transfer_collapsed=True`、`worst_pair=fit_wiki__test_gmw`。
4. **例外是公文**：gmw→notice 0.9812/5.7%、wiki+gmw→notice 0.9803/0% → 拟合里见过
   报刊/百科后公文仍低分；但**反方向（任何缺 wiki 的拟合 → wiki）全塌**（74–100%）。
5. **不是长度**：9 对长度基线 AUC 0.509–0.689，全部低于迁移 AUC（`unseen_beats_length_all_pairs`）。
6. **同来源语域对（维基讨论页）供给不足**：39 片试 39 个 Talk 页 → 38 非空、剥模板后
   ≥300 字仅 **19**（<30）→ `n_ok_for_claim=False`、只记观察；讨论页混 DYK/GA 投票 18.4%、
   63.2% 带签名时间戳。
7. **讨论页打分只当线索**：用「正 vs 维基条目」拟合的头给同来源讨论页打分 mean 0.565 /
   78.9% ≥0.5（n=19），条目侧 OOF 只有 5.1%（H12b at_0.5 fpr）→ 线索是头读页面体裁而非来源，
   但 n<30 + 长度差（讨论页干净中位 330 vs 条目 3469）→ 不得宣称。
8. 只读：不落盘语料、唯一写操作是自己的 JSON、`--help` 不联网。
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REP = os.path.join(ROOT, "docs", "zh_register_source_holdout_probe.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_register_source_holdout_probe.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(REP), reason="zh_register_source_holdout_probe.json 未生成（需联网复算）")

PAIR_KEYS_1 = ["fit_wiki__test_gmw", "fit_wiki__test_notice",
               "fit_gmw__test_wiki", "fit_gmw__test_notice",
               "fit_notice__test_wiki", "fit_notice__test_gmw"]
PAIR_KEYS_2 = ["fit_gmw_notice__test_wiki", "fit_wiki_notice__test_gmw",
               "fit_wiki_gmw__test_notice"]


@pytest.fixture(scope="module")
def rep():
    return json.load(open(REP, encoding="utf-8"))


class TestControls:
    def test_three_controls_bit_exact(self, rep):
        ro = rep["readout"]
        assert ro["controls"]["H12b_control_long_vs_wiki_layout"] == 0.9878
        assert ro["controls"]["H14b_control_long_vs_gmw_layout"] == 0.999
        assert ro["controls"]["H16_control_long_vs_notice"] == 1.0
        assert ro["H12b_reproduced"] is True
        assert ro["H14b_reproduced"] is True
        assert ro["H16_reproduced"] is True

    def test_two_extra_seen_arms(self, rep):
        """2 来源拟合的「同来源内」参照（见得到负类来源时 OOF 仍 0.995+）。"""
        ro = rep["readout"]
        assert ro["controls"]["H15b_seen_wiki_plus_notice"] == 0.9954
        assert ro["controls"]["H15c_seen_gmw_plus_notice"] == 0.9991

    def test_data_reproduced(self, rep):
        """正类按冻结 review_ids 复取 81 条、维基 39、通知 122 —— 与 §1.40 同一批。"""
        a = rep["A_data"]
        assert a["douban_long"]["ids"] == 81 and a["douban_long"]["accepted"] == 81
        assert a["douban_long"]["detail_err"] == 0
        assert a["wiki"]["accepted"] == 39
        assert a["notice_kept_len_ge_800"] == 122
        assert rep["readout"]["pos_n"] == 81
        assert rep["readout"]["neg_n"] == {"wiki": 39, "gmw": 123, "notice": 122}


class TestTransferMatrix:
    def test_nine_pairs_all_present(self, rep):
        assert rep["readout"]["n_transfer_pairs"] == 9
        for k in PAIR_KEYS_1 + PAIR_KEYS_2:
            assert k in rep["C_transfer"], k
            v = rep["C_transfer"][k]
            assert v["pos_n"] == 81
            assert len(v["runs"]) == 3
        assert rep["transfer_error"] is None

    def test_pairs_use_one_or_two_sources_only(self, rep):
        """1→1 对只见过 1 个负类来源；2→1 对只见过 2 个 → 测的第三来源从未进过拟合。"""
        assert len(rep["C_transfer"]["fit_wiki__test_gmw"]["fit_neg_sources"]) == 1
        assert rep["C_transfer"]["fit_wiki__test_gmw"]["test_neg_sources"] == ["gmw_film"]
        assert len(rep["C_transfer"]["fit_gmw_notice__test_wiki"]["fit_neg_sources"]) == 2
        assert rep["C_transfer"]["fit_gmw_notice__test_wiki"]["test_neg_sources"] == ["wiki_film"]

    def test_transfer_collapses(self, rep):
        """核心结果：迁移后 AUC 0.7747–0.9812，最低两对 <0.80（同来源内是 0.99+）。"""
        ro = rep["readout"]
        assert ro["transfer_collapsed"] is True
        assert ro["transfer_auc_min"] == 0.7747
        assert ro["transfer_auc_max"] == 0.9812
        assert ro["worst_pair"] == "fit_wiki__test_gmw"
        assert rep["C_transfer"]["fit_wiki__test_gmw"]["transfer_auc_mean"] == 0.7747
        assert rep["C_transfer"]["fit_notice__test_wiki"]["transfer_auc_mean"] == 0.7826
        assert rep["C_transfer"]["fit_gmw__test_wiki"]["transfer_auc_mean"] == 0.7916
        # 至少 3 对跌到 <0.90（对照：同来源内 OOF 全部 0.9878–1.0）
        assert sum(1 for v in rep["C_transfer"].values() if v["transfer_auc_mean"] < 0.90) >= 3

    def test_unseen_written_source_gets_called_colloquial(self, rep):
        """未见来源被当成口语的比例：最高 100%（notice→wiki），wiki→gmw 97.6%。"""
        t = rep["C_transfer"]
        assert rep["readout"]["max_unseen_share_ge_0.5"] == 1.0
        assert t["fit_notice__test_wiki"]["test_neg"]["share_ge_0.5"] == 1.0
        assert t["fit_wiki__test_gmw"]["test_neg"]["share_ge_0.5"] == 0.9756
        assert t["fit_notice__test_gmw"]["test_neg"]["share_ge_0.5"] == 0.9919
        assert t["fit_wiki__test_notice"]["test_neg"]["share_ge_0.5"] == 0.9344
        # 拟合来源自身 in-sample 都是低分（头对见过的来源很自信地判「书面」）
        assert t["fit_wiki__test_gmw"]["fit_neg_insample"]["mean"] == 0.1023
        assert t["fit_notice__test_wiki"]["fit_neg_insample"]["mean"] == 0.0504

    def test_notice_is_the_remote_exception(self, rep):
        """公文（跨题材）在见过报刊/百科的拟合里仍低分；但任何缺 wiki 的拟合 → wiki 都塌。"""
        t = rep["C_transfer"]
        assert t["fit_gmw__test_notice"]["transfer_auc_mean"] == 0.9812
        assert t["fit_gmw__test_notice"]["test_neg"]["share_ge_0.5"] == 0.0574
        assert t["fit_wiki_gmw__test_notice"]["transfer_auc_mean"] == 0.9803
        assert t["fit_wiki_gmw__test_notice"]["test_neg"]["share_ge_0.5"] == 0.0
        # 反方向：wiki 作为未见来源时（两个 2 来源/1 来源拟合）都塌
        assert t["fit_gmw_notice__test_wiki"]["test_neg"]["share_ge_0.5"] == 0.7436
        assert t["fit_gmw_notice__test_wiki"]["transfer_auc_mean"] == 0.8426
        assert t["fit_wiki_notice__test_gmw"]["transfer_auc_mean"] == 0.8567
        assert t["fit_wiki_notice__test_gmw"]["test_neg"]["share_ge_0.5"] == 0.8618

    def test_not_a_length_artifact(self, rep):
        """9 对长度基线 0.509–0.689，全部低于迁移 AUC → AUC 不是「长度也能做到」。"""
        ro = rep["readout"]
        assert ro["unseen_beats_length_all_pairs"] is True
        for k, v in rep["C_transfer"].items():
            assert v["length_only_auc_seed0"] <= 0.69, k
            assert v["transfer_auc_mean"] > v["length_only_auc_seed0"], k
        assert rep["C_transfer"]["fit_wiki__test_gmw"]["length_only_auc_seed0"] == 0.5095
        assert rep["C_transfer"]["fit_gmw__test_wiki"]["length_only_auc_seed0"] == 0.6893


class TestTalkSupply:
    def test_talk_supply_below_30(self, rep):
        """同片维基讨论页：39 片 → 38 非空；剥模板后 ≥300 字仅 19（<30）→ 只记观察。"""
        d = rep["D_talk_supply"]
        assert d["titles"] == 39 and d["tried"] == 39
        assert d["non_empty"] == 38 and d["missing"] == 1 and d["http_err"] == 0
        assert d["clean_ge_300"] == 19 and d["clean_ge_500"] == 15 and d["clean_ge_1000"] == 12
        ro = rep["readout"]["talk"]
        assert ro["non_empty"] == 38 and ro["clean_ge_300"] == 19
        assert ro["ge_30_after_clean"] is False
        assert rep["E_talk_diagnostic"]["n_ok_for_claim"] is False

    def test_talk_pages_are_noisy(self, rep):
        """讨论页是半结构化：18.4% 是 DYK/GA 评选投票页、63.2% 带签名时间戳。"""
        d = rep["D_talk_supply"]
        assert d["vote_page_share"] == 0.1842
        assert d["sig_share"] == 0.6316
        assert d["len_clean"]["median"] == 330

    def test_talk_scored_high_but_only_a_hint(self, rep):
        """同来源（维基）讨论页 mean 0.565 / 78.9% ≥0.5；条目侧 OOF 只 5.1%（H12b fpr）。"""
        e = rep["E_talk_diagnostic"]
        assert e["talk_clean"]["n"] == 19
        assert e["talk_clean"]["mean"] == 0.5651
        assert e["talk_clean"]["share_ge_0.5"] == 0.7895
        assert e["wiki_main_insample"]["share_ge_0.5"] == 0.0
        assert rep["B_controls"]["H12b_control_long_vs_wiki_layout"]["runs"][0]["at_0_5"]["fpr"] == 0.0513
        assert rep["readout"]["talk"]["diagnostic_talk_share_ge_0.5"] == 0.7895

    def test_talk_markup_stripped_in_script(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert "def strip_talk_markup" in src
        assert "TALK_API" in src and "Talk:" in src
        assert "TALK_MIN_LEN" in src


class TestClaimDiscipline:
    def test_cannot_claim_register(self, rep):
        assert "claim_eligible" not in rep and "verdict" not in rep
        blob = json.dumps(rep["caveats"], ensure_ascii=False)
        assert "不得宣称学到语域" in blob
        assert "边界相对" in blob
        assert "正类只有单一来源" in blob
        assert "n_ok_for_claim=false" in blob or "不足 30 条" in blob

    def test_script_records_both_branches(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert "边界相对" in src and "不得宣称学到语域" in src
        assert "留出来源" in src and "不落盘" in src

    def test_does_not_change_anything(self, rep):
        assert "不改中文 A/B/C" in rep["does_not_change"]
        assert "不改 claim_gate" in rep["does_not_change"]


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
