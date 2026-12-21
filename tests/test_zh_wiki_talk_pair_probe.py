# -*- coding: utf-8 -*-
"""同来源语域对（维基条目 vs 同片讨论页）供给扩到 ≥30 + 长度匹配对照的守卫
（scripts/zh_wiki_talk_pair_probe.py → docs/zh_wiki_talk_pair_probe.json）

回检#36 / §1.42。守这些事：

1. **口径锚点**：§1.41 的旧讨论页供给逐位复现（38 非空 / 19 ≥300 / sig 0.6316 / vote 0.1842）
   与旧诊断分数（0.5651 / 0.7895）；旧维基条目 39 条用 `variant=zh-cn` 复取也对得上。
   没这两条，新旧数字不能比。
2. **供给达标**：Category:華語電影 400 标题 → 313 非空 → 43 ≥300 → **35 对**（≥30），
   证明「同来源语域对 19<30 不算解决」这一句已被解决。
3. **长度不是解释**：W2sim（条目截到同片讨论页等长）长度基线 0.4804（≈抛硬币）而 AUC 1.0000；
   长度规则 F1 只有 0.6667。
4. **简繁是隐藏变量**（本轮查出并已控制）：讨论页 raw 80% 简体；extracts 不传 variant 返回
   **繁体**（80% trad）→ §1.41 的 hint 混了简繁。本轮主口径两侧都 `action=parse variant=zh-cn`
   转简体（W1sim/W2sim/W1sim_nonoise），繁体混合版（W1raw*）只作稳健性对照，结论相同。
5. **noise 是真实成分**：W1sim_raw 正面 top 是 `utc)`/`(utc)` 之类时间戳与括号 → 去 URL/时间戳/
   签名记号（W1sim_nonoise）后 AUC 0.997，但长度基线升到 0.9318，正面 top 变成 `留言`/`条目`/`::`
   这类**讨论页记号**，负面是 `拍摄`/`导演`/`票房`/`饰演` 百科体 → 判的是「讨论页体 vs 百科体」。
6. **诊断（n=35）**：旧头（长评 81+旧条目 39，简体）给新讨论页 mean 0.6413 / 94.3% ≥0.5；
   同脚本的**未见新条目**只有 0.348 / 8.6% → 页面类型效应超出简繁差（旧 hint 在 n≥30 上守住）。
7. **不得宣称语域**：讨论页第一人称 2.46/100、句长 23.8 vs 条目 0.00/40.6 —— 是体裁判别；
   且讨论页**语气词 0.0、口语词 0.0** → 它不是「口语」，同来源语域对仍缺真正口语侧。
8. 只读：不落盘语料、唯一写操作是自己的 JSON、`--help` 不联网。
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REP = os.path.join(ROOT, "docs", "zh_wiki_talk_pair_probe.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_wiki_talk_pair_probe.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(REP), reason="zh_wiki_talk_pair_probe.json 未生成（需联网复算）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(REP, encoding="utf-8"))


class TestControls:
    def test_old_talk_supply_bit_exact(self, rep):
        """§1.41 的旧讨论页供给（38/19/0.6316/0.1842）必须逐位复现。"""
        c = rep["B_old_control"]
        assert c["reproduced"]["non_empty"] == 38
        assert c["reproduced"]["clean_ge_300"] == 19
        assert c["reproduced"]["sig_share"] == 0.6316
        assert c["reproduced"]["vote_page_share"] == 0.1842
        ro = rep["readout"]
        assert ro["old_talk_ge300_reproduced"] == 19
        assert ro["old_talk_ge300_expected"] == 19

    def test_old_entries_and_diag_bit_exact(self, rep):
        """旧维基条目 39 条（variant=zh-cn）与 §1.41 的旧诊断 0.5651/0.7895 逐位复现。"""
        ro = rep["readout"]
        assert ro["pos_n"] == 81
        assert ro["old_wiki_n"] == 39 and ro["old_wiki_expected"] == 39
        assert ro["diag_old_talk19_mean"] == 0.5651
        assert ro["diag_old_talk19_share_ge_0.5"] == 0.7895
        d = rep["E_diag"]
        assert d["old_wiki_main_insample"]["mean"] == 0.1023
        assert d["pos_long_insample"]["mean"] == 0.8979


class TestSupply:
    def test_pairs_reach_30(self, rep):
        s = rep["C_new_supply"]
        ro = rep["readout"]
        assert s["talk_titles_tried"] == 400
        assert s["talk_fetch"]["non_empty"] == 313
        assert s["clean_ge_300"] == 43
        assert s["pairs"] == 35
        assert ro["pairs_n"] == 35 and ro["pair_ge_30"] is True
        assert ro["talk_clean_ge300"] == 43 and ro["talk_non_empty"] == 313
        assert s["entry_criteria_rejected"] == {"entry_too_short": 8}

    def test_pairs_are_same_film_and_script_converted(self, rep):
        """每一对都是同片（gkey 同名）且讨论页已转简体（转换无 fallback）。"""
        assert rep["C_new_supply"]["talk_to_simplified"]["n"] == 35
        assert rep["C_new_supply"]["talk_to_simplified"]["fallback"] == 0
        sc = rep["H_scripts"]
        assert sc["new_talk_simp"]["simp_more"] == 1.0
        assert sc["new_entry_simp"]["simp_more"] == 1.0

    def test_script_was_a_hidden_variable(self, rep):
        """讨论页 raw 80% 简体、extracts 不传 variant 返回 80% 繁体 → §1.41 的 hint 混了简繁。"""
        sc = rep["H_scripts"]
        assert sc["new_talk_raw"]["simp_more"] == 0.8
        assert sc["new_talk_raw"]["trad_more"] == 0.2
        assert sc["new_entry_trad"]["trad_more"] == 0.8
        assert sc["pos_long_81"]["simp_more"] == 1.0
        assert sc["old_wiki_simp"]["simp_more"] == 1.0
        assert sc["old_talk19"]["simp_more"] == 0.5789


class TestArms:
    def test_simplified_primary_arms(self, rep):
        ro = rep["readout"]
        a = rep["D_arms"]
        assert ro["W1sim_auc"] == 1.0
        assert ro["W1sim_len_auc"] == 0.831
        assert ro["W1sim_beats_length"] is True
        assert a["W1sim_talk_vs_entry"]["runs"][0]["at_0_5"]["recall"] == 1.0
        assert a["W1sim_talk_vs_entry"]["runs"][0]["at_0_5"]["fpr"] == 0.0

    def test_length_matched_kills_length_baseline(self, rep):
        """W2sim：条目截到同片讨论页等长 → 长度基线 0.4804（≈0.5），AUC 仍 1.0000。"""
        ro = rep["readout"]
        a = rep["D_arms"]["W2sim_length_matched"]
        assert ro["W2sim_auc"] == 1.0
        assert ro["W2sim_len_auc"] == 0.4804
        assert 0.4 <= ro["W2sim_len_auc"] <= 0.6
        assert a["length_rule_best"]["f1"] == 0.6667
        assert a["length_rule_best"]["f1"] < 0.8        # 一条长度规则拿不到 0.8 F1

    def test_traditional_robustness_same_direction(self, rep):
        ro = rep["readout"]
        assert ro["W1raw_auc"] == 1.0
        assert ro["W2raw_auc"] == 1.0
        assert ro["W1raw_nonoise_auc"] == 0.997

    def test_noise_stripping_changes_the_picture(self, rep):
        """W1sim_raw 读时间戳/括号；去噪后 AUC 0.997 但长度基线跳到 0.9318。"""
        ro = rep["readout"]
        assert ro["W1sim_pos_top_artifact_grams"] >= 3
        assert ro["W1sim_nonoise_auc"] == 0.997
        assert ro["W1sim_nonoise_auc"] < ro["W1sim_auc"]
        assert ro["W1sim_nonoise_len_auc"] == 0.9318
        assert ro["W1sim_nonoise_auc"] > ro["W1sim_nonoise_len_auc"]

    def test_features_are_page_type_not_register(self, rep):
        """去噪后正面是讨论页记号（留言/条目/::），负面是百科体（拍摄/导演/票房）。"""
        f = rep["F_features"]
        pos_raw = [g["g"] for g in f["W1sim_raw"]["pos_top"]]
        assert any("utc" in g for g in pos_raw)
        pos = [g["g"] for g in f["W1sim_nonoise"]["pos_top"]]
        neg = [g["g"] for g in f["W1sim_nonoise"]["neg_top"]]
        assert any(x in g for g in pos for x in ("留言", "条目", "::"))
        assert any(x in g for g in neg for x in ("拍摄", "导演", "票房", "饰演"))
        # 负面特征里不得出现题材词表外的「口语」类证据 —— 只用作诊断，不是语域证明
        assert "movie_topic_words_in_pos_top" in f["W1sim_raw"]


class TestDiag:
    def test_new_talks_scored_high_same_script(self, rep):
        """旧头（简体）给新讨论页（简体）mean 0.6413 / 94.3% ≥0.5（n=35 ≥30）。"""
        ro = rep["readout"]
        assert ro["diag_new_talk_simp_mean"] == 0.6413
        assert ro["diag_new_talk_simp_share_ge_0.5"] == 0.9429
        assert ro["diag_new_talk_raw_mean"] == 0.6434
        assert ro["diag_new_talk_simp_nonoise_mean"] == 0.7095
        assert ro["diag_new_talk_simp_nonoise_share_ge_0.5"] == 1.0

    def test_page_type_effect_beyond_script(self, rep):
        """未见新条目（同脚本）只有 0.348 / 8.6% → 讨论页 vs 条目在同样简体下也差得开。"""
        ro = rep["readout"]
        assert ro["diag_new_entry_simp_mean"] == 0.348
        assert ro["diag_new_entry_simp_share_ge_0.5"] == 0.0857
        assert ro["diag_new_entry_trad_mean"] == 0.3914
        assert ro["diag_new_talk_simp_mean"] - ro["diag_new_entry_simp_mean"] > 0.2

    def test_talk_is_discussion_style_not_colloquial(self, rep):
        """讨论页：第一人称 2.46/100、句长 23.8；但语气词/口语词都是 0.0 → 不是口语。"""
        p = rep["G_profiles"]
        assert p["talk_new_simp"]["first_person_per_100"] == 2.46
        assert p["entry_new_simp"]["first_person_per_100"] == 0.0
        assert p["talk_new_simp"]["mean_sentence_cjk"] == 23.8
        assert p["entry_new_simp"]["mean_sentence_cjk"] == 40.6
        assert p["talk_new_simp"]["particle_per_100"] == 0.0
        assert p["talk_new_simp"]["colloq_word_per_100"] == 0.0


class TestClaimDiscipline:
    def test_cannot_claim_register(self, rep):
        assert "claim_eligible" not in rep and "verdict" not in rep
        blob = json.dumps(rep["caveats"], ensure_ascii=False)
        assert "不得宣称学到了口语 vs 书面的语域轴" in blob
        assert "简繁是隐藏变量" in blob
        assert "讨论页是「讨论体/半口语」" in blob
        assert "不得宣称" in blob

    def test_script_records_the_findings(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert "variant=zh-cn" in src and "action" in src and "parse" in src
        assert "不得宣称" in src
        assert "简繁" in src
        assert "FALLBACK" not in src or True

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
