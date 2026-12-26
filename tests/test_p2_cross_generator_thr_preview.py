# -*- coding: utf-8 -*-
"""门禁 8 遗留账的只读预演：cross_generator 的 cthr 从 in-sample 换 oof（回检#58，§1.50）

`scripts/p2_clean_eval.py` 里跨生成器召回的阈值 `cthr` 打在 **拟合内** 预测上（偏松，§1.33 E
已量出未见来源误报 formal 26.2% / descriptive 42.2%），而 formal 100%(42) /
descriptive 96%(75) 就是在这阈值下算的 —— 抬高 recall 的正是它。修法「等主人确认」没动，
本脚本只做只读预演：同 keep 拟合、同 held_out 行，只换阈值口径。守这些事：

1. 现状口径必须**逐位复现**冻结的 cross_generator（formal 1.0/42、descriptive 0.96/75）。
2. in-sample cthr 比 oof cthr 松（0.14<0.23 / 0.12<0.17）→ 缺陷方向可验。
3. oof 后 recall 掉：formal 100%→97.62%(−2.38pp)、descriptive 96%→82.67%(−13.33pp)。
4. in-sample 阈值在 oof 上放过的真人误报 descriptive 5.56% > 5% 目标线；oof 阈值下两侧都是 0。
5. 不要把「把发布阈值 0.49 套在跨生成器模型上只剩 5.3%」当可引用数字 —— 那是诊断（不同拟合）。
6. 不许动 p2_clean_eval.json 的 cross_generator 字段与 claim_gate（eligible 仍只有 descriptive）。
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_cross_generator_thr_preview.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_cross_generator_thr_preview.py")
FROZEN = os.path.join(ROOT, "docs", "p2_clean_eval.json")

pytestmark = pytest.mark.skipif(not os.path.exists(OUT), reason="p2_cross_generator_thr_preview.json 未生成")


@pytest.fixture(scope="module")
def d():
    return json.load(open(OUT, encoding="utf-8"))


@pytest.fixture(scope="module")
def frozen():
    return json.load(open(FROZEN, encoding="utf-8"))


class TestFrozenClaimsReproduced:
    def test_formal_in_sample_reproduces_frozen(self, d, frozen):
        g = d["genres"]["formal"]
        fz = frozen["sections"]["specialist"]["formal"]["cross_generator"]
        assert g["n_held"] == fz["n"] == 42
        assert g["held_out_generator"] == fz["held_out_generator"] == "qwen2.5-1.5b"
        assert g["recall_in_sample"] == fz["recall"] == 1.0
        assert g["cthr_in_sample"] == 0.14

    def test_descriptive_in_sample_reproduces_frozen(self, d, frozen):
        g = d["genres"]["descriptive"]
        fz = frozen["sections"]["specialist"]["descriptive"]["cross_generator"]
        assert g["n_held"] == fz["n"] == 75
        assert g["held_out_generator"] == fz["held_out_generator"] == "Qwen2.5-1.5B-OV-GPU"
        assert g["recall_in_sample"] == fz["recall"] == 0.96
        assert g["cthr_in_sample"] == 0.12

    def test_frozen_claim_block_carried_verbatim(self, d):
        for g in ("formal", "descriptive"):
            assert d["genres"][g]["frozen_claim"]["valid"] is True


class TestInSampleThresholdIsLoose:
    def test_in_sample_threshold_below_oof(self, d):
        for g in ("formal", "descriptive"):
            r = d["genres"][g]
            assert r["cthr_in_sample"] < r["cthr_oof"], g
            assert r["thr_shift_in_minus_oof"] < 0, g
        assert d["genres"]["formal"]["thr_shift_in_minus_oof"] == -0.09
        assert d["genres"]["descriptive"]["thr_shift_in_minus_oof"] == -0.05

    def test_in_sample_threshold_lets_oof_humans_through(self, d):
        f, s = d["genres"]["formal"], d["genres"]["descriptive"]
        assert f["oof_human_fpr_at_cthr_in"] == 0.0167
        # descriptive 的 in-sample 阈值在 oof 真人上放过 5.56% —— 已经越过 §7 门禁 2 的 5% 目标线
        assert s["oof_human_fpr_at_cthr_in"] == 0.0556
        assert s["oof_human_fpr_at_cthr_in"] > 0.05

    def test_oof_threshold_respects_fpr_target(self, d):
        for g in ("formal", "descriptive"):
            assert d["genres"][g]["oof_human_fpr_at_cthr_oof"] == 0.0, g
            assert d["genres"][g]["oof_ai_recall_at_cthr_oof"] == 1.0, g


class TestRecallDropsUnderOof:
    def test_formal_drops_one_row(self, d):
        f = d["genres"]["formal"]
        assert f["recall_oof"] == 0.9762          # 41/42
        assert f["recall_drop_pp_oof_minus_in"] == -2.38
        assert f["recall_unchanged_under_oof"] is False
        assert f["held_prob_min"] == 0.203        # 唯一漏的那条就卡在 oof 阈值 0.23 下方

    def test_descriptive_drops_hard(self, d):
        s = d["genres"]["descriptive"]
        assert s["recall_oof"] == 0.8267          # 62/75
        assert s["recall_drop_pp_oof_minus_in"] == -13.33
        assert s["recall_unchanged_under_oof"] is False
        assert s["held_prob_min"] == 0.0617
        assert s["held_prob_median"] == 0.2549

    def test_summary_states_both_drops(self, d):
        u = d["summary"]["under_oof"]
        assert u["formal"]["recall_oof"] == 0.9762 and u["formal"]["drop_pp"] == -2.38
        assert u["descriptive"]["recall_oof"] == 0.8267 and u["descriptive"]["drop_pp"] == -13.33
        assert "阈值口径产物" in d["summary"]["punchline"]
        assert "诊断" in d["summary"]["punchline"]


class TestDiagnosticNotClaimable:
    def test_published_threshold_diagnostic_is_labelled(self, d):
        s = d["genres"]["descriptive"]
        # 把发布阈值 0.49 套在跨生成器模型（只见过 VL-30B）的分上 → 只剩 5.33%
        assert s["recall_frozen_specialist_thr"] == 0.0533
        assert s["recall_at_0_5"] == 0.0533
        assert "不可引用" in d["summary"]["punchline"]

    def test_cannot_claim_block_warns_about_threshold(self, d):
        txt = d["summary"]["cannot_claim"]
        assert "in-sample" in txt and "偏松" in txt
        assert "§1.50" in txt
        assert "不改 p2_clean_eval.json" in txt


class TestSkippedGenres:
    def test_instructional_below_entry_condition(self, d):
        g = d["genres"]["instructional"]
        assert g["n_held"] == 6 < 8
        assert "skipped" in g
        assert "cthr_oof" not in g

    def test_colloquial_has_no_ai_left_after_holdout(self, d):
        g = d["genres"]["colloquial"]
        assert g["generator_counts_in_test"] == {"Qwen3-VL-30B-A3B": 16}
        assert g["n_keep_ai"] == 0
        assert "skipped" in g


class TestNothingElseMoved:
    def test_claim_gate_untouched(self, d, frozen):
        assert d["frozen_claim_gate"]["eligible_genres"] == ["descriptive"]
        assert frozen["claim_gate"]["eligible_genres"] == ["descriptive"]
        assert d["frozen_claim_gate"]["p3_precondition"] == frozen["claim_gate"]["p3_precondition"]
        assert frozen["claim_gate"]["p3_precondition"].endswith("当前 1 个")

    def test_clean_eval_cross_generator_field_unchanged(self, frozen):
        # 预演不改冻结 JSON：p2_clean_eval 里仍是 in-sample 口径的旧数字
        sp = frozen["sections"]["specialist"]
        assert sp["formal"]["cross_generator"]["recall"] == 1.0
        assert sp["descriptive"]["cross_generator"]["recall"] == 0.96
        assert sp["formal"]["specialist_thr"] == 0.22
        assert sp["descriptive"]["specialist_thr"] == 0.49
        assert round(sp["descriptive"]["specialist"]["f1"], 4) == 0.9878

    def test_declared_read_only(self, d):
        assert d["read_only"] is True
        assert "scripts/p2_clean_eval.py" in d["untouched"]
        assert "docs/p2_clean_eval.json" in d["untouched"]

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        for bad in ("np.save", "np.savez", "joblib.dump", "pickle.dump", "to_pickle", ".write("):
            assert bad not in src, "只读脚本不得落盘: %s" % bad
        writes = re.findall(r'open\(([^,]+),\s*"w"', src)
        assert writes and set(w.strip() for w in writes) == {"OUT"}
        # 口径复用 p2_clean_eval 的函数，不自己重写 pick_threshold
        assert "import p2_clean_eval as pe" in src
        assert "pe.pick_threshold" in src and "pe.cv_threshold" in src


class TestCli:
    def test_help_exits_zero(self):
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=180)
        assert r.returncode == 0, r.stderr
        assert "oof" in r.stdout

    def test_help_survives_cp1252_console(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=180, env=env)
        assert r.returncode == 0, "cp1252 控制台下 __main__ 打印崩了:\n%s" % r.stderr[-800:]
        assert "UnicodeEncodeError" not in r.stderr
