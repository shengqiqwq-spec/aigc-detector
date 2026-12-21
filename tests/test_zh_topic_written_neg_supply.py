# -*- coding: utf-8 -*-
"""「题材匹配长书面负类」扩源（Top250 影片宇宙）的守卫（scripts/zh_topic_written_neg_supply.py → docs/zh_topic_written_neg_supply.json）

回检#32 / §1.38。守这些事：

1. 供给达标：同一批 Top250 影片的维基条目 **39 条 ≥ 30**（§7 的样本量闸门对负类解除），
   正类同片长评 81 条、47 部片 —— 不再有「n<30 只能观察」这个借口，但也不许把 n≥30
   说成「头学到了语域」。
2. 控制组：H1 必须逐位复现 §1.35（0.9916 / 0.9986 / 143）；H4c 与 §1.37 不可比
   （正类换了取样口径：Top250 每片最新 2 条、中位 2046 字 vs best 页 113 条、中位 1313 字）。
3. 特征表仍露**来源排版痕迹**（维基 `》的资料` / `（英` / `文）`）→ AUC≈0.997 不能说成「学到了语域」。
4. 只读：不落盘语料（报告里没有正文）、脚本唯一写操作是自己的 JSON、无 npz/joblib/pickle、
   `--help` 不联网不采集。
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REP = os.path.join(ROOT, "docs", "zh_topic_written_neg_supply.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_topic_written_neg_supply.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(REP), reason="zh_topic_written_neg_supply.json 未生成（需联网采集）")


@pytest.fixture(scope="module")
def rep():
    return json.load(open(REP, encoding="utf-8"))


class TestSupplyReachesGate:
    def test_universe_is_top250_two_pages(self, rep):
        u = rep["universe"]
        assert u["pages"] == 2 and u["top250_ids"] == 50
        assert len(u["film_ids"]) == 50 and len(set(u["film_ids"])) == 50

    def test_wiki_negatives_now_clear_30(self, rep):
        w = rep["A_supply"]["wiki"]
        assert w["accepted"] == 39 and w["matched_films"] == 39
        assert w["accepted"] >= 30, "本轮的目的就是把这个负类补到 ≥30"
        assert rep["readout"]["wiki_neg_n"] == 39
        assert rep["readout"]["neg_n_ge_30"] is True
        assert w["criteria"]["len_min"] == 500 and w["criteria"]["len_max"] == 20000
        assert w["tried"] == w["subjects"] == 47

    def test_long_positives_from_same_film_universe(self, rep):
        d = rep["A_supply"]["douban_long"]
        assert d["films_tried"] == 50 and d["detail_requests"] == 100
        assert d["detail_err"] == 0 and d["list_err"] == 0
        assert d["accepted"] == 81 and d["films_with_rows"] == 47
        assert 60 <= d["accepted"] <= 110, "豆瓣影评源会滚动（§1.37 D）→ 只按容差守"
        assert d["rejected"] == {"too_long": 18, "too_few_cjk": 1}
        assert d["len"]["min"] >= 200 and d["len"]["max"] <= 5000
        assert d["len"]["median"] == 2046

    def test_shared_films_align_both_sides(self, rep):
        s = rep["A_supply"]["shared_films"]
        assert s == 39, "39 条维基条目全部落在有长评的那批片里（同片同组键）"
        arm = rep["C_same_film_arm"]
        assert arm["neg_n"] == 39 and arm["pos_n"] == 67

    def test_review_ids_are_frozen_metadata(self, rep):
        """不落盘语料，但把 review id 冻结进报告 → 下次可以按 id 复现（§1.37 D 的要求）。"""
        ids = rep["A_supply"]["douban_long"]["review_ids"]
        assert len(ids) == rep["A_supply"]["douban_long"]["accepted"]
        assert len(set(ids)) == len(ids)
        assert all(re.fullmatch(r"\d+", i) for i in ids[:20])


class TestControls:
    def test_h1_bit_exact(self, rep):
        a = rep["C_arms"]["H1_control_short_vs_written"]
        assert a["mean_oof_auc"] == 0.9916 and a["length_only_auc_seed0"] == 9986 / 10000
        assert a["length_rule_best"]["cutoff_len"] == 143
        assert rep["readout"]["H1_reproduced"] is True

    def test_h4c_not_comparable_to_1_37(self, rep):
        """正类换了口径（Top250 每片最新 2 条、中位 2046 字）→ H4c 不是 §1.37 的 0.8842。"""
        a = rep["C_arms"]["H4c_control_long_vs_topic_neg_cleaned"]
        assert a["neg_n"] == 105 and a["pos_n"] == 81
        assert abs(a["mean_oof_auc"] - 0.8842) > 0.05
        assert any("正类换了取样口径" in c for c in rep["caveats"])


class TestHeadArms:
    def test_arms_present_with_cleaned_numbers(self, rep):
        arms = rep["C_arms"]
        for k in ("H9c_long_vs_wiki_all_cleaned", "H10_aligned_groups_cleaned"):
            assert k in arms, k
            a = arms[k]
            assert 0.99 <= a["mean_oof_auc"] <= 1.0, k
            assert a["neg_n"] == 39, k
        assert rep["readout"]["H9c_auc"] == arms["H9c_long_vs_wiki_all_cleaned"]["mean_oof_auc"]

    def test_auc_beats_length_baseline(self, rep):
        a = rep["C_arms"]["H9c_long_vs_wiki_all_cleaned"]
        assert a["mean_oof_auc"] > a["length_only_auc_seed0"] + 0.15
        assert 0.6 <= a["length_only_auc_seed0"] <= 0.85, "维基中位 3469 字 vs 长评 2046 字 → 长度有 ~0.73"
        assert a["length_rule_best"]["cutoff_len"] == 4503
        assert a["length_rule_best"]["f1"] < a["mean_oof_auc"]

    def test_still_source_typography_not_register(self, rep):
        """n≥30 解除了样本量闸门，**不**解除「来源排版痕迹」这条。"""
        f = rep["D_feature_diagnostic"]["H9c_long_vs_wiki_cleaned"]
        neg = [x["g"] for x in f["neg_top"]]
        assert any("的资料" in g or "（英" in g or "文）" in g for g in neg), neg
        pos = [x["g"] for x in f["pos_top"]]
        assert any(g in ("我们", "什么", "，我", "时候", "这个") for g in pos), pos
        assert any("来源排版痕迹" in c for c in rep["caveats"])


class TestReadOnly:
    def test_report_is_read_only_probe(self, rep):
        assert rep["read_only"] is True
        assert rep["collected_corpus"] is False
        assert "claim_eligible" not in rep and "verdict" not in rep

    def test_report_has_no_text_samples(self, rep):
        blob = json.dumps(rep, ensure_ascii=False)
        assert '"text"' not in blob
        assert "samples" not in rep

    def test_entities_stay_cleaned(self, rep):
        assert rep["E_cleanup"]["entity_share_after_clean"] == {"long": 0.0, "wiki": 0.0}

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(args.out, "w"' in src
        assert "np.savez" not in src and "joblib" not in src and "pickle" not in src
        assert "argparse" in src and "collected_corpus" in src
        # 只读：数据路径只作 V9/STAGE 常量读取，不出现写入调用
        assert "V9 = L.V9" in src and "STAGE = L.STAGE" in src

    def test_help_exits_without_network(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120, env=env)
        assert r.returncode == 0, r.stderr[-400:]
        assert "usage" in r.stdout.lower()
