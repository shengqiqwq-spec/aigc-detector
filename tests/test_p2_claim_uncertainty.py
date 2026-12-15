# -*- coding: utf-8 -*-
"""P2 descriptive 发布数字的不确定度（scripts/p2_claim_uncertainty.py → docs/p2_claim_uncertainty.json）

回检#14: 唯一一条已发布结论的置信区间此前从没量过。守五件事:
1. 点估计必须复现冻结值（recall 0.9878 / fpr 1.69% / F1 0.9878, n_ai 82 / n_human 59）。
2. Wilson 区间必须宽到能打脸「小数点后四位」——误报上界 > 5%（所以不能把 1.7% 当稳态）。
3. 门禁 1 的 +2 点余量在配对 bootstrap 下的把握要如实记下来（不许写成 1.0）。
4. 「误报 ≤5%」要统计上成立需要多少人类样本 —— 必然 > 当前 59 条。
5. 预检脚本只读：不写 genre_v8、不改别的 docs/*.json。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
UQ = os.path.join(ROOT, "docs", "p2_claim_uncertainty.json")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_claim_uncertainty.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(UQ), reason="p2_claim_uncertainty.json 未生成（需 genre_v8 + desc.npz）")


@pytest.fixture(scope="module")
def uq():
    return json.load(open(UQ, encoding="utf-8"))


class TestClaimUncertainty:
    def test_point_estimates_reproduce_frozen(self, uq):
        clean = json.load(open(CLEAN, encoding="utf-8"))
        ref = clean["sections"]["specialist"]["descriptive"]
        sp = uq["point"]["specialist"]
        assert uq["frozen_reproduced"] is True
        assert uq["test"]["n_ai"] == ref["n_ai"] == 82
        assert uq["test"]["n_human"] == ref["n_human"] == 59
        assert uq["test"]["tp"] == 81 and uq["test"]["fp"] == 1
        assert abs(sp["f1"] - ref["specialist"]["f1"]) <= 0.002
        assert abs(sp["fpr"] - ref["specialist"]["fpr"]) <= 0.005
        assert abs(sp["recall"] - ref["specialist"]["recall"]) <= 0.002
        assert uq["thr"] == ref["specialist_thr"]
        assert uq["general_thr_from_clean_eval"] == ref["general_thr"]

    def test_wilson_intervals_are_honestly_wide(self, uq):
        w = uq["wilson_95"]
        rec_lo, rec_hi = w["specialist_recall"]
        fpr_lo, fpr_hi = w["specialist_fpr"]
        assert rec_lo < 0.95 < rec_hi <= 1.0          # 81/82 的下界不能是 0.988
        assert fpr_lo <= 0.0169 <= fpr_hi
        assert fpr_hi > 0.05, "1/59 的 Wilson 上界必须超过 5% 目标线, 否则这份 JSON 在粉饰"
        assert fpr_hi - fpr_lo > 0.05                 # 区间比点估计宽一个量级
        # 通用对照的误报上界更宽（5/59）
        g_lo, g_hi = w["general_fpr"]
        assert g_hi > fpr_hi and g_lo > 0.0

    def test_bootstrap_delta_margin_is_not_certainty(self, uq):
        b = uq["bootstrap"]
        assert b["n_boot"] == 10000 and b["seed"] == 0
        assert b["p_delta_f1_gt_0"] > 0.99             # 方向几乎肯定
        assert 0.85 <= b["p_delta_f1_ge_0_02"] < 1.0   # 但 +2 点余量不是 100%
        # 门禁 2（误报不升）方向也有约 90% 的配对把握, 不是 100% —— 两个门禁都要如实记
        assert 0.80 <= b["p_specialist_fpr_le_general"] < 1.0
        dlo, dhi = b["delta_fpr_95"]
        assert dlo < 0 < dhi
        lo, hi = b["delta_f1_95"]
        assert lo > 0 and hi > 0.05
        f1_lo, f1_hi = b["f1_95"]
        assert f1_lo < 0.9878 and f1_hi == 1.0

    def test_sample_size_requirement_recorded(self, uq):
        s = uq["sample_size_for_fpr_target"]
        assert s["target"] == 0.05
        rows = {r["fp"]: r["min_human_n"] for r in s["min_human_n_by_observed_fp"]}
        assert set(rows) == {0, 1, 2}
        assert rows[0] < rows[1] < rows[2]             # 观察到更多误报 → 需要更多样本
        assert rows[1] > s["current"]["n_human"]       # 当前 59 条不够把「≤5%」当结论讲
        assert s["current"]["fp"] == 1 and s["current"]["n_human"] == 59
        assert s["current"]["wilson_upper"] > 0.05

    def test_script_is_read_only(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(OUT, "w"' in src   # 唯一写操作 = 写自己的 JSON
        assert "np.savez" not in src                          # 不写 ckpt
        assert 'open(CLEAN, "w"' not in src                   # 不覆盖 p2_clean_eval.json
