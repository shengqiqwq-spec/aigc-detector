# -*- coding: utf-8 -*-
"""P2 formal 子项目「不做专用检测器」结论的一致性守卫

2026-12-14 12:00 两名独立裁判（docs/p2_formal_sweep.json 超参扫描 /
docs/p2_threshold_budget.json 阈值准则）都在 formal 上判定 ΔF1 < 0.02 门禁线。
这两个文件是那条负面结论的唯一证据，未来重训/改准则时会静默变旧，
所以用测试把「结论形状」锁住（不锁具体模型，重训后重生成 JSON 即可）。
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
GATE = 0.02


def _load(name):
    p = os.path.join(DOCS, name)
    if not os.path.exists(p):
        import pytest
        pytest.skip(f"{name} 不在仓库（生成脚本: scripts/p2_formal_sweep.py / p2_threshold_budget.py）")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def test_formal_hyperparam_sweep_offers_no_selection_signal():
    """CV 在 train∪val 上已经饱和（全部 1.0）→ 没有任何配置能被诚实选中，
    所以 formal 的 test 过线只能来自多重比较噪声。"""
    d = _load("p2_formal_sweep.json")
    scores = [t["cv_score"] for t in d["table"].values()]
    assert len(scores) >= 6, "扫描配置太少，结论不成立"
    assert max(scores) - min(scores) < 1e-9, f"CV 分数不再是平的，选择信号出现了: {sorted(scores)}"
    assert all(t["cv"]["f1"] >= 0.99 for t in d["table"].values())


def test_formal_stays_below_the_two_point_gate_under_both_probes():
    sweep = _load("p2_formal_sweep.json")
    chosen = sweep["chosen_detail"]["test_diag"]
    assert chosen["f1"] - sweep["general_calibrated"]["f1"] < GATE, \
        "CV 选中的配置既然过线了，就该按门禁 1 立项并更新计划文档"
    budget = _load("p2_threshold_budget.json")
    f = budget["genres"]["formal"]
    assert f["delta_f1"] < GATE, f"formal 在 3% 预算准则下 ΔF1={f['delta_f1']} 已过线，结论要改"
    assert f["verdict"] != "✅通过"


def test_budget_rule_is_symmetric_between_specialist_and_general():
    """公平性守卫: 通用模型的阈值必须也由同一准则在 train∪val 上定出来，
    不许拿 test 上挑好的数给基线，也不许给基线留 0.5 默认阈值。"""
    d = _load("p2_threshold_budget.json")
    for g, r in d["genres"].items():
        assert "general_thr" in r and r["general_thr"] > 0, g
        assert r["specialist_test"]["n_ai"] == r["n_ai"]
