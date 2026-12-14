# -*- coding: utf-8 -*-
"""P3 影子评估的守卫测试（只读准备阶段）

守五件事:
1. 影子评估确实是**影子**：JSON 自述 wired_into_detect=False, 且 model_zoo / src
   里没有任何对 p2_descriptive ckpt 的引用 —— P3 前置（≥2 个达标 P2 子项目）
   未满足就接进 detect(), 违反 §7 门禁 1。
2. 门禁 2：路由后整体人类误报不得比通用基线高（+0.5 点预算）。
3. 路由不得丢 AI 召回（按样本条数核对, 不用近似值）。
4. 人类误报的净效应必须是正的（救回 > 新增）：这是"接入值不值得"的核心判据。
5. 路由器代价有界：shadow 与 oracle（金标签分流）的差距不能大到说明路由本身失效。

数字全部来自 docs/p3_shadow_eval.json（复跑 scripts/p3_shadow_eval.py 生成），
测试只读它 + 读源码, 不重训、不重新打分 —— 数据在 D:/ai_train/data 时才会跑评估。
"""
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EVAL = os.path.join(ROOT, "docs", "p3_shadow_eval.json")
DESC_CKPT = os.path.join(ROOT, "ckpt", "p2_descriptive", "desc.npz")

pytestmark = pytest.mark.skipif(not os.path.exists(EVAL), reason="p3_shadow_eval.json 未生成")


@pytest.fixture(scope="module")
def ev():
    return json.load(open(EVAL, encoding="utf-8"))


class TestP3ShadowReadOnly:
    def test_declares_not_wired(self, ev):
        assert ev["config"]["wired_into_detect"] is False
        assert "1/2" in ev["verdict"]["blocker"], "P3 前置状态必须写清楚: %s" % ev["verdict"]["blocker"]

    def test_src_never_references_specialist_ckpt(self):
        """静态守卫: src/ 里任何模块引用 p2_descriptive 就说明偷偷接上了。"""
        bad = []
        for fn in os.listdir(os.path.join(ROOT, "src")):
            if not fn.endswith(".py"):
                continue
            src = open(os.path.join(ROOT, "src", fn), encoding="utf-8").read()
            for needle in ("p2_descriptive", "desc.npz", "p3_shadow"):
                if needle in src:
                    bad.append("%s: %s" % (fn, needle))
        assert bad == [], "src 不得引用 P2 专用 ckpt / P3 影子脚本: %s" % bad

    def test_detect_still_has_no_specialist(self):
        import sys
        sys.path.insert(0, os.path.join(ROOT, "src"))
        import model_zoo as M
        r = M.detect("The camera has a 24 megapixel sensor and a sharp lens.", use_genre=True)
        assert "specialist" not in json.dumps(r, ensure_ascii=False).lower()


class TestP3ShadowMetrics:
    def test_gate2_fpr_not_up(self, ev):
        d = ev["delta_shadow_vs_general"]
        assert ev["verdict"]["gate2_fpr_ok"] is True
        assert d["fpr"] <= 0.005, "门禁2: 误报升幅超 0.5 点 -> %+.4f" % d["fpr"]

    def test_ai_recall_not_lost(self, ev):
        g, s = ev["policies"]["general"], ev["policies"]["shadow_router"]
        assert s["n_ai"] == g["n_ai"], "AI 分母必须相同"
        assert s["recall"] >= g["recall"] - 1e-9, "路由丢了 AI 召回: %.4f -> %.4f" % (g["recall"], s["recall"])
        assert ev["routed_flips"]["ai_lost_tp_to_fn"] == 0

    def test_human_false_positives_net_rescued(self, ev):
        f = ev["routed_flips"]
        assert f["human_rescued_fp_to_tn"] > f["human_harmed_tn_to_fp"], (
            "人类误报净效应必须是正的: 救回 %d vs 新增 %d"
            % (f["human_rescued_fp_to_tn"], f["human_harmed_tn_to_fp"]))

    def test_router_cost_bounded(self, ev):
        gap = ev["route_cost_gap_shadow_vs_oracle"]
        assert gap["f1"] >= -0.02, "路由器把 shadow 拖低超过 2 点 F1 -> 路由不可用: %+.4f" % gap["f1"]

    def test_desc_threshold_matches_ckpt(self, ev):
        """阈值必须是 ckpt 里落盘的那个（不在 test 上重新选）。"""
        np = pytest.importorskip("numpy")
        if not os.path.exists(DESC_CKPT):
            pytest.skip("desc ckpt 未导出")
        z = np.load(DESC_CKPT, allow_pickle=False)
        thr = float(z["thr"][0])
        assert "@%.2f" % thr in ev["config"]["desc"], ev["config"]["desc"]
