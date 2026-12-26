# -*- coding: utf-8 -*-
"""中文人类侧「留出来源」预演（scripts/zh_human_source_holdout_preview.py → docs/zh_human_source_holdout_preview.json）

回检#56：§1.33 量过英文侧「1.69% 是见过来源、换一个来源 5.09%」，并把中文这笔债写死
（formal 151 全 v2ex:jobs → 并入更多源后必须重跑留出来源）。§1.47 的 A2 预演臂把
formal 变成 4 来源、colloquial 变成 3 来源 → 本轮首次量中文的 LOSO。守七件事：

1. **口径有锚**：base_test 必须逐位复现 §1.47 A2 的 0.7812 / 0.7139（固定配置没漂）。
2. **单源类不许硬算**：descriptive / instructional 人类全 v2ex → 必须标 cannot_loso。
3. **formal 留出来源有代价值**：LOSO 均值 0.6617 vs 对照 0.9423，gap −28.1 点；最坏 v2ex 4.3%。
4. **方向是「留 v2ex 才塌」**：留 jwc_jnu/moe（通知类）召回 94%/100%，留 v2ex（求职帖）
   只剩 4.3% 且 97/116 被判 instructional → 学到的是「正式 = 通知腔」，不是抽象的正式。
5. **colloquial 的 LOSO 量不出东西**：base 召回本来就 0.2222、对照 0.0385，gap 只有
   +0.01 点 → 说它是标签轴问题（§1.11），不是「没有来源问题」。
6. **预演不得写成批准**：A2 未拍板 → 不许出现 ✅/已达标/建议立项/已通过。
7. 脚本只读：不落盘模型、唯一写操作 = 自己的 JSON。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "zh_human_source_holdout_preview.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_human_source_holdout_preview.py")
ARM = "A2_prefix160_plus_staged313"

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="zh_human_source_holdout_preview.json 未生成")


@pytest.fixture(scope="module")
def d():
    return json.load(open(OUT, encoding="utf-8"))


class TestBaseAnchored:
    def test_base_reproduces_a2_preview_metrics(self, d):
        assert d["arm"] == ARM
        assert d["base_reproduces_preview"] is True
        assert d["base_test"]["macro_f1"] == 0.7812
        assert d["base_test"]["human_f1"] == 0.7139
        assert d["base_test"]["ai_f1"] == 0.8274
        assert d["base_test"]["test_n"] == 323

    def test_seen_source_human_recall_is_recorded(self, d):
        r = d["base_test"]["human_recall_by_class"]
        assert r["formal"] == {"n": 41, "recall": 0.9512}
        assert r["colloquial"] == {"n": 27, "recall": 0.2222}
        assert r["descriptive"]["recall"] == 0.814
        assert r["instructional"]["recall"] == 0.9355


class TestSingleSourceClassesRefuseLOSO:
    def test_descriptive_and_instructional_cannot_loso(self, d):
        for c in ("descriptive", "instructional"):
            e = d["classes"][c]
            assert e["cannot_loso"] == "single_source", "%s 不该有 LOSO" % c
            assert set(e["human_sources"]) == {"v2ex"}
            assert "loso" not in e

    def test_formal_and_colloquial_can_loso(self, d):
        assert set(d["classes"]["formal"]["sources_ge_min"]) == {"v2ex", "jwc_jnu", "moe"}
        assert set(d["classes"]["colloquial"]["sources_ge_min"]) == {"douban", "hc3", "v2ex"}

    def test_tiny_source_is_not_held_out_on_its_own(self, d):
        """chinatax 只有 2 条（< min_source_n=20）→ 不单留，不许悄悄塞进 holdouts。"""
        f = d["classes"]["formal"]
        assert f["human_sources"].get("chinatax") == 2
        assert "chinatax" not in f["sources_ge_min"]
        assert "chinatax" not in f["loso"]
        assert d["min_source_n"] == 20


class TestFormalSourceGeneralizationCost:
    def test_loso_drops_and_worst_is_v2ex(self, d):
        f = d["classes"]["formal"]
        assert f["mean_loso_recall_own_class"] == 0.6617
        assert f["worst_source"] == "v2ex"
        assert f["worst_source_recall"] == 0.0431
        assert f["gap_loso_minus_control"] == -0.2806
        assert f["gap_loso_minus_control"] < -0.15, "来源泛化代价消失 → §1.55 结论要重写"

    def test_notice_sources_survive_but_v2ex_collapses(self, d):
        h = d["classes"]["formal"]["loso"]
        assert h["jwc_jnu"]["recall_own_class"] == 0.942
        assert h["moe"]["recall_own_class"] == 1.0
        assert h["v2ex"]["recall_own_class"] == 0.0431
        # 方向性：只留通知类训练时，v2ex 求职帖被当 instructional
        assert h["v2ex"]["pred_dist"].get("instructional", 0) >= 80
        assert h["v2ex"]["n_held"] == 116

    def test_control_is_far_above_loso(self, d):
        f = d["classes"]["formal"]
        ctl = f["control_random_third_of_train_humans"]
        assert ctl["seed"] == 0
        assert ctl["recall_own_class"] == 0.9423
        assert f["mean_loso_recall_own_class"] < ctl["recall_own_class"]

    def test_holdout_accounting_is_self_consistent(self, d):
        base_n = d["base_test"]["test_n"]
        for s, v in d["classes"]["formal"]["loso"].items():
            assert v["n_held"] >= d["min_source_n"], s
            assert v["n_removed_from_train"] > 0 and v["n_removed_from_test"] > 0
            assert v["test_excl_source"]["test_n"] == base_n - v["n_removed_from_test"]


class TestColloquialCouldNotMeasure:
    def test_gap_is_near_zero_and_base_is_already_low(self, d):
        c = d["classes"]["colloquial"]
        assert c["mean_loso_recall_own_class"] == 0.048
        assert c["control_random_third_of_train_humans"]["recall_own_class"] == 0.0385
        assert abs(c["gap_loso_minus_control"]) < 0.05
        assert d["base_test"]["human_recall_by_class"]["colloquial"]["recall"] < 0.30
        joined = " ".join(d["caveats"])
        assert "标签轴" in joined and "量不出东西" in joined


class TestNoApprovalLanguageAndScope:
    def test_no_approval_words(self, d):
        blob = json.dumps(d["classes"], ensure_ascii=False)
        for bad in ("✅", "已达标", "建议立项", "已通过", "可以并入"):
            assert bad not in blob, "预演里出现批准字样: %s" % bad

    def test_caveats_declare_preview_and_granularity(self, d):
        joined = " ".join(d["caveats"])
        assert "只读预演" in joined
        assert "未拍板" in joined
        assert "不可直接相减" in joined
        assert "门禁 3 结论不变" in joined
        assert "粒度偏粗" in joined

    def test_declared_read_only(self, d):
        assert d["read_only"] is True
        assert d["wrote_only"] == "docs/zh_human_source_holdout_preview.json"
        assert "不重选" in d["rule"] and "test 只报告" in d["rule"]

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        for bad in ("np.save", "np.savez", "joblib.dump", "pickle.dump", "to_pickle", ".write("):
            assert bad not in src, "只读脚本不得落盘: %s" % bad
        writes = re.findall(r'open\(([^,]+),\s*"w"', src)
        assert writes, "找不到写 JSON 的地方"
        assert set(w.strip() for w in writes) == {"A.out"}
