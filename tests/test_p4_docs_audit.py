# -*- coding: utf-8 -*-
"""P4-S2 文档一致性审计守卫（scripts/p4_docs_audit.py → docs/p4_docs_audit.json）

回检#38: README / README_EN / MODEL_CARD 自 2026-11-17 起没对过账，查出的 9 条里最贵的是
「英文档写 en_v5 0.9905，而发出去的 pred_en 读的是 detector_en_v10 (0.9899)」与
MODEL_CARD 把 v8 之前 12.4% 的英文误报当现状。守这些：
1. 9 条缺陷在文档里必须全部消失（重跑 check_present 全 False），且 JSON 记账自洽。
2. 模型矩阵每一行的 F1 / 体积必须逐条匹配 ckpt 报告（不让 docs 再漂到别的权重上）。
3. model_zoo 实际读的目录必须还是 SHIPPED_DIRS 记的那几个（改权重就必须改文档）。
4. 路由器 0.9524 是发的 detect_genre()（含形态守卫）测出来的，不是 report 的 0.9546。
5. README 目录树里每个文件都在盘上；不再出现 style_features.py。
6. 不再手写用例数 / 体积写死 old 值；最后更新日期不是 2026-11-17。
7. 脚本只读（唯一写 = 自己的 JSON）。
"""
import json
import os
import re
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
AUDIT = os.path.join(ROOT, "docs", "p4_docs_audit.json")
SCRIPT = os.path.join(ROOT, "scripts", "p4_docs_audit.py")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p4_docs_audit as A  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(AUDIT),
                                reason="p4_docs_audit.json 未生成（跑 scripts/p4_docs_audit.py）")


@pytest.fixture(scope="module")
def audit():
    return json.load(open(AUDIT, encoding="utf-8"))


@pytest.fixture(scope="module")
def texts():
    return {d: open(os.path.join(ROOT, d), encoding="utf-8").read() for d in A.DOCS}


class TestDefectsFixed:
    def test_all_nine_defects_recorded_and_gone(self, audit):
        assert [d["id"] for d in audit["defects"]] == ["D%d" % i for i in range(1, 10)]
        assert audit["defects_still_present"] == []
        assert audit["defects_fixed_now"] == ["D%d" % i for i in range(1, 10)]
        assert all(d["present_now"] is False for d in audit["defects"])

    def test_recomputed_on_live_docs_all_false(self, texts):
        dates = {k: A.extract_date(v) for k, v in texts.items()}
        present = A.check_present(texts, dates)
        assert present == {k: False for k in present}

    def test_shipped_dirs_still_what_model_zoo_reads(self, audit):
        """文档数字对应的是 ckpt 目录；代码一换权重，这条守卫就红（必须同步改文档）。"""
        src = open(os.path.join(ROOT, "src", "model_zoo.py"), encoding="utf-8").read()
        for tier, d in audit["ground_truth"]["shipped_dirs"].items():
            if tier == "genre_router":
                gr = open(os.path.join(ROOT, "src", "genre_router.py"), encoding="utf-8").read()
                assert "ckpt" in gr and "genre_en_v7" in gr
                continue
            assert '"%s"' % d in src, "model_zoo 不再引用 %s，文档里的 %s 数字要重对" % (d, tier)

    def test_readme_en_and_model_card_do_not_advertise_en_v5(self, texts):
        assert not re.search(r"\|\s*en_v5\s*\|", texts["README_EN.md"])
        assert "**0.9905**" not in texts["README_EN.md"].split("## 📊")[1].split("---")[0]
        card_table = texts["docs/MODEL_CARD.md"].split("|---|---|---|---|---|---|---|---|")[1].split("\n\n")[0]
        assert "0.9905" not in card_table and "0.9899" in card_table
        assert "en_v5" not in card_table

    def test_model_card_does_not_present_pre_v8_fpr_as_current(self, texts):
        mc = texts["docs/MODEL_CARD.md"]
        assert not re.search(r"\|\s*英文\s*\|\s*497\s*\|\s*45\s*\|", mc)
        assert "0.56%" in mc and "9.1%" in mc      # 旧值留着当历史，但不再是现状
        assert "v8 重训前" in mc


class TestModelMatrixNumbers:
    def test_every_claimed_f1_matches_ckpt_report(self, audit):
        rows = audit["f1_claims"]
        assert set(rows) == {"README.md", "README_EN.md", "docs/MODEL_CARD.md"}
        n = 0
        for name, per_tier in rows.items():
            for tier, claims in per_tier.items():
                for c in claims:
                    n += 1
                    assert c["match"] is True, "%s %s: 声明 %s vs 报告 %s" % (
                        name, tier, c["claimed_f1"], c["truth_f1"])
        assert n == 13            # README 5 + README_EN 4 + MODEL_CARD 4（EN 的 tier1 行叫 zh_final）

    def test_every_claimed_size_matches_disk(self, audit):
        for name, per_tier in audit["size_tier_claims"].items():
            for tier, claims in per_tier.items():
                for c in claims:
                    assert c["match"] is True, "%s %s: 声明 %s vs 实际 %s MiB" % (
                        name, tier, c["claimed_size"], c["actual_mib"])

    def test_tier_f1_truth_is_the_frozen_shipped_values(self, audit):
        f1 = {k: v["f1"] for k, v in audit["ground_truth"]["tier_f1"].items()}
        assert f1 == {"tier1": 0.9823, "en": 0.9899, "tier3": 0.9709,
                      "tier0": 0.9579, "en_tier0": 0.9616}


class TestRouterAccuracy:
    def test_reported_accuracy_is_the_shipped_router_with_guard(self, audit):
        r = audit["ground_truth"]["router_v7_measured"]
        assert r["available"] is True
        assert r["n"] == 882 and r["correct"] == 840
        assert abs(r["accuracy"] - 0.9524) < 1e-9
        assert r["guard_rejected"] == 2
        assert sorted(x["row"] for x in r["rejected"]) == [256, 723]
        assert all(x["reason"] == "transcript" for x in r["rejected"])
        # sklearn 报告值（无守卫）= 0.9546；旧文档值 0.9535 两者都不是
        assert abs(r["sklearn_report_accuracy"] - 0.9546) < 1e-9
        assert abs(r["stale_claim"] - 0.9535) < 1e-9 and r["stale_claim"] != r["accuracy"]

    def test_readme_quotes_guard_era_number(self, texts):
        for name in ("README.md", "README_EN.md"):
            assert re.search(r"0\.9524", texts[name]), name
        assert not re.search(r"\|\s*纯 numpy 准确率\s*\|\s*0\.9535\s*\|", texts["README.md"])
        assert not re.search(r"\|\s*Pure-numpy accuracy\s*\|\s*0\.9535\s*\|", texts["README_EN.md"])


class TestTreeAndCounts:
    def test_tree_paths_all_exist(self, audit):
        for name, t in audit["tree"].items():
            assert t["missing"] == [], "%s 目录树列了盘上没有的文件: %s" % (name, t["missing"])
            assert "genre_router.py" in t["listed"]
            assert "style_features.py" not in t["listed"]

    def test_no_hardcoded_test_case_counts(self, texts):
        for name in ("README.md", "README_EN.md"):
            assert not A.TEST_COUNT_RE.search(texts[name]), \
                "%s 里还写着用例数（会每加一条测试就过期）" % name

    def test_ckpt_is_npz_only_and_size_claim_matches(self, audit, texts):
        tk = audit["ground_truth"]["tracked_ckpt"]
        assert tk["pkl_tracked"] == [], "仓库里不应再跟踪 .pkl（只发 npz）"
        assert 20 * 1048576 < tk["bytes"] < 30 * 1048576
        assert "24MB" in texts["README.md"] and "24MB" in texts["README_EN.md"]

    def test_last_updated_not_stale(self, audit, texts):
        assert audit["last_updated"]["README.md"] != "2026-11-17"
        assert audit["last_updated"]["README_EN.md"] != "2026-11-17"
        assert audit["last_updated"]["README.md"] >= "2026-12-20"
        assert audit["last_updated"]["README_EN.md"] >= "2026-12-20"


class TestAuditScriptDiscipline:
    def test_script_is_read_only(self):
        src = open(SCRIPT, encoding="utf-8").read()
        for bad in ("np.save", "joblib.dump", "pickle.dump", "torch.save"):
            assert bad not in src
        assert src.count('open(OUT, "w"') == 1

    def test_unverifiable_claims_are_listed_not_guessed(self, audit):
        claims = " ".join(x["claim"] for x in audit["not_checked"])
        assert "训练数据条数" in claims
        assert "分长度" in claims
        assert "冷启动" in claims
        assert len(audit["not_checked"]) == 3

    def test_ground_truth_tests_files_count(self, audit):
        n = len([f for f in os.listdir(os.path.join(ROOT, "tests"))
                 if f.startswith("test_") and f.endswith(".py")])
        assert audit["ground_truth"]["tests_files"] == n
