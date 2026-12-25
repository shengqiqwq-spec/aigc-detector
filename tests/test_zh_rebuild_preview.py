# -*- coding: utf-8 -*-
"""中文切分「重建预演」（scripts/zh_rebuild_preview.py → docs/zh_rebuild_preview.json）

回检#55：§1.46 的近重复泄漏与 §1.34 的暂存 313 都要「重建中文切分」才生效，但没人量过
重建后数字长什么样。守六件事：

1. **重建器忠实**：A0 用现规则重建必须**逐行**复现冻结 `genre_v9_zh`，指标也要逐位
   复现 report.json（4 类 0.7889/0.7282、3 类 0.9157/0.921）→ 口径没漂才谈得上比较。
2. **A0 仍带那 11 组近重复**（§1.46 的缺陷在重建器里复现）→ 修法确实必要。
3. **去重键改「前 160 字」后近重复=0、逐字泄漏=0**，池 1551→1535（删掉 16 条双胞胎）。
4. **A2 并入暂存 313 后仍干净**，且 formal 人类从单源 v2ex:jobs 变成 4 来源。
5. **门禁 3 结论不变**：三条臂的 4 类人类 F1 全部 < 0.80（中文 4 类仍未过），
   且 A2 的数字比 A1 还低 —— 并入不是免费午餐，预演不是立项。
6. 脚本只读：不落盘模型、不写冻结数据集/暂存，唯一写操作 = 自己的 JSON。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "zh_rebuild_preview.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_rebuild_preview.py")

A0 = "A0_rebuild_as_is"
A1 = "A1_prefix160_dedupe"
A2 = "A2_prefix160_plus_staged313"

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="zh_rebuild_preview.json 未生成（需 genre_v9_zh + 暂存）")


@pytest.fixture(scope="module")
def d():
    return json.load(open(OUT, encoding="utf-8"))


class TestControlArmIsFaithful:
    def test_a0_reproduces_frozen_split_row_for_row(self, d):
        a0 = d["arms"][A0]
        assert a0["reproduces_frozen_split"] is True
        assert a0["sizes"] == {"train": 1085, "val": 156, "test": 310}
        assert a0["sizes"] == d["frozen_reference"]["frozen_split_sizes"]
        assert a0["pool"] == 1551

    def test_a0_reproduces_frozen_router_metrics(self, d):
        a0 = d["arms"][A0]
        fr = d["frozen_reference"]
        assert a0["reproduces_frozen_4class_metrics"] is True
        assert a0["reproduces_frozen_3class_metrics"] is True
        for k in ("macro_f1", "accuracy", "ai_f1", "human_f1", "gap"):
            assert a0["router_4class"][k] == fr["control_4class"][k], "4 类口径漂了: %s" % k
            assert a0["router_3class_no_colloquial"][k] == fr["control_3class"][k], "3 类口径漂了: %s" % k
        assert a0["router_4class"]["macro_f1"] == 0.7889
        assert a0["router_4class"]["human_f1"] == 0.7282
        assert a0["router_3class_no_colloquial"]["macro_f1"] == 0.9157

    def test_a0_still_carries_the_11_cross_split_neardups(self, d):
        """§1.46 的缺陷必须在重建器里复现 —— 否则「修好了」是空话。"""
        a0 = d["arms"][A0]
        assert len(a0["neardup_cross_split_ge_095"]) == 11
        assert a0["exact_leak_test"] == 0
        assert min(a0["neardup_cross_split_ge_095"]) >= 0.95


class TestPrefix160DedupeFixesIt:
    def test_neardup_and_exact_leak_drop_to_zero(self, d):
        a1 = d["arms"][A1]
        assert a1["neardup_cross_split_ge_095"] == []
        assert a1["exact_leak_test"] == 0

    def test_pool_shrinks_by_the_16_twins(self, d):
        assert d["arms"][A0]["pool"] == 1551
        assert d["arms"][A1]["pool"] == 1535
        assert d["arms"][A0]["pool"] - d["arms"][A1]["pool"] == 16


class TestStagedMerge:
    def test_a2_stays_clean_and_reports_what_it_merged(self, d):
        a2 = d["arms"][A2]
        assert a2["neardup_cross_split_ge_095"] == []
        assert a2["exact_leak_test"] == 0
        assert a2["pool"] == 1610
        staged = {x["file"]: x["n"] for x in a2["staged_files"]}
        assert staged == {"douban_short.jsonl": 150, "notice_formal.jsonl": 163}
        # 池从 1535 → 1610 = +75（formal 人类被 AI_CAP 截到 226，colloquial 人类被截到 115）
        assert sum(staged.values()) == 313
        assert a2["pool"] > d["arms"][A1]["pool"]

    def test_formal_gains_three_more_human_sources(self, d):
        f1 = d["arms"][A1]["describe"]["formal"]
        f2 = d["arms"][A2]["describe"]["formal"]
        assert f1["human_n_sources"] == 1 and set(f1["human_sources"]) == {"v2ex"}
        assert f2["human_n_sources"] == 4
        assert set(f2["human_sources"]) == {"v2ex", "jwc_jnu", "moe", "chinatax"}
        assert f2["human_n"] > f1["human_n"]
        assert sum(f2["human_sources"].values()) == f2["human_n"]

    def test_colloquial_length_shortcut_is_real_and_recorded(self, d):
        """豆瓣短评中位 ~29 字 → 并入后 colloquial 人类中位长度腰斩，长度捷径必须写进 caveat。"""
        c1 = d["arms"][A1]["describe"]["colloquial"]
        c2 = d["arms"][A2]["describe"]["colloquial"]
        assert c2["human_median_len"] < c1["human_median_len"]
        assert "douban" in c2["human_sources"]
        joined = " ".join(d["caveats"])
        assert "长度捷径" in joined


class TestGate3ConclusionUnchanged:
    def test_4class_human_f1_stays_below_080_in_every_arm(self, d):
        for name in (A0, A1, A2):
            g = d["arms"][name]["router_4class"]["gate3"]
            assert g["human_f1_ge_080"] is False, "%s 的 4 类人类 F1 过 0.80 了 → 门禁 3 结论要重写" % name
            assert g["ai_f1_ge_080"] is True
            assert d["arms"][name]["router_4class"]["human_f1"] < 0.80

    def test_numbers_are_not_an_improvement_claim(self, d):
        """预演/单切分数字不得写成「变好了」—— A1 涨、A2 掉，都只是这一套切分的读数。"""
        joined = " ".join(d["caveats"])
        assert "不可" in joined and "直接相减" in joined
        assert "未拍板" in joined
        for bad in ("✅", "已达标", "建议立项", "已通过", "可以并入"):
            assert bad not in json.dumps(d["arms"], ensure_ascii=False), "预演里出现批准字样: %s" % bad

    def test_split_seed_robustness_is_paired_and_clean(self, d):
        """多切分种子（同池同配平只换分组分配）→ 用来把「并入效应」和「切分噪声」分开。"""
        rob = d.get("split_seed_robustness")
        if not rob:
            pytest.skip("本轮未跑 --extra-seeds")
        assert set(rob["arms"]) == {A1, A2}
        for sd, per_arm in rob["seeds"].items():
            assert sd.isdigit()
            assert set(per_arm) == {A1, A2}, "同一种子下必须两臂都有（配对比较）"
            for arm_name, v in per_arm.items():
                assert v["neardup"] == 0 and v["exact_leak"] == 0, "去重修后任何种子都不许有泄漏"
                assert v["router_4class"]["human_f1"] < 0.80, "种子 %s %s 的 4 类人类 F1 过线" % (sd, arm_name)

    def test_merge_effect_flips_sign_across_split_seeds(self, d):
        """4 个切分种子下 A2−A1 有正有负 → 并入效应在切分噪声里，不得写成「变好/变差」。"""
        rob = d.get("split_seed_robustness")
        if not rob or len(rob["seeds"]) < 3:
            pytest.skip("多种子未跑全")
        deltas = [per[A2]["router_4class"]["macro_f1"] - per[A1]["router_4class"]["macro_f1"]
                  for per in rob["seeds"].values()]
        assert min(deltas) < 0 < max(deltas), "并入效应不再翻号 → 结论要重写: %s" % deltas
        assert "切分噪声" in rob["note"]


class TestReadOnlyAndScope:
    def test_declared_read_only(self, d):
        assert d["read_only"] is True
        assert d["wrote_only"] == "docs/zh_rebuild_preview.json"
        assert "逐行一致" in d["rule"] and "只在 val 上选" in d["rule"]

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        for bad in ("np.save", "np.savez", "joblib.dump", "pickle.dump", "to_pickle", ".write("):
            assert bad not in src, "只读脚本不得落盘: %s" % bad
        writes = re.findall(r'open\(([^,]+),\s*"w"', src)
        assert writes, "找不到写 JSON 的地方"
        assert set(w.strip() for w in writes) == {"A.out"}, "只允许写自己的 --out: %s" % writes
        assert "genre_v9_zh" not in re.findall(r'open\(([^,]+),\s*"w"', src)
