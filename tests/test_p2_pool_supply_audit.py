# -*- coding: utf-8 -*-
"""磁盘上已有候选池的余量盘点（scripts/p2_pool_supply_audit.py → docs/p2_pool_supply_audit.json）

回检#15: §1.17/§1.20 量出的三个缺口都卡在「等主人拍板」，没人问过一句
「这些缺口是不是靠已经躺在 D:/ai_train/data 的行就能补上」。守六件事:
1. 账要自洽: unused == candidates - in_v8，且 in_v8 与 genre_v8 实际唯一条数一致。
2. descriptive 人类缺口（+51 test 行）盘上确有存量（SE 145 条未入池）——来自 v7 配平
   用 random.choices 有放回抽样把 420 条真人抽成 434 个样本、去重后只剩 275 条，
   不是被质量过滤掉的。
3. instructional AI / colloquial AI 盘上余量都是 0（colloquial 全池仍只有 1 个生成器），
   所以这两个缺口**只能靠新生成**，不是「有一堆没用上的旧数据」。
4. formal 人类余量 0 → 门禁 1 formal 要的「真人多样性」确实必须新采集。
5. 估算的 test 增量 59→88 只够 0 误报那条线（73 条），不够 1 误报那条线（110 条）——
   不许把它讲成「补完就达标」。
6. 脚本只读: 不写 genre_v8、不训练、唯一写操作是写自己的 JSON。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SUP = os.path.join(ROOT, "docs", "p2_pool_supply_audit.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_pool_supply_audit.py")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
UQ = os.path.join(ROOT, "docs", "p2_claim_uncertainty.json")

pytestmark = pytest.mark.skipif(
    not os.path.exists(SUP), reason="p2_pool_supply_audit.json 未生成（需 genre_v8 + 本地候选池）")


@pytest.fixture(scope="module")
def sup():
    return json.load(open(SUP, encoding="utf-8"))


class TestPoolSupplyAudit:
    def test_ledger_is_internally_consistent(self, sup):
        assert sup["read_only"] is True
        assert sup["candidates"]["ai_rows"] > 0 and sup["candidates"]["human_rows"] > 0
        for top, g in sup["genres"].items():
            for side in ("ai", "human"):
                s = g[side]
                assert s["in_v8"] <= s["candidates"], top
                assert s["unused"] == s["candidates"] - s["in_v8"], top
                assert sum(g[side]["unused_by_generator" if side == "ai" else "unused_by_source"].values()) \
                    == s["unused"], top

    def test_in_v8_counts_match_genre_v8_test_freeze(self, sup):
        clean = json.load(open(CLEAN, encoding="utf-8"))
        # 冻结口径: test 上的 n_ai / n_human（真实唯一条数，而非含重复的候选数）
        ref = clean["sections"]["specialist"]["descriptive"]
        assert sup["genres"]["descriptive"]["ai"]["in_v8"] >= ref["n_ai"]
        assert sup["genres"]["descriptive"]["human"]["in_v8"] >= ref["n_human"]
        # descriptive 人类: 进池 275, test 落 59 (约 1/5)
        assert sup["genres"]["descriptive"]["human"]["in_v8"] == 275
        assert sup["genres"]["descriptive"]["ai"]["in_v8"] == 434
        # test 占比要对得上
        assert 0.15 < sup["genres"]["descriptive"]["test_share"] < 0.25

    def test_descriptive_human_gap_has_disk_supply(self, sup):
        h = sup["genres"]["descriptive"]["human"]
        budget = sup["gap_budget"]["descriptive_human_test"]
        assert budget["need"] == 51 and budget["required"] - budget["now"] == 51
        assert h["unused"] >= 51, "盘上该有 ≥51 条未入池的 SE 真人 descriptive 行"
        assert h["unused"] == 145
        assert h["unused_by_source"] == {"se": 145}

    def test_ai_gaps_have_no_disk_supply(self, sup):
        # instructional 缺的 +79 AI 在盘上一条余量都没有 → 只能新生成
        ins = sup["genres"]["instructional"]["ai"]
        assert ins["unused"] == 0
        assert sup["gap_budget"]["instructional_ai_test"]["need"] == 79
        # colloquial 缺 +56 且全池只有 1 个生成器（VL-30B）→ 必须第二生成器
        col = sup["genres"]["colloquial"]["ai"]
        assert col["unused"] == 0
        assert col["n_generators"] == 1
        assert list(col["by_generator"]) == ["Qwen3-VL-30B-A3B"]
        assert sup["gap_budget"]["colloquial_ai_test"]["need"] == 56

    def test_formal_human_needs_new_collection(self, sup):
        f = sup["genres"]["formal"]
        assert f["human"]["unused"] == 0, "formal 真人多样性没有盘上存量, 必须新采集"
        assert f["ai"]["n_generators"] >= 2 and f["ai"]["unused"] > 0
        assert sup["gap_budget"]["formal_human"]["need"] is None   # 定量不了, 只记原因

    def test_projection_is_not_oversold(self, sup):
        proj = sup["projected_extra_test_rows"]["descriptive"]["human"]
        assert proj == 29
        now = sup["gap_budget"]["descriptive_human_test"]["now"]
        assert now + proj == 88
        # 88 条只够「0 误报」那条线(73), 够不着「1 误报」那条线(110)
        assert now + proj > 73
        assert now + proj < sup["gap_budget"]["descriptive_human_test"]["required"] == 110
        assert "冻结切分作废" in sup["note"]

    def test_script_is_read_only(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1 and 'open(OUT, "w"' in src
        assert "np.savez" not in src and "joblib" not in src
        assert 'genre_v8' not in re.findall(r'open\([^)]*"w"[^)]*', src)[0]
