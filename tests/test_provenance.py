# -*- coding: utf-8 -*-
"""AI 生成器来源（provenance）守卫 —— 锁住 2026-12-15 修复后的状态

历史（三段时间线）:
* 2026-12-14 18:00 回检#9 查出: genre_v8 里 267 条 AI 行的 gkey 生成器位是占位符 `?`
  （源文件 ai_en_functional.jsonl / ai_en_func_fresh.jsonl 的 `src` 没写进 gkey），
  而 p2_clean_eval.py 拿 `gkey.split("|")[-1]` 当生成器名 → formal 100%(44) /
  instructional 100%(9) 的"跨生成器召回"其实留出的是 `?`，是假结论。
* 2026-12-15 00:00 回检#10 只读预演证明: 每个源文件只有一个生成器 → 把 `?` 换成真名
  不重排分组、切分逐行不变（§1.16）。
* 2026-12-15 12:00 回检#12 落地（scripts/fix_ai_provenance.py）: 只改 gkey 生成器位。
  修后 formal 跨生成器 **100%(42)**（留出真名 qwen2.5-1.5b）、descriptive 96%(75) 复现冻结值。

本文件现在守的是"修复后不能坏回去":
1. 审计里 `unknown_gen_total == 0`、`affected_claims == []` → 数据里没有占位符生成器。
2. p2_clean_eval.json 的 cross_generator 与审计一致: formal 有效 42、descriptive 有效 75，
   instructional / colloquial 无有效宣称（None）。
3. p2_clean_eval.py 仍保留 PLACEHOLDER_GENS 检测（占位符若再来会被标 invalid 而不是当生成器）。
4. 审计脚本仍然只读（唯一写操作是写自己的 docs/*.json）。
"""
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
AUDIT = os.path.join(ROOT, "docs", "ai_provenance_audit.json")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_clean_eval.py")
AUDIT_SCRIPT = os.path.join(ROOT, "scripts", "audit_ai_provenance.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(AUDIT), reason="ai_provenance_audit.json 未生成（需 genre_v8 数据）")


@pytest.fixture(scope="module")
def audit():
    return json.load(open(AUDIT, encoding="utf-8"))


@pytest.fixture(scope="module")
def clean():
    return json.load(open(CLEAN, encoding="utf-8"))


class TestProvenanceAudit:
    def test_no_placeholder_generators_left(self, audit):
        """2026-12-15 已修: 数据里不该再有生成器 = '?' 的 AI 行。这里红了 = 数据被改回去了。"""
        assert audit["unknown_gen_total"] == 0, (
            "又有 %d 条 AI 行生成器未知（占位符）—— 先跑 scripts/fix_ai_provenance.py --check"
            % audit["unknown_gen_total"])

    def test_all_genres_have_valid_provenance(self, audit):
        assert audit["affected_claims"] == []
        for g, v in audit["genres"].items():
            assert v["unknown_gen"] == 0, g
            assert v["cross_generator_claim_valid"] is True, g

    def test_fix_report_matches_audit_history(self, audit):
        """修法的前提仍是"没传进去"而不是"没记录": 修复报告必须能对上审计的历史口径。"""
        fix = os.path.join(ROOT, "docs", "ai_provenance_fix.json")
        assert os.path.exists(fix), "缺 docs/ai_provenance_fix.json（scripts/fix_ai_provenance.py 的产物）"
        r = json.load(open(fix, encoding="utf-8"))
        assert r["fixed_rows"] == 267 and r["remaining_unknown"] == 0
        assert r["split_invariant"] is True and r["rows_moved_by_refix"] == 0 and r["leak_check"] == 0
        assert r["rows_total"] == 2867


class TestCleanEvalCrossGenerator:
    def test_formal_claim_is_now_valid(self, clean):
        """修 provenance 后 formal 的跨生成器召回: 留出真名 qwen2.5-1.5b, n=42, 100%。"""
        cg = clean["sections"]["specialist"]["formal"]["cross_generator"]
        assert cg is not None and cg["valid"] is True
        assert cg["held_out_generator"] == "qwen2.5-1.5b"
        assert cg["n"] == 42
        assert cg["recall"] >= 0.95

    def test_descriptive_claim_reproduces_frozen_number(self, clean):
        cg = clean["sections"]["specialist"]["descriptive"]["cross_generator"]
        assert cg["valid"] is True and cg["n"] == 75
        assert cg["recall"] == pytest.approx(0.96, abs=0.011)

    def test_small_ai_genres_have_no_claim(self, clean):
        """instructional test AI 13 / colloquial 16（<30）且留出行 <8 → 不许有跨生成器宣称。"""
        sp = clean["sections"]["specialist"]
        for g in ("instructional", "colloquial"):
            assert sp[g]["cross_generator"] is None, "%s 不该有跨生成器结论" % g

    def test_caveats_list_is_empty_and_matches_audit(self, clean, audit):
        cav = clean["provenance_caveats"]
        assert cav["cross_generator_invalid_genres"] == []
        assert set(cav["cross_generator_invalid_genres"]) == set(audit["affected_claims"])
        assert cav.get("fixed_at") and cav.get("fix_report") == "docs/ai_provenance_fix.json"

    def test_script_regenerates_the_caveats(self):
        """复跑 p2_clean_eval.py 必须继续写 caveat 字段与占位符检测, 否则警告会被静默洗掉。"""
        src = open(SCRIPT, encoding="utf-8").read()
        assert "PLACEHOLDER_GENS" in src
        assert 'res["provenance_caveats"]' in src

    def test_audit_script_writes_only_its_own_json(self):
        """只读审计: 唯一的写操作是写自己的 docs/*.json, 不许碰 D:/ai_train/data。"""
        src = open(AUDIT_SCRIPT, encoding="utf-8").read()
        assert src.count('"w"') == 1, "审计脚本只允许一处写文件(输出 JSON): %d 处" % src.count('"w"')
        assert 'open(OUT, "w"' in src
        for bad in ("os.remove", "shutil.move", "os.rename", "open(p, \"a\""):
            assert bad not in src, "审计脚本不得改动数据文件: %s" % bad
