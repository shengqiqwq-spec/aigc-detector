# -*- coding: utf-8 -*-
"""AI 生成器来源（provenance）守卫

守的是 2026-12-14 18:00 回检#9 查出的一个**静止了三个月的假结论**：
`docs/p2_clean_eval.json` 里 formal / instructional 的 `cross_generator` 把
`"?"` 当成"留出的生成器"，还给出 recall 1.0。而 `"?"` 只是 gkey 里没被填上的
占位符 —— 源文件 `ai_en_functional.jsonl` 明确写着 `src: qwen2.5-1.5b`。

为什么不能只是"别信它"：规范要求 AI 类必须能在**留出的生成器**上量召回。
一个占位符算出来的 100% 召回会被后人当成证据引用，所以必须写进 JSON 并加测试锁住。

四条守卫:
1. 审计脚本能在不改动任何数据文件的前提下，把每个未知生成器行反查回源文件。
2. 受影响文体（formal/instructional）与未受影响文体（descriptive/colloquial）分得清。
3. p2_clean_eval.json 里 cross_generator 的 valid 标记与审计结论一致。
4. p2_clean_eval.py 仍然会写这些标记（否则下次复跑就把警告洗掉了）。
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


class TestProvenanceAudit:
    def test_unknown_generators_are_recoverable(self, audit):
        """全是"没传进去"，不是"没记录"：这决定了修法是改 builder 而不是重新生成数据。"""
        assert audit["unknown_gen_total"] > 0, "若已修好, 请更新本测试与文档 §1.15"
        assert audit["recoverable_from_source"] == audit["unknown_gen_total"], (
            "有未知生成器行无法从源文件反查: %d/%d"
            % (audit["recoverable_from_source"], audit["unknown_gen_total"]))

    def test_affected_genres(self, audit):
        assert set(audit["affected_claims"]) == {"formal", "instructional"}
        assert audit["genres"]["descriptive"]["cross_generator_claim_valid"] is True
        assert audit["genres"]["colloquial"]["cross_generator_claim_valid"] is True

    def test_does_not_reroute_split(self, audit):
        """改 gkey 会重排分组 → 冻结数字失效; 审计必须明确自己是只读的。"""
        assert "重切分" in audit["why_not_fixed_here"]


class TestCleanEvalCaveats:
    def test_cross_generator_flags_match_audit(self, audit):
        clean = json.load(open(CLEAN, encoding="utf-8"))
        sp = clean["sections"]["specialist"]
        for g in ("formal", "instructional"):
            cg = sp[g]["cross_generator"]
            assert cg is not None
            assert cg["valid"] is False and "占位符" in cg["reason"]
        assert sp["descriptive"]["cross_generator"]["valid"] is True
        assert set(clean["provenance_caveats"]["cross_generator_invalid_genres"]) == \
            set(audit["affected_claims"])

    def test_script_regenerates_the_caveats(self):
        """复跑 p2_clean_eval.py 必须继续写这两个标记, 否则警告会被静默洗掉。"""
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
