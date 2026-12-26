# -*- coding: utf-8 -*-
"""中文侧 AI 生成器来源审计（scripts/zh_ai_provenance_audit.py → docs/zh_ai_provenance_audit.json）

回检#57：门禁 8（2026-12-14 18:00 新增）只对英文 `genre_v8` 审过并修过
（`docs/ai_provenance_audit.json`，225 条 `?` → 真名）。中文 `genre_v9_zh` 的 AI 行
`model` 字段大批是 `?` —— 这笔债从来没量过。守这些事：

1. 冻结切分事实：AI 883 行里 225 行（25.5%）生成器是 `?`。
2. 分文体缺口：formal 77/234 最差（32.9%）、descriptive 59/300 最好（19.7%）但也不过。
3. 已知侧 3/4 类只有 VL-30B 单生成器（descriptive 是唯一两生成器的类）。
4. **从源文件恢复不了**（与英文相反）：blindspots 无 model 字段、big/styles/styles2 只有
   `source='qwen-style'`（提示族标签，不是模型名）→ recoverable_from_source == 0。
5. A1/A2 重建臂 AI 侧逐条相同（868 / 未知 211）→ 重建中文切分买不到 provenance。
6. 门禁 8：中文 4 类全部 cross_generator_claim_valid == False；「留出生成器」今天
   哪一类都做不了（3 类单生成器 + descriptive test 最大单生成器 26 条 < 30）。
7. JSON 必须和盘上冻结切分重算一致（防陈旧产物）；不许出现批准字样。
"""
import collections
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "zh_ai_provenance_audit.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_ai_provenance_audit.py")
FROZEN = os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh")
CLASSES = ("colloquial", "descriptive", "formal", "instructional")

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="zh_ai_provenance_audit.json 未生成")


@pytest.fixture(scope="module")
def d():
    return json.load(open(OUT, encoding="utf-8"))


class TestFrozenDebtNumbers:
    def test_pool_and_ai_row_counts(self, d):
        f = d["frozen"]
        assert f["rows"] == 1551
        assert f["ai_rows"] == 883
        assert f["human_rows"] == 668
        assert f["unknown_gen_total"] == 225
        assert f["unknown_share"] == 0.2548

    def test_unknown_per_class(self, d):
        g = d["frozen"]["genres"]
        assert g["formal"]["ai_rows_total"] == 234
        assert g["formal"]["unknown_gen"] == 77
        assert g["descriptive"]["unknown_gen"] == 59
        assert g["instructional"]["unknown_gen"] == 58
        assert g["colloquial"]["unknown_gen"] == 31
        assert sum(v["unknown_gen"] for v in g.values()) == 225

    def test_worst_class_is_formal(self, d):
        g = d["frozen"]["genres"]
        worst = max(g.items(), key=lambda kv: kv[1]["unknown_share"])[0]
        assert worst == "formal"
        assert g["formal"]["unknown_share"] == 0.3291

    def test_known_side_is_mostly_single_generator(self, d):
        g = d["frozen"]["genres"]
        assert g["formal"]["known_by_gen"] == {"Qwen3-VL-30B-A3B": 157}
        assert g["instructional"]["known_by_gen"] == {"Qwen3-VL-30B-A3B": 176}
        assert g["colloquial"]["known_by_gen"] == {"Qwen3-VL-30B-A3B": 84}
        # descriptive 是唯一有第二个生成器的类
        assert g["descriptive"]["known_by_gen"] == {
            "Qwen2.5-1.5B-OV-GPU": 172, "Qwen3-VL-30B-A3B": 69}
        two = [c for c, v in g.items() if len(v["known_by_gen"]) >= 2]
        assert two == ["descriptive"]

    def test_prompt_family_is_not_a_generator(self, d):
        """`qwen-style` 是提示族标签，不许被当生成器计数。"""
        blob = json.dumps(d["frozen"]["genres"], ensure_ascii=False)
        assert "qwen-style" not in blob
        assert d["frozen"]["known_gen_counter"] == {
            "Qwen3-VL-30B-A3B": 486, "Qwen2.5-1.5B-OV-GPU": 172}


class TestRecoveryImpossible:
    def test_zero_recoverable(self, d):
        r = d["recovery"]
        assert r["recoverable_from_source"] == 0
        assert r["recovered_gen_counter"] == {}

    def test_source_file_breakdown(self, d):
        bs = d["recovery"]["by_source_file"]
        assert bs["ai_zh_blindspots.jsonl"]["n"] == 102
        assert bs["ai_zh_big.jsonl"]["n"] == 65
        assert bs["ai_zh_blindspots_clean.jsonl"]["n"] == 30
        assert bs["ai_zh_styles.jsonl"]["n"] == 18
        assert bs["ai_zh_styles2.jsonl"]["n"] == 10
        assert sum(v["n"] for v in bs.values()) == 225

    def test_no_source_file_has_a_real_model_field(self, d):
        for fname, e in d["recovery"]["by_source_file"].items():
            assert e["file_has_real_model_field"] is False, fname
            assert e["file_model_values"] == [], fname

    def test_prompt_family_rationale_is_recorded(self, d):
        bs = d["recovery"]["by_source_file"]
        assert bs["ai_zh_big.jsonl"]["prompt_family_values"] == ["qwen-style"]
        assert "提示族标签" in bs["ai_zh_big.jsonl"]["reason"]
        assert "无 model/src 字段" in bs["ai_zh_blindspots.jsonl"]["reason"]

    def test_lookup_misses_are_counted_not_hidden(self, d):
        """16 条按归一化文本没对上源文件 —— 必须显式记数，不许假装全匹配。"""
        assert d["recovery"]["unmatched_rows"] == 16
        bs = d["recovery"]["by_source_file"]
        assert bs["ai_zh_big.jsonl"]["matched_rows"] == 50
        assert bs["ai_zh_blindspots.jsonl"]["matched_rows"] == 102


class TestRebuildDoesNotFixIt:
    def test_both_arms_have_same_ai_side(self, d):
        arms = d["arms_ai_side"]
        a1 = arms["A1_prefix160"]
        a2 = arms["A2_prefix160_plus_staged313"]
        assert a1["pool"] == 1535 and a2["pool"] == 1610
        assert a1["ai_rows"] == a2["ai_rows"] == 868
        assert a1["unknown_gen_total"] == a2["unknown_gen_total"] == 211
        assert a1["unknown_share"] == a2["unknown_share"] == 0.2431

    def test_per_class_unknown_unchanged_by_arm(self, d):
        arms = d["arms_ai_side"]
        for c in CLASSES:
            assert (arms["A1_prefix160"]["genres"][c]["unknown_gen"]
                    == arms["A2_prefix160_plus_staged313"]["genres"][c]["unknown_gen"]), c
        assert arms["A1_prefix160"]["genres"]["formal"]["unknown_gen"] == 70

    def test_caveat_says_rebuild_does_not_fix_provenance(self, d):
        joined = " ".join(d["caveats"])
        assert "重建中文切分的决定不改变这笔债" in joined


class TestGate8Verdict:
    def test_all_four_classes_invalid(self, d):
        s = d["gate8_zh_status"]
        assert s["valid_claims"] == []
        assert set(s["invalid_claims"]) == set(CLASSES)
        assert d["affected_claims"] == list(CLASSES)
        for c in CLASSES:
            assert d["frozen"]["genres"][c]["cross_generator_claim_valid"] is False, c

    def test_holdout_generator_infeasible_everywhere(self, d):
        f = d["holdout_generator_feasible"]
        for c in CLASSES:
            assert f[c]["feasible"] is False, c
        assert f["descriptive"]["known_generators_in_test"] == {
            "Qwen3-VL-30B-A3B": 19, "Qwen2.5-1.5B-OV-GPU": 26}
        assert f["descriptive"]["unknown_in_test"] == 15
        for c in ("formal", "instructional", "colloquial"):
            assert "只有 1 个" in f[c]["reason"]

    def test_fix_paths_named(self, d):
        joined = " ".join(d["what_would_fix_it"])
        assert "ov_qwen1.5b" in joined
        assert "剔掉" in joined
        assert "第二生成器" in joined or "第二个生成器" in joined


class TestDataRecomputeAgrees:
    """防陈旧产物：JSON 的冻结数字必须与盘上切分现算的一致。"""

    def test_recompute_from_frozen_split(self, d):
        if not os.path.exists(os.path.join(FROZEN, "test.jsonl")):
            pytest.skip("无本地中文冻结切分")
        rows = []
        for s in ("train", "val", "test"):
            for line in open(os.path.join(FROZEN, s + ".jsonl"), encoding="utf-8"):
                if line.strip():
                    rows.append(json.loads(line))
        ai = [r for r in rows if int(r["is_ai"]) == 1]
        assert len(rows) == d["frozen"]["rows"]
        assert len(ai) == d["frozen"]["ai_rows"]
        assert sum(1 for r in ai if r.get("model") in ("?", "", None)) == d["frozen"]["unknown_gen_total"]
        for c in CLASSES:
            sub = [r for r in ai if r["top"] == c]
            assert len(sub) == d["frozen"]["genres"][c]["ai_rows_total"], c
            unk = sum(1 for r in sub if r.get("model") in ("?", "", None))
            assert unk == d["frozen"]["genres"][c]["unknown_gen"], c


class TestNoApprovalLanguageAndScope:
    def test_no_approval_words(self, d):
        blob = json.dumps(d["frozen"], ensure_ascii=False) + json.dumps(d["gate8_zh_status"], ensure_ascii=False)
        for bad in ("✅", "已达标", "建议立项", "已通过"):
            assert bad not in blob, "审计里出现批准字样: %s" % bad

    def test_declared_read_only(self, d):
        assert d["read_only"] is True
        assert d["wrote_only"] == "docs/zh_ai_provenance_audit.json"
        joined = " ".join(d["caveats"])
        assert "未改 genre_v9_zh" in joined
        assert "弱证据" in joined

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        for bad in ("np.save", "np.savez", "joblib.dump", "pickle.dump", "to_pickle", ".write("):
            assert bad not in src, "只读脚本不得落盘: %s" % bad
        writes = re.findall(r'open\(([^,]+),\s*"w"', src)
        assert writes, "找不到写 JSON 的地方"
        assert set(w.strip() for w in writes) == {"A.out"}

    def test_help_exits_zero(self):
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=120)
        assert r.returncode == 0, r.stderr
        assert "门禁 8" in r.stdout

    def test_help_survives_cp1252_console(self):
        """CI 的 windows runner 是 cp1252 控制台：__main__ 不 reconfigure 就会 UnicodeEncodeError。

        回检#57 首推 CI run 51932840454 三个 windows 任务就是这么红的（1 failed/639 passed），
        本地中文 UTF-8 终端看不出来 —— 这条守卫在本地就把它按住。
        """
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=120, env=env)
        assert r.returncode == 0, "cp1252 控制台下 __main__ 打印崩了:\n%s" % r.stderr[-800:]
        assert "UnicodeEncodeError" not in r.stderr
