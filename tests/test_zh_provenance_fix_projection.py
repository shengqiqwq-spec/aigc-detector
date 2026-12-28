# -*- coding: utf-8 -*-
"""中文门禁 8 的债「修 ①/②」只读投影（scripts/zh_provenance_fix_projection.py）。

回检#66：§1.49 列了三条修法却从没量过收益。本投影在内存里算「225 条 `?` 用本地
Qwen2.5-1.5B 重生成并标真生成器（修 ①）」/「整批剔掉（修 ②）」之后，按
p2_clean_eval 自身的 held 规则各式还能不能出「留出生成器」结论。守：

1. 冻结盘点（1551 / 883 / 668 / 225；train 134 / val 32 / test 59）。
2. 修 ①：3/4 类过 n>=30（formal 31 / instructional 32 / descriptive 41），colloquial 18 不过。
3. 修 ① 拟合侧 AI 只有 ~50 条（formal 53 / instructional 49 / descriptive 50）；
   英文已发布数字的同一格是 36（formal）/ 27（descriptive）。
4. 修 ②：4 类全不可宣称（3 类 keep 侧 AI=0，descriptive n=26<30）。
5. JSON 与盘上冻结切分重算一致；无批准字样；不得顶替主人拍板。
"""
import collections
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "zh_provenance_fix_projection.json")
SCRIPT = os.path.join(ROOT, "scripts", "zh_provenance_fix_projection.py")
FROZEN = os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh")
EN_DIR = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
CLASSES = ("colloquial", "descriptive", "formal", "instructional")
LOCAL_GEN = "Qwen2.5-1.5B-OV-GPU"
VL = "Qwen3-VL-30B-A3B"

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="zh_provenance_fix_projection.json 未生成")


@pytest.fixture(scope="module")
def d():
    return json.load(open(OUT, encoding="utf-8"))


class TestFrozenOverview:
    def test_totals(self, d):
        f = d["frozen_overview"]
        assert (f["rows"], f["ai_rows"], f["human_rows"]) == (1551, 883, 668)
        assert f["unknown_gen_total"] == 225

    def test_unknown_by_split(self, d):
        assert d["frozen_overview"]["unknown_by_split"] == {"train": 134, "val": 32, "test": 59}

    def test_unknown_per_genre(self, d):
        s = d["scenarios"]
        assert {g: sum(s[g]["frozen"]["unknown_by_split"].values()) for g in CLASSES} == {
            "colloquial": 31, "descriptive": 59, "formal": 77, "instructional": 58}

    def test_min_ai_and_local_gen_declared(self, d):
        assert d["min_ai_for_claim"] == 30
        assert d["local_generator_used_for_projection"]["name"] == LOCAL_GEN
        assert "ov_qwen1.5b" in d["local_generator_used_for_projection"]["path"]


class TestFix1Projection:
    def test_which_genres_clear_n30(self, d):
        assert d["summary"]["fix1_clears_n30"] == ["descriptive", "formal", "instructional"]

    def test_colloquial_still_below(self, d):
        assert d["summary"]["fix1_still_below_n30"] == {"colloquial": 18}
        s = d["scenarios"]["colloquial"]["fix1_regenerate_unknown_local_gen"]
        assert s["shortfall_to_30"] == 12
        assert s["clears_n30"] is False

    def test_held_generator_and_n_held(self, d):
        assert d["summary"]["fix1_held_by_genre"] == {
            "colloquial": VL, "descriptive": LOCAL_GEN, "formal": VL, "instructional": VL}
        s = d["scenarios"]
        assert {g: s[g]["fix1_regenerate_unknown_local_gen"]["n_held"] for g in CLASSES} == {
            "colloquial": 18, "descriptive": 41, "formal": 31, "instructional": 32}

    def test_fit_side_ai_row_counts(self, d):
        assert d["summary"]["fix1_keep_ai_by_genre"] == {
            "colloquial": 20, "descriptive": 50, "formal": 53, "instructional": 49}

    def test_rows_replaced_declared(self, d):
        s = d["scenarios"]["formal"]["fix1_regenerate_unknown_local_gen"]
        assert s["rows_text_replaced"] == 77
        assert "重测" in s["note"]


class TestFix2Projection:
    def test_no_genre_claimable(self, d):
        assert d["summary"]["fix2_claimable"] == []

    def test_single_generator_classes_have_zero_fit_ai(self, d):
        assert d["summary"]["fix2_keep_ai_by_genre"] == {
            "colloquial": 0, "descriptive": 50, "formal": 0, "instructional": 0}

    def test_descriptive_fix2_below_30(self, d):
        s = d["scenarios"]["descriptive"]["fix2_drop_unknown_rows"]
        assert s["n_held"] == 26 and s["clears_n30"] is False
        assert s["enters_p2_clean_eval"] is True


class TestEnglishReference:
    def test_english_fit_side_is_thin_too(self, d):
        assert d["summary"]["english_published_fit_ai_side"] == {"formal": 36, "descriptive": 27}

    def test_english_fit_ai_by_gen(self, d):
        e = d["english_reference"]
        assert e["formal"]["fit_ai_by_gen"] == {
            "qwen2.5-1.5b": 164, "qwen15": 17, VL: 19}
        assert e["descriptive"]["fit_ai_by_gen"] == {VL: 27, LOCAL_GEN: 325}
        assert e["formal"]["held_out_generator"] == "qwen2.5-1.5b"
        assert e["formal"]["n_held"] == 42
        assert e["descriptive"]["n_held"] == 75


class TestDataRecomputeAgrees:
    def test_recompute_zh(self, d):
        if not os.path.exists(os.path.join(FROZEN, "test.jsonl")):
            pytest.skip("无本地中文冻结切分")
        counts = collections.defaultdict(collections.Counter)
        for s in ("train", "val", "test"):
            for line in open(os.path.join(FROZEN, s + ".jsonl"), encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if int(r["is_ai"]) != 1:
                    continue
                gen = str(r.get("gkey") or "").split("|")[-1]
                if gen in ("?", "", "none", "None", "unknown", "nan"):
                    counts[s][r["top"]] += 1
        s = d["scenarios"]
        for g in CLASSES:
            assert counts["test"][g] == s[g]["frozen"]["unknown_by_split"]["test"], g
            assert counts["train"][g] == s[g]["frozen"]["unknown_by_split"]["train"], g
            assert counts["val"][g] == s[g]["frozen"]["unknown_by_split"]["val"], g

    def test_recompute_en(self, d):
        p = os.path.join(EN_DIR, "test.jsonl")
        if not os.path.exists(p):
            pytest.skip("无本地英文切分")
        te = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        fitted = collections.Counter()
        for sp in ("train", "val"):
            for line in open(os.path.join(EN_DIR, sp + ".jsonl"), encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["top"] == "formal" and int(r["is_ai"]) == 1:
                    fitted[str(r.get("gkey") or "").split("|")[-1]] += 1
        assert dict(fitted) == d["english_reference"]["formal"]["fit_ai_by_gen"]
        n_held = sum(1 for r in te if r["top"] == "formal" and int(r["is_ai"]) == 1
                     and str(r.get("gkey") or "").endswith("|qwen2.5-1.5b"))
        assert n_held == d["english_reference"]["formal"]["n_held"] == 42


class TestScopeAndLanguage:
    def test_not_a_claim(self, d):
        assert "不是结论" in d["summary"]["not_a_claim"]
        assert "claim_valid" in d["summary"]["not_a_claim"]
        assert "拍板" in d["summary"]["not_a_claim"]

    def test_no_approval_words(self, d):
        blob = json.dumps(d["scenarios"], ensure_ascii=False) + json.dumps(
            d["summary"], ensure_ascii=False)
        for bad in ("✅", "建议立项", "已通过", "已达标"):
            assert bad not in blob, "投影里出现批准字样: %s" % bad

    def test_declared_read_only_and_untouched(self, d):
        assert d["read_only"] is True
        assert d["wrote_only"] == "docs/zh_provenance_fix_projection.json"
        joined = " ".join(d["caveats"]) + " " + " ".join(d["untouched"])
        assert "未改 genre_v9_zh" in joined
        assert "docs/p2_clean_eval.json" in d["untouched"]

    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        for bad in ("np.save", "np.savez", "joblib.dump", "pickle.dump", "to_pickle"):
            assert bad not in src, "只读脚本不得落盘: %s" % bad
        writes = re.findall(r'open\(([^,]+),\s*"w"', src)
        assert writes and set(w.strip() for w in writes) == {"OUT"}


class TestCli:
    def test_help_exits_zero(self):
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=120)
        assert r.returncode == 0, r.stderr
        assert "门禁 8" in r.stdout

    def test_help_survives_cp1252_console(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=120, env=env)
        assert r.returncode == 0, "cp1252 控制台下 __main__ 打印崩了:\n%s" % r.stderr[-800:]
        assert "UnicodeEncodeError" not in r.stderr

    @pytest.mark.skipif(not os.path.exists(os.path.join(FROZEN, "train.jsonl")),
                        reason="CI 无本地中文冻结切分，--check 要读数据")
    def test_check_reports_consistent(self):
        r = subprocess.run([sys.executable, SCRIPT, "--check"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=180)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "一致" in r.stdout
