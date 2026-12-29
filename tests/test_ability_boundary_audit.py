# -*- coding: utf-8 -*-
"""`docs/能力边界说明.md` 的对账（回检#70，§1.60）

这份文档被 README 引用两次（第 13 行「两个口径的诚实对比」、第 147 行「85–100%」），
但它既不在 `p4_docs_audit` 的 scope（README / README_EN / MODEL_CARD）里，也不在
`p4_walkthrough_verify` 的 5 份入门文档里 —— 从来没对过账。

本轮 `scripts/ability_boundary_audit.py` → `docs/ability_boundary_audit.json` 只读对账：

  * 口径 A 英文行（11160 条）与 README 当前表**逐位一致**（98.87% / 0.32% → F1 0.9910 可复算）；
  * 口径 A **中文行与 README 当前表不一致**（6105 条 / 99.18% / 0.36% / F1 0.9941 vs
    README 6031 条 / 97.42% / 1.17%；发布报告 `report.json` 是 F1 0.9823 / ind_n 6108），
    那组数字全仓**无机读产物**，且文档自己给的 n / 召回 / 误报 能反推出同一个 F1（不是笔误）；
  * 口径 B 四行 = `scripts/binary_filehold.py` 每次留出一个 AI 文件**重训**再测的读数
    （不是发布权重、无盘上 JSON、不可复测）；文档点名的 `source_filehold.py` 已不在仓库；
  * 文档与 README 已补口径（数字一个没改，沿用 §1.59 的做法）。

这不是新能力结论 —— JSON 里 `not_a_claim` 写死了。
"""
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "scripts", "ability_boundary_audit.py")
AUDIT = os.path.join(ROOT, "docs", "ability_boundary_audit.json")
DOC = os.path.join(ROOT, "docs", "能力边界说明.md")
README = os.path.join(ROOT, "README.md")
ZH_REPORT = os.path.join(ROOT, "ckpt", "detector_zh_final", "report.json")


def _script():
    spec = importlib.util.spec_from_file_location("ability_boundary_audit", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(path):
    return open(path, encoding="utf-8").read()


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("ability_boundary_audit.json 未生成（scripts/ability_boundary_audit.py）")
    return json.load(open(AUDIT, encoding="utf-8"))


def _row(rep, lang):
    return next(c for c in rep["readme_comparison"] if c["lang"] == lang)


class TestAuditShape:
    def test_header(self, rep):
        assert "回检#70" in rep["audited_at"]
        assert rep["reads_only"] is True
        assert "不发布任何新能力数字" in rep["not_a_claim"]
        assert rep["doc"] == "docs/能力边界说明.md"

    def test_counts(self, rep):
        s = rep["summary"]
        assert s["tier_a_rows"] == 2 and s["tier_b_rows"] == 4
        assert len(rep["claimed_tier_a"]) == 2 and len(rep["claimed_tier_b"]) == 4

    def test_doc_numbers_live_equal_json(self, rep):
        """文档改了数字而审计没重跑 → 这条红（两边不许各自漂）。"""
        mod = _script()
        live = mod.parse_doc(DOC)
        assert live["tier_a"] == rep["claimed_tier_a"]
        assert live["tier_b"] == rep["claimed_tier_b"]
        assert live["py_refs"] == [r["ref"] for r in rep["scripts_referenced"]]


class TestReadmeComparison:
    def test_en_row_matches_readme(self, rep):
        en = _row(rep, "en")
        assert en["matches_readme"] is True
        assert en["doc"]["n"] == en["readme_row"]["n_total"] == 11160
        assert en["f1_reconstructable"] is True
        assert abs(en["doc"]["f1"] - en["readme_f1_implied"]) <= 0.0005

    def test_zh_row_conflicts_with_readme(self, rep):
        zh = _row(rep, "zh")
        assert zh["matches_readme"] is False
        assert zh["doc"]["n"] != zh["readme_row"]["n_total"]
        assert abs(zh["doc"]["recall_pct"] - zh["readme_row"]["recall_pct"]) > 1.0
        assert abs(zh["doc"]["fpr_pct"] - zh["readme_row"]["fpr_pct"]) > 0.5
        assert zh["readme_f1_gap"] > 0.01
        # 不是笔误：文档自己那组数字能反推回同一个 F1
        assert zh["f1_reconstructable"] is True
        assert abs(zh["doc"]["f1"] - zh["derived"]["f1_from_counts"]) <= 0.0005

    def test_zh_row_has_no_machine_readable_artifact(self, rep):
        a = rep["artifacts"]
        assert a["zh_artifact_in_repo"] is False
        assert a["tier_b_artifact_in_repo"] is False
        assert "tier_a_zh" not in a["hits"]
        assert "tier_b_short" not in a["hits"]
        assert rep["summary"]["tier_a_zh_artifact_in_repo"] is False

    def test_shipped_zh_report_differs_from_doc_row(self, rep):
        s = rep["shipped_zh"]
        assert s["model"] == "zh_v12_short_aug"
        assert abs(s["f1"] - 0.9823) <= 0.0005
        assert s["ind_n"] == 6108
        zh = _row(rep, "zh")
        assert zh["doc"]["n"] != s["ind_n"]
        assert zh["doc"]["f1"] != s["f1"]


class TestTierBHarness:
    def test_dead_script_reference_recorded(self, rep):
        assert rep["summary"]["dead_script_refs"] == ["source_filehold.py"]
        ref = next(r for r in rep["scripts_referenced"] if r["name"] == "source_filehold.py")
        assert ref["exists"] is False and ref["on_disk"] == [] and ref["tracked"] == []

    def test_binary_filehold_is_the_live_harness(self, rep):
        h = rep["tier_b_harness"]
        assert h["same_file_list"] is True
        assert h["script_files"] == h["doc_files"] == [
            "ai_zh_modern2.jsonl", "ai_zh_short2.jsonl", "ai_zh_vl30b2.jsonl", "ai_en_npu2.jsonl"]
        assert h["retrains_per_file"] is True
        assert h["is_shipped_weights"] is False
        assert "source_filehold.py" in h["note"]

    def test_source_filehold_really_absent(self):
        for dp, dn, fn in os.walk(ROOT):
            parts = dp.split(os.sep)
            if ".git" in parts or ".local" in parts:
                continue
            assert "source_filehold.py" not in fn, "source_filehold.py 又回来了？更新 §1.60 与审计脚本"


class TestCaveatsLanded:
    def test_doc_caveat_sits_next_to_tier_a_rows(self):
        lines = _text(DOC).split("\n")
        idx = [i for i, l in enumerate(lines) if l.startswith("- 英文 11160 条")]
        assert idx, "能力边界说明.md 的口径A 英文行不见了"
        window = "\n".join(lines[idx[0]:idx[0] + 12])
        assert "ability_boundary_audit.json" in window
        assert "6105" in window and "6031" in window
        assert "不可复测" in window
        assert "binary_filehold.py" in window

    def test_dead_ref_annotated_in_doc(self):
        text = _text(DOC)
        assert "source_filehold.py`（**已不在仓库**" in text

    def test_readme_pointer_carries_caveat(self):
        lines = _text(README).split("\n")
        idx = [i for i, l in enumerate(lines) if "85–100%" in l]
        assert idx, "README 的 85–100% 指针不见了"
        window = "\n".join(lines[idx[0]:idx[0] + 4])
        assert "ability_boundary_audit.json" in window
        assert "不可复测" in window
        assert "不是发布权重" in window

    def test_readme_doc_pointer_present(self):
        assert len(rep_refs()) == 2


def rep_refs():
    return [l for l in _text(README).split("\n") if "能力边界说明" in l]


class TestScriptContract:
    def test_script_does_not_hardcode_doc_numbers(self):
        src = _text(SRC)
        for lit in ("6105", "0.9941", "99.18", "85.2", "0.9910", "11160"):
            assert lit not in src, "审计脚本不许把文档数字抄成字面量: %s" % lit

    def test_script_read_only(self):
        src = _text(SRC)
        assert len(re.findall(r'open\([^)]*"w"', src)) == 1
        for bad in ("np.save", "joblib", "pickle.dump"):
            assert bad not in src

    def test_help_exits_zero_under_cp1252(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SRC, "--help"], capture_output=True,
                           env=env, timeout=90, encoding="utf-8", errors="replace")
        assert r.returncode == 0
        assert r.stdout and "ability_boundary_audit" in r.stdout
