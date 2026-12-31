# -*- coding: utf-8 -*-
"""`CHANGELOG.md` 对账守卫（回检#79，§1.66）

21 份受跟踪 markdown 里最后一份没人管的：`CHANGELOG.md` 既不在 `p4_docs_audit`
（README/README_EN/MODEL_CARD）、也不在 `p4_walkthrough_verify`（5 份入门文档）、
`history_docs_audit`（5 份历史叙述）、`ability_boundary_audit`、`contributing_security_audit`、
`github_templates_audit`（.github 三份模板）的 scope 里。

本轮查出的一条真漂移：**`v0.5.0` 一节写「纯 numpy 准确率 0.9535」，README 模型矩阵
的现测值是 0.9524 并注明「0.9535 是加形态守卫前的口径」** —— 回检#38（§1.44 D2）
只改了 README，CHANGELOG 那行没跟着改。修法：v0.5.0 那行补一句现测口径，数字不改。
修复前证据在 `docs/changelog_audit_found.json`。

另外两条只是观察、不算缺陷：历史条目日期 2026-11-21 没有对应 git 提交（开源整理时
历史被压平）；`新增 14 项测试` 是增量，不能进测试条数单调性比较。
"""
import copy
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "scripts", "changelog_audit.py")
AUDIT = os.path.join(ROOT, "docs", "changelog_audit.json")
FOUND = os.path.join(ROOT, "docs", "changelog_audit_found.json")
CHANGELOG = os.path.join(ROOT, "CHANGELOG.md")
README = os.path.join(ROOT, "README.md")


def _script():
    spec = importlib.util.spec_from_file_location("changelog_audit", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(p):
    return open(p, encoding="utf-8", errors="replace").read()


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("changelog_audit.json 未生成（scripts/changelog_audit.py）")
    return json.load(open(AUDIT, encoding="utf-8"))


@pytest.fixture(scope="module")
def found():
    if not os.path.exists(FOUND):
        pytest.skip("changelog_audit_found.json 未生成（--found 修复前快照）")
    return json.load(open(FOUND, encoding="utf-8"))


class TestDefectWasFound:
    def test_one_defect_open_before_fix(self, found):
        ids = {d["id"] for d in found["defects"] if d.get("present_now")}
        assert ids == {"v050_router_accuracy_stale"}
        assert found["verdict"] == "DEFECTS"

    def test_found_evidence(self, found):
        ra = found["router_accuracy"]
        assert ra["changelog_value"] == "0.9535"
        assert ra["readme_current"] == "0.9524"
        assert ra["readme_notes_old_value"] is True   # README 已注明旧口径
        assert ra["changelog_notes_current"] is False  # CHANGELOG 当时没跟
        assert ra["present_now"] is True

    def test_found_other_checks_clean(self, found):
        # 修前除了那一条，路径引用/版本序/测试条数/未发布数字都干净
        assert found["path_refs_summary"]["n_unresolved"] == 0
        assert found["version_order_ok"] is True
        assert found["test_counts_monotonic"] is True


class TestCurrentState:
    def test_clean_now(self, rep):
        assert rep["defects_still_present"] == []
        assert rep["verdict"] == "ok"
        assert rep["router_accuracy"]["present_now"] is False
        assert rep["router_accuracy"]["changelog_notes_current"] is True

    def test_changelog_carries_both_numbers_and_scope(self, rep):
        txt = _text(CHANGELOG)
        line = rep["router_accuracy"]["changelog_line"]
        window = "\n".join(txt.split("\n")[line - 1:line + 3])
        assert "0.9535" in window
        assert rep["router_accuracy"]["readme_current"] in window
        assert ("守卫" in window) and ("口径" in window)
        assert "0.9524" in _text(README)

    def test_scope(self, rep):
        assert rep["scope"]["file"] == "CHANGELOG.md"
        assert rep["scope"]["n_sections"] == 21
        assert rep["scope"]["n_released"] == 20
        assert rep["version_order_ok"] is True

    def test_dates_observation_only(self, rep):
        d = rep["dates"]
        assert set(d["section_dates_without_git_commit"]) <= set(d["section_dates"])
        # git 依赖字段在不同 clone 深度下会变 → 只断言解释在场，不断言具体日期
        assert "压平" in d["note"] or "观察" in d["note"]

    def test_path_refs(self, rep):
        s = rep["path_refs_summary"]
        assert s["n_refs"] == 30
        assert s["n_unresolved"] == 0
        assert s["n_exempt"] == 4
        assert sum(s["by_how"].values()) == s["n_refs"]
        assert {e["ref"] for e in rep["path_refs_exempt"]} == {
            "humanize_llm.py", "humanize_auto.py", "start_llama_server.bat", "style_features.py",
        }
        for e in rep["path_refs_exempt"]:
            assert len(e["reason"]) >= 8

    def test_test_count_claims(self, rep):
        assert rep["test_counts_monotonic"] is True
        assert max(rep["test_counts_by_version"].values()) == 178
        assert rep["current_baseline"] and rep["current_baseline"] > 178
        added = [c for c in rep["test_count_claims"] if c["kind"] == "added"]
        assert len(added) == 1 and added[0]["count"] == 14

    def test_unreleased_numbers_match_artifacts(self, rep):
        checks = rep["unreleased_number_checks"]
        for k, v in checks.items():
            if isinstance(v, dict) and "in_text" in v:
                assert v["in_text"] is True, k
        assert checks["cg_together_with_n"]["in_sample_with_n"] is True
        assert checks["cg_together_with_n"]["oof_with_n"] is True
        assert checks["desc_recall_frac"]["artifact_value"] == "81/82"
        assert checks["desc_fpr_frac"]["artifact_value"] == "1/59"

    def test_not_a_claim_flag(self, rep):
        assert "不得当能力数字引用" in rep["not_a_claim"]
        assert rep["reads_only"] is True


class TestScriptDiscipline:
    def test_recompute_matches_disk(self, rep):
        mod = _script()
        a, _ = mod.build()
        b, _ = mod.build()
        volatile = {"generated_at"}
        for k in volatile:
            a.pop(k, None)
            b.pop(k, None)
        for d in (a, b):
            d["dates"]["git_commit_dates"] = None
            d["dates"]["section_dates_without_git_commit"] = None
        cur = copy.deepcopy(rep)
        cur.pop("generated_at", None)
        cur["dates"]["git_commit_dates"] = None
        cur["dates"]["section_dates_without_git_commit"] = None
        assert a == b
        assert a == cur

    def test_no_hardcoded_findings(self):
        # 数字必须从产物现算：只扫「代码」部分（docstring 里写的是给人读的证据）
        src = _text(SRC)
        body = src.split('"""', 2)[-1]
        for lit in ["0.9524", "0.9878", "81/82", "1/59", "0.9375", "96.00", "82.67"]:
            assert lit not in body, lit

    def test_only_writes_own_json(self):
        src = _text(SRC)
        for bad in ["np.save", "joblib", "pickle.dump", "json.dump(out, open"]:
            assert bad not in src
        assert "FOUND = " in src and "OUT = " in src
        assert len(re.findall(r'open\(target, "w"', src)) == 1

    def test_check_and_help(self):
        py = sys.executable
        r = subprocess.run([py, SRC, "--check"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout + r.stderr
        r = subprocess.run([py, SRC, "--help"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        assert r.returncode == 0
        assert "CHANGELOG" in r.stdout
        assert "wrote" not in r.stdout

    def test_tracked_uses_utf8_decoding(self):
        # CI 的 Windows runner locale 是 cp1252：`git ls-files` 的 UTF-8 中文路径
        # 若不用 encoding="utf-8" 解码，整份 tracked 集合会变空 → 26 条引用全判 unresolved
        mod = _script()
        tracked = mod._tracked()
        if not tracked:
            pytest.skip("本环境没有 git")
        assert "docs/能力边界说明.md" in tracked
        assert "scripts/changelog_audit.py" in tracked

    def test_check_ignores_git_dependent_dates(self):
        mod = _script()
        cur = json.load(open(AUDIT, encoding="utf-8"))
        other = copy.deepcopy(cur)
        other["dates"]["git_commit_dates"] = ["1999-01-01"]
        other["dates"]["section_dates_without_git_commit"] = []
        other["generated_at"] = "1999-01-01T00:00:00"
        assert mod._strip_volatile(cur) == mod._strip_volatile(other)

    def test_help_survives_cp1252_console(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SRC, "--help"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env=env)
        assert r.returncode == 0, r.stderr
