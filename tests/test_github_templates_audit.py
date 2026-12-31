# -*- coding: utf-8 -*-
"""`.github/` 三份贡献者模板的对账（回检#77，§1.65）

仓库里最后一组从没进过任何审计的受跟踪 markdown 是 `.github/` 的 PR 模板与两份 issue 模板：
`p4_docs_audit` 只扫 README / README_EN / MODEL_CARD，`p4_walkthrough_verify` 只扫 5 份入门文档，
`history_docs_audit` 只扫 5 份历史叙述文档，`ability_boundary_audit` 只管能力边界说明，
`contributing_security_audit`（回检#76）只管 CONTRIBUTING / SECURITY。

本轮查出两条真漂移：

  * PR 模板的依赖检查项写「核心功能保持零依赖」—— 而回检#76 刚把 CONTRIBUTING 改成
    numpy 口径、`requirements.txt` 生效依赖只有 `numpy`、CI 的 `numpy-only` job 专门证明它；
  * PR 模板检查清单缺 CI 排在 pytest 之前的 `ruff` lint 那一步 —— 照模板做的人本地全绿、CI 仍会红。

修法：PR 模板依赖行改成 numpy 口径 + 检查清单补一行 lint 命令（逐字取自 `ci.yml`）；**不动任何数字**。
修复前证据留在 `docs/github_templates_audit_found.json`。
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
SRC = os.path.join(ROOT, "scripts", "github_templates_audit.py")
AUDIT = os.path.join(ROOT, "docs", "github_templates_audit.json")
FOUND = os.path.join(ROOT, "docs", "github_templates_audit_found.json")
PR = os.path.join(ROOT, ".github", "PULL_REQUEST_TEMPLATE.md")
BUG = os.path.join(ROOT, ".github", "ISSUE_TEMPLATE", "bug_report.md")
CI = os.path.join(ROOT, ".github", "workflows", "ci.yml")


def _script():
    spec = importlib.util.spec_from_file_location("github_templates_audit", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(p):
    return open(p, encoding="utf-8", errors="replace").read()


def _ci_cmd(kind):
    txt = _text(CI)
    pat = r"^\s*run:\s*(ruff check[^\n]*)$" if kind == "lint" else r"^\s*run:\s*(pytest[^\n]*)$"
    m = re.search(pat, txt, re.M)
    return m.group(1).strip() if m else None


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("github_templates_audit.json 未生成（scripts/github_templates_audit.py）")
    return json.load(open(AUDIT, encoding="utf-8"))


@pytest.fixture(scope="module")
def found():
    if not os.path.exists(FOUND):
        pytest.skip("github_templates_audit_found.json 未生成（修复前快照 --found）")
    return json.load(open(FOUND, encoding="utf-8"))


class TestDefectWasFound:
    def test_two_defects_open_before_fix(self, found):
        ids = {d["id"] for d in found["defects"] if d["present_now"]}
        assert ids == {"pr_template_dep_claims_zero_dep", "pr_template_missing_lint_step"}

    def test_found_dep_evidence(self, found):
        pt = found["pr_template"]
        assert pt["dep_flags"]["zero_dep_claim"] is True
        assert pt["dep_flags"]["mentions_core_dep"] is False
        assert "核心功能保持零依赖" in pt["dep_line"]
        assert found["requirements_active"] == ["numpy"]

    def test_found_lint_step_missing(self, found):
        pt = found["pr_template"]
        assert pt["lint_step_present"] is False
        assert pt["lint_cmd_expected"] == _ci_cmd("lint")
        assert pt["pytest_cmd_matches_ci"] is True  # pytest 那步本来就对得上


class TestNowResolved:
    def test_no_defect_still_present(self, rep):
        assert [d["id"] for d in rep["defects"] if d["present_now"]] == []
        assert rep["verdict"] == "ok"

    def test_pr_dep_line_now_numpy_scoped(self, rep):
        pt = rep["pr_template"]
        assert pt["dep_flags"]["zero_dep_claim"] is False
        assert pt["dep_flags"]["mentions_core_dep"] is True
        t = _text(PR)
        assert "核心功能保持零依赖" not in t
        assert "核心功能运行时只需要 numpy" in t

    def test_pr_lint_step_matches_ci_exactly(self, rep):
        assert rep["pr_template"]["lint_step_present"] is True
        cmd = _ci_cmd("lint")
        assert cmd and cmd in _text(PR)  # 逐字等于 ci.yml 里的那条

    def test_pr_pytest_step_matches_ci_exactly(self, rep):
        assert rep["pr_template"]["pytest_cmd_matches_ci"] is True
        cmd = _ci_cmd("pytest")
        assert cmd and cmd in _text(PR)


class TestEnvironmentClaims:
    def test_bug_report_python_list_matches_ci_matrix(self, rep):
        bug = rep["bug_report"]
        assert bug["python_list_matches_ci"] is True
        assert sorted(bug["python_list"]) == sorted(bug["ci_matrix_python"])
        m = re.search(r"^\s*python-version:\s*\[([^\]]+)\]", _text(CI), re.M)
        ci_py = sorted(x.strip().strip('"').strip("'") for x in m.group(1).split(",") if x.strip())
        assert sorted(bug["python_list"]) == ci_py

    def test_numpy_probe_command_works(self, rep):
        bug = rep["bug_report"]
        assert bug["numpy_probe_ok"] is True
        npr = bug["numpy_probe"]
        assert npr["rc"] == 0 and npr["version_ok"] is True
        # 原始版本号不许进 JSON：本机 numpy 2.4.6 / CI 2.6.0 会让 --check 跨环境必红
        # （回检#77 推送后 CI run 52945425548 5/6 test job 就是这么挂的）
        assert "out" not in npr and "version" not in npr
        assert set(npr) == {"ran", "rc", "version_ok"}

    def test_torch_question_matches_optional_tier(self, rep):
        bug = rep["bug_report"]
        assert bug["asks_torch"] is True
        assert bug["torch_is_optional"] is True
        assert bug["asks_torch_consistent"] is True

    def test_feature_request_template_is_valid(self, rep):
        f = rep["feature_request"]
        assert f["is_valid_frontmatter"] is True
        assert f["has_scene_section"] and f["has_expect_section"]
        assert _text(BUG).startswith("---")  # bug 模板也有 frontmatter

    def test_all_backtick_path_refs_exist(self, rep):
        assert all(rep["path_refs"].values())


class TestScopeAndShape:
    def test_scope_is_three_github_templates(self, rep):
        assert rep["scope"] == [".github/PULL_REQUEST_TEMPLATE.md",
                                ".github/ISSUE_TEMPLATE/bug_report.md",
                                ".github/ISSUE_TEMPLATE/feature_request.md"]
        assert all(rep["files_present"].values())
        assert rep["file_lines"]["PULL_REQUEST_TEMPLATE.md"] > 10

    def test_not_a_claim_and_reads_only(self, rep):
        assert rep.get("reads_only") is True
        assert "not_a_claim" in rep and "对账产物" in rep["not_a_claim"]

    def test_recompute_matches_disk(self, rep):
        """重跑 build() 必须与磁盘一致（generated_at 除外）—— 模板一改，守卫先红。"""
        cur = _script().build()[0]
        a, b = copy.deepcopy(cur), copy.deepcopy(rep)
        a.pop("generated_at", None)
        b.pop("generated_at", None)
        assert a == b


class TestScriptHygiene:
    def test_help_exits_zero_under_cp1252(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SRC, "--help"], capture_output=True,
                           env=env, timeout=120, encoding="utf-8", errors="replace")
        assert r.returncode == 0
        assert r.stdout and "github_templates_audit" in r.stdout

    def test_check_mode_does_not_write(self):
        before = open(AUDIT, "rb").read()
        r = subprocess.run([sys.executable, SRC, "--check"], capture_output=True,
                           timeout=300, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout[-500:]
        assert "CHECK ok" in r.stdout
        assert open(AUDIT, "rb").read() == before

    def test_script_hardcodes_no_present_flag(self):
        src = _text(SRC)
        assert "np.save" not in src and "pickle.dump" not in src
        assert '"present_now": True' not in src
        for pat in ("ruff check", "零依赖", "pytest", "python-version"):
            assert pat in src, pat
