# -*- coding: utf-8 -*-
"""`CONTRIBUTING.md` / `SECURITY.md` 两份仓库级文档的对账（回检#76，§1.64）

这两份文档挂在 GitHub 首页给贡献者和报告漏洞的人看，却从没进过任何审计：
`p4_docs_audit` 只扫 README / README_EN / MODEL_CARD，`p4_walkthrough_verify` 只扫 5 份入门文档，
`history_docs_audit` 只扫 5 份历史叙述文档，`ability_boundary_audit` 只管能力边界说明。

本轮查出两条真漂移：

  * 贡献指南把核心依赖写成 **sklearn**（中文「核心功能只用 sklearn」/ 英文 "only sklearn for detect"），
    而 `requirements.txt` 的生效依赖只有 `numpy`，CI 有专门的 `numpy-only` job 证明这件事，
    README 也写「运行时只需要 numpy」—— 一个来贡献的人读到指南会以为核心必须留 sklearn；
  * 「特别欢迎的贡献」表第一行中英不是同一件事：中文 `GPT-4 / 文心 / 豆包`，英文 `GPT-4 / Claude / Gemini`。

修法：两处措辞对齐到 numpy 口径、中英清单统一成 `GPT-4 / Claude / Gemini / 文心 / 豆包`；
**不动任何数字**（CI 矩阵 3.11/3.13/3.14、Apache 2.0、命令路径都对得上）。

SECURITY.md 的四条特有风险本轮逐条实测（全部属实）：JSON/HTML/代码/重复文本返回
`error` 而不是猜分数、`ckpt/` 里 0 个 `.pkl`/`.joblib`、`src/serve.py` 默认 `127.0.0.1`、
`scripts/export_fast.py` 确实读 `.pkl`；README 的「已知限制」「文体覆盖」两处也都在。

JSON 是文档对账产物，`not_a_claim` 写死，不是能力结论。
"""
import copy
import importlib.util
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "scripts", "contributing_security_audit.py")
AUDIT = os.path.join(ROOT, "docs", "contributing_security_audit.json")
FOUND = os.path.join(ROOT, "docs", "contributing_security_audit_found.json")
CONTRIB = os.path.join(ROOT, "CONTRIBUTING.md")


def _script():
    spec = importlib.util.spec_from_file_location("contributing_security_audit", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(p):
    return open(p, encoding="utf-8", errors="replace").read()


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("contributing_security_audit.json 未生成（scripts/contributing_security_audit.py）")
    return json.load(open(AUDIT, encoding="utf-8"))


@pytest.fixture(scope="module")
def found():
    if not os.path.exists(FOUND):
        pytest.skip("contributing_security_audit_found.json 未生成（修复前快照）")
    return json.load(open(FOUND, encoding="utf-8"))


class TestDefectWasFound:
    def test_two_defects_open_before_fix(self, found):
        ids = {d["id"] for d in found["defects"] if d["present_now"]}
        assert ids == {"core_dep_contradicts_numpy_only", "welcome_table_zh_en_mismatch"}

    def test_found_core_dep_evidence(self, found):
        cd = found["core_dep"]
        assert cd["requirements_active"] == ["numpy"]
        assert cd["readme_claim"] == "numpy"
        assert cd["doc_zh_claim"] == "sklearn" and cd["doc_en_claim"] == "sklearn"
        assert cd["match"] is False

    def test_found_table_evidence(self, found):
        row = found["welcome_table"]["pairs"][0]
        assert row["zh_generators"] != row["en_generators"]
        assert "文心" in row["zh_generators"] and "Claude" in row["en_generators"]
        assert found["welcome_table"]["ok"] is False


class TestNowResolved:
    def test_no_defect_still_present(self, rep):
        assert [d["id"] for d in rep["defects"] if d["present_now"]] == []
        assert rep["verdict"] == "ok"

    def test_core_dep_now_matches_requirements(self, rep):
        cd = rep["core_dep"]
        assert cd["doc_zh_claim"] == cd["doc_en_claim"] == cd["readme_claim"] == "numpy"
        assert cd["requirements_active"] == ["numpy"]
        assert cd["match"] is True
        assert cd["numpy_only_proven"] is True  # 实跑：numpy-only 路径能检测、非散文返回 error

    def test_welcome_table_parity(self, rep):
        t = rep["welcome_table"]
        assert t["ok"] is True and t["rows"] is True
        row = t["pairs"][0]
        assert row["zh_generators"] == row["en_generators"]
        assert row["generators_match"] is True
        assert len(t["zh_labels"]) == len(t["en_labels"]) == 5

    def test_doc_text_no_longer_names_sklearn_as_core(self):
        t = _text(CONTRIB)
        assert "核心功能只用 sklearn" not in t
        assert "only sklearn for detect" not in t
        assert "核心功能只需要 numpy" in t


class TestEnvironmentClaims:
    def test_ci_matrix_matches_docs(self, rep):
        env = rep["env"]
        assert env["ci_matrix"]["python"] == ["3.11", "3.13", "3.14"]
        assert sorted(env["doc_ci_py_zh"]) == sorted(env["ci_matrix"]["python"])
        assert sorted(env["doc_ci_py_en"]) == sorted(env["ci_matrix"]["python"])
        assert env["matrix_matches_zh"] and env["matrix_matches_en"]

    def test_python_floor_is_the_ci_minimum(self, rep):
        assert rep["env"]["doc_floor_zh"] == rep["env"]["doc_floor_en"] == "3.11"
        assert rep["env"]["floor_is_ci_min"] is True

    def test_license_consistent(self, rep):
        lic = rep["license"]
        assert lic["license_file_is_apache2"] and lic["doc_zh_apache2"] and lic["doc_en_apache2"]

    def test_documented_commands_and_paths_exist(self, rep):
        cmd = rep["commands"]
        assert cmd["info_cmd_in_doc"] and cmd["pytest_cmd_in_doc"] and cmd["devreq_cmd_in_doc"]
        assert all(cmd["paths_exist"].values())
        assert cmd["clone_slug"] == cmd["repo_name"] == "aigc-detector"


class TestSecurityClaims:
    def test_security_section_all_verified(self, rep):
        sec = rep["security"]
        assert sec["ok"] is True
        assert sec["advisory_slug_matches_repo"] is True
        assert sec["export_fast_reads_pkl"] is True
        assert sec["serve_defaults_loopback"] is True
        assert sec["ships_no_pickle"] is True and sec["shipped_pkl_joblib"] == []
        assert sec["readme_has_known_limits"] and sec["readme_has_genre_coverage"]

    def test_non_prose_returns_error_not_a_score(self, rep):
        probe = rep["security"]["errors_instead_of_guessing"]
        assert probe["ran"] is True
        assert probe["all_error"] is True
        got = {k: v["error"] for k, v in probe["probes"].items()}
        assert set(got) == {"json", "html", "code", "repeat"}
        assert all(got.values())


class TestScopeAndShape:
    def test_scope_is_the_two_repo_level_docs(self, rep):
        assert rep["scope"] == ["CONTRIBUTING.md", "SECURITY.md"]
        assert rep["doc_lines"]["CONTRIBUTING.md"] > 100 and rep["doc_lines"]["SECURITY.md"] > 40

    def test_not_a_claim_and_reads_only(self, rep):
        assert rep.get("reads_only") is True
        assert "not_a_claim" in rep and "文档对账产物" in rep["not_a_claim"]

    def test_recompute_matches_disk(self, rep):
        """重跑 build() 必须与磁盘一致（generated_at 除外）—— 文档一改，守卫先红。"""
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
        assert r.stdout and "contributing_security_audit" in r.stdout

    def test_check_mode_does_not_write(self):
        before = open(AUDIT, "rb").read()
        r = subprocess.run([sys.executable, SRC, "--check"], capture_output=True,
                           timeout=300, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout[-500:]
        assert "CHECK ok" in r.stdout
        assert open(AUDIT, "rb").read() == before

    def test_script_reads_the_docs_and_hardcodes_no_present_flag(self):
        src = _text(SRC)
        assert "np.save" not in src and "pickle.dump" not in src
        # 缺陷状态由实时解析算，不许写死（"present_now": True 不应出现在源码里）
        assert '"present_now": True' not in src
        # 依赖声明的正则必须在（否则改文档就测不出来）
        for pat in ("核心功能只[用需]", "for detect", "运行时只需要", "AI texts from"):
            assert pat in src, pat
