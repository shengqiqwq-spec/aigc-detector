# -*- coding: utf-8 -*-
"""泄漏年代（genre_v7）产物口径守卫（回检#82，§1.69）

2026-12-13 §1.8 查实 `genre_v7` 的「分组留出」不成立（分组键把行下标拼进 hash →
21–52% 的 test 原文重复出现在 train）。该轮只给 `docs/p2_genre_specialist.json` 加了
`WARNING`，另两个同年代产物 + §5 SOP 基线表 + 两个生成脚本一直把泄漏数字当正常读数端出来。

本守卫锁死修复后的状态：三个 v7 JSON 都带警示字段、§5 表下 20 行内必须有 ⚠️ 泄漏口径
（且指向 §1.8 与 v8 干净口径）、两个脚本 docstring 不再声称「分组留出」、生成脚本里的
常量与 JSON 里存的那份逐字相同（重跑不会把提示丢掉）。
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
SRC = os.path.join(ROOT, "scripts", "leaky_era_surface_audit.py")
AUDIT = os.path.join(ROOT, "docs", "leaky_era_surface_audit.json")
FOUND = os.path.join(ROOT, "docs", "leaky_era_surface_audit_found.json")
PLAN = os.path.join(ROOT, "docs", "DEV_PLAN_GENRE_ROUTER.md")
BASE_JSON = os.path.join(ROOT, "docs", "p2_baseline_en.json")
CALIB_JSON = os.path.join(ROOT, "docs", "p2_threshold_calib.json")
SPEC_JSON = os.path.join(ROOT, "docs", "p2_genre_specialist.json")


def _mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _script():
    return _mod("leaky_era_surface_audit", "scripts/leaky_era_surface_audit.py")


def _text(p):
    return open(p, encoding="utf-8", errors="replace").read()


def _j(p):
    return json.load(open(p, encoding="utf-8"))


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("leaky_era_surface_audit.json 未生成（scripts/leaky_era_surface_audit.py）")
    return _j(AUDIT)


@pytest.fixture(scope="module")
def found():
    if not os.path.exists(FOUND):
        pytest.skip("leaky_era_surface_audit_found.json 未生成（--found 修复前快照）")
    return _j(FOUND)


EXPECTED_IDS = {
    "p2_baseline_en.json_no_caveat",
    "p2_threshold_calib.json_no_caveat",
    "dev_plan_s5_table_no_caveat",
    "p2_baseline_no_caveat",
    "p2_baseline_false_group_split_claim",
    "p2_threshold_calib_no_caveat",
}


class TestDefectsWereFound:
    def test_six_defects_open_before_fix(self, found):
        assert set(found["defects_still_present"]) == EXPECTED_IDS
        assert found["verdict"] == "DEFECTS"

    def test_found_control_was_already_caveated(self, found):
        js = {s["id"]: s for s in found["json_surfaces"]}
        assert js["docs/p2_genre_specialist.json"]["caveated"] is True
        assert js["docs/p2_baseline_en.json"]["has_warning"] is False
        assert js["docs/p2_threshold_calib.json"]["has_warning"] is False

    def test_found_doc_block_had_no_leak_mark(self, found):
        d = found["doc_surface"]
        assert d["found"] is True
        assert d["has_leak_mark"] is False
        assert d["refs_section_1_8"] is False

    def test_found_script_false_claim(self, found):
        sc = {s["id"]: s for s in found["script_surfaces"]}
        assert sc["scripts/p2_baseline.py"]["keeps_false_group_split_claim"] is True
        assert sc["scripts/p2_threshold_calib.py"]["mentions_leak"] is False


class TestCurrentState:
    def test_clean_now(self, rep):
        assert rep["defects_still_present"] == []
        assert rep["verdict"] == "ok"

    def test_all_three_json_caveated(self, rep):
        for s in rep["json_surfaces"]:
            assert s["caveated"] is True, s["id"]
            assert s["has_warning"] is True
            assert s["mentions_leak"] is True

    def test_json_fields_present_and_meaningful(self):
        for p in (BASE_JSON, CALIB_JSON):
            d = _j(p)
            assert d["leaky_split"] is True
            assert "v7" in d["SPLIT_WARNING"] and "重复" in d["SPLIT_WARNING"]
            assert "p2_clean_eval" in d["SPLIT_WARNING"]

    def test_control_json_kept_its_warning(self):
        d = _j(SPEC_JSON)
        assert "WARNING" in d and "v7" in d["WARNING"]

    def test_numbers_unchanged(self, rep):
        w = rep["numbers_unchanged_witness"]
        b = w["p2_baseline_en.json"]
        assert b["n"] == 882
        assert b["overall_fpr"] == 0.1644      # 16.4% 泄漏年代读数
        assert b["overall_f1"] == 0.915
        assert b["genres"] == ["colloquial", "descriptive", "formal", "instructional"]
        c = w["p2_threshold_calib.json"]
        assert c["overall_f1"] == 0.942
        assert c["overall_fpr"] == 0.0731
        assert c["thresholds"]["formal"] == 0.83
        # 现读 JSON 与见证值一致（只加字段没动数）
        assert round(_j(BASE_JSON)["overall"]["en"]["fpr"], 4) == b["overall_fpr"]
        assert round(_j(CALIB_JSON)["overall_calibrated"]["f1"], 3) == c["overall_f1"]

    def test_doc_s5_block_has_caveat(self, rep):
        d = rep["doc_surface"]
        assert d["found"] is True
        assert d["has_leak_mark"] is True
        assert d["refs_section_1_8"] is True
        assert d["points_to_clean_v8"] is True
        block = _script()._doc_block()["text"]
        assert "⚠️" in block and "泄漏" in block
        assert "16.4%" in block and "0.942" in block      # 表内数字仍在（没被删）
        assert "不能当门禁 2 的基准" in block

    def test_scripts_caveated_and_no_false_claim(self, rep):
        for s in rep["script_surfaces"]:
            assert s["caveated"] is True, s["id"]
            assert s["keeps_false_group_split_claim"] is False, s["id"]
        for rel in ("scripts/p2_baseline.py", "scripts/p2_threshold_calib.py",
                    "scripts/p2_genre_specialist.py"):
            assert "分组留出集(按生成器/来源分离)" not in _text(os.path.join(ROOT, rel))


class TestGeneratorKeepsCaveat:
    """重跑生成脚本不能把提示丢掉：常量逐字等于 JSON 里那份。"""

    def test_baseline_constant_matches_json(self):
        m = _mod("p2_baseline", "scripts/p2_baseline.py")
        assert _j(BASE_JSON)["SPLIT_WARNING"] == m.SPLIT_WARNING
        assert "SPLIT_WARNING" in _text(os.path.join(ROOT, "scripts", "p2_baseline.py")).split('"""', 2)[-1]

    def test_calib_constant_matches_json(self):
        m = _mod("p2_threshold_calib", "scripts/p2_threshold_calib.py")
        assert _j(CALIB_JSON)["SPLIT_WARNING"] == m.SPLIT_WARNING

    def test_calib_overall_no_longer_hardcoded(self):
        body = _text(os.path.join(ROOT, "scripts", "p2_threshold_calib.py")).split('"""', 2)[-1]
        for lit in ("0.915", "0.980", "0.164"):
            assert lit not in body, lit


class TestScriptDiscipline:
    def test_recompute_matches_disk(self, rep):
        mod = _script()
        a, _ = mod.build()
        b, _ = mod.build()
        a.pop("generated_at", None)
        b.pop("generated_at", None)
        cur = copy.deepcopy(rep)
        cur.pop("generated_at", None)
        assert a == b
        assert a == cur

    def test_no_hardcoded_findings(self):
        body = _text(SRC).split('"""', 2)[-1]
        for lit in ("0.1644", "0.915", "0.942", "21–52%", "16.4%"):
            assert lit not in body, lit

    def test_only_writes_own_json(self):
        src = _text(SRC)
        for bad in ("np.save", "joblib", "pickle.dump", "json.dump(out, open"):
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
        assert "genre_v7" in r.stdout
        assert "wrote" not in r.stdout

    def test_help_survives_cp1252_console(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SRC, "--help"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env=env)
        assert r.returncode == 0, r.stderr
