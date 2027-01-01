# -*- coding: utf-8 -*-
"""`scripts/README.md` 对账守卫（回检#80，§1.67）

回检#79 把 `CHANGELOG.md` 对账掉之后，`git ls-files '*.md'` 的 21 份受跟踪 markdown
里只剩 `scripts/README.md` 还没有 scope owner。它是**代码索引**：读者拿它找脚本、
找产出目录、决定自训模型怎么接线上。

修前查出 4 条（`docs/scripts_readme_audit_found.json`）：
  1. 索引覆盖 31/77 —— 41% 的受跟踪脚本一行说明都没有（含所有回检审计脚本与
     导出器 `export_fast.py`）。
  2. 文件说明表 2 行产出目录写错：`train_zh_v7.py` 写 `detector_zh_final` 而脚本
     `OUT` 是 `detector_zh_v7`；`train_en_v8.py` 写「当前线上版本 → detector_en_v5」
     而 `OUT` 是 `detector_en_v8`、线上 `pred_en` 读的是 `detector_en_v10`。
  3. 「训练配置（当前线上版本）」表 6 项数字/名称与 ckpt 产物不一致（zh F1 0.9802
     → 0.9823、en F1 0.9905 → 0.9899、tier0 0.9144/Hashing+NB → 0.9579/Hashing+SGD、
     en C=10 → 30、en 特征 300k → 491,315）。
  4. 模型格式一段教读者「线上加载器优先读 `.pkl`、训练完请转换」，而仓库只发
     `fast.npz`/`fast_nb.npz`（tracked 0 个 pkl/joblib）、`model_zoo` 快路径先读 npz。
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
SRC = os.path.join(ROOT, "scripts", "scripts_readme_audit.py")
AUDIT = os.path.join(ROOT, "docs", "scripts_readme_audit.json")
FOUND = os.path.join(ROOT, "docs", "scripts_readme_audit_found.json")
README = os.path.join(ROOT, "scripts", "README.md")


def _script():
    spec = importlib.util.spec_from_file_location("scripts_readme_audit", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(p):
    return open(p, encoding="utf-8", errors="replace").read()


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("scripts_readme_audit.json 未生成（scripts/scripts_readme_audit.py）")
    return json.load(open(AUDIT, encoding="utf-8"))


@pytest.fixture(scope="module")
def found():
    if not os.path.exists(FOUND):
        pytest.skip("scripts_readme_audit_found.json 未生成（--found 修复前快照）")
    return json.load(open(FOUND, encoding="utf-8"))


class TestDefectsWereFound:
    def test_found_four_defects(self, found):
        assert set(found["defects_still_present"]) == {
            "undocumented_scripts", "table_output_dir_mismatch",
            "shipped_model_claim_stale", "pkl_priority_instruction_stale"}
        assert found["verdict"] == "DEFECTS"

    def test_found_coverage(self, found):
        cov = found["coverage"]
        assert cov["n_undocumented"] >= 31
        assert cov["uncovered_ratio"] > 0.35
        assert "export_fast.py" in cov["undocumented"]

    def test_found_out_dir_mismatch(self, found):
        bad = {i["script"]: i for i in found["script_out_dir_claims"]
               if i.get("checked") and i.get("ok") is False}
        assert set(bad) == {"train_zh_v7.py", "train_en_v8.py"}
        assert bad["train_zh_v7.py"]["actual"] == "detector_zh_v7"
        assert bad["train_en_v8.py"]["actual"] == "detector_en_v8"

    def test_found_shipped_mismatch_keys(self, found):
        keys = {m["key"] for m in found["shipped_config"]["mismatches"]}
        assert keys == {"zh_f1", "en_f1", "tier0_f1", "tier0_model", "en_C", "en_features"}
        for m in found["shipped_config"]["mismatches"]:
            assert m["claimed"] != m["truth"]
            assert m["source"].startswith("ckpt/")

    def test_found_pkl_instruction(self, found):
        pkl = found["pkl_instruction"]
        assert pkl["claims_pkl_priority"] is True
        assert pkl["n_tracked_pkl_joblib"] == 0
        assert pkl["loader_reads_npz_first"] is True
        assert pkl["present_now"] is True


class TestCleanNow:
    def test_no_defects(self, rep):
        assert rep["defects_still_present"] == []
        assert rep["verdict"] == "ok"

    def test_coverage_complete(self, rep):
        cov = rep["coverage"]
        assert cov["n_undocumented"] == 0
        assert cov["phantom"] == []
        assert cov["n_mentioned"] >= cov["n_on_disk"]

    def test_out_dirs_match_scripts(self, rep):
        checked = [i for i in rep["script_out_dir_claims"] if i.get("checked")]
        assert checked and all(i["ok"] for i in checked)
        assert {i["script"] for i in checked} >= {"train_zh_v7.py", "train_en_v8.py",
                                                 "train_tier0.py"}

    def test_shipped_config_all_ok(self, rep):
        claims = rep["shipped_config"]["claims"]
        assert rep["shipped_config"]["mismatches"] == []
        for k in ("zh_f1", "en_f1", "tier0_f1", "tier0_model", "zh_C", "en_C",
                  "zh_features", "en_features"):
            assert claims[k]["ok"] is True, k

    def test_pkl_instruction_gone(self, rep):
        assert rep["pkl_instruction"]["present_now"] is False
        text = _text(README)
        assert "优先读 `.pkl`" not in text
        assert "scripts/export_fast.py" in text

    def test_path_refs_resolve(self, rep):
        assert rep["path_refs_summary"]["n_unresolved"] == 0
        assert rep["path_refs_summary"]["n_refs"] >= 90

    def test_not_checked_keeps_unverifiable_counts(self, rep):
        items = " ".join(x["item"] for x in rep["not_checked"])
        assert "训练数据条数" in items
        assert rep["reads_only"] is True
        assert "不得当能力数字引用" in rep["not_a_claim"]


class TestScriptDiscipline:
    def test_recompute_matches_disk(self, rep):
        mod = _script()
        a, _ = mod.build()
        b, _ = mod.build()
        for d in (a, b):
            d.pop("generated_at", None)
        cur = copy.deepcopy(rep)
        cur.pop("generated_at", None)
        assert a == b
        assert a == cur

    def test_no_hardcoded_findings(self):
        # 数字必须从 ckpt 产物现算 —— 只扫代码部分（docstring 里是给人读的证据）
        src = _text(SRC)
        body = src.split('"""', 2)[-1]
        for lit in ["0.9823", "0.9899", "0.9802", "0.9905", "0.9579", "491315",
                    "491,315", "0.9144"]:
            assert lit not in body, lit

    def test_only_writes_own_json(self):
        # docstring 里提到 .joblib 是在讲现状；只扫代码部分
        src = _text(SRC)
        body = src.split('"""', 2)[-1]
        # `".joblib"` 作为后缀判断是用来数 tracked 的 pkl/joblib，不算写模型；
        # 要禁的是 import joblib / pickle / np.save / 直接写别的 JSON
        for bad in ["import joblib", "import pickle", "np.save", "pickle.dump",
                    "json.dump(out, open"]:
            assert bad not in body, bad
        assert "FOUND = " in src and "OUT = " in src
        assert len(re.findall(r'open\(target, "w"', src)) == 1

    def test_tier_report_matches_p4_docs_audit(self):
        # 两张审计表指向同一份产物，别各写一份漂开
        mod = _script()
        p4 = os.path.join(ROOT, "scripts", "p4_docs_audit.py")
        spec = importlib.util.spec_from_file_location("p4_docs_audit", p4)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        for tier, (rel, field) in mod.TIER_REPORT.items():
            assert m.TIER_REPORT[tier] == (rel, field), tier
            assert mod.SHIPPED_DIRS[tier] in rel

    def test_shipped_dirs_still_what_model_zoo_reads(self):
        mod = _script()
        zoo = _text(os.path.join(ROOT, "src", "model_zoo.py"))
        for tier, d in mod.SHIPPED_DIRS.items():
            assert f'"{d}"' in zoo, (tier, d)

    def test_check_and_help(self):
        py = sys.executable
        r = subprocess.run([py, SRC, "--check"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout + r.stderr
        before = os.path.getmtime(AUDIT)
        r = subprocess.run([py, SRC, "--help"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        assert r.returncode == 0
        assert "scripts/README.md" in r.stdout
        assert "wrote" not in r.stdout
        assert os.path.getmtime(AUDIT) == before

    def test_tracked_uses_utf8_decoding(self):
        mod = _script()
        tracked = mod._tracked()
        if not tracked:
            pytest.skip("本环境没有 git")
        assert "scripts/scripts_readme_audit.py" in tracked
        assert "docs/能力边界说明.md" in tracked

    def test_help_survives_cp1252_console(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SRC, "--help"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env=env)
        assert r.returncode == 0, r.stderr
