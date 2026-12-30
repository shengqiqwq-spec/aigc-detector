# -*- coding: utf-8 -*-
"""活文档 `docs/DEV_PLAN_GENRE_ROUTER.md` 的路径引用对账（回检#75，§1.63）

这份 3300 行的计划文档是每次回检必读的活文档（268 个路径引用），但它从没进过任何路径审计：
`p4_docs_audit` 的 scope 只有 README / README_EN / MODEL_CARD，`p4_walkthrough_verify` 只扫
5 份入门文档，`history_docs_audit` 只扫 5 份历史叙述文档。§1.45 在使用指南里抓出过 3 条死引用，
这里第一次把计划文档自己的引用全部解析一遍。

本轮只读结果：`scripts/dev_plan_refs_audit.py` → `docs/dev_plan_refs_audit.json`

  * 268 个引用：237 在仓（`git ls-files`）/ 19 仓外数据产物 / 1 仓外文件 / 11 缺；
  * 缺的 11 条全在 `EXEMPT` 表里带理由（已删脚本、从未入仓的 P0 探针、§8 的归档目标路径）；
  * **查出 1 条真死引用**：§5 P0 SOP 第 6 步写「输出 … + `label_map.json` + `stats.json`」，
    但 `scripts/build_genre_dataset.py` 是把 stats **内嵌进 `label_map.json`**（`{fine2top, stats}`），
    从没写过单独文件 → 已把那行改成「`label_map.json`（`fine2top` + 内嵌 `stats`）」。

这不是能力结论 —— JSON 里 `not_a_claim` 写死了。
"""
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "scripts", "dev_plan_refs_audit.py")
AUDIT = os.path.join(ROOT, "docs", "dev_plan_refs_audit.json")
DOC = os.path.join(ROOT, "docs", "DEV_PLAN_GENRE_ROUTER.md")
DATA_ROOT = os.environ.get("AIGC_DATA_DIR", "D:/ai_train/data")
ALLOWED_KINDS = {"deleted_historical", "never_committed", "outside_repo",
                 "future_target", "fixed_historical"}


def _script():
    spec = importlib.util.spec_from_file_location("dev_plan_refs_audit", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(path):
    return open(path, encoding="utf-8").read()


def _tracked():
    r = subprocess.run(["git", "-C", ROOT, "-c", "core.quotepath=false", "ls-files"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        pytest.skip("git 不可用")
    return set(x for x in r.stdout.split("\n") if x)


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("dev_plan_refs_audit.json 未生成（scripts/dev_plan_refs_audit.py）")
    return json.load(open(AUDIT, encoding="utf-8"))


def _sec_lines(text, start_re, stop_re):
    """返回 start_re 匹配行之后、stop_re 之前的所有行（不含标题行）。"""
    out, on = [], False
    for line in text.split("\n"):
        if re.match(start_re, line):
            on = True
            continue
        if on and re.match(stop_re, line):
            break
        if on:
            out.append(line)
    return out


class TestShape:
    def test_schema_and_flags(self, rep):
        for k in ("doc", "n_refs", "by_class", "per_section", "missing", "exempt",
                  "live_missing", "exempt_unused", "non_tracked", "env", "verdict",
                  "not_a_claim", "reads_only"):
            assert k in rep, k
        assert rep["doc"] == "docs/DEV_PLAN_GENRE_ROUTER.md"
        assert rep["reads_only"] is True
        assert "not_a_claim" in rep and len(rep["not_a_claim"]) > 20

    def test_doc_actually_exists_and_is_the_long_plan(self, rep):
        assert os.path.exists(DOC)
        assert len(_text(DOC).split("\n")) == rep["doc_lines"]

    def test_counts_add_up(self, rep):
        assert sum(rep["by_class"].values()) == rep["n_refs"]
        assert sum(rep["body_only"]["by_class"].values()) == rep["body_only"]["refs"]
        assert sum(v["refs"] for v in rep["per_section"].values()) == rep["n_refs"]
        assert len(rep["missing"]) <= rep["by_class"]["missing"]

    def test_regex_did_not_silently_shrink(self, rep):
        # 若有人改了文档的反引号写法（或正则被改窄），这两个下限会先红
        assert rep["n_refs"] >= 250
        assert rep["by_class"]["tracked"] >= 220

    def test_no_untracked_repo_refs(self, rep):
        # 仓工作区里有、但没进 git 的文件被当「存在」会让 CI 与本地分叉
        assert rep["repo_untracked_refs"] == []


class TestNoLiveDeadRef:
    def test_live_missing_empty_and_verdict_ok(self, rep):
        assert rep["live_missing"] == []
        assert rep["verdict"] == "ok"

    def test_every_missing_ref_carries_a_reasoned_exemption(self, rep):
        assert len(rep["exempt"]) == rep["by_class"]["missing"]
        for e in rep["exempt"]:
            assert e["kind"] in ALLOWED_KINDS, e["ref"]
            assert len(e["reason"]) >= 8, e["ref"]
            assert e["line_check_ok"] is True, e["ref"]
            assert e["lines"], e["ref"]

    def test_exempt_refs_really_are_not_in_the_repo(self, rep):
        # 文件被加回仓库（或改名回仓库）后，这条豁免就该删 —— 否则表会悄悄失效
        tr = _tracked()
        for e in rep["exempt"]:
            assert e["ref"] not in tr, e["ref"]
            assert os.path.basename(e["ref"]) not in {os.path.basename(x) for x in tr}, e["ref"]

    def test_exempt_table_has_no_dead_rows(self, rep):
        assert rep["exempt_unused"] == []

    def test_exempt_refs_stay_out_of_the_gate_and_sop_sections(self, rep):
        # §7 硬门禁 与 §5 各子项目 SOP（### P0..P4）引用的东西必须全解析：
        # 这里按文档原文再核一遍，不依赖 JSON 里的 section 字段
        text = _text(DOC)
        gate = "\n".join(_sec_lines(text, r"^## §7", r"^## §8"))
        sop = []
        for n in ("P0", "P1", "P2", "P3", "P4"):
            sop += _sec_lines(text, r"^### %s —" % n, r"^### |^## ")
        blob = gate + "\n" + "\n".join(sop)
        for e in rep["exempt"]:
            assert e["ref"] not in blob, (e["ref"], "门禁/SOP 里引用了被豁免的死引用")

    def test_non_tracked_refs_are_data_or_external_only(self, rep):
        for n in rep["non_tracked"]:
            assert n["class"] in ("data_artifact", "external_artifact"), n
            assert n["n_same_name"] >= 1
            if n["class"] == "data_artifact":
                assert n["path"].endswith((".jsonl", ".json", ".txt", ".csv")), n

    def test_section_coverage_includes_gate_and_review_log(self, rep):
        ps = rep["per_section"]
        assert ps.get("§7", {}).get("refs", 0) >= 1
        assert ps.get("§9", {}).get("refs", 0) >= 20
        assert ps.get("§P0", {}).get("missing", 0) == 0


class TestScriptContract:
    def test_check_mode_matches_disk(self):
        if not os.path.isdir(DATA_ROOT):
            pytest.skip("本地数据根不在（%s）" % DATA_ROOT)
        r = subprocess.run([sys.executable, SRC, "--check"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", cwd=ROOT)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "CHECK OK" in r.stdout

    def test_help_writes_nothing_and_exits_zero(self):
        before = os.path.getmtime(AUDIT) if os.path.exists(AUDIT) else None
        r = subprocess.run([sys.executable, SRC, "--help"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", cwd=ROOT)
        assert r.returncode == 0
        after = os.path.getmtime(AUDIT) if os.path.exists(AUDIT) else None
        assert before == after

    def test_help_survives_cp1252_console(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SRC, "--help"], capture_output=True,
                           env=env, cwd=ROOT)
        assert r.returncode == 0, r.stderr[:400]

    def test_script_writes_only_its_own_json(self):
        src = _text(SRC)
        assert "np.save" not in src and "pickle" not in src and "joblib" not in src
        assert src.count('open(OUT, "w"') == 1
        assert "AIGC_DATA_DIR" in src

    def test_module_reads_only(self, rep):
        # 重算一遍（不写盘）应当逐位等于磁盘产物；读数据失败就 skip（CI 无本地数据）
        if not os.path.isdir(DATA_ROOT):
            pytest.skip("本地数据根不在")
        mod = _script()
        out, verdict = mod.build()
        for k in ("n_refs", "by_class", "body_only", "per_section", "live_missing",
                  "exempt", "non_tracked", "verdict"):
            assert out[k] == rep[k], k
        assert "live_missing=0" in verdict

class TestDocStatesCurrentNumbers:
    """§1.63 写的数字必须永远等于 JSON 现算的数字（同 §1.44/§1.60 的「文档里每个数从 JSON 现读」约定）。"""

    def _sec(self):
        text = _text(DOC)
        return "\n".join(_sec_lines(text, r"^### 1\.63 ", r"^### |^## "))

    def test_section_63_quotes_current_counts(self, rep):
        # 正文口径（body_only）：剔掉只在 §9 回检记录行出现的引用 —— 否则每轮追加一行数字就过期
        body = rep["body_only"]
        sec = self._sec()
        assert "**正文口径 %d 个**反引号路径引用" % body["refs"] in sec
        assert "| **%d** |" % body["by_class"]["tracked"] in sec
        assert "| **%d** |" % body["by_class"]["missing"] in sec
        assert body["refs"] <= rep["n_refs"]

    def test_section_63_records_the_fixed_ref_and_p0_sop_drops_it(self, rep):
        sec = self._sec()
        assert "stats.json" in sec
        assert "fixed_historical" in sec
        p0 = "\n".join(_sec_lines(_text(DOC), r"^### P0 —", r"^### |^## "))
        assert "stats.json" not in p0, "P0 SOP 又写回了单独统计文件"
        assert "label_map.json" in p0
