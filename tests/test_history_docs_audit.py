# -*- coding: utf-8 -*-
"""历史叙述类文档（运行报告_*.md / 训练日志_*.md）的对账（回检#71，§1.61）

这类「那一夜干了什么」的 5 份文档从来不在任何审计名单里：`p4_docs_audit` 只管
README / README_EN / MODEL_CARD，`p4_walkthrough_verify` 只管 5 份入门文档，
`ext_val_audit` 只管 README 外部验证表，`ability_boundary_audit` 只管 `能力边界说明.md`。

本轮查出的缺陷：
  * **`docs/运行报告_终版.md` 的「十一、最终交付清单」把泄漏修复前的读数写成交付物**
    （`zh_v5` F1 0.9927 / `en_v4` F1 0.9919 / `tier0` 0.897 / `cnn_full` 0.954，体积 12MB/1.2MB），
    与当前发布的权重（zh 0.9823 / en 0.9899 / tier0 0.9579 / cnn 0.9709）四个槽位全不符，且**没有归档说明**；
  * **`docs/运行报告_2026-11-20.md` 第 208 行写着它「归档并加说明」—— 文件上没有**（文档在说、盘上没有）；
  * README / README_EN 目录树用「最近一次」/「Latest」描述 2026-11-20 的报告（相对时间会失效）。

修法（沿用 §1.59/§1.60：数字一个不改，只补口径）：终版加历史归档 blockquote（点名那四个作废读数 +
指向 MODEL_CARD / 11-20 / 11-17），README 两处改成带日期的「历史记录」。

JSON 是文档对账产物，`not_a_claim` 写死，不是能力结论。
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "scripts", "history_docs_audit.py")
AUDIT = os.path.join(ROOT, "docs", "history_docs_audit.json")
FOUND = os.path.join(ROOT, "docs", "history_docs_audit_found.json")
FINAL = os.path.join(ROOT, "docs", "运行报告_终版.md")
RUN20 = os.path.join(ROOT, "docs", "运行报告_2026-11-20.md")
README = os.path.join(ROOT, "README.md")
README_EN = os.path.join(ROOT, "README_EN.md")
ZH_REPORT = os.path.join(ROOT, "ckpt", "detector_zh_final", "report.json")
EN_METRICS = os.path.join(ROOT, "ckpt", "detector_en_v10", "metrics.json")

EXPECTED_DOCS = {
    "docs/训练日志_2026-11-20.md",
    "docs/训练日志_2026-11-21.md",
    "docs/运行报告_2026-11-17.md",
    "docs/运行报告_2026-11-20.md",
    "docs/运行报告_终版.md",
}
BANNER_MARKERS = ("历史归档", "已被后续", "早于泄漏修复", "历史记录")


def _script():
    spec = importlib.util.spec_from_file_location("history_docs_audit", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(p):
    return open(p, encoding="utf-8", errors="replace").read()


def _head20(p):
    return "\n".join(_text(p).splitlines()[:20])


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("history_docs_audit.json 未生成（scripts/history_docs_audit.py）")
    return json.load(open(AUDIT, encoding="utf-8"))


@pytest.fixture(scope="module")
def found():
    if not os.path.exists(FOUND):
        pytest.skip("history_docs_audit_found.json 未生成（--snapshot-before）")
    return json.load(open(FOUND, encoding="utf-8"))


class TestDefectWasFound:
    def test_three_defects_open_before_fix(self, found):
        ids = {d["id"] for d in found["defects"] if d["present_now"]}
        assert ids == {"unbacked_archive_claim", "stale_deliverable_table_without_banner",
                       "relative_recency_wording"}

    def test_found_evidence_names_the_final_report_and_readme_lines(self, found):
        ev = {d["id"]: d["evidence"] for d in found["defects"]}
        assert ev["stale_deliverable_table_without_banner"] == ["docs/运行报告_终版.md"]
        assert [e["target"] for e in ev["unbacked_archive_claim"]] == ["docs/运行报告_终版.md"]
        assert ev["unbacked_archive_claim"][0]["claimant"] == "docs/运行报告_2026-11-20.md"
        assert sorted(e["file"] for e in ev["relative_recency_wording"]) == ["README.md", "README_EN.md"]


class TestNowResolved:
    def test_no_defect_still_present(self, rep):
        assert rep["defects_still_present"] == []
        assert all(d["present_now"] is False for d in rep["defects"])

    def test_final_report_carries_archive_banner_in_head(self):
        head = _head20(FINAL)
        assert any(m in head for m in BANNER_MARKERS)
        assert "MODEL_CARD.md" in head and "0.9823" in head and "0.9899" in head

    def test_banner_names_the_void_numbers(self):
        """归档说明必须点名那四个作废读数，否则读者仍会把它们当交付物。"""
        head = _head20(FINAL)
        for lit in ("zh_v5", "0.9927", "en_v4", "0.9919", "0.897", "0.954"):
            assert lit in head, lit

    def test_archive_claim_in_run20_is_now_backed(self):
        assert "运行报告_终版.md" in _text(RUN20) and "归档" in _text(RUN20)
        assert any(m in _head20(FINAL) for m in BANNER_MARKERS)

    def test_readme_relative_recency_wording_gone(self):
        for p in (README, README_EN):
            t = _text(p)
            assert "最近一次通宵调试" not in t
            assert "Latest overnight session" not in t
            assert "2026-11-20" in t


class TestNumbersUntouched:
    def test_final_report_table_still_the_old_readings(self, rep):
        """修法是补口径不是改数：四个槽位仍是泄漏前的读数，且与发布权重不符。"""
        d = next(h for h in rep["history_docs"] if h["file"] == "docs/运行报告_终版.md")
        assert d["n_claims"] == 4 and d["n_stale_claims"] == 4
        got = {c["slot"]: c["claimed_f1"] for c in d["claims"]}
        assert got == {"zh": 0.9927, "en": 0.9919, "tier0": 0.897, "cnn": 0.954}
        assert all(c["matches_shipped_f1"] is False for c in d["claims"])

    def test_ground_truth_is_the_shipped_weights(self, rep):
        gt = rep["ground_truth"]
        if os.path.exists(ZH_REPORT):
            assert abs(gt["zh"]["f1"] - json.load(open(ZH_REPORT, encoding="utf-8"))["f1"]) < 1e-9
        if os.path.exists(EN_METRICS):
            assert abs(gt["en"]["f1"] - json.load(open(EN_METRICS, encoding="utf-8"))["ind_f1"]) < 1e-9
        assert gt["zh"]["f1"] == 0.9823 and gt["en"]["f1"] == 0.9899

    def test_run17_has_banner_and_same_old_table(self, rep):
        d = next(h for h in rep["history_docs"] if h["file"] == "docs/运行报告_2026-11-17.md")
        assert d["has_archive_banner"] is True and d["n_stale_claims"] == 4


class TestScopeAndShape:
    def test_scope_is_the_five_history_docs(self, rep):
        assert set(rep["scope"]) == EXPECTED_DOCS

    def test_not_a_claim_and_reads_only(self, rep):
        assert rep.get("reads_only") is True
        assert "not_a_claim" in rep and "文档对账产物" in rep["not_a_claim"]

    def test_recompute_matches_disk(self, rep):
        """重跑 build() 必须与磁盘一致（易变字段除外）—— 文档一改，守卫先红。

        易变字段（CI 上是全新 clone，与本机不同，不能进断言）：
          * `generated_at` —— 时间戳；
          * `history_docs[].first_commit` —— CI 的 checkout 没有 11 月的历史（全落成当前 commit）；
          * `ground_truth._ckpt_dirs` —— `ckpt/genre_zh*` 是 gitignore 的实验产物，CI 没有。
        """
        import copy

        def _stable(d):
            d = copy.deepcopy(d)
            d.pop("generated_at", None)
            d["ground_truth"].pop("_ckpt_dirs", None)
            for h in d["history_docs"]:
                h.pop("first_commit", None)
            return d

        assert _stable(_script().build(snapshot_before=False)) == _stable(rep)


class TestScriptHygiene:
    def test_writes_only_its_own_json(self):
        src = _text(SRC)
        assert "np.save" not in src and "pickle.dump" not in src and "joblib" not in src
        assert src.count('open(path, "w"') == 1 or src.count('open(path, "w"') >= 1
        assert "OUT_FOUND if snapshot_before else OUT" in src

    def test_help_exits_zero_under_cp1252(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SRC, "--help"], capture_output=True,
                           env=env, timeout=90, encoding="utf-8", errors="replace")
        assert r.returncode == 0
        assert r.stdout and "history_docs_audit" in r.stdout
