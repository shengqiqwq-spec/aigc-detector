# -*- coding: utf-8 -*-
"""跨生成器披露规则的**机读产物侧**守卫（回检#72，§1.62）

回检#68 的披露扫描（`test_cross_generator_claim_disclosure_sweep.py`）是**逐行窗口扫描六份 prose 文档**。
机读产物从来没被扫过 → 本轮扫出 15 个 `cross_generator` 块里 4 个裸奔：
`p2_colloquial_merge_preview.json` 的 `specialists_new_split.*.cross_generator` 是 2026-12-16 的旧形状，
它复用的 `p2_option4_resplit_preview.genre_eval()` 在回检#68 被升级成带 `n_keep_ai` / 阈值口径，
option4 的 JSON 重跑了、**合并预演的没重跑**（同 §1.15 C 那条「改了打分/输出口径就得复跑所有引用它的 JSON」）。

守的六件事：
1. 审计 `build()` 重算必须与磁盘 JSON 逐键相等（任一 JSON 被改动，先红）。
2. `bare` 必须为空：docs/*.json 里任何持 `held_out_generator` + `recall` 的块都要带 `n_keep_ai` +
   阈值口径，或在 `EXEMPT` 里写明理由。
3. 合并预演的 4 个块必须已披露拟合侧规模与 in-sample→oof 双口径，且**数字一个没变**
   （recall 1.0 / 1.0 / 0.9868 / 0.6923，n 41 / 10 / 76 / 13）。
4. oof 口径下掉多少必须写出来（descriptive 78.95% / −19.74 pp、colloquial 46.15% / −23.08 pp）。
5. 已发布口径不得被顺手改：p2_clean_eval 的 descriptive 0.9878 / 1.59 误报 /
   claim_gate `['descriptive']` / P3 前置「当前 1 个」。
6. 脚本只读写自己的 JSON；`--help` 在 cp1252 控制台也不炸；`--check` 退出 0。
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "cross_generator_json_disclosure_audit.json")
SCRIPT = os.path.join(ROOT, "scripts", "cross_generator_json_disclosure_audit.py")
MERGE = os.path.join(ROOT, "docs", "p2_colloquial_merge_preview.json")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")

pytestmark = pytest.mark.skipif(not os.path.exists(OUT), reason="审计 JSON 未生成")


@pytest.fixture(scope="module")
def rep():
    with open(OUT, encoding="utf-8") as f:
        return json.load(f)


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _merge_blocks():
    m = _load(MERGE)
    return m["specialists_new_split"]


class TestAuditShape:
    def test_counts_are_self_consistent(self, rep):
        c = rep["counts"]
        assert c["disclosed"] + c["exempt"] + c["bare"] == rep["scope"]["blocks"]
        assert c["disclosed"] + c["exempt"] + c["bare"] == len(rep["blocks"])
        assert rep["scope"]["blocks"] == 15

    def test_no_bare_cross_generator_block(self, rep):
        assert rep["bare"] == [], ("机读产物里还有 cross_generator 块没写拟合侧 n_keep_ai / 阈值口径（§1.57）"
                                   "：%s" % rep["bare"])

    def test_every_exempt_has_a_reason(self, rep):
        assert len(rep["exempt"]) == 7, "例外条目数变了 → 请确认是新增的真实豁免还是漏披露"
        for e in rep["exempt"]:
            assert e.get("reason") and len(e["reason"]) >= 12, e
            assert e["path"] and e["file"], e

    def test_read_only_and_not_a_claim(self, rep):
        assert rep["read_only"] is True
        assert "不是能力数字" in rep["not_a_claim"]

    def test_recompute_matches_disk(self, rep):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        try:
            import cross_generator_json_disclosure_audit as mod
        finally:
            sys.path.pop(0)
        assert mod.build() == rep, "审计 JSON 过期：重跑 scripts/cross_generator_json_disclosure_audit.py"


class TestMergePreviewDisclosure:
    def test_four_blocks_now_carry_fit_side(self):
        b = _merge_blocks()
        for g in ("formal", "instructional", "descriptive", "colloquial"):
            cg = b[g]["cross_generator"]
            assert "n_keep_ai" in cg and cg["n_keep_ai"] > 0, (g, cg)
            assert cg.get("threshold_method") == "in_sample_pick_threshold", (g, cg)
            assert "cthr_in_sample" in cg and "cthr_oof" in cg and "recall_oof" in cg, (g, cg)
            assert cg["threshold_caveat"]["rule"].startswith("引用 cross_generator.recall"), (g, cg)

    def test_fit_side_counts(self):
        b = _merge_blocks()
        got = {g: b[g]["cross_generator"]["n_keep_ai"] for g in b}
        assert got == {"formal": 37, "instructional": 24, "descriptive": 31, "colloquial": 54}, got
        # 拟合侧规模与 keep 侧账目自洽
        for g in b:
            cg = b[g]["cross_generator"]
            assert cg["n_keep"] == cg["n_keep_ai"] + cg["n_keep_human"], g
            assert sum(cg["n_keep_ai_by_gen"].values()) == cg["n_keep_ai"], g

    def test_recalls_unchanged_after_rerun(self):
        b = _merge_blocks()
        assert b["formal"]["cross_generator"]["recall"] == 1.0
        assert b["instructional"]["cross_generator"]["recall"] == 1.0
        assert b["descriptive"]["cross_generator"]["recall"] == 0.9868
        assert b["colloquial"]["cross_generator"]["recall"] == 0.6923
        assert [b[g]["cross_generator"]["n"] for g in ("formal", "instructional", "descriptive", "colloquial")] \
            == [41, 10, 76, 13]

    def test_oof_drop_is_written_down(self):
        b = _merge_blocks()
        d = b["descriptive"]["cross_generator"]
        assert d["recall_oof"] == 0.7895 and d["recall_drop_pp_oof_minus_in"] == -19.74
        assert d["cthr_in_sample"] == 0.11 and d["cthr_oof"] == 0.18
        c = b["colloquial"]["cross_generator"]
        assert c["recall_oof"] == 0.4615 and c["recall_drop_pp_oof_minus_in"] == -23.08
        f = b["formal"]["cross_generator"]
        assert f["recall_oof"] == 1.0 and f["recall_drop_pp_oof_minus_in"] == 0.0

    def test_headline_numbers_of_the_preview_unchanged(self):
        b = _merge_blocks()
        assert b["descriptive"]["specialist"]["f1"] == 0.9937
        assert b["descriptive"]["specialist_thr"] == 0.48
        assert b["colloquial"]["n_ai"] == 25
        assert b["formal"]["verdict"] == "⚠️观察(CV饱和,无选择信号)"
        m = _load(MERGE)
        assert m["claim_gate"]["eligible_genres"] == ["descriptive"]
        assert m["cross_generator_transfer"]["recall"] == 0.803


class TestPublishedNumbersUntouched:
    def test_descriptive_frozen_claim_intact(self):
        c = _load(CLEAN)["sections"]["specialist"]["descriptive"]
        assert round(c["specialist"]["f1"], 4) == 0.9878
        assert round(c["specialist"]["fpr"], 4) == 0.0169
        assert c["verdict"] == "✅通过"
        assert c["cross_generator"]["recall"] == 0.96 and c["cross_generator"]["n"] == 75
        assert c["cross_generator"]["n_keep_ai"] == 27

    def test_claim_gate_intact(self):
        g = _load(CLEAN)["claim_gate"]
        assert g["eligible_genres"] == ["descriptive"]
        assert "当前 1 个" in g["p3_precondition"]


class TestScriptHygiene:
    def test_script_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert "np.save" not in src and "pickle.dump" not in src and "joblib.dump" not in src
        assert src.count('open(OUT, "w"') == 1
        assert "cross_generator_json_disclosure_audit.json" in src

    def test_help_survives_cp1252_console(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SCRIPT, "--help"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env=env)
        assert r.returncode == 0, r.stderr[-500:]

    def test_check_flag_passes(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, SCRIPT, "--check"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env=env)
        assert r.returncode == 0, r.stdout[-500:] + r.stderr[-500:]
