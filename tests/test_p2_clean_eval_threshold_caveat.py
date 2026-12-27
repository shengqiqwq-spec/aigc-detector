# -*- coding: utf-8 -*-
"""`docs/p2_clean_eval.json` 的 cross_generator 必须带「阈值口径」注（回检#60，§1.52）

起因（§1.33 E 查出、§1.50/#58 量化）：`p2_clean_eval.cross_generator` 的判定阈值 `cthr`
是 `pick_threshold(拟合内预测)` 的 **in-sample** 阈值，系统性偏松 —— 同一 keep 拟合、同一批
held 行只把 `cthr` 换成 5 折 oof：formal 100%→97.62%(42)、**descriptive 96%→82.67%(75)**，
且 descriptive 的 in-sample 阈值 0.12 在 oof 真人上放过 5.56%（>5% 目标线）。

§1.51 把口径只写进了**人读的**指标卡（`docs/P2_DESCRIPTIVE_SPECIALIST.md`，且加了
「每一处 96.00% 所在行必须带口径标记」的守卫），而这份「唯一发布依据」的**机读** JSON
里的 `cross_generator` 还是裸的（只有 held_out_generator / n / recall / valid）——
任何脚本或下游读者拿到的就是「96% valid=true」，和 §1.15 B 那个占位符 `?` 的假跨生成器结论
是同一类缺陷（文档改了口径、机读产物没改）。

本文件锁死：
1. 有 cross_generator 的文体必须带 `threshold_method` + `threshold_caveat`；
2. caveat 里的每个数字必须与 `docs/p2_cross_generator_thr_preview.json` **逐位一致**（不手写）；
3. 这层标注**不许动指标**：recall/n/valid、四文体 F1/FPR、claim_gate 一个字都不许变；
4. `cross_generator=None` 的文体（instructional / colloquial）不得被塞进空 caveat；
5. 生成脚本必须真的去读那份预演 JSON（不是把 82.67 / 0.9762 抄进代码）。
"""
import json
import os

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
PREV = os.path.join(ROOT, "docs", "p2_cross_generator_thr_preview.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_clean_eval.py")

pytestmark = pytest.mark.skipif(
    not (os.path.exists(CLEAN) and os.path.exists(PREV)),
    reason="p2_clean_eval.json / p2_cross_generator_thr_preview.json 未生成")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def clean():
    return _load(CLEAN)


@pytest.fixture(scope="module")
def prev():
    return _load(PREV)


@pytest.fixture(scope="module")
def spec(clean):
    return clean["sections"]["specialist"]


@pytest.fixture(scope="module")
def src():
    with open(SCRIPT, encoding="utf-8") as f:
        return f.read()


class TestCaveatPresent:
    @pytest.mark.parametrize("g", ["formal", "descriptive"])
    def test_declared_cross_generator_carries_threshold_caveat(self, spec, g):
        cg = spec[g]["cross_generator"]
        assert cg is not None
        assert cg["threshold_method"] == "in_sample_pick_threshold"
        cav = cg["threshold_caveat"]
        for k in ("issue", "preview", "rule", "decision_pending",
                  "cthr_in_sample", "cthr_oof", "recall_oof", "recall_drop_pp",
                  "oof_human_fpr_at_cthr_in", "oof_human_fpr_at_cthr_oof",
                  "recall_at_frozen_specialist_thr"):
            assert k in cav, f"{g}.threshold_caveat 缺 {k}"
        assert "in-sample" in cav["issue"] and "偏松" in cav["issue"]
        assert "oof" in cav["rule"]
        assert cav["preview"] == "docs/p2_cross_generator_thr_preview.json"
        assert "拍板" in cav["decision_pending"]
        assert "preview_missing" not in cav

    @pytest.mark.parametrize("g", ["instructional", "colloquial"])
    def test_null_cross_generator_stays_null(self, spec, g):
        # 这两类本来就不宣称跨生成器（held<8 / 单生成器）→ 不得凭空塞一个空 caveat
        assert spec[g]["cross_generator"] is None

    def test_top_level_pointer(self, clean):
        t = clean["cross_generator_threshold_caveat"]
        assert t["preview"] == "docs/p2_cross_generator_thr_preview.json"
        assert "oof" in t["rule"]
        assert "拍板" in t["decision_pending"]
        assert "in-sample" in t["what"]
        assert t["annotated_at"].startswith("2026-12-27 12:00")


class TestCaveatNumbersMatchPreview:
    @pytest.mark.parametrize("g", ["formal", "descriptive"])
    def test_every_number_comes_from_preview_json(self, spec, prev, g):
        cav = spec[g]["cross_generator"]["threshold_caveat"]
        p = prev["genres"][g]
        assert cav["cthr_in_sample"] == p["cthr_in_sample"]
        assert cav["cthr_oof"] == p["cthr_oof"]
        assert cav["recall_oof"] == p["recall_oof"]
        assert cav["recall_drop_pp"] == p["recall_drop_pp_oof_minus_in"]
        assert cav["oof_human_fpr_at_cthr_in"] == p["oof_human_fpr_at_cthr_in"]
        assert cav["oof_human_fpr_at_cthr_oof"] == p["oof_human_fpr_at_cthr_oof"]
        assert cav["recall_at_frozen_specialist_thr"] == p["recall_frozen_specialist_thr"]
        # caveat 里的 in-sample 数必须就是本 JSON 的 recall（标的是同一格）
        assert cav["cthr_in_sample"] < cav["cthr_oof"]
        assert p["recall_in_sample"] == spec[g]["cross_generator"]["recall"]

    def test_the_two_numbers_everyone_quotes(self, spec):
        f = spec["formal"]["cross_generator"]
        d = spec["descriptive"]["cross_generator"]
        assert f["recall"] == 1.0 and f["n"] == 42
        assert f["threshold_caveat"]["recall_oof"] == 0.9762
        assert f["threshold_caveat"]["recall_drop_pp"] == -2.38
        assert d["recall"] == 0.96 and d["n"] == 75
        assert d["threshold_caveat"]["recall_oof"] == 0.8267
        assert d["threshold_caveat"]["recall_drop_pp"] == -13.33
        # descriptive 的 in-sample 阈值在 oof 真人上越线（5.56% > 5%）
        assert d["threshold_caveat"]["oof_human_fpr_at_cthr_in"] == 0.0556
        assert d["threshold_caveat"]["oof_human_fpr_at_cthr_oof"] == 0.0

    def test_top_level_under_oof_matches_preview_summary(self, clean, prev):
        assert clean["cross_generator_threshold_caveat"]["under_oof"] == \
            prev["summary"]["under_oof"]


class TestNothingElseMoved:
    def test_valid_and_n_untouched(self, spec):
        for g in ("formal", "descriptive"):
            cg = spec[g]["cross_generator"]
            assert cg["valid"] is True
            assert cg["n"] == {"formal": 42, "descriptive": 75}[g]
            assert cg["held_out_generator"] == \
                {"formal": "qwen2.5-1.5b", "descriptive": "Qwen2.5-1.5B-OV-GPU"}[g]
            assert "reason" not in cg          # valid 行不该带作废理由

    def test_published_descriptive_metrics_untouched(self, spec, clean):
        d = spec["descriptive"]
        assert d["test_n"] == 141 and d["n_ai"] == 82 and d["n_human"] == 59
        assert d["specialist_thr"] == 0.49
        assert d["specialist"]["f1"] == pytest.approx(0.9878, abs=5e-5)
        assert d["specialist"]["fpr"] == pytest.approx(1 / 59, abs=1e-12)
        assert d["verdict"] == "✅通过" and d["claim_eligible"] is True

    def test_four_genre_verdicts_untouched(self, spec):
        # formal 是门禁 1 没过（Δ+0.0192），另两个是 n_ai<30 观察 —— 这层标注不许碰判定
        assert spec["formal"]["verdict"] == "❌F1不足"
        assert spec["instructional"]["verdict"] == "⚠️观察(n_ai<30,不得立项)"
        assert spec["colloquial"]["verdict"] == "⚠️观察(n_ai<30,不得立项)"
        assert spec["instructional"]["n_ai"] == 13
        assert spec["colloquial"]["n_ai"] == 16

    def test_claim_gate_untouched(self, clean):
        cg = clean["claim_gate"]
        assert cg["eligible_genres"] == ["descriptive"]
        assert set(cg["observation_only"]) == {"formal", "instructional", "colloquial"}
        assert "当前 1 个" in cg["p3_precondition"]

    def test_provenance_caveats_still_empty(self, clean):
        # §1.18 修完后的状态：不许因为本轮标注又长出 invalid 列表
        assert clean["provenance_caveats"]["cross_generator_invalid_genres"] == []

    def test_router_section_untouched(self, clean):
        r = clean["sections"]["router"]
        assert r["acc_ai"] == 0.9878 and r["acc_human"] == 0.9683


class TestGeneratedNotHardcoded:
    def test_script_reads_preview_json(self, src):
        assert "CG_PREVIEW" in src
        assert "p2_cross_generator_thr_preview.json" in src
        assert "def load_cg_preview" in src
        assert "def attach_threshold_caveat" in src
        # 字符串被拆成 chr() 拼装的那个是打印列；这里的 caveat 生成必须是函数调用
        assert "attach_threshold_caveat(cross, g, pv_genres)" in src

    def test_no_hardcoded_caveat_numbers(self, src):
        # 数字只能来自预演 JSON，不能抄进脚本（否则预演重跑后两份会静默分叉）
        for lit in ("0.8267", "0.9762", "82.67", "97.62", "0.0556", "-13.33", "-2.38"):
            assert lit not in src, f"p2_clean_eval.py 硬编码了 caveat 数字 {lit}"

    def test_script_still_writes_own_output_only(self, src):
        assert src.count("json.dump(") == 1
        assert "open(OUT, \"w\"" in src
