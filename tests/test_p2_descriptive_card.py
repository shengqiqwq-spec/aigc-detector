# -*- coding: utf-8 -*-
"""descriptive 分文体专用检测器「独立指标卡」的守卫测试（P2 SOP 第 6 步）

守五件事:
1. 卡是**生成的**、不是手写的：`scripts/p2_descriptive_card.py` 的 build() 重跑一遍必须与磁盘
   逐字节相同（防"改了 JSON 忘了重生成"→ §1.15 C 那个 18h 陈旧数字的同类问题）。
2. 卡上的数字必须与 `docs/p2_clean_eval.json` / `p2_claim_uncertainty.json` /
   `p2_descriptive_human_sim.json` / `p2_option4_resplit_preview.json` / ckpt report 逐位一致，
   而且必须带**样本量**（AI 82 / 人类 59）。
3. 不得过度宣称：误报 1/59 的 Wilson 上界 9.0% > 5% 必须写在卡上，"不能说「误报已证明 ≤5%」"
   这句话必须在；「不是 Turnitin」必须在。
4. 必须写清楚「未接入 detect()」「P3 前置当前 1 个」——不能读起来像已经上线。
5. 选项④（145 条入池重切）的数字必须标明是**预览**，不得与冻结口径混在一起。

只读 JSON，不需要 D:/ai_train 数据 —— 无数据的 CI 上照样跑。
"""
import importlib.util
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CARD = os.path.join(ROOT, "docs", "P2_DESCRIPTIVE_SPECIALIST.md")
GEN = os.path.join(ROOT, "scripts", "p2_descriptive_card.py")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
UQ = os.path.join(ROOT, "docs", "p2_claim_uncertainty.json")
SIM = os.path.join(ROOT, "docs", "p2_descriptive_human_sim.json")
OPT4 = os.path.join(ROOT, "docs", "p2_option4_resplit_preview.json")
PREV = os.path.join(ROOT, "docs", "p2_cross_generator_thr_preview.json")
REPORT = os.path.join(ROOT, "ckpt", "p2_descriptive", "report.json")

pytestmark = pytest.mark.skipif(
    not (os.path.exists(CARD) and os.path.exists(GEN)),
    reason="descriptive 指标卡或其生成脚本不存在",
)


def _load(path):
    return json.load(open(path, encoding="utf-8"))


@pytest.fixture(scope="module")
def card():
    return open(CARD, encoding="utf-8").read().replace("\r\n", "\n")


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("p2_descriptive_card", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCardIsGenerated:
    def test_marker_and_inputs(self, card):
        assert "由 `scripts/p2_descriptive_card.py` 生成" in card
        assert "不要手改" in card
        for name in ("p2_clean_eval.json", "p2_claim_uncertainty.json",
                     "p2_descriptive_human_sim.json", "p2_option4_resplit_preview.json",
                     "ckpt/p2_descriptive/report.json"):
            assert name in card, "卡里没写数字来源: %s" % name

    def test_regenerated_bytes_equal_file(self, gen, card):
        md = gen.build(gen.read_all()).replace("\r\n", "\n")
        assert md == card, "卡与 JSON 不一致：请复跑 scripts/p2_descriptive_card.py"

    def test_deterministic(self, gen):
        a = gen.build(gen.read_all())
        b = gen.build(gen.read_all())
        assert a == b

    def test_generator_only_reads(self, gen):
        """生成脚本只读 JSON、只写这一张卡：不得落 json/npz、不得训练。"""
        src = open(GEN, encoding="utf-8").read()
        for bad in ("json.dump", "np.save", "pickle.dump", "joblib.dump"):
            assert bad not in src, "生成脚本不该写别的产物: %s" % bad
        assert 'OUT = os.path.join(DOCS, "P2_DESCRIPTIVE_SPECIALIST.md")' in src


class TestNumbersMatchJson:
    def test_specialist_point_estimates(self, card):
        d = _load(CLEAN)["sections"]["specialist"]["descriptive"]
        sp = d["specialist"]
        assert "%.2f%%" % (100 * sp["recall"]) in card
        assert "%.2f%%" % (100 * sp["fpr"]) in card
        assert "%.4f" % sp["f1"] in card
        assert "%.4f" % d["delta_f1"] in card

    def test_sample_sizes_present(self, card):
        d = _load(CLEAN)["sections"]["specialist"]["descriptive"]
        assert "| %d | %d / %d |" % (d["test_n"], d["n_ai"], d["n_human"]) in card
        assert "(%d/%d)" % (d["n_ai"] - 1, d["n_ai"]) in card, "召回分数 81/82 必须写出来"
        assert "n_ai = %d" % d["n_ai"] in card

    def test_general_baselines(self, card):
        d = _load(CLEAN)["sections"]["specialist"]["descriptive"]
        g = d["general_calibrated"]
        g05 = d["general_at_0_5"]
        assert "%.4f" % g["f1"] in card
        assert "%.2f%%" % (100 * g["fpr"]) in card
        assert "%.4f" % g05["f1"] in card
        assert str(d["general_thr"]) in card
        assert "%.2f%%" % (100 * g05["fpr"]) in card

    def test_cross_generator(self, card):
        cg = _load(CLEAN)["sections"]["specialist"]["descriptive"]["cross_generator"]
        assert cg["held_out_generator"] in card
        assert "%.2f%% (%d)" % (100 * cg["recall"], cg["n"]) in card
        assert "valid=true" in card

    def test_wilson_upper_bound_uses_uncertainty_json(self, card):
        u = _load(UQ)
        assert "%.1f%%" % (100 * u["wilson_95"]["specialist_fpr"][1]) in card
        assert "%.1f%%" % (100 * u["wilson_95"]["specialist_recall"][0]) in card
        need = [r["min_human_n"] for r in u["sample_size_for_fpr_target"]["min_human_n_by_observed_fp"]]
        assert " / ".join(str(n) for n in need) in card

    def test_pooled_145_numbers(self, card):
        p = _load(SIM)["extra_humans_probe"]
        assert "%d 条" % p["pooled"]["n"] in card
        assert "%.2f%%" % (100 * p["pooled"]["fpr"]) in card
        assert "%.1f%%" % (100 * p["pooled"]["wilson95_upper"]) in card
        assert p["new_145_humans"]["fp"] == 0 and "**0 误报**" in card

    def test_router_block_matches_clean_eval(self, card):
        r = _load(CLEAN)["sections"]["router"]
        assert "%.2f%%" % (100 * r["acc_ai"]) in card
        assert "%.2f%%" % (100 * r["acc_human"]) in card


class TestNoOverclaim:
    def test_fpr_upper_bound_and_ban_on_claiming_5pct(self, card):
        assert "9.0%" in card
        assert "不能说「误报已证明 ≤5%」" in card
        assert "不是稳态值" in card

    def test_not_turnitin(self, card):
        assert "不是 Turnitin" in card
        assert "不能单独作为学术不诚信的判定依据" in card

    def test_not_wired_into_detect(self, card):
        assert "未接入 `detect()`" in card
        assert "P3 接入需 ≥2 个 eligible 子项目；当前 1 个" in card

    def test_only_descriptive_is_claim_eligible(self, card):
        gate = _load(CLEAN)["claim_gate"]
        assert gate["eligible_genres"] == ["descriptive"]
        assert "| 可宣称子项目 | `descriptive` |" in card
        for g in gate["observation_only"]:
            assert "`%s`" % g in card

    def test_weak_spots_written_down(self, card):
        for phrase in ("模型指纹", "register 是天花板", "短文本", "机器翻译"):
            assert phrase in card, "弱点没写: %s" % phrase

    def test_option4_marked_as_preview(self, card):
        o = _load(OPT4)["specialists_new_split"]["descriptive"]
        assert "%d 条（%d/%d）" % (o["test_n"], o["n_ai"], o["n_human"]) in card
        assert "是预览，不是当前发布数字" in card
        # 预览的满分不能挂在"唯一发布口径"那张表里
        head = card.split("## 四、")[0]
        main_table = head.split("## 二、")[1].split("## 三、")[0]
        assert "1.0000" not in main_table


class TestCrossGeneratorThresholdCaveat:
    """§1.50：跨生成器 96.00%(75) 是 in-sample 阈值口径产物，卡上必须把这个口径写出来。
    回检#59 之前这张卡的「跨生成器」一行只写 `96.00% (75)，valid=true`，
    读起来像稳态能力 —— 与 §1.50 的「引用必须写阈值口径」直接冲突。"""

    def test_preview_json_is_listed_as_card_input(self, card):
        assert "p2_cross_generator_thr_preview.json" in card

    def test_cross_generator_line_states_in_sample_threshold(self, card):
        pv = _load(PREV)["genres"]["descriptive"]
        line = next(l for l in card.splitlines() if l.startswith("- 跨生成器"))
        assert "in-sample" in line and "阈值口径" in line
        assert str(pv["cthr_in_sample"]) in line
        assert "%.2f%% (%d)" % (100 * pv["frozen_claim"]["recall"], pv["frozen_claim"]["n"]) in line

    def test_oof_threshold_number_present_and_matches_json(self, card):
        pv = _load(PREV)["genres"]["descriptive"]
        assert pv["recall_oof"] < pv["recall_in_sample"], "预演前提：oof 阈值下召回更低"
        assert "%.2f%% (%d)" % (100 * pv["recall_oof"], pv["n_held"]) in card
        assert "%.2f%% (%d)" % (100 * pv["recall_oof"], pv["n_held"]) != "%.2f%% (%d)" % (
            100 * pv["recall_in_sample"], pv["n_held"])
        assert str(pv["cthr_oof"]) in card and str(pv["cthr_in_sample"]) in card
        assert "%+.2f pp" % pv["recall_drop_pp_oof_minus_in"] in card
        assert "%.2f%%" % (100 * pv["oof_human_fpr_at_cthr_in"]) in card
        assert "%.2f%%" % (100 * pv["recall_frozen_specialist_thr"]) in card

    def test_claim_labeled_as_threshold_artifact_not_capability(self, card):
        assert "阈值口径产物" in card
        assert "不是稳态能力" in card
        assert "必须同时写出 in-sample 口径与 oof 口径的两个数" in card
        assert "`p2_clean_eval.json` 的 recall/n/valid 未动" in card
        assert "threshold_caveat" in card
        assert "回检#60" in card

    def test_oof_gap_and_both_thresholds_live_in_section_two(self, card):
        main = card.split("## 二、")[1].split("## 三、")[0]
        pv = _load(PREV)["genres"]["descriptive"]
        assert "%.2f%% (%d)" % (100 * pv["recall_oof"], pv["n_held"]) in main
        assert "in-sample" in main

    def test_cross_generator_caveat_also_in_weak_spots(self, card):
        sec4 = card.split("## 四、")[1].split("## 五、")[0]
        assert "阈值口径产物" in sec4
        assert "82.67%" in sec4

    def test_card_does_not_print_bare_96_without_caveat(self, card):
        """96.00% 出现的每一行都得带口径标记，不能有一行裸奔。"""
        hits = [l for l in card.splitlines() if "96.00%" in l]
        assert hits, "卡上必须仍留着发布口径的 96.00%"
        for l in hits:
            assert "in-sample" in l or "口径" in l, "这行把 96.00% 写成了无限定能力: %s" % l

    def test_generator_reads_preview_json(self, gen):
        src = open(GEN, encoding="utf-8").read()
        assert 'PREV = os.path.join(DOCS, "p2_cross_generator_thr_preview.json")' in src
        assert 'prev=load(PREV)' in src
