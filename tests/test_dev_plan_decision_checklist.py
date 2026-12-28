# -*- coding: utf-8 -*-
"""§1.54 待拍板六项决策清单的守卫（2026-12-28 回检#63 加）。

背景：六项决策（中文 A/B/C、A1 vs A2、§1.14 饱和判例、门禁 2 比较口径、cthr 改 oof、
145 条真人③④）散在 §1.11/§1.14/§1.16/§1.22/§1.47/§1.50 六节里，三十多轮 §9 只写一句
「待拍板六项不变」，主人想回答任何一项都得自己翻 2800 行。§1.54 把六项收成一张表。

守卫分两层：
  1. 结构 —— 六行都在、每行 6 列（7 个未转义竖线）、每行引的证据 JSON 真在盘上；
  2. 数字 —— 表里每个数字都从对应 JSON 现算再断言出现在该节文本里。
     重跑预演/重训让 JSON 一变，这里的守卫就红（文档数字不许比 JSON 旧）。
    （这条正是 skill 的「过时数字」教训：p2_clean_eval.json 曾被 18h 未刷的旧值喂给文档。）
"""
import json
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PLAN = os.path.join(ROOT, "docs", "DEV_PLAN_GENRE_ROUTER.md")
DOCS = os.path.join(ROOT, "docs")

SECTION_HEAD = "### 1.54 待主人拍板六项"
DECISION_IDS = ["D1", "D2", "D3", "D4", "D5", "D6"]


def _section():
    text = open(PLAN, encoding="utf-8").read()
    assert SECTION_HEAD in text, "§1.54 决策清单不见了（活文档里这一节不得删除/改名）"
    rest = text.split(SECTION_HEAD, 1)[1]
    # 节界 = 下一个同级小节（或 §8）—— 不能一直切到 §8，否则后加的 §1.5x 表会被当成决策行
    # （回检#65 加 §1.55 时正好踩到：本文件的白名单行数从 6 变 7）
    cut = len(rest)
    for mark in ("\n### ", "\n## §8 完成定义"):
        i = rest.find(mark)
        if i != -1:
            cut = min(cut, i)
    body = rest[:cut]
    assert body.strip(), "§1.54 是空节"
    return body


def _rows():
    return [ln.rstrip("\r") for ln in _section().split("\n") if ln.strip().startswith("|")]


def _pipes(row):
    return re.sub(r"\\\|", "", row).count("|")


def _load(name):
    with open(os.path.join(DOCS, name), encoding="utf-8") as f:
        return json.load(f)


def _tok4(v):
    """按文档写法：最多 4 位小数、去尾零（0.9210 -> 0.921）。"""
    return str(round(float(v), 4))


def _pct2(v):
    return f"{float(v) * 100:.2f}"


def _pct1(v):
    return f"{float(v) * 100:.1f}"


# ---------------------------------------------------------------- 结构


def test_section_has_six_decision_rows_with_six_cells():
    rows = _rows()
    assert rows[0].startswith("| 编号 | 决策 | 选项 |"), rows[0][:60]
    assert set(rows[1].replace("|", "").replace("-", "").strip()) == set(), rows[1]
    data = rows[2:]
    assert len(data) == 6, f"§1.54 应当正好 6 行决策（D1..D6），实际 {len(data)} 行"
    ids = [r.split("|")[1].strip() for r in data]
    assert ids == DECISION_IDS, f"决策编号/顺序变了：{ids}"
    bad = [(r.split("|")[1].strip(), _pipes(r)) for r in data if _pipes(r) != 7]
    assert not bad, f"§1.54 有行不是 6 列（竖线数 != 7）：{bad}"


def test_every_row_cites_an_existing_evidence_json():
    for r in _rows()[2:]:
        cited = re.findall(r"`(docs/[^`]+\.json)`", r)
        assert cited, f"这一行没引证据 JSON：{r[:60]}"
        for rel in cited:
            assert os.path.exists(os.path.join(ROOT, rel)), f"引的证据文件不在盘上：{rel}"


def test_every_row_states_a_default():
    for r in _rows()[2:]:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        assert len(cells) == 6
        assert cells[-1], f"最后一列（不拍板时的默认）为空：{cells[0]}"
        assert cells[-2], f"证据列（倒数第二列）为空：{cells[0]}"


def test_six_topics_are_the_six_open_decisions():
    body = _section()
    for needle in ["中文路由器架构", "A1", "A2", "饱和判例", "门禁 2", "cthr", "145"]:
        assert needle in body, f"§1.54 缺了待拍板项的关键词：{needle}"


# ---------------------------------------------------------------- 数字对账


def _assert_tokens(tokens):
    body = _section()
    missing = [t for t in tokens if t not in body]
    assert not missing, f"§1.54 的数字与 JSON 不一致（JSON 变了/文档旧了）：缺 {missing}"


def test_d1_numbers_match_zh_rebuild_json():
    arms = _load("zh_rebuild_preview.json")["arms"]
    a0 = arms["A0_rebuild_as_is"]["router_4class"]
    a1 = arms["A1_prefix160_dedupe"]["router_4class"]
    a2 = arms["A2_prefix160_plus_staged313"]["router_4class"]
    t3 = [arms[k]["router_3class_no_colloquial"]["human_f1"]
          for k in ("A0_rebuild_as_is", "A1_prefix160_dedupe", "A2_prefix160_plus_staged313")]
    _assert_tokens([_tok4(a0["human_f1"]), _tok4(a1["human_f1"]), _tok4(a2["human_f1"]),
                    _tok4(t3[0]), _tok4(t3[1]), _tok4(t3[2]),
                    str(arms["A0_rebuild_as_is"]["pool"])])
    # 四类人类 F1 的 0.80 门槛（门禁 3）必须写出来
    assert "0.80" in _section()


def test_d2_numbers_match_rebuild_and_holdout_json():
    z = _load("zh_rebuild_preview.json")
    arms = z["arms"]
    _assert_tokens([str(arms["A1_prefix160_dedupe"]["pool"]),
                    str(arms["A2_prefix160_plus_staged313"]["pool"])])
    # 跨切分近重复：A0 有、A1/A2 归零
    assert len(arms["A0_rebuild_as_is"]["neardup_cross_split_ge_095"]) == 11
    assert arms["A1_prefix160_dedupe"]["neardup_cross_split_ge_095"] == []
    assert arms["A2_prefix160_plus_staged313"]["neardup_cross_split_ge_095"] == []
    assert "11 → 0" in _section()
    # 4 个切分种子配对差（A2-A1 macro_f1），翻号 = 切分噪声
    seeds = z["split_seed_robustness"]["seeds"]
    deltas = []
    for sd in seeds:
        a1 = seeds[sd]["A1_prefix160_dedupe"]["router_4class"]["macro_f1"]
        a2 = seeds[sd]["A2_prefix160_plus_staged313"]["router_4class"]["macro_f1"]
        deltas.append(a2 - a1)
    assert any(d < 0 for d in deltas) and any(d > 0 for d in deltas), "种子配对差不再翻号 → 结论要改"
    _assert_tokens([_tok4(d) for d in deltas])
    # 8 个臂×种子里的最高人类 F1 必须 < 0.80 且被引用
    top = max(v["router_4class"]["human_f1"] for sd in seeds for v in seeds[sd].values())
    assert top < 0.80, f"8 个臂×种子出现人类 F1 >= 0.80 的组合（{top}）→ 门禁 3 结论要重写"
    assert _tok4(top) in _section()
    h = _load("zh_human_source_holdout_preview.json")["classes"]["formal"]
    _assert_tokens([_tok4(h["worst_source_recall"]),
                    _tok4(h["control_random_third_of_train_humans"]["recall_own_class"]),
                    str(h["human_n"]),
                    str(h["human_sources"]["v2ex"]), str(h["human_sources"]["jwc_jnu"]),
                    str(h["human_sources"]["moe"])])
    assert len(h["human_sources"]) == 4, "A2 的 formal 人类来源不再是 4 个 → D2 的收益行要重写"
    _assert_tokens([_tok4(h["mean_loso_recall_own_class"])])
    assert h["mean_loso_recall_own_class"] < 0.7 and h["worst_source_recall"] < 0.1


def test_d3_numbers_match_clean_eval_and_rule3_json():
    spec = _load("p2_clean_eval.json")["sections"]["specialist"]["formal"]
    _assert_tokens([_tok4(spec["specialist"]["f1"]), _tok4(spec["delta_f1"])])
    assert spec["verdict"].startswith("❌"), spec["verdict"]
    s = _load("p2_rule3_resplit_robustness.json")["summary"]["formal"]
    assert s["cv_saturated_seeds"] == s["n_seeds"] == 7, "CV 饱和不再是 7/7 → D3 的前提要重写"
    assert s["rule3_f1"]["min"] == s["rule3_f1"]["max"] == 1.0
    assert max(s["rule3_fpr"]) == 0.0
    assert s["rule3_pass_seeds"] == 7
    assert min(s["n_ai_per_seed"]) >= 30
    assert str(s["n_ai_per_seed"][0]) == "53"
    _assert_tokens([str(s["n_ai_per_seed"][0]), "1.0000"])
    assert "7/7" in _section()


def test_d4_numbers_match_gate2_evidence():
    spec = _load("p2_clean_eval.json")["sections"]["specialist"]["formal"]
    _assert_tokens([_pct2(spec["specialist"]["fpr"]),
                    _pct2(spec["general_calibrated"]["fpr"])])
    assert abs(spec["delta_fpr"]) < 1e-9, spec["delta_fpr"]
    rob = _load("p2_rule3_resplit_robustness.json")["summary"]
    assert rob["formal"]["rule2_pass_seeds"] == 6
    assert rob["descriptive"]["rule2_pass_seeds"] == 6
    assert "6/7" in _section()


def test_d5_numbers_match_cross_generator_preview():
    g = _load("p2_cross_generator_thr_preview.json")["genres"]
    f, d = g["formal"], g["descriptive"]
    _assert_tokens([_tok4(f["cthr_in_sample"]), _tok4(f["cthr_oof"]),
                    _pct2(f["recall_oof"]), _pct2(abs(f["recall_drop_pp_oof_minus_in"]) / 100),
                    _tok4(d["cthr_in_sample"]), _tok4(d["cthr_oof"]),
                    _pct2(d["recall_oof"]), _pct2(abs(d["recall_drop_pp_oof_minus_in"]) / 100),
                    _pct2(d["oof_human_fpr_at_cthr_in"]),
                    _pct2(d["recall_at_0_5"]),
                    _tok4(d["held_prob_min"]), _tok4(d["held_prob_median"])])
    _assert_tokens([f'{round(f["recall_oof"] * f["n_held"])}/{f["n_held"]}',
                    f'{round(d["recall_oof"] * d["n_held"])}/{d["n_held"]}'])
    assert f["recall_in_sample"] == 1.0 and d["recall_in_sample"] == 0.96
    assert d["oof_human_fpr_at_cthr_oof"] == 0.0 and f["oof_human_fpr_at_cthr_oof"] == 0.0
    assert d["recall_drop_pp_oof_minus_in"] < -10, "descriptive 的跨生成器跌幅应远大于 formal"


def test_d6_numbers_match_human_sim_and_option4_json():
    h = _load("p2_descriptive_human_sim.json")
    assert h["added_humans"] == 145
    pooled = h["extra_humans_probe"]["pooled"]
    aug = h["descriptive_augmented_split"]
    _assert_tokens([str(pooled["n"]), str(pooled["fp"]), _pct2(pooled["fpr"]),
                    _pct2(pooled["wilson95_upper"]),
                    str(aug["test_n"]), str(aug["n_ai"]), str(aug["n_human"]),
                    _tok4(aug["thr"]), "1.0000", _pct2(h["verdict_vs_gate"]["fpr_wilson_upper"]),
                    str(h["cost"]["old_test_rows_moved_out"]),
                    _pct1(h["cost"]["share_moved"])])
    _assert_tokens([str(h["split"]["sizes"]["test"]), "0/91"])
    assert aug["f1"] == 1.0 and aug["fpr"] == 0.0
    o4 = _load("p2_option4_resplit_preview.json")
    assert o4["claim_gate"]["eligible_genres"] == ["descriptive"], "eligible 变了 → D6 的结论要重写"
    assert o4["specialists_new_split"]["formal"]["oof_saturated"] is True
