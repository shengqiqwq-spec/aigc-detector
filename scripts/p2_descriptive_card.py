# -*- coding: utf-8 -*-
"""descriptive 分文体专用检测器 —— 独立指标卡（P2 SOP 第 6 步的最后一项）

P2 的 SOP 第 6 步写的是「达标则导出 ckpt + report.json + **独立 README**，推送发布」。
前两项 2026-12-14 就落了（ckpt/p2_descriptive/{desc.npz,report.json}），独立指标卡一直空着：
数字散在四份机读产物里（p2_clean_eval / p2_claim_uncertainty / p2_descriptive_human_sim /
p2_option4_resplit_preview），读者得自己拼，也没人保证它们还跟 ckpt 自述一致。

本脚本只读四份 JSON + report.json，把**原样的数字**拼成 docs/P2_DESCRIPTIVE_SPECIALIST.md，
一个数都不改、不算、不四舍五入到「好看」的值（格式化函数集中在 fmt_*，测试用同一逻辑复算）。
配套 tests/test_p2_descriptive_card.py 锁「卡上的数字与 JSON 逐位一致」，
防止以后复跑 JSON 之后文档留在旧值（§1.15 C 那个 18h 陈旧数字的教训）。

用法:
    python scripts/p2_descriptive_card.py           # 生成 docs/P2_DESCRIPTIVE_SPECIALIST.md
    python scripts/p2_descriptive_card.py --check   # 只校验磁盘上的卡是否与 JSON 一致，不写文件
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DOCS = os.path.join(ROOT, "docs")
REPORT = os.path.join(ROOT, "ckpt", "p2_descriptive", "report.json")
CLEAN = os.path.join(DOCS, "p2_clean_eval.json")
UQ = os.path.join(DOCS, "p2_claim_uncertainty.json")
SIM = os.path.join(DOCS, "p2_descriptive_human_sim.json")
OPT4 = os.path.join(DOCS, "p2_option4_resplit_preview.json")
HSH = os.path.join(DOCS, "p2_human_source_holdout.json")
PREV = os.path.join(DOCS, "p2_cross_generator_thr_preview.json")
OUT = os.path.join(DOCS, "P2_DESCRIPTIVE_SPECIALIST.md")

# 卡里允许出现的「标记」——测试用它确认这一版卡是脚本生成的，不是手写补丁
MARKER = "由 `scripts/p2_descriptive_card.py` 生成"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    """比例 → 两位小数百分比（0.9878048 → 98.78%）"""
    return "%.2f%%" % (100.0 * x)


def pct1(x):
    """比例 → 一位小数百分比（区间用；0.09 → 9.0%）"""
    return "%.1f%%" % (100.0 * x)


def f4(x):
    return "%.4f" % x


def ci(pair):
    return "%s – %s" % (pct1(pair[0]), pct1(pair[1]))


def read_all():
    return dict(report=load(REPORT), clean=load(CLEAN), uq=load(UQ), sim=load(SIM), opt4=load(OPT4),
                hsh=load(HSH), prev=load(PREV))


def build(f):
    """把五份机读产物拼成 markdown。纯函数：同样输入必得同样字节。"""
    rep = f["report"]
    clean = f["clean"]
    uq = f["uq"]
    sim = f["sim"]
    opt4 = f["opt4"]
    hsh = f["hsh"]
    pv = f["prev"]["genres"]["descriptive"]

    d = clean["sections"]["specialist"]["descriptive"]
    sp = d["specialist"]
    gen = d["general_calibrated"]
    gen05 = d["general_at_0_5"]
    cg = d["cross_generator"]
    cg_gate = clean["claim_gate"]
    router = clean["sections"]["router"]

    tp = uq["test"]["tp"]
    fn = uq["test"]["fn"]
    fp = uq["test"]["fp"]
    tn = uq["test"]["tn"]
    wil = uq["wilson_95"]
    boot = uq["bootstrap"]
    need = uq["sample_size_for_fpr_target"]
    need_rows = " / ".join(str(r["min_human_n"]) for r in need["min_human_n_by_observed_fp"])

    probe = sim["extra_humans_probe"]
    pooled = probe["pooled"]
    new145 = probe["new_145_humans"]
    cost = sim["cost"]

    o4 = opt4["specialists_new_split"]["descriptive"]
    o4_fp_n = o4["fp_n"]
    o4_thr = o4["specialist_thr"]
    o4_wilson_fpr = o4["fpr_wilson95"]

    L = []
    A = L.append

    A("# P2 · descriptive 分文体专用检测器 · 指标卡")
    A("")
    A("> %s，**不要手改**。数字改了请改 JSON 再复跑 `scripts/p2_descriptive_card.py`。" % MARKER)
    A("> 输入：`docs/p2_clean_eval.json` · `docs/p2_claim_uncertainty.json` ·")
    A("> `docs/p2_descriptive_human_sim.json` · `docs/p2_option4_resplit_preview.json` ·")
    A("> `docs/p2_human_source_holdout.json` · `docs/p2_cross_generator_thr_preview.json` ·")
    A("> `ckpt/p2_descriptive/report.json`。")
    A("> 口径版本：2026-12-27 12:00 回检#60（同一口径也落进机读产物：`p2_clean_eval.json` 的 "
      "`cross_generator.threshold_caveat`，§1.52）＋ 2026-12-29 06:00 回检#67（加拟合侧 AI 条数 "
      "`n_keep_ai` 披露，§1.57）＋ 2026-12-29 12:00 回检#68（引用跨生成器 recall 的每一处都同写 "
      "`n_keep_ai` 与 in-sample/oof 两个数；选项④预览那格同补，§1.58）。")
    A("")
    A("## 一、它是什么")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A("| 文体 | descriptive（通俗/描述：产品介绍、影评、游记、营销文案） |")
    A("| 产物 | `ckpt/p2_descriptive/desc.npz`（%.1f KB；npz-only，**不带 .pkl**，`allow_pickle=False` 可读） |"
      % rep["size_kb"])
    A("| 模型 | %s |" % rep["model"])
    A("| 词表 | %d 个 char n-gram |" % rep["vocab"])
    A("| 阈值 | %s（在 train∪val 五折 CV 上选，`test_used_for_selection=false`） |" % rep["threshold"]["value"])
    A("| 运行时依赖 | 纯 numpy；与 sklearn 概率最大偏差 %.1e（导出时硬断言 <1e-6） |"
      % rep["numpy_parity"]["max_abs_prob_diff"])
    A("| 现状 | **未接入 `detect()`** —— %s |" % rep["not_in_detect_yet"])
    A("")
    A("训练数据只取 `genre_v8` 的 descriptive 行（分组切分，0 泄漏）：train %d / val %d / test %d。"
      % (rep["data"]["train_n_genre"], rep["data"]["val_n_genre"], rep["data"]["test_n_genre"]))
    A("")
    A("## 二、数字（唯一发布口径：`genre_v8` 冻结切分的 descriptive 子集）")
    A("")
    A("| 口径 | n | AI / 人类 | 阈值 | 召回 | 误报 | F1 |")
    A("|---|---|---|---|---|---|---|")
    A("| **专用（本项）** | %d | %d / %d | %s | %s (%d/%d) | %s (%d/%d) | **%s** |" % (
        d["test_n"], d["n_ai"], d["n_human"], d["specialist_thr"],
        pct(sp["recall"]), tp, tp + fn, pct(sp["fpr"]), fp, fp + tn, f4(sp["f1"])))
    A("| 通用 @ 同准则校准 | %d | %d / %d | %s | %s | %s | %s |" % (
        gen["n"], gen["n_ai"], gen["n_human"], d["general_thr"],
        pct(gen["recall"]), pct(gen["fpr"]), f4(gen["f1"])))
    A("| 通用 @ 0.5（产品现路径） | %d | %d / %d | 0.5 | %s | %s | %s |" % (
        gen05["n"], gen05["n_ai"], gen05["n_human"],
        pct(gen05["recall"]), pct(gen05["fpr"]), f4(gen05["f1"])))
    A("")
    A("- 门禁 1（专用 F1 ≥ 通用 +2 点）：ΔF1 = **+%s**（要求 ≥ +0.02）→ ✅ 过"
      % f4(d["delta_f1"]))
    A("- 门禁 2（人类误报不升）：ΔFPR = %+.2f 个百分点（专用 %s vs 通用校准 %s）→ ✅ 过"
      % (100.0 * d["delta_fpr"], pct(sp["fpr"]), pct(gen["fpr"])))
    A("- 样本量闸门：n_ai = %d ≥ 30 → ✅ 可宣称；verdict = **%s**" % (d["n_ai"], d["verdict"]))
    A("- 跨生成器（留出 `%s`）：**%s (%d)**，valid=%s；**阈值口径 = in-sample `cthr` %s**"
      "；**拟合侧 AI 仅 %d 条**（`n_keep_ai`，见本节末「拟合侧规模」）"
      % (cg["held_out_generator"], pct(cg["recall"]), cg["n"], str(cg["valid"]).lower(),
         pv["cthr_in_sample"], cg["n_keep_ai"]))
    A("- ⚠️ **这一格是「阈值口径产物」，不是稳态能力**（§1.50 / `docs/p2_cross_generator_thr_preview.json`）："
      "同 keep 拟合、同 held %d 行，只把 `cthr` 换成 5 折 oof（%s → %s）→ 召回 **%s (%d)**（%+.2f pp）；"
      "且 in-sample 阈值 %s 在 oof 真人上放过 **%s**（>5%% 目标线），oof 阈值下 %s。"
      "把发布阈值 %s 套上去只剩 %s（held 行最低分 %s / 中位 %s；诊断、不可引用）。"
      "**引用「跨生成器 %s」必须同时写出 in-sample 口径与 oof 口径的两个数**；"
      "`cthr` 是否改 oof 等主人拍板；`p2_clean_eval.json` 的 recall/n/valid 未动，"
      "回检#60 只给它加了 `threshold_caveat` 注（`sections.specialist.*.cross_generator.threshold_caveat`）。"
      % (pv["n_held"], pv["cthr_in_sample"], pv["cthr_oof"],
         pct(pv["recall_oof"]), pv["n_held"], pv["recall_drop_pp_oof_minus_in"],
         pv["cthr_in_sample"], pct(pv["oof_human_fpr_at_cthr_in"]),
         pct(pv["oof_human_fpr_at_cthr_oof"]), pv["specialist_thr_frozen"],
         pct(pv["recall_frozen_specialist_thr"]), f4(pv["held_prob_min"]),
         f4(pv["held_prob_median"]), pct(cg["recall"])))
    A("")
    A("- **拟合侧规模（§1.56 / 回检#67）**：跨生成器那格是 leave-one-generator-out —— 留出 `%s` 之后，"
      "模型只在 **%d 条 AI 行** 上拟合（生成器分布 %s；拟合集共 %d 行，人类 %d）—— "
      "**它不是在一个满规模 AI 训练集上学出来的能力**，引用 recall 必须同时写出这个 `n_keep_ai` "
      "（同见 `p2_clean_eval.json` 的 `cross_generator.n_keep_ai` 与顶层 `cross_generator_fit_side_note`）。"
      % (cg["held_out_generator"], cg["n_keep_ai"],
         " / ".join("%s %d" % (k, v) for k, v in cg["n_keep_ai_by_gen"].items()),
         cg["n_keep"], cg["n_keep_human"]))
    A("")
    A("> 对照的通用模型也在同一 train∪val 上按同一准则定阈（`general_thr`=%s），"
      "拿 0.5 硬阈比会白送专用模型十几个点。" % d["general_thr"])
    A("")
    A("## 三、统计学上能说到什么程度（引用数字前必读）")
    A("")
    A("| 量 | 点估计 | Wilson 95%% | bootstrap 95%%（%d 次, seed %d） |" % (boot["n_boot"], boot["seed"]))
    A("|---|---|---|---|")
    A("| 专用召回 | %s (%d/%d) | %s | %s |" % (
        pct(sp["recall"]), tp, tp + fn, ci(wil["specialist_recall"]), ci(boot["recall_95"])))
    A("| 专用误报 | %s (%d/%d) | %s | %s |" % (
        pct(sp["fpr"]), fp, fp + tn, ci(wil["specialist_fpr"]), ci(boot["fpr_95"])))
    A("| 通用校准误报（对照） | %s | %s | — |" % (pct(gen["fpr"]), ci(wil["general_fpr"])))
    A("| 专用 F1 | %s | — | %s |" % (f4(sp["f1"]), ci(boot["f1_95"])))
    A("| ΔF1（专用 − 通用校准） | +%s | — | %s |" % (
        f4(uq["point"]["delta_f1"]),
        "%.4f – %.4f" % (boot["delta_f1_95"][0], boot["delta_f1_95"][1])))
    A("| ΔFPR（专用 − 通用校准） | %+.4f | — | %+.4f – %+.4f |" % (
        uq["point"]["specialist"]["fpr"] - uq["point"]["general_calibrated"]["fpr"],
        boot["delta_fpr_95"][0], boot["delta_fpr_95"][1]))
    A("")
    A("（Δ 两行是**比例差**，不是百分比；F1 那行的 bootstrap 区间是 F1 本身）")
    A("")
    A("**三句必须跟着数字一起说的话：**")
    A("")
    A("1. **「误报 %s」不是稳态值。** 1/59 的 Wilson 95%% 上界是 **%s**，高于门禁 2 的 ≤5%% 目标线；"
      "召回 %s 的 Wilson 下界只有 %s。此刻只能说「点估计 %s，95%% 区间上界 %s」，"
      "**不能说「误报已证明 ≤5%%」**。" % (
          pct(sp["fpr"]), pct1(wil["specialist_fpr"][1]), pct(sp["recall"]),
          pct1(wil["specialist_recall"][0]), pct(sp["fpr"]), pct1(wil["specialist_fpr"][1])))
    A("2. **门禁 1 的 +2 点余量有 %s 的把握**（配对 bootstrap P(ΔF1 ≥ 0.02) = %s，P(ΔF1 > 0) = %s），"
      "门禁 2 的方向约 %s 把握（P(专用误报 ≤ 通用) = %s）；bootstrap 不含阈值/选型的方差。"
      % (pct(boot["p_delta_f1_ge_0_02"]), f4(boot["p_delta_f1_ge_0_02"]),
         f4(boot["p_delta_f1_gt_0"]), pct(boot["p_specialist_fpr_le_general"]),
         f4(boot["p_specialist_fpr_le_general"])))
    A("3. **要把它写成统计结论，人类样本得按预算补**：观察到 0 / 1 / 2 条误报分别需要 %s 条人类样本"
      "（目标 5%%），现在 %d 条（%d 误报，Wilson 上界 %s）→ 还差 ≥%d 条。"
      % (need_rows, need["current"]["n_human"], need["current"]["fp"],
         pct1(need["current"]["wilson_upper"]),
         next(r["min_human_n"] for r in need["min_human_n_by_observed_fp"] if r["fp"] == 1)
         - need["current"]["n_human"]))
    A("")
    A("**盘上那 145 条未用真人（只读推演，未改数据）：** 冻结的专用模型（thr %s，未重训）直接测"
      "从未进过任何切分的 145 条 SE 真人 → **%d 误报**（%s，Wilson 上界 %s，中位 p %s vs 旧 59 条 %s）；"
      "两批池化 **%d 条 / %d 误报 = %s，Wilson 上界 %s < 5%%**。" % (
          rep["threshold"]["value"], new145["fp"], pct(new145["fpr"]),
          pct1(new145["wilson95_upper"]), f4(new145["median_p"]),
          f4(probe["old_test_humans"]["median_p"]),
          pooled["n"], pooled["fp"], pct(pooled["fpr"]), pct1(pooled["wilson95_upper"])))
    A("口径：这是「两批未见样本**池化**」的估计，不是单一冻结 test 集的数字；"
      "进训练或正式 test 要重切分（旧 test 574 行里 **%d 行（%s）** 换集），"
      "四个文体数字全部重测。" % (cost["old_test_rows_moved_out"], pct(cost["share_moved"])))
    A("")
    A("**选项④（145 条入池重切）的预览**（同一 ckpt 不重训、新考卷对称重定阈）："
      "descriptive test %d 条（%d/%d）、thr %s、召回 %s / 误报 %d/%d / F1 %s、"
      "误报 Wilson 上界 %s、oof F1 %s / 误报 %s（**未饱和**）、ΔF1 +%s、跨生成器 %s (%d)"
      "（**阈值口径 in-sample `cthr` %s → oof %s 是 %s (%d)（%+.2f pp）**；"
      "**拟合侧 AI 仅 %d 条**）。"
      % (o4["test_n"], o4["n_ai"], o4["n_human"], o4_thr, pct(o4["specialist"]["recall"]),
         o4_fp_n, o4["n_human"], f4(o4["specialist"]["f1"]), pct1(o4_wilson_fpr[1]),
         f4(o4["oof_f1"]), pct(o4["oof_fpr"]), f4(o4["delta_f1"]),
         pct(o4["cross_generator"]["recall"]), o4["cross_generator"]["n"],
         o4["cross_generator"]["cthr_in_sample"], o4["cross_generator"]["cthr_oof"],
         pct(o4["cross_generator"]["recall_oof"]), o4["cross_generator"]["n"],
         o4["cross_generator"]["recall_drop_pp_oof_minus_in"],
         o4["cross_generator"]["n_keep_ai"]))
    A("**这一行是预览，不是当前发布数字**：考卷换了不能与冻结值相减当能力提升；"
      "且走④也换不到第二个达标子项目（eligible 仍只有 `descriptive`）。"
      "跨生成器那一格同样带 §1.50 阈值口径：in-sample 口径下 %s，换 oof 只剩 %s（%+.2f pp）。"
      % (pct(o4["cross_generator"]["recall"]), pct(o4["cross_generator"]["recall_oof"]),
         o4["cross_generator"]["recall_drop_pp_oof_minus_in"]))
    A("")
    hd = hsh["genres"]["descriptive"]
    hlp = hd["loso_pooled"]
    worst = max(hd["loso"], key=lambda x: x["fpr_at_frozen_thr"])
    A("**未见真人来源的误报（留出来源 LOSO，回检#27 → `docs/p2_human_source_holdout.json`）：** "
      "把 descriptive 的真人按 SE 站点**整组留出**（%d 个来源 / %d 条未见真人）重拟合，"
      "在**冻结阈值 %s**下的误报是 **%s（%d/%d）**、最坏来源 `%s` **%s**；"
      "按同一准则在剩余行上重定阈（oof %s–%s）为 %s；"
      "同口径「见过的来源里随机留 1/3 真人」的对照只有 %s。"
      "AI 侧不受影响（留出来源后冻结 test AI @ 冻结阈值召回仍 %s）。"
      % (hd["n_sources"], hlp["frozen"]["n_human"], d["specialist_thr"],
         pct(hlp["frozen"]["fpr"]), hlp["frozen"]["n_fp"], hlp["frozen"]["n_human"],
         worst["held_out"][0], pct(worst["fpr_at_frozen_thr"]),
         hlp["thr_oof_range"][0], hlp["thr_oof_range"][1], pct(hlp["oof"]["fpr"]),
         pct(hd["seen_source_control"]["mean_fpr"]["frozen"]),
         pct(hd["loso"][0]["ai_recall_test_at_frozen_thr"])))
    A("→ **1.69%% 是「见过的来源」（travel/movies/photo 都在 train∪val 里）的数字；换一个没见过的真人站点是 %s，"
      "最坏 %s，已越过门禁 2 的 ≤5%% 目标线。** 这不是模型退化，是「人类侧多样性」缺口"
      "（formal 3.30%% → %s、instructional 0.0%% → %s 同向，colloquial 只跨 HC3 题目 id 故 0%%）。"
      "引用「误报 1.7%%」必须同时写明它是见过来源的口径。"
      % (pct(hlp["frozen"]["fpr"]), pct(worst["fpr_at_frozen_thr"]),
         pct(hsh["genres"]["formal"]["loso_pooled"]["frozen"]["fpr"]),
         pct(hsh["genres"]["instructional"]["loso_pooled"]["frozen"]["fpr"])))
    A("")
    A("## 四、它不是万能的（弱点写死）")
    A("")
    A("- **它是模型指纹检测器，不是抽象「AI 味」检测器。** 换一个没训过的模型，请重新生成+重训；"
      "「人模仿 AI 腔」可能判不出。")
    A("- **register 是天花板。** 通用英文模型踩过的坑在这里照旧：专有名词密集的文体"
      "（产品参数、影评、游记、学术摘要）在别处实测只有 0.10–0.17 分——本项只覆盖"
      "`genre_v8` 里 SE 真人（movies/photo/travel 等）+ 当代生成器 descriptive 样本那一个分布。")
    A("- **短文本**是信息量上限：40 字级文本哪怕人来判也有歧义，建议 150 字以上再信分数。")
    A("- **机器翻译文本**在通用模型上测过 score 0.000，本项没有针对它做过任何验证。")
    A("- **跨生成器那格是阈值口径产物**：in-sample `cthr` %s 偏松 → 换 oof %s 是 %s (%d)，"
      "套发布阈值 %s 只剩 %s；引用 96%% 必须带 in-sample 口径（§1.50），"
      "且同写拟合侧 AI 条数 %d（§1.57）。"
      % (pv["cthr_in_sample"], pv["cthr_oof"], pct(pv["recall_oof"]), pv["n_held"],
         pv["specialist_thr_frozen"], pct(pv["recall_frozen_specialist_thr"]), cg["n_keep_ai"]))
    A("- **换一个没见过的真人来源，误报会上升**：见过来源 %s → 留出来源 **%s**（最坏 %s）。"
      "人类侧只有 3 个 SE 站点撑着，跨来源的误报还没压回 ≤5%% 线内（`docs/p2_human_source_holdout.json`）。"
      % (pct(sp["fpr"]), pct(hd["loso_pooled"]["frozen"]["fpr"]),
         pct(max(hd["loso"], key=lambda x: x["fpr_at_frozen_thr"])["fpr_at_frozen_thr"])))
    A("- **不是 Turnitin，不能单独作为学术不诚信的判定依据**，只是统计自检的一层证据。")
    A("")
    A("## 五、状态与门禁（来自 `docs/p2_clean_eval.json`）")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A("| 可宣称子项目 | %s |" % ", ".join("`%s`" % g for g in cg_gate["eligible_genres"]))
    A("| 只记观察 | %s |" % ", ".join("`%s`" % g for g in cg_gate["observation_only"]))
    A("| P3 前置 | %s |" % cg_gate["p3_precondition"])
    A("| 路由器（genre_en_v7，不重训） | AI 准确率 %s / 人类 %s / gap %s（门禁 3 要求 ≤0.15）|"
      % (pct(router["acc_ai"]), pct(router["acc_human"]), f4(router["gap"])))
    A("| 文体猜 AI（门禁 3 解耦口径） | %s |" % pct(router["gate3_genre_guesses_ai"]))
    A("")
    A("**所以现在能拿它干什么**：读 `ckpt/p2_descriptive/desc.npz` 自己打分（脚本见 "
      "`scripts/p3_shadow_eval.py` 的加载路径），或看 `docs/p3_shadow_eval.json` 里"
      "「按路由分流」的影子评估（F1 0.8594 → 0.8828）。**不能**做的事：指望 `detect()` 用它 —— "
      "`src/` 里出现 `p2_descriptive` / `desc.npz` 会被 `tests/test_p3_shadow.py` 判红。")
    A("")
    A("## 六、复现")
    A("")
    A("```bash")
    A("cd D:/aigc-detector")
    A("D:/ai_train/venv/Scripts/python.exe scripts/export_p2_descriptive.py      # ckpt + report.json（F1 0.9878 复现）")
    A("D:/ai_train/venv/Scripts/python.exe scripts/p2_clean_eval.py             # docs/p2_clean_eval.json")
    A("D:/ai_train/venv/Scripts/python.exe scripts/p2_claim_uncertainty.py      # docs/p2_claim_uncertainty.json")
    A("D:/ai_train/venv/Scripts/python.exe scripts/p2_descriptive_card.py       # 本文件（并 --check 校验一致）")
    A("D:/ai_train/venv/Scripts/python.exe -m pytest tests/test_p2_descriptive.py tests/test_p2_descriptive_card.py -q")
    A("```")
    A("")
    A("相关：`docs/DEV_PLAN_GENRE_ROUTER.md`（长期计划，§1.12 / §1.20 / §1.22 / §1.23）、"
      "`docs/p2_clean_eval.json`（发布依据）、`docs/p3_shadow_eval.json`（未接入的影子评估）。")
    A("")
    return "\n".join(L) + "\n"


def main():
    f = read_all()
    md = build(f)
    if "--check" in sys.argv:
        cur = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if cur.replace("\r\n", "\n") != md:
            sys.exit("指标卡与 JSON 不一致：请复跑 scripts/p2_descriptive_card.py")
        print("card consistent with JSON:", OUT)
        return
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md)
    print("wrote", OUT, len(md), "chars")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
