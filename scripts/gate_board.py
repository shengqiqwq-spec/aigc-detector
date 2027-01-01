# -*- coding: utf-8 -*-
"""§7 八道硬门禁的机读状态板（回检#81，§1.68）

**为什么查**：计划文档 §7 有 8 条硬门禁，但每一条的证据散在 6 份 JSON 里
（`p2_clean_eval.json` / `gate6_openness.json` / `ai_provenance_audit.json` /
`zh_ai_provenance_audit.json` / `p2_cross_generator_thr_preview.json`），
而「今天哪道门禁在卡谁」只写在 §0 与 §9 的散文里。每 6 小时的回检第 4 步要手抄一遍，
抄错一个数字没人会红 —— 和 §1.44/#69/#80 同一类病灶：结论有产物，产物没有汇总点。

本脚本**只做聚合**：把已落盘的 JSON / ckpt report 里的判定读到一张表上，
不重训、不重跑评测、不改任何数字、不重新评分。唯一写操作 = 自己的一个 JSON
（`--check` 不写盘）。

**读什么**（全部是仓库内受跟踪文件，CI 上可复现）：

  * `docs/p2_clean_eval.json` → 门禁 1/2（各文体专用 vs 通用校准）、门禁 3（英文路由 gap +
    「文体猜AI」）、`claim_gate`（eligible / observation_only / P3 前置）
  * `ckpt/genre_*/report.json` → 门禁 3 中文侧（4 类 v1/v3、3 类域）、门禁 6 的文类外探针、
    **门禁 7 的类别列表**（`classes`）
  * `docs/gate6_openness.json` → 门禁 6（文类外 share）
  * `docs/ai_provenance_audit.json` / `docs/zh_ai_provenance_audit.json` → 门禁 8
  * `docs/p2_cross_generator_thr_preview.json` → 门禁 8 的阈值口径（in-sample vs oof）
  * `docs/DEV_PLAN_GENRE_ROUTER.md` §7 / §9 → 门禁 5 的测试基线 + 最近一次回检记下的实测条数
  * `docs/运行报告_2026-11-20.md` → 门禁 4 的唯一先例（第二批 55 条指南数据 → 已回退）

**八道门禁的 state 词表**（写死，读的人不用猜）：

  * `pass`           所有测得的候选都过，无例外
  * `partial`        既有过的也有卡住的（卡住的列在 `blocked_genres` / `blocked` 里）
  * `blocked`        只有卡住的
  * `observation_only` 只有 n_ai<30 的候选在测 → 不得立项
  * `prose_only`     规则只在散文里有先例，没有机读判定（本轮标出门禁 4）
  * `needs_decision` 规则字面与既成事实打架、且没有明文豁免（本轮标出门禁 7）
  * `regressed`      门禁 5 实测条数低于 §7 基线（出现即红）

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/gate_board.py
    D:/ai_train/venv/Scripts/python.exe scripts/gate_board.py --check
输出:
    docs/gate_board.json
"""
import argparse
import datetime
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOCS = os.path.join(ROOT, "docs")
PLAN = os.path.join(DOCS, "DEV_PLAN_GENRE_ROUTER.md")
OUT = os.path.join(DOCS, "gate_board.json")

# 判定线：原样来自计划文档（tests 会核这些字面量确实出现在 §7/§3.3 正文里，不是脚本自己发明）
GATE3_GAP_MAX = 0.15          # §7 门禁 3：「差>0.15」
GATE6_SHARE_MAX = 0.30        # §7 门禁 6：「必须 < 30%」
GATE3_GUESS_AI_MAX = 0.80     # §1.7：「若文体猜AI准确率降到 <80%，门禁3解除」
GATE3_HUMAN_F1_MIN = 0.80     # scripts/train_genre_zh_v1.py 的 gate3 判据：human_f1 / ai_f1 >= 0.80
FPR_LINE = 0.005              # §7 门禁 2：「人类误报上升 > 0.5 点」

# §3.3 规则 1 的两张词表（原文：register 词=正式/口语/书面/中性；domain 词=公文/教程/学术/影评/营销）
REGISTER_WORDS = ("formal", "colloquial")
DOMAIN_WORDS = ("instructional", "descriptive", "academic")

# ⚠️ CI 上没有 `ckpt/genre_zh*`：`.gitignore` 把三个中文路由器 ckpt 明确挡在仓外
#（「不进仓库 —— 一个能 import 但没接任何入口的模型会诱使别人直接接线」）。
# 所以中文路由器的数字必须从**在仓的** `docs/zh_rebuild_preview.json` 读
#（`frozen_reference.control_*` 与 A0 臂的 per_class_test 就是冻结模型的指标与类别列表）。
EN_ROUTER = "ckpt/genre_en_v7/report.json"     # 在仓（git ls-files 命中）
ZH_PREVIEW = "docs/zh_rebuild_preview.json"     # 在仓；中文冻结路由器的唯一机读来源
ZH_ARM = "A0_rebuild_as_is"
ZH_3CLASS_ARM_KEY = "router_3class_no_colloquial"

PASSED_RE = re.compile(r"(\d+)\s*passed\s*/\s*(\d+)\s*skipped")
ROW_DATE_RE = re.compile(r"^\|\s*(\d{4}-\d{2}-\d{2}[^|]*)\|")


def _load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def _text(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def _blocks(plan_text):
    lines = plan_text.split("\n")
    idx = {}
    for key, head in (("7", "## §7"), ("8", "## §8"), ("9", "## §9")):
        idx[key] = next(i for i, ln in enumerate(lines) if ln.startswith(head))
    g7 = "\n".join(lines[idx["7"]:idx["8"]])
    g9 = "\n".join(lines[idx["9"]:])
    return g7, g9


def _state_from(clear, blocked, obs):
    if blocked:
        return "partial" if clear else "blocked"
    if obs:
        return "partial" if clear else "observation_only"
    return "pass"


# ---------------------------------------------------------------- 门禁 1 / 2
def _gate1(cle):
    sp = cle["sections"]["specialist"]
    per = {}
    for g, v in sp.items():
        per[g] = {"n_ai": v["n_ai"], "n_human": v["n_human"], "n_ai_ok": v["n_ai_ok"],
                  "delta_f1": v["delta_f1"], "gate_f1": v["gate_f1"],
                  "verdict": v["verdict"], "claim_eligible": v["claim_eligible"]}
    clear = [g for g, v in per.items() if v["gate_f1"] and v["n_ai_ok"]]
    blocked = [g for g, v in per.items() if not v["gate_f1"]]
    obs = [g for g, v in per.items() if v["gate_f1"] and not v["n_ai_ok"]]
    return {
        "id": 1,
        "title": "新检测器在该文体独立集上不优于通用模型 → 不发布，回退",
        "state": _state_from(clear, blocked, obs),
        "criterion": "专用 F1 ≥ 通用校准 F1 + 0.02（`gate_f1`）；且 n_ai≥30 才可立项（§7 附加要求）",
        "clear_genres": clear, "blocked_genres": blocked, "observation_only_genres": obs,
        "per_genre": per,
        "sources": ["docs/p2_clean_eval.json"],
    }


def _gate2(cle):
    sp = cle["sections"]["specialist"]
    per = {}
    for g, v in sp.items():
        per[g] = {"n_human": v["n_human"], "delta_fpr": v["delta_fpr"], "gate_fpr": v["gate_fpr"],
                  "specialist_fpr": v["specialist"]["fpr"], "general_fpr": v["general_calibrated"]["fpr"]}
    clear = [g for g, v in per.items() if v["gate_fpr"]]
    blocked = [g for g, v in per.items() if not v["gate_fpr"]]
    max_delta = max(v["delta_fpr"] for v in per.values())
    return {
        "id": 2,
        "title": "人类误报上升 > 0.5 点 → 回滚",
        "state": _state_from(clear, blocked, []),
        "criterion": "专用误报 ≤ 通用校准误报（`gate_fpr`），红线 ΔFPR > +0.005",
        "line": FPR_LINE,
        "max_delta_fpr": max_delta,
        "margin_to_line": round(FPR_LINE - max_delta, 4),
        "clear_genres": clear, "blocked_genres": blocked,
        "per_genre": per,
        "sources": ["docs/p2_clean_eval.json"],
    }


# ---------------------------------------------------------------- 门禁 3
def _gate3(cle):
    r = cle["sections"]["router"]
    en_rep = _load(EN_ROUTER)
    en = {"classes": en_rep.get("classes"),
          "acc_ai": r["acc_ai"], "acc_human": r["acc_human"], "gap": r["gap"],
          "gap_le_line": r["gap"] <= GATE3_GAP_MAX,
          "genre_guesses_ai": r["gate3_genre_guesses_ai"],
          "genre_guesses_ai_lt_line": r["gate3_genre_guesses_ai"] < GATE3_GUESS_AI_MAX,
          "source": "docs/p2_clean_eval.json sections.router"}
    zhp = _load(ZH_PREVIEW)
    arm = zhp["arms"][ZH_ARM]
    zh = {}
    for key, metrics, arm_key in (
            ("zh_v1_4class", zhp["frozen_reference"]["control_4class"], "router_4class"),
            ("zh_3class", zhp["frozen_reference"]["control_3class"], ZH_3CLASS_ARM_KEY)):
        per_class = arm[arm_key].get("per_class_test") or {}
        zh[key] = {
            "classes": sorted(per_class),
            "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
            "ai_f1": metrics["ai_f1"], "human_f1": metrics["human_f1"], "gap": metrics["gap"],
            "gate3": {"human_f1_ge_080": metrics["human_f1"] >= GATE3_HUMAN_F1_MIN,
                      "ai_f1_ge_080": metrics["ai_f1"] >= GATE3_HUMAN_F1_MIN,
                      "gap_le_015": abs(metrics["gap"]) <= GATE3_GAP_MAX},
            # 文类外探针（3 类域 91.84% ≥0.45 硬塞）只在 ckpt/genre_zh_3class/report.json，
            # 而那个目录被 .gitignore 挡在仓外 → 这里不读它，只记「正文口径」
            "out_of_taxonomy_probe": None,
            "out_of_taxonomy_probe_note": "探针结果不在仓库（ckpt/genre_zh* 被 .gitignore 挡在仓外）；"
                                          "口径见 docs/DEV_PLAN_GENRE_ROUTER.md §1.11 / §1.13",
            "source": ZH_PREVIEW + " frozen_reference." + ("control_4class" if arm_key == "router_4class"
                                                          else "control_3class"),
        }
    en_ok = en["gap_le_line"] and en["genre_guesses_ai_lt_line"]
    zh_ok = [k for k, v in zh.items() if all(v["gate3"].values())]
    zh_blocked = [k for k, v in zh.items() if not all(v["gate3"].values())]
    return {
        "id": 3,
        "title": "文体分类器对人类文本准确率显著低于 AI 文本（差>0.15）→ 停止，回 P0 修数据",
        "state": ("partial" if (en_ok and zh_blocked) else
                  ("pass" if (en_ok and not zh_blocked) else "blocked")),
        "criterion": "|acc_ai-acc_human| ≤ 0.15；英文另看「文体猜AI」< 0.80（§1.7）；"
                     "中文按 train_genre_zh_v1.py 的 gate3（human_f1 / ai_f1 ≥ 0.80、gap ≤ 0.15）"
                     "+ 文类外探针（该探针的产物不在仓库）",
        "line_gap": GATE3_GAP_MAX, "line_genre_guesses_ai": GATE3_GUESS_AI_MAX,
        "line_human_f1": GATE3_HUMAN_F1_MIN,
        "en_v7": en, "zh": zh, "zh_pass": zh_ok, "zh_blocked": zh_blocked,
        "zh_not_shipped_note": "3 类域过了门禁 3，但 §1.11 的文类外探针（91.84% ≥0.45 硬塞）→ 不接入 "
                               "detect()；英文 v7 是唯一在线的文体路由器",
        "sources": [EN_ROUTER, ZH_PREVIEW, "docs/p2_clean_eval.json"],
    }


# ---------------------------------------------------------------- 门禁 4
def _gate4():
    rel = "docs/运行报告_2026-11-20.md"
    txt = _text(rel)
    hits = [ln.strip() for ln in txt.split("\n") if "第二批" in ln and "回退" in ln]
    return {
        "id": 4,
        "title": "第二批同类数据无泛化（历史教训）→ 立即回滚，不加数据",
        "state": "prose_only",
        "criterion": "加同分布新数据后若在未见样本上没有泛化 → 回滚这批数据",
        "evidence": {"file": rel, "lines": [h[:200] for h in hits], "n_hits": len(hits)},
        "note": "没有机读产物记录「某批数据被判无泛化并回退」；唯一先例是历史运行报告的散文。"
                "本轮只登记这笔债，不改历史文档、不补造产物",
        "sources": [rel],
    }


# ---------------------------------------------------------------- 门禁 5
def _gate5(plan_text):
    g7, g9 = _blocks(plan_text)
    base_line = next((ln for ln in g7.split("\n") if "随阶段上调" in ln), "")
    base_seq = PASSED_RE.findall(base_line)
    rows = [ln for ln in g9.split("\n") if ROW_DATE_RE.match(ln)]
    rec = None
    rec_row = None
    for ln in rows:
        m = PASSED_RE.findall(ln)
        if m:
            rec = m[-1]
            rec_row = ROW_DATE_RE.match(ln).group(1).strip()
    baseline = {"passed": int(base_seq[-1][0]), "skipped": int(base_seq[-1][1]),
                "n_entries": len(base_seq), "first": int(base_seq[0][0])} if base_seq else None
    last = {"passed": int(rec[0]), "skipped": int(rec[1]), "row": rec_row} if rec else None
    ok = bool(baseline and last and last["passed"] >= baseline["passed"])
    return {
        "id": 5,
        "title": "任一阶段导致现有测试失败 → 立即修复或回退，不得带病发布",
        "state": "pass" if ok else "regressed",
        "criterion": "§7 基线链只许升不许降；最近一次回检 §9 行记下的实测条数不得低于基线",
        "baseline_from_plan_s7": baseline,
        "last_recorded_from_s9": last,
        "sources": ["docs/DEV_PLAN_GENRE_ROUTER.md §7 基线链", "docs/DEV_PLAN_GENRE_ROUTER.md §9 最后一行"],
    }


# ---------------------------------------------------------------- 门禁 6
def _gate6():
    d = _load("docs/gate6_openness.json")
    cats = d["categories"]
    n = sum(c["n"] for c in cats.values())
    hits = sum(c["hits"] for c in cats.values())
    share = hits / n if n else None
    ind = d["indomain"]
    return {
        "id": 6,
        "title": "文体路由器不得给不负责的文体一个自信标签（文类外拒识）",
        "state": "pass" if (share is not None and share < GATE6_SHARE_MAX) else "blocked",
        "criterion": "全部负样本为分母，share(conf ≥ 阈值) < 30%；附加：in-domain 误拒不得显著",
        "line": GATE6_SHARE_MAX,
        "hits": hits, "n": n, "share": round(share, 4) if share is not None else None,
        "per_category": {k: {"n": v["n"], "hits": v["hits"]} for k, v in cats.items()},
        "indomain_false_reject": {k: v["false_reject_rate"] for k, v in ind.items()},
        "sources": ["docs/gate6_openness.json"],
    }


# ---------------------------------------------------------------- 门禁 7
def _gate7():
    zhp = _load(ZH_PREVIEW)
    arm = zhp["arms"][ZH_ARM]
    routers = {
        "en_v7": (list(_load(EN_ROUTER).get("classes") or []), EN_ROUTER),
        "zh_v1_4class": (sorted(arm["router_4class"].get("per_class_test") or {}),
                         ZH_PREVIEW + " arms.A0.router_4class.per_class_test"),
        "zh_3class": (sorted(arm[ZH_3CLASS_ARM_KEY].get("per_class_test") or {}),
                      ZH_PREVIEW + " arms.A0." + ZH_3CLASS_ARM_KEY + ".per_class_test"),
    }
    per = {}
    mixed = []
    for key, (classes, src) in routers.items():
        reg = [c for c in classes if c in REGISTER_WORDS]
        dom = [c for c in classes if c in DOMAIN_WORDS]
        is_mixed = bool(reg and dom)
        per[key] = {"classes": classes, "register_words": reg, "domain_words": dom,
                    "mixed": is_mixed, "source": src}
        if is_mixed:
            mixed.append(key)
    return {
        "id": 7,
        "title": "标签轴混淆（语域词与领域词塞进同一个单标签列表）→ 停止训练并按 §3.3 拆轴",
        "state": "needs_decision" if mixed else "pass",
        "criterion": "§3.3 规则 1 同轴检查：类别列表不得同时出现 register 词与 domain 词；"
                     "规则 2 细粒度类重合检查（判例 §1.11）",
        "register_word_list": list(REGISTER_WORDS), "domain_word_list": list(DOMAIN_WORDS),
        "per_router": per, "mixed_routers": mixed,
        "note": "§3.3 是 2026-12-13 18:00 加进来的；已发布的英文 4 类 v7（12-12）与中文 3 类域"
                "都属于「字面不合规、实测可用」，文档里没有一条明文豁免。本轮只标 needs_decision，"
                "不改任何 ckpt、不改 §3.3 正文",
        "sources": [EN_ROUTER, ZH_PREVIEW, "docs/DEV_PLAN_GENRE_ROUTER.md"],
    }


# ---------------------------------------------------------------- 门禁 8
def _gate8():
    en = _load("docs/ai_provenance_audit.json")
    zh = _load("docs/zh_ai_provenance_audit.json")
    thr = _load("docs/p2_cross_generator_thr_preview.json")
    zh_frozen = zh["frozen"]
    under_oof = {g: {"cthr_in_sample": v.get("cthr_in_sample"), "cthr_oof": v.get("cthr_oof"),
                     "recall_in_sample": v.get("recall_in_sample"), "recall_oof": v.get("recall_oof"),
                     "recall_drop_pp_oof_minus_in": v.get("recall_drop_pp_oof_minus_in")}
                 for g, v in thr.get("genres", {}).items()
                 if "recall_oof" in v}
    en_ok = en.get("unknown_gen_total") == 0 and all(
        v.get("cross_generator_claim_valid") for v in en["genres"].values())
    zh_valid = [g for g, v in zh_frozen["genres"].items() if v.get("cross_generator_claim_valid")]
    return {
        "id": 8,
        "title": "AI provenance 完整性：生成器标签未知（`?`）的跨生成器召回一律无效",
        "state": "partial" if (en_ok and len(zh_valid) < len(zh_frozen["genres"])) else (
            "pass" if en_ok else "blocked"),
        "criterion": "AI 行生成器标签必须真实；未知当生成器的召回在 JSON 里带 valid:false，"
                     "不得进 README/汇报；引用跨生成器还要写阈值口径（in-sample/oof）",
        "en": {"unknown_gen_total": en.get("unknown_gen_total"),
               "affected_claims": en.get("affected_claims"),
               "all_genres_claim_valid": en_ok,
               "per_genre": {g: {"ai_rows": v["ai_rows_total"], "unknown_gen": v["unknown_gen"],
                                 "claim_valid": v["cross_generator_claim_valid"]}
                             for g, v in en["genres"].items()}},
        "zh": {"unknown_gen_total": zh_frozen["unknown_gen_total"],
               "unknown_share": zh_frozen["unknown_share"],
               "claim_valid_genres": zh_valid,
               "all_invalid": not zh_valid,
               "per_genre": {g: {"ai_rows": v["ai_rows_total"], "unknown_gen": v["unknown_gen"],
                                 "claim_valid": v["cross_generator_claim_valid"]}
                             for g, v in zh_frozen["genres"].items()}},
        "threshold_caveat": {"source": "docs/p2_cross_generator_thr_preview.json", "by_genre": under_oof},
        "sources": ["docs/ai_provenance_audit.json", "docs/zh_ai_provenance_audit.json",
                    "docs/p2_cross_generator_thr_preview.json"],
    }


# ---------------------------------------------------------------- 组装
def build():
    plan_text = _text("docs/DEV_PLAN_GENRE_ROUTER.md")
    cle = _load("docs/p2_clean_eval.json")
    gates = [_gate1(cle), _gate2(cle), _gate3(cle), _gate4(), _gate5(plan_text), _gate6(),
             _gate7(), _gate8()]
    cg = cle["claim_gate"]

    findings = []
    g7 = next(g for g in gates if g["id"] == 7)
    if g7["mixed_routers"]:
        findings.append({
            "id": "gate7_literal_label_axis",
            "severity": "observation",
            "summary": ("§3.3 规则 1 按字面（register 词 + domain 词不得同列表）判全部 %d 个已存在路由器"
                        "不合规（%s），但 §3.3 是 2026-12-13 才加的、这些路由器 12-12/13 就定型，"
                        "文档里没有豁免条目 → 需要主人拍板：改 §3.3 规则 1 的措辞（以规则 2 细粒度类"
                        "重合为准）还是给既存路由器写明文豁免"
                        % (len(g7["mixed_routers"]), ",".join(g7["mixed_routers"]))),
            "evidence": {k: v["classes"] for k, v in g7["per_router"].items()},
        })
    g4 = next(g for g in gates if g["id"] == 4)
    if g4["state"] == "prose_only":
        findings.append({
            "id": "gate4_no_machine_record",
            "severity": "gap",
            "summary": "门禁 4（第二批无泛化→回滚）只有历史运行报告里的散文先例，没有机读记录",
            "evidence": g4["evidence"],
        })
    g8 = next(g for g in gates if g["id"] == 8)
    if g8["zh"]["all_invalid"]:
        findings.append({
            "id": "gate8_zh_provenance_blocked",
            "severity": "blocker",
            "summary": ("中文 genre_v9_zh 的 AI 行 %d 条生成器为占位符（%.1f%%）→ 4 类全部 "
                        "cross_generator_claim_valid=false，中文今天做不了任何留出生成器结论"
                        % (g8["zh"]["unknown_gen_total"], 100 * g8["zh"]["unknown_share"])),
            "evidence": g8["zh"]["per_genre"],
        })

    summary = {}
    for g in gates:
        summary.setdefault(g["state"], []).append(g["id"])
    blocked_ids = [g["id"] for g in gates if g["state"] in
                   ("blocked", "partial", "regressed", "needs_decision")]

    return {
        "generated_from": "scripts/gate_board.py",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "round": "回检#81",
        "read_only": True,
        "not_a_claim": ("本表只汇总仓库内已有的判定产物，不是新指标；不得把表里的数字当能力宣称引用 —— "
                        "能力宣称仍以 docs/p2_clean_eval.json 的 claim_gate 与各自指标卡为准"),
        "plan": "docs/DEV_PLAN_GENRE_ROUTER.md",
        "gates": gates,
        "summary": {"by_state": summary, "blocked_gates": blocked_ids},
        "p2_claims": {"eligible_genres": cg["eligible_genres"],
                      "observation_only": cg["observation_only"],
                      "min_ai_for_claim": cg["min_ai_for_claim"],
                      "p3_precondition": cg["p3_precondition"],
                      "p3_precondition_met": len(cg["eligible_genres"]) >= 2,
                      "rule": cg["rule"]},
        "findings": findings,
        "verdict": "blocked" if blocked_ids else "ok",
    }


def _strip_volatile(o):
    o = dict(o)
    o.pop("generated_at", None)
    return o


def main():
    ap = argparse.ArgumentParser(description="§7 八道硬门禁的机读状态板（只读聚合）")
    ap.add_argument("--check", action="store_true", help="只校验磁盘 JSON 是否等于现算结果，不写盘")
    args = ap.parse_args()
    out = build()
    if args.check:
        try:
            old = json.load(open(OUT, encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print("CHECK FAIL: cannot read", OUT, exc)
            sys.exit(1)
        a, b = _strip_volatile(out), _strip_volatile(old)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff:
            print("CHECK FAIL keys:", diff)
            sys.exit(1)
        print("CHECK OK", out["summary"]["by_state"])
        return
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote", OUT)
    print("states:", out["summary"]["by_state"])
    print("p2 eligible:", out["p2_claims"]["eligible_genres"],
          "| p3 precondition met:", out["p2_claims"]["p3_precondition_met"])


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    main()
