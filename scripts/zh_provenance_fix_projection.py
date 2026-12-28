# -*- coding: utf-8 -*-
"""中文门禁 8 的债「修 ①」到底能买到什么 —— 只读投影（不生成、不改数据）。

背景
----
§1.49 量清了中文 `genre_v9_zh` 的 provenance 债：AI 883 行里 225 行生成器是 `?`，
已知侧 3/4 类只有 VL-30B 单生成器 → 中文 4 类 `cross_generator_claim_valid` 全 False，
今天任何一类都做不了「留出生成器」。§1.49 写了三条修法，但从没量过**修法 ① 的实际收益**：

  ① 重新生成这 211–225 条时把 model 写进行字段（盘上唯一可用生成器 = `D:/models/ov_qwen1.5b`
     = Qwen2.5-1.5B-OV-GPU；VL-30B GGUF 仍缺）；
  ② 把它们从 AI 类剔掉；
  ③ 补一条新的已知生成器来源。

本脚本在内存里投影 ① 与 ②，按 `p2_clean_eval.py` 的同一条规则（`held = 测试里
最多的生成器` + 入口条件 `n_held>=8 and len(keep)>=100 and 两类都在`）算出每个文体：

* 投影后测试里各生成器条数、`held_out_generator`、`n_held`；
* §7「AI 测试样本 <30 只记观察」这条线过不过（`clears_n30` / `shortfall_to_30`）；
* 留出生成器之后**拟合侧还剩多少条 AI**（`n_keep_ai`）—— 这一格是 §7 门禁 8 从没
  要求披露的，但决定「跨生成器召回」这句话有多硬；
* 代价：225 行文本被新生成的文本替换 → 中文冻结切分的所有数字（路由器 0.7282 等）
  都要重测，且这是一次**数据变更**，不在任何已拍板项里。

顺带把英文已发布数字的同一格算出来（`genre_v8`，只读）当参照：英文 formal 100%(42)
的留出生成器模型是拿 **36 条** AI 行的拟合出来的（17 `qwen15` + 19 VL-30B）、
descriptive 96%(75) 是 **27 条**（VL-30B）—— 所以「拟合侧只有 50 条」不是中文特有的弱，
是今天所有跨生成器数字共同的口径，只是从没写出来过。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/zh_provenance_fix_projection.py
    D:/ai_train/venv/Scripts/python.exe scripts/zh_provenance_fix_projection.py --help
输出: docs/zh_provenance_fix_projection.json
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh")
EN_DIR = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(HERE, "docs", "zh_provenance_fix_projection.json")
SCRIPT = "scripts/zh_provenance_fix_projection.py"
CLASSES = ("colloquial", "descriptive", "formal", "instructional")
MIN_AI_FOR_CLAIM = 30          # §7 附加要求，同 p2_clean_eval.MIN_AI_FOR_CLAIM
LOCAL_GEN = "Qwen2.5-1.5B-OV-GPU"   # 盘上唯一可用生成器（D:/models/ov_qwen1.5b，§1.25）
UNKNOWN = {"?", "", "none", "None", "unknown", "nan"}


def gen_of(row):
    """生成器 = gkey 最后一段（与 p2_clean_eval / zh_ai_provenance_audit 同口径）。"""
    parts = str(row.get("gkey") or "").split("|")
    return parts[-1] if parts else "?"


def is_unknown(row):
    return (gen_of(row) in UNKNOWN) or (str(row.get("model") or "").strip() in UNKNOWN)


def load_dir(d):
    rows = {}
    for split in ("train", "val", "test"):
        p = os.path.join(d, split + ".jsonl")
        if not os.path.exists(p):
            raise SystemExit("缺数据: %s（设 GENRE_DIR_V9ZH / GENRE_DIR_V8）" % p)
        rows[split] = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return rows


def held_rule(fit_rows, test_ai):
    """照 p2_clean_eval 的规则：held = 测试里最多的生成器；返回 held/n_held/keep 统计。"""
    gens = collections.Counter(gen_of(r) for r in test_ai)
    held = gens.most_common(1)[0][0]
    held_rows = [r for r in test_ai if gen_of(r) == held]
    keep = [r for r in fit_rows if not (int(r["is_ai"]) == 1 and gen_of(r) == held)]
    return {
        "held_out_generator": held,
        "n_held": len(held_rows),
        "n_keep": len(keep),
        "n_keep_ai": sum(1 for r in keep if int(r["is_ai"]) == 1),
        "enters_p2_clean_eval": bool(
            len(held_rows) >= 8 and len(keep) >= 100
            and len({int(r["is_ai"]) for r in keep}) == 2),
        "clears_n30": len(held_rows) >= MIN_AI_FOR_CLAIM,
        "shortfall_to_30": max(0, MIN_AI_FOR_CLAIM - len(held_rows)),
        "test_gen_counts": dict(gens),
    }


def project(rows):
    out = {}
    for g in CLASSES:
        test_ai = [r for r in rows["test"] if r["top"] == g and int(r["is_ai"]) == 1]
        frozen = {
            "n_ai_test": len(test_ai),
            "test_gen_counts_frozen": dict(collections.Counter(gen_of(r) for r in test_ai)),
            "unknown_by_split": {s: sum(1 for r in rows[s] if r["top"] == g
                                        and int(r["is_ai"]) == 1 and is_unknown(r))
                                 for s in ("train", "val", "test")},
        }

        # 方案 ①：把未知行重新生成并标成盘上唯一的本地生成器
        def relabeled(r):
            rr = dict(r)
            if is_unknown(rr):
                parts = str(rr.get("gkey") or "").split("|")
                parts[-1] = LOCAL_GEN
                rr["gkey"] = "|".join(parts) if len(parts) > 1 else LOCAL_GEN
                rr["model"] = LOCAL_GEN
            return rr

        fit1 = [relabeled(r) for r in rows["train"] + rows["val"] if r["top"] == g]
        test_ai1 = [relabeled(r) for r in rows["test"]
                    if r["top"] == g and int(r["is_ai"]) == 1]
        s1 = held_rule(fit1, test_ai1)

        # 方案 ②：把未知行整批剔掉（不改文本）
        keep_known_fit = [r for r in rows["train"] + rows["val"]
                          if r["top"] == g and int(r["is_ai"]) == 0]\
            + [r for r in rows["train"] + rows["val"]
               if r["top"] == g and int(r["is_ai"]) == 1 and not is_unknown(r)]
        test_ai2 = [r for r in test_ai if not is_unknown(r)]
        s2 = held_rule(keep_known_fit, test_ai2) if test_ai2 else \
            {"held_out_generator": None, "n_held": 0, "n_keep": len(keep_known_fit),
             "n_keep_ai": 0, "enters_p2_clean_eval": False, "clears_n30": False,
             "shortfall_to_30": MIN_AI_FOR_CLAIM, "test_gen_counts": {}}

        out[g] = {
            "frozen": frozen,
            "fix1_regenerate_unknown_local_gen": dict(
                s1,
                relabeled_rows=frozen["unknown_by_split"],
                rows_text_replaced=sum(frozen["unknown_by_split"].values()),
                note=("225 行里属于本类的未知行会被新文本替换 → 冻结切分内容变化，"
                      "中文路由器/clean_eval 等所有冻结数字须重测；本脚本未执行"),
            ),
            "fix2_drop_unknown_rows": dict(
                s2,
                dropped_rows=sum(frozen["unknown_by_split"].values()),
                note="只删不补：剔完后多数类只剩 VL-30B 单生成器 → keep 侧 AI=0，连拟合都做不了",
            ),
        }
    return out


def english_reference():
    """英文已发布的跨生成器数字，拟合侧 AI 条数是多少（§1.50 之后才有的口径）。"""
    rows = load_dir(EN_DIR)
    out = {}
    for g in CLASSES:
        fit = [r for r in rows["train"] + rows["val"] if r["top"] == g]
        test_ai = [r for r in rows["test"] if r["top"] == g and int(r["is_ai"]) == 1]
        rec = held_rule(fit, test_ai)
        rec["fit_ai_by_gen"] = dict(collections.Counter(
            gen_of(r) for r in fit if int(r["is_ai"]) == 1))
        rec["n_human_fit"] = sum(1 for r in fit if int(r["is_ai"]) == 0)
        out[g] = rec
    return out


def main():
    ap = argparse.ArgumentParser(
        description="中文门禁 8 债「修 ①/②」只读投影：修完能不能出留出生成器结论")
    ap.add_argument("--check", action="store_true", help="只校验现有 JSON 是否与盘上重算一致（不写）")
    a = ap.parse_args()

    rows = load_dir(FROZEN)
    all_rows = rows["train"] + rows["val"] + rows["test"]
    ai = [r for r in all_rows if int(r["is_ai"]) == 1]
    proj = project(rows)
    en = english_reference()

    res = {
        "script": SCRIPT,
        "read_only": True,
        "wrote_only": "docs/zh_provenance_fix_projection.json",
        "what": ("把 §1.49 的两条修法（① 未知行重新生成并标真生成器 / ② 整批剔掉）在内存里投影，"
                 "照 p2_clean_eval 的 held 规则算每个文体修完能不能出「留出生成器」结论"),
        "why": ("§1.49 列了三条修法但没量收益；本脚本只读投影，未生成任何文本、未改切分"),
        "min_ai_for_claim": MIN_AI_FOR_CLAIM,
        "local_generator_used_for_projection": {
            "name": LOCAL_GEN,
            "path": "D:/models/ov_qwen1.5b",
            "note": "盘上唯一可用生成器（Qwen2.5-1.5B-OV-GPU）；VL-30B GGUF 仍缺，因此投影只能把未知行算成它",
        },
        "frozen_overview": {
            "rows": len(all_rows),
            "ai_rows": len(ai),
            "human_rows": len(all_rows) - len(ai),
            "unknown_gen_total": sum(1 for r in ai if is_unknown(r)),
            "unknown_by_split": {s: sum(1 for r in rows[s]
                                        if int(r["is_ai"]) == 1 and is_unknown(r))
                                 for s in ("train", "val", "test")},
        },
        "scenarios": proj,
        "english_reference": en,
    }

    f1 = {g: proj[g]["fix1_regenerate_unknown_local_gen"] for g in CLASSES}
    f2 = {g: proj[g]["fix2_drop_unknown_rows"] for g in CLASSES}
    res["summary"] = {
        "fix1_clears_n30": sorted(g for g in CLASSES if f1[g]["clears_n30"]),
        "fix1_still_below_n30": {g: f1[g]["n_held"] for g in CLASSES if not f1[g]["clears_n30"]},
        "fix1_keep_ai_by_genre": {g: f1[g]["n_keep_ai"] for g in CLASSES},
        "fix1_held_by_genre": {g: f1[g]["held_out_generator"] for g in CLASSES},
        "fix2_claimable": sorted(g for g in CLASSES
                                 if f2[g]["enters_p2_clean_eval"] and f2[g]["clears_n30"]),
        "fix2_keep_ai_by_genre": {g: f2[g]["n_keep_ai"] for g in CLASSES},
        "english_published_fit_ai_side": {
            "formal": en["formal"]["n_keep_ai"],
            "descriptive": en["descriptive"]["n_keep_ai"],
        },
        "punchline": (
            "修 ①（225 条未知行用本地 Qwen2.5-1.5B 重生成并标真生成器）之后，按 p2_clean_eval 自身的 "
            "held 规则，4 类里 3 类会越过 §7 的 n>=30 门槛（formal 31 / instructional 32 / descriptive 41），"
            "colloquial 只有 18 仍不过；但每类的留出生成器模型都只在 ~50 条 AI 行上拟合"
            "（formal 53 / instructional 49 / descriptive 50）——与已发布的英文 formal 100%(42)、"
            "descriptive 96%(75) 的拟合侧（36 条 / 27 条）同级，不是中文特有的弱。"
            "修 ②（只剔不补）连拟合都做不了：剔完只剩 VL-30B 单生成器，keep 侧 AI=0。"
        ),
        "not_a_claim": (
            "本投影不是结论、不构成任何 cross_generator 宣称：① 需要真的重生成 225 行（本次未做），"
            "② 会替换冻结切分的文本、令中文所有冻结数字（路由器 4 类人类 F1 0.7282 等）重测，"
            "属于数据变更，须主人拍板；今天中文 4 类 cross_generator_claim_valid 仍是 False（§1.49）"
        ),
    }
    res["caveats"] = [
        "未改 genre_v9_zh / genre_v8 / 切分 / ckpt / 任何指标 JSON；未生成任何文本",
        "投影把未知行一律算成 Qwen2.5-1.5B-OV-GPU（盘上唯一可用生成器），实际重生成时若换模型，逐类条数会变",
        "修 ① 会替换 225 行文本（train 134 / val 32 / test 59）→ 冻结切分的全部中文数字都要重测，不能与 0.7282 直接比",
        "n_keep_ai 是拟合侧 AI 条数，§7 门禁 8 的条文没有要求披露（只在 p2_cross_generator_thr_preview.json 里有同名字段），英文已发布数字这一格同样只有 36/27",
        "中文 router 4 类模型仍未发布、中文 A/B/C + A1/A2 仍待主人拍板；本投影不替主人做决定",
    ]
    res["untouched"] = ["genre_v9_zh", "genre_v8", "ckpt/", "docs/p2_clean_eval.json",
                        "src/genre_router.py", "§7 规则", "claim_gate"]

    if a.check:
        cur = json.load(open(OUT, encoding="utf-8"))
        same = cur.get("scenarios") == res["scenarios"] and cur.get("summary") == res["summary"]
        print("check:", "一致" if same else "不一致（需重跑本脚本）")
        raise SystemExit(0 if same else 1)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    for g in CLASSES:
        print(f"[{g}] unknown={sum(proj[g]['frozen']['unknown_by_split'].values())} "
              f"fix1 held={f1[g]['held_out_generator']} n={f1[g]['n_held']} "
              f"keepAI={f1[g]['n_keep_ai']} n30={f1[g]['clears_n30']} | "
              f"fix2 n={f2[g]['n_held']} keepAI={f2[g]['n_keep_ai']} "
              f"enter={f2[g]['enters_p2_clean_eval']}")
    print("en fit-side AI: formal", en["formal"]["n_keep_ai"],
          "descriptive", en["descriptive"]["n_keep_ai"])
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    getattr(sys.stdout, "reconfigure", lambda **kw: None)(encoding="utf-8")
    main()
