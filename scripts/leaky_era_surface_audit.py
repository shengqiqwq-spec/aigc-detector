# -*- coding: utf-8 -*-
"""泄漏年代（genre_v7）产物口径审计（回检#82，§1.69）

**为什么查**：2026-12-13（§1.8）查实 `genre_v7` 的「分组留出」不成立 ——
分组键把行下标拼进了 hash（`hash(text + str(i)) % 50`），配平期的有放回抽样造出
重复行 → **21–52% 的 test 原文同时出现在 train**。该轮只给 `docs/p2_genre_specialist.json`
加了 `WARNING`（三个 v7 产物里唯一一个），并在 §1.8 / §7 写了影响面；可**同年代的另两个
产物和它们背后的脚本、以及 §5 的 SOP 基线表**一直把泄漏数字当正常读数端出来：

  1. `docs/p2_baseline_en.json` —— 无任何泄漏警示字段（同目录 `p2_genre_specialist.json` 有）。
  2. `docs/p2_threshold_calib.json` —— 同上。
  3. `docs/DEV_PLAN_GENRE_ROUTER.md` §5「P2 基线实测」表 —— 从表头到「P2 实验 2」标题之间
     **0 处「泄漏」字样**；读 SOP 的人拿 16.4% 当门禁 2 基准，而 §7 早就写明这组数字
     「不能作为门禁基准」。§1.8 的免责在 1700 行之外。
  4. `scripts/p2_baseline.py` —— docstring 第 8 行与打印行仍声称「**分组留出**集(按生成器/来源分离)」，
     这正是 §1.8 证伪的那句话；脚本里 0 处泄漏提示。
  5. `scripts/p2_threshold_calib.py` —— docstring 只说「val 定阈 / test 验」，0 处泄漏提示。

修法（数字一个不改，只加口径）：
  * 两个 JSON 由**自己的生成脚本**加 `SPLIT_WARNING` + `leaky_split: true` 两个**新增字段**
    （脚本里放同一常量，重跑即复现 → 以后不会再漂）；重跑后与旧文件逐字节比，只多这两个键。
  * §5 表下补一段 `> ⚠️` 口径（指向 §1.8 与 v8 干净表），表内数字一个未动。
  * 两个脚本的 docstring / 打印行改成实话（v7 含跨集重复，§1.8），删掉「分组留出」的说法。

本脚本只读 JSON / 文档 / 脚本源码（唯一写操作 = 自己的两个 JSON，`--check` 不写盘），
不改 ckpt / 指标数字 / 切分 / 训练数据 / 规则。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/leaky_era_surface_audit.py
    D:/ai_train/venv/Scripts/python.exe scripts/leaky_era_surface_audit.py --check
    D:/ai_train/venv/Scripts/python.exe scripts/leaky_era_surface_audit.py --found
输出:
    docs/leaky_era_surface_audit.json（`--found` 写 docs/leaky_era_surface_audit_found.json）
"""
import argparse
import datetime
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PLAN = os.path.join(ROOT, "docs", "DEV_PLAN_GENRE_ROUTER.md")
OUT = os.path.join(ROOT, "docs", "leaky_era_surface_audit.json")
FOUND = os.path.join(ROOT, "docs", "leaky_era_surface_audit_found.json")

# 三个 v7 年代 JSON —— 第一个是「对照组」：它从一开始就带 WARNING（2026-12-13 加的），
# 另两个是同一批数字却裸奔。
JSON_SURFACES = [
    ("docs/p2_baseline_en.json", "P2 基线（通用检测器在 882 条 v7 test 上的 F1/误报）"),
    ("docs/p2_threshold_calib.json", "P2 实验 1（v7 val 定阈 / test 评估）"),
    ("docs/p2_genre_specialist.json", "P2 实验 2 前身（专用模型在 v7 上跑满分 → 正是它查出泄漏）"),
]
SCRIPT_SURFACES = [
    ("scripts/p2_baseline.py", "产生 p2_baseline_en.json"),
    ("scripts/p2_threshold_calib.py", "产生 p2_threshold_calib.json"),
    ("scripts/p2_genre_specialist.py", "产生 p2_genre_specialist.json（对照组）"),
]
# §5 SOP 里这张表的起点 / 终点（用标题原文定位，不写行号）
S5_START = "**P2 基线实测（2026-12-12 18:00 回检）**"
S5_END = "**P2 实验 2（2026-12-13 00:xx 回检）"
FALSE_CLAIM = "分组留出集(按生成器/来源分离)"
WARN_KEYS = ("WARNING", "SPLIT_WARNING")


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_surface(rel, why):
    """一个 JSON 表面：有没有警示字段、警示说的是什么。"""
    d = _load(os.path.join(ROOT, rel))
    warns = {k: d[k] for k in WARN_KEYS if isinstance(d.get(k), str) and d[k].strip()}
    text = " ".join(warns.values())
    mentions_leak = ("v7" in text) and ("重复" in text or "泄漏" in text)
    return {
        "id": rel,
        "kind": "json",
        "why": why,
        "has_warning": bool(warns),
        "warning_keys": sorted(warns),
        "mentions_leak": mentions_leak,
        "leaky_split_flag": d.get("leaky_split"),
        "caveated": bool(warns) and mentions_leak,
        # 数字指纹：证明「只加字段、没动数」
        "numbers": _numbers(rel, d),
    }


def _numbers(rel, d):
    """各产物里最贵的那几个数（现读，不写字面量）。"""
    if rel.endswith("p2_baseline_en.json"):
        o = d["overall"]["en"]
        return {"n": d["n"], "overall_fpr": round(o["fpr"], 4),
                "overall_f1": round(o["f1"], 3), "genres": sorted(d["genres"])}
    if rel.endswith("p2_threshold_calib.json"):
        c = d["overall_calibrated"]
        return {"overall_f1": round(c["f1"], 3), "overall_fpr": round(c["fpr"], 4),
                "thresholds": {g: v["calibrated"]["threshold"] for g, v in d["genres"].items()}}
    return {"genres": sorted(d["genres"]),
            "verdicts": {g: v.get("verdict") for g, v in d["genres"].items()}}


def _doc_block():
    """§5 SOP 的 P2 基线表那一段（起点到实验 2 标题之间）。"""
    lines = _read(PLAN).split("\n")
    i = next((n for n, l in enumerate(lines) if S5_START in l), None)
    j = next((n for n, l in enumerate(lines) if S5_END in l), None)
    if i is None or j is None or j <= i:
        return {"found": False, "start_line": i, "end_line": j, "n_lines": 0,
                "has_leak_mark": False, "refs_section_1_8": False, "text": ""}
    block = "\n".join(lines[i:j])
    return {
        "found": True,
        "start_line": i + 1,
        "end_line": j + 1,
        "n_lines": j - i,
        "has_leak_mark": "泄漏" in block,
        "refs_section_1_8": "§1.8" in block,
        "points_to_clean_v8": ("genre_v8" in block) or ("v8" in block),
        "text": block,
    }


def _script_surface(rel, why):
    t = _read(os.path.join(ROOT, rel))
    return {
        "id": rel,
        "kind": "script",
        "why": why,
        "mentions_leak": ("泄漏" in t) or ("重复" in t),
        "mentions_v7": "v7" in t,
        "keeps_false_group_split_claim": FALSE_CLAIM in t,
        "caveated": (("泄漏" in t) or ("重复" in t)) and "v7" in t,
    }


def build():
    jsons = [_json_surface(r, w) for r, w in JSON_SURFACES]
    doc = _doc_block()
    scripts = [_script_surface(r, w) for r, w in SCRIPT_SURFACES]

    defects = []
    for s in jsons:
        if not s["caveated"]:
            defects.append({
                "id": f"{os.path.basename(s['id'])}_no_caveat",
                "present_now": True,
                "where": s["id"],
                "summary": "v7 泄漏年代产物，无任何泄漏警示字段（同目录 p2_genre_specialist.json 有 WARNING）",
                "evidence": {"has_warning": s["has_warning"], "warning_keys": s["warning_keys"],
                             "numbers": s["numbers"]},
            })
    if doc["found"] and not (doc["has_leak_mark"] and doc["refs_section_1_8"]):
        defects.append({
            "id": "dev_plan_s5_table_no_caveat",
            "present_now": True,
            "where": "docs/DEV_PLAN_GENRE_ROUTER.md §5 P2 基线实测表",
            "summary": "§5 SOP 的 v7 基线表到「P2 实验 2」之间 0 处「泄漏」，读 SOP 的人拿泄漏数字当门禁 2 基准",
            "evidence": {"start_line": doc["start_line"], "end_line": doc["end_line"],
                         "n_lines": doc["n_lines"], "has_leak_mark": doc["has_leak_mark"],
                         "refs_section_1_8": doc["refs_section_1_8"]},
        })
    for s in scripts:
        if not s["caveated"]:
            defects.append({
                "id": f"{os.path.basename(s['id']).replace('.py', '')}_no_caveat",
                "present_now": True,
                "where": s["id"],
                "summary": "v7 年代脚本 docstring / 打印行无泄漏提示",
                "evidence": {"mentions_leak": s["mentions_leak"], "mentions_v7": s["mentions_v7"]},
            })
        if s["keeps_false_group_split_claim"]:
            defects.append({
                "id": f"{os.path.basename(s['id']).replace('.py', '')}_false_group_split_claim",
                "present_now": True,
                "where": s["id"],
                "summary": "仍声称「分组留出集(按生成器/来源分离)」——§1.8 证伪的那句话",
                "evidence": {"claim": FALSE_CLAIM},
            })

    out = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "round": "回检#82",
        "read_only": True,
        "why": ("2026-12-13 §1.8 查实 genre_v7 有跨集原文重复（test 原文同时出现在 train）："
                "三个 v7 年代 JSON 里只有 p2_genre_specialist.json 带 WARNING，"
                "另两个 + §5 SOP 基线表 + 两个生成脚本一直把泄漏数字当正常读数"),
        "json_surfaces": [{k: v for k, v in s.items() if k != "numbers"} for s in jsons],
        "numbers_unchanged_witness": {os.path.basename(s["id"]): s["numbers"] for s in jsons},
        "doc_surface": {k: v for k, v in doc.items() if k != "text"},
        "script_surfaces": scripts,
        "defects": defects,
        "defects_still_present": [d["id"] for d in defects],
        "verdict": "ok" if not defects else "DEFECTS",
        "not_a_claim": ("本产物只核对「泄漏年代读数的口径有没有落到位」，不是新指标；"
                        "v7 上的那些数字一律不得当能力或门禁基准引用"),
        "fix_note": ("修法只加口径不改数字：两个 JSON 由各自生成脚本新增 SPLIT_WARNING + leaky_split，"
                     "§5 表下补 ⚠️ 段，两个脚本 docstring/打印行改实话"),
    }
    return out, f"defects={out['defects_still_present']} verdict={out['verdict']}"


def main():
    ap = argparse.ArgumentParser(description="泄漏年代（genre_v7）产物口径审计（只读）")
    ap.add_argument("--check", action="store_true", help="只校验磁盘 JSON 是否等于现算结果，不写盘")
    ap.add_argument("--found", action="store_true", help="把本次结果写到 docs/leaky_era_surface_audit_found.json（修复前快照）")
    args = ap.parse_args()
    out, verdict = build()
    target = FOUND if args.found else OUT
    if args.check:
        try:
            old = json.load(open(OUT, encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print("CHECK FAIL: cannot read", OUT, exc)
            sys.exit(1)
        a, b = dict(out), dict(old)
        a.pop("generated_at", None)
        b.pop("generated_at", None)
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff:
            print("CHECK FAIL keys:", diff)
            sys.exit(1)
        print(verdict)
        return
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote", target)
    print(verdict)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    main()
