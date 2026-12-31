# -*- coding: utf-8 -*-
"""`CHANGELOG.md` 对账（回检#79，§1.66）

**为什么查**：到这里 `git ls-files '*.md'` 的 21 份受跟踪 markdown 里，
只剩 `CHANGELOG.md` 既没有脚本解析、也没有任何机读产物（回检#77 把 `.github/`
三份模板对账掉之后就剩它）。按 skill 的「每一份受跟踪 md 都要有 scope owner」，
它必须在某个审计里被现解析过 —— 否则它说的数字可以一直漂下去，没人会红。

**实跑结果（2026-12-31，修前）**：

  1. **`v0.5.0` 一节还写着「纯 numpy 准确率 0.9535」，而 README 的模型矩阵表
     写的是 0.9524 并注明「0.9535 是加形态守卫前的口径」** —— 回检#38（§1.44 D2）
     已经把 README 改成现测值，CHANGELOG 那行没人跟着改：同一个数字在仓库里
     两个版本并存，读 CHANGELOG 的人拿到的是旧口径（守卫生效后 882 条测试集
     里有 2 条被按「对白」拒，准确率从 0.9535 掉到 0.9524）。
  2. 两处**历史日期没有对应的 git 提交**（2026-11-21 / 2026-11-22 的 5 个版本）：
     仓库历史在开源整理时被压平，`git log` 最早是 2026-11-17、下一次直接
     2026-12-12 —— 这条只记观察（历史条目不能改写，也不能当缺陷算）。

**其余声明对得上（所以不改数字、不放宽闸门）**：

  * 30 个反引号路径引用：26 个在仓（精确 20 / `src/` 前缀 4 / 基名唯一 2），
    4 个是确已删除的历史脚本（`humanize_llm.py` / `humanize_auto.py` /
    `start_llama_server.bat` / `style_features.py`，与 §1.63 的豁免表同源）。
  * 「未发布」一节里的 13 个数字逐个对上机读产物：descriptive 141 条（82/59）
    F1 0.9878 / 召回 81/82 / 误报 1/59、通用校准 0.9375 / 5.08%、ΔF1 +0.0503、
    跨生成器 96.00%(75) 与 oof 82.67%(75)、拟合侧 27 条、formal ΔF1 +0.0192、
    instructional/colloquial AI 13/16 条。
  * 各版本的测试条数（0.4.2–0.5.0 的 171→178）单调不减，且都 ≤ 当前基线。

修法（数字一个不改）：在 `v0.5.0` 那行后面补一句口径 —— 现测 **0.9524**
（形态守卫 2026-12-14 上线后的口径，见 README 模型矩阵），0.9535 是加守卫前的数。
修复前的证据先落到 `docs/changelog_audit_found.json`（`--found`），
因为直接改 CHANGELOG 会把「修前长什么样」抹掉。

本脚本只读 CHANGELOG / README / 机读产物 / `git ls-files`（唯一写操作 = 自己的
两个 JSON，`--check` 不写盘），不改 ckpt / 指标 JSON / 切分 / 训练数据 / 规则。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/changelog_audit.py
    D:/ai_train/venv/Scripts/python.exe scripts/changelog_audit.py --check
    D:/ai_train/venv/Scripts/python.exe scripts/changelog_audit.py --found
输出:
    docs/changelog_audit.json（`--found` 写 docs/changelog_audit_found.json）
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CHANGELOG = os.path.join(ROOT, "CHANGELOG.md")
README = os.path.join(ROOT, "README.md")
PLAN = os.path.join(ROOT, "docs", "DEV_PLAN_GENRE_ROUTER.md")
OUT = os.path.join(ROOT, "docs", "changelog_audit.json")
FOUND = os.path.join(ROOT, "docs", "changelog_audit_found.json")

# 与 §1.63（scripts/dev_plan_refs_audit.py）同源的「历史已删除」豁免表：
# 这些脚本/配置在开源整理（63d83d1）之前存在，CHANGELOG 记的是当时的历史。
DELETED_HISTORY = {
    "humanize_llm.py": "63d83d1 开源整理时删除（被 humanize_pro.py 取代）",
    "humanize_auto.py": "63d83d1 开源整理时删除（被 humanize_pro.py --batch 取代）",
    "start_llama_server.bat": "63d83d1 开源整理时删除（llama-server 需自备）",
    "style_features.py": "63d83d1 开源整理时删除（从未进 src/）",
}

SECTION_RE = re.compile(
    r"^## (?:\[)?(?P<ver>未发布|v?[0-9]+\.[0-9]+\.[0-9]+)(?:\])?(?: \(| - )(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})"
)
BACKTICK_RE = re.compile(r"`([^`]+)`")
TEST_COUNT_RE = re.compile(r"(\d+)\s*(?:passed|项测试)")
PASSED_RE = re.compile(r"\*\*(\d+) passed / 6 skipped\*\*")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _parse_sections(text):
    lines = text.split("\n")
    idx = [i for i, ln in enumerate(lines) if SECTION_RE.match(ln)]
    out = []
    for n, i in enumerate(idx):
        m = SECTION_RE.match(lines[i])
        end = idx[n + 1] if n + 1 < len(idx) else len(lines)
        body = lines[i + 1:end]
        out.append({
            "version": m.group("ver"),
            "date": m.group("date"),
            "line": i + 1,
            "n_lines": end - i - 1,
            "n_bullets": sum(1 for b in body if b.startswith("- ")),
            "text": "\n".join(body),
        })
    return out


def _tracked():
    try:
        r = subprocess.run(["git", "-c", "core.quotepath=false", "ls-files"],
                           cwd=ROOT, capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        if r.returncode == 0:
            return set(x for x in r.stdout.split("\n") if x)
    except Exception:  # noqa: BLE001
        pass
    return set()


def _git_commit_dates():
    try:
        r = subprocess.run(["git", "log", "--format=%ad", "--date=short"],
                           cwd=ROOT, capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        if r.returncode == 0:
            return sorted(set(x for x in r.stdout.split("\n") if x))
    except Exception:  # noqa: BLE001
        pass
    return []


def _path_refs(sections, tracked):
    """反引号路径引用：精确 → `src/` 前缀 → 基名唯一 → 删除豁免 → 未解析。"""
    refs = []
    for s in sections:
        for m in BACKTICK_RE.finditer(s["text"]):
            tok = m.group(1).strip()
            if " " in tok or not tok:
                continue
            if not ("/" in tok or tok.endswith((".py", ".json", ".md", ".npz", ".bat", ".txt", ".yml"))):
                continue
            refs.append((s["version"], tok))
    seen, items = set(), []
    bases = {}
    for t in tracked:
        bases.setdefault(t.rsplit("/", 1)[-1], []).append(t)
    for ver, tok in refs:
        if (ver, tok) in seen:
            continue
        seen.add((ver, tok))
        base = tok.rsplit("/", 1)[-1]
        norm = tok.replace("\\", "/")
        if tok in tracked:
            how = "exact"
        elif norm in tracked:
            # v0.5.1 那行本身在讲「反斜杠被写进文件名」这件事
            how = "backslash_normalized"
        elif ("src/" + tok) in tracked:
            how = "src_prefix"
        elif any(t.startswith(norm + "/") for t in tracked):
            how = "dir_prefix"
        elif len(bases.get(base, [])) == 1 and "/" not in tok:
            how = "basename_unique"
        elif len(bases.get(base, [])) > 1 and "/" not in tok:
            # 裸文件名（如 0.2.1 的 `fast.npz` 导出），仓内存在多个同名产物
            how = "basename_any"
        elif base in DELETED_HISTORY:
            how = "exempt_deleted_history"
        else:
            how = "unresolved"
        items.append({"version": ver, "ref": tok, "how": how})
    summary = {}
    for it in items:
        summary[it["how"]] = summary.get(it["how"], 0) + 1
    return {
        "n_refs": len(items),
        "by_how": summary,
        "unresolved": [it for it in items if it["how"] == "unresolved"],
        "exempt": [{"ref": it["ref"], "reason": DELETED_HISTORY[it["ref"].rsplit("/", 1)[-1]]}
                   for it in items if it["how"] == "exempt_deleted_history"],
        "items": items,
    }


def _test_count_claims(sections):
    claims = []
    for s in sections:
        for m in TEST_COUNT_RE.finditer(s["text"]):
            kind = "passed" if "passed" in m.group(0) else "项测试"
            pre = s["text"][max(0, m.start() - 6):m.start()]
            if "新增" in pre:
                # 「新增 14 项测试」是增量，不是总数 —— 不能进单调性比较
                kind = "added"
            claims.append({"version": s["version"], "date": s["date"],
                           "count": int(m.group(1)), "kind": kind})
    return claims


def _current_baseline():
    try:
        text = _read(PLAN)
    except Exception:  # noqa: BLE001
        return None
    nums = [int(x) for x in PASSED_RE.findall(text)]
    return max(nums) if nums else None


def _norm_ver(v):
    return tuple(int(x) for x in (v[1:] if v.startswith("v") else v).split("."))


def _unreleased_claims(sections):
    """未发布一节里的数字 ↔ 机读产物。每个数字从产物现算，不写字面量。"""
    ce = json.load(open(os.path.join(ROOT, "docs", "p2_clean_eval.json"), encoding="utf-8"))
    tp = json.load(open(os.path.join(ROOT, "docs", "p2_cross_generator_thr_preview.json"),
                        encoding="utf-8"))
    spec = ce["sections"]["specialist"]
    d = spec["descriptive"]
    sp, ge = d["specialist"], d["general_calibrated"]
    cg = d["cross_generator"]
    oof = tp["genres"]["descriptive"]
    unreleased = next((s["text"] for s in sections if s["version"] == "未发布"), "")
    facts = {
        "desc_f1": (f"{sp['f1']:.4f}", "F1"),
        "desc_recall_frac": (f"{round(sp['recall'] * sp['n_ai'])}/{sp['n_ai']}", "召回"),
        "desc_fpr_frac": (f"{round(sp['fpr'] * sp['n_human'])}/{sp['n_human']}", "误报"),
        "generic_f1": (f"{ge['f1']:.4f}", "通用模型"),
        "generic_fpr_pct": (f"{ge['fpr'] * 100:.2f}%", "通用"),
        "delta_f1_desc": (f"+{d['delta_f1']:.4f}", "ΔF1"),
        "cg_in_sample": (f"{cg['recall'] * 100:.2f}%", "跨生成器"),
        "cg_oof": (f"{oof['recall_oof'] * 100:.2f}%", "oof"),
        "n_keep_ai": (str(cg["n_keep_ai"]), "拟合侧 AI 只有"),
        "formal_delta": (f"+{spec['formal']['delta_f1']:.4f}", "formal"),
        "n_ai_instr_colloq": (f"{spec['instructional']['n_ai']} / {spec['colloquial']['n_ai']}", "AI 测试样本只有"),
    }
    out = {}
    for k, (val, anchor) in facts.items():
        out[k] = {"artifact_value": val, "in_text": val in unreleased,
                  "anchor": anchor, "anchor_in_text": anchor in unreleased}
    # 跨生成器两个百分比后面必须跟同一批条数（口径纪律，§1.58）
    in_pct = f"{cg['recall'] * 100:.2f}"
    oof_pct = f"{oof['recall_oof'] * 100:.2f}"
    out["cg_together_with_n"] = {
        "in_sample_with_n": bool(re.search(
            re.escape(in_pct) + r"%.{0,12}（" + str(cg["n"]) + r"\s*条）", unreleased)),
        "oof_with_n": bool(re.search(
            re.escape(oof_pct) + r"%.{0,12}（" + str(cg["n"]) + r"）", unreleased)),
        "in_sample_pct": in_pct, "oof_pct": oof_pct, "n": cg["n"],
    }
    return out


def _stale_router_accuracy(sections, changelog_text):
    """README 已改成现测值，CHANGELOG 的 v0.5.0 那节还是加守卫前的旧口径。"""
    readme = _read(README)
    m = re.search(r"纯 numpy 准确率\s*\|\s*([0-9]+\.[0-9]+)\s*\|(.*)", readme)
    readme_cur = m.group(1) if m else None
    readme_note = (m.group(2) if m else "")
    v050 = next((s for s in sections if s["version"] == "v0.5.0"), None)
    line = None
    old_val = None
    if v050:
        for off, ln in enumerate(v050["text"].split("\n")):
            mm = re.search(r"纯 numpy 准确率\s*([0-9]+\.[0-9]+)", ln)
            if mm:
                old_val = mm.group(1)
                line = v050["line"] + 1 + off
                break
    notes_current = bool(readme_cur and old_val and readme_cur != old_val
                         and readme_cur in (v050["text"] if v050 else ""))
    return {
        "changelog_line": line,
        "changelog_value": old_val,
        "readme_current": readme_cur,
        "readme_notes_old_value": old_val in readme_note if old_val else False,
        "changelog_notes_current": notes_current,
        "present_now": bool(old_val and readme_cur and old_val != readme_cur and not notes_current),
    }


def build():
    text = _read(CHANGELOG)
    sections = _parse_sections(text)
    tracked = _tracked()
    dates = _git_commit_dates()
    vers = [s["version"] for s in sections if s["version"] != "未发布"]
    order_ok = all(_norm_ver(vers[i]) > _norm_ver(vers[i + 1]) for i in range(len(vers) - 1))
    missing_dates = sorted({s["date"] for s in sections
                            if dates and s["date"] not in dates})
    counts = _test_count_claims(sections)
    # 版本从旧到新排列后检查测试条数单调不减
    by_ver = {}
    for c in counts:
        if c["version"] == "未发布" or c["kind"] == "added":
            continue
        by_ver.setdefault(c["version"], []).append(c["count"])
    ordered = sorted(by_ver, key=_norm_ver)
    seq = [max(by_ver[v]) for v in ordered]
    monotonic = all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
    baseline = _current_baseline()
    stale = _stale_router_accuracy(sections, text)
    unreleased = _unreleased_claims(sections)
    refs = _path_refs(sections, tracked)

    defects = []
    if stale["present_now"]:
        defects.append({
            "id": "v050_router_accuracy_stale",
            "present_now": True,
            "where": f"CHANGELOG.md:{stale['changelog_line']}",
            "summary": (f"v0.5.0 一节写「纯 numpy 准确率 {stale['changelog_value']}」，"
                        f"而 README 模型矩阵的现测值是 {stale['readme_current']}"
                        "（口径：形态守卫 2026-12-14 上线后 882 条测试集里有 2 条被按"
                        "「对白」拒）—— 回检#38 只改了 README，CHANGELOG 没跟着改"),
            "evidence": {"changelog_value": stale["changelog_value"],
                         "readme_current": stale["readme_current"],
                         "readme_notes_old_value": stale["readme_notes_old_value"]},
            "fix": "在 v0.5.0 那行补一句现测口径说明（现测值取自 README 模型矩阵那行，注明形态守卫上线后口径）",
        })
    if refs["unresolved"]:
        defects.append({
            "id": "changelog_unresolved_path_refs",
            "present_now": True,
            "where": "CHANGELOG.md",
            "summary": f"{len(refs['unresolved'])} 个反引号路径引用既不精确在仓、也不是唯一基名、也不在豁免表",
            "evidence": refs["unresolved"],
        })
    if not order_ok:
        defects.append({
            "id": "version_order",
            "present_now": True,
            "where": "CHANGELOG.md",
            "summary": "版本号不是按大小降序排列",
            "evidence": vers,
        })
    if not monotonic:
        defects.append({
            "id": "test_counts_not_monotonic",
            "present_now": True,
            "where": "CHANGELOG.md",
            "summary": "各版本声明的测试条数随版本递增时出现回落",
            "evidence": {"ordered_versions": ordered, "seq": seq},
        })
    bad_claims = [k for k, v in unreleased.items()
                  if isinstance(v, dict) and "in_text" in v and not v["in_text"]]
    if bad_claims:
        defects.append({
            "id": "unreleased_number_mismatch",
            "present_now": True,
            "where": "CHANGELOG.md 未发布一节",
            "summary": f"{len(bad_claims)} 个数字与机读产物不一致：{bad_claims}",
            "evidence": {k: unreleased[k] for k in bad_claims},
        })
    if baseline is not None and counts:
        over = [c for c in counts if c["count"] > baseline]
        if over:
            defects.append({
                "id": "test_count_above_baseline",
            "present_now": True,
                "where": "CHANGELOG.md",
                "summary": f"{len(over)} 处声明的测试条数高于当前基线 {baseline}",
                "evidence": over,
            })

    out = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "round": "回检#79",
        "scope": {
            "file": "CHANGELOG.md",
            "lines": len(text.split("\n")),
            "n_sections": len(sections),
            "n_released": len(vers),
            "why_this_file": "21 份受跟踪 md 里唯一既没有脚本解析、也没有机读产物的一份（#77 对账 .github 后剩下的最后一个）",
        },
        "sections": [{k: s[k] for k in ("version", "date", "line", "n_lines", "n_bullets")}
                     for s in sections],
        "version_order_ok": order_ok,
        "dates": {
            "section_dates": sorted({s["date"] for s in sections}),
            "git_commit_dates": dates,
            "section_dates_without_git_commit": missing_dates,
            "note": ("历史条目日期没有对应 git 提交 = 开源整理（63d83d1）压平了历史，"
                     "不是缺陷、也不能改写历史条目；此处只记观察"),
        },
        "path_refs_summary": {"n_refs": refs["n_refs"], "by_how": refs["by_how"],
                              "n_unresolved": len(refs["unresolved"]),
                              "n_exempt": len(refs["exempt"])},
        "path_refs_exempt": refs["exempt"],
        "test_count_claims": counts,
        "test_counts_monotonic": monotonic,
        "test_counts_by_version": {v: max(by_ver[v]) for v in ordered},
        "current_baseline": baseline,
        "unreleased_number_checks": unreleased,
        "router_accuracy": stale,
        "defects": defects,
        "defects_still_present": [d["id"] for d in defects],
        "verdict": "ok" if not defects else "DEFECTS",
        "not_a_claim": ("本产物只对 CHANGELOG 的历史声明做对账，不得当能力数字引用；"
                        "历史版本里的旧口径不代表当前模型"),
        "reads_only": True,
    }
    return out, f"defects={out['defects_still_present']} sections={len(sections)} refs={refs['n_refs']} verdict={out['verdict']}"


def _strip_volatile(o):
    """`--check` 比对前剥掉随环境变的字段。

    - `generated_at`：时间戳。
    - `dates.git_commit_dates` / `dates.section_dates_without_git_commit`：
      依赖 clone 深度（CI 是单提交浅克隆、历史被压平），跨环境必然不同 ——
      #71 的教训：把这些写进 `--check` 的比对范围，CI 一定红。
    """
    o = dict(o)
    o.pop("generated_at", None)
    d = dict(o.get("dates", {}))
    d["git_commit_dates"] = None
    d["section_dates_without_git_commit"] = None
    o["dates"] = d
    return o


def main():
    ap = argparse.ArgumentParser(description="CHANGELOG.md 对账（只读）")
    ap.add_argument("--check", action="store_true", help="只校验磁盘 JSON 是否等于现算结果，不写盘")
    ap.add_argument("--found", action="store_true", help="把本次结果写到 docs/changelog_audit_found.json（修复前快照）")
    args = ap.parse_args()
    out, verdict = build()
    target = FOUND if args.found else OUT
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
