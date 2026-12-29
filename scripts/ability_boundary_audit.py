# -*- coding: utf-8 -*-
"""`docs/能力边界说明.md` 的对账（回检#70，§1.60）

**为什么查**：这份文档被 README 引用了两次（第 13 行「两个口径的诚实对比」、第 147 行
「二分类准确率见 docs/能力边界说明.md：85–100%」），但它从 2026-11 期写下来之后再没对过账 ——
`scripts/p4_docs_audit.py` 的 scope 只有 README.md / README_EN.md / docs/MODEL_CARD.md，
`scripts/p4_walkthrough_verify.py` 只扫 5 份入门文档（README×2 + 新手跑起来 / 使用指南 / 怎么用好），
这份说明不在任何审计的名单里。

本轮只读对账（唯一写操作 = `docs/ability_boundary_audit.json`）：

  1. 从文档里把口径 A 两行、口径 B 四行解析出来（文档是唯一真源，脚本里不抄数字字面量）；
  2. 与 README 当前的「实测对比」表逐项比：英文行应当一致、中文行是否一致；
  3. 用文档自己给的 n / 召回 / 误报 反推 F1，看那组数字内部能不能自洽；
  4. 全仓扫 json 产物：查找这组数字有没有任何机读来源（特别是口径 A 中文那一行）；
  5. 文档点名的 `source_filehold.py` 在不在仓库里；现存同链路脚本 `scripts/binary_filehold.py`
     的四个文件名与口径 B 表是否同一组；
  6. git 时间戳：文档与发布权重（`ckpt/detector_zh_final/report.json`）谁先谁后。

结论口径：这是**文档对账**，不是能力结论；数字用 `not_a_claim` 标死。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/ability_boundary_audit.py
输出:
    docs/ability_boundary_audit.json
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOC = os.path.join(ROOT, "docs", "能力边界说明.md")
README = os.path.join(ROOT, "README.md")
OUT = os.path.join(ROOT, "docs", "ability_boundary_audit.json")
DATA_DIR = os.environ.get("AIGC_DATA_DIR", "D:/ai_train/data")

A_ROW_RE = re.compile(
    r"^-\s*(?P<lang>中文|英文)\s*(?P<n>\d+)\s*条：\s*F1\s*(?P<f1>[\d.]+)，\s*"
    r"误报\s*(?P<fpr>[\d.]+)%，\s*召回\s*(?P<rec>[\d.]+)%")
B_ROW_RE = re.compile(r"^\|\s*(?P<fname>ai_[a-z0-9_]+)\s*(?:\((?P<note>[^)]*)\))?\s*\|\s*(?P<pct>[\d.]+)%\s*\|")
PY_REF_RE = re.compile(r"`([A-Za-z0-9_./-]+\.py)`")
README_ROW_RE = re.compile(
    r"^\|\s*(?P<tier>tier1|en)[^|]*\|\s*\*\*(?P<rec>[\d.]+)%\*\*（(?P<hit>\d+)/(?P<nai>\d+)）\s*\|\s*"
    r"\*\*(?P<fpr>[\d.]+)%\*\*（(?P<fp>\d+)/(?P<nh>\d+)）\s*\|\s*(?P<note>[^|]+)\|")
NOTE_N_RE = re.compile(r"(?P<n>\d+)\s*条")


def _git(*args):
    r = subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return r.stdout.strip() if r.returncode == 0 else ""


def f1_from_counts(tp, fp, fn):
    d = 2 * tp + fp + fn
    return (2.0 * tp / d) if d else 0.0


def parse_doc(path):
    text = open(path, encoding="utf-8").read()
    tier_a, tier_b = [], []
    for line in text.split("\n"):
        m = A_ROW_RE.match(line.strip())
        if m:
            tier_a.append({
                "lang": "zh" if m.group("lang") == "中文" else "en",
                "n": int(m.group("n")),
                "f1": float(m.group("f1")),
                "fpr_pct": float(m.group("fpr")),
                "recall_pct": float(m.group("rec")),
            })
            continue
        m = B_ROW_RE.match(line.strip())
        if m:
            tier_b.append({"file": m.group("fname") + ".jsonl" if not m.group("fname").endswith(".jsonl")
                           else m.group("fname"),
                           "label": m.group("fname"),
                           "note": (m.group("note") or "").strip(),
                           "acc_pct": float(m.group("pct"))})
    py_refs = sorted(set(PY_REF_RE.findall(text)))
    return {"tier_a": tier_a, "tier_b": tier_b, "py_refs": py_refs, "lines": len(text.split("\n"))}


def parse_readme(path):
    """README 的「实测对比」表两行（tier1 / en）：文档是唯一真源。"""
    out = {}
    for line in open(path, encoding="utf-8").read().split("\n"):
        m = README_ROW_RE.match(line.strip())
        if not m:
            continue
        note = m.group("note")
        mn = NOTE_N_RE.search(note)
        out[m.group("tier")] = {
            "recall_pct": float(m.group("rec")), "hit": int(m.group("hit")),
            "n_ai": int(m.group("nai")),
            "fpr_pct": float(m.group("fpr")), "fp": int(m.group("fp")),
            "n_human": int(m.group("nh")),
            "n_total": int(mn.group("n")) if mn else None,
            "f1_implied": round(f1_from_counts(int(m.group("hit")), int(m.group("fp")),
                                                int(m.group("nai")) - int(m.group("hit"))), 4),
            "note": note.strip(),
        }
    return out


def find_script(name):
    """仓库里（git 跟踪 + 工作区）有没有这个脚本。"""
    tracked = _git("ls-files")
    tracked_hit = [p for p in tracked.split("\n") if p.endswith("/" + name) or p == name]
    disk = []
    for dp, dn, fn in os.walk(ROOT):
        parts = dp.split(os.sep)
        if ".git" in parts or ".local" in parts or "__pycache__" in parts:
            continue
        if name in fn:
            disk.append(os.path.relpath(os.path.join(dp, name), ROOT).replace("\\", "/"))
    return {"name": name, "tracked": tracked_hit, "on_disk": disk,
            "exists": bool(tracked_hit or disk)}


def scan_json_artifacts(signatures):
    """在仓库的 json 产物里找这些数字签名（全部 = 同一文件里都出现）。"""
    hits = {}
    for dp, dn, fn in os.walk(ROOT):
        parts = dp.split(os.sep)
        if ".git" in parts or ".local" in parts or "__pycache__" in parts:
            continue
        for f in fn:
            if not f.endswith(".json"):
                continue
            p = os.path.join(dp, f)
            if os.path.abspath(p) == OUT:
                continue  # 自己的产物（里面就写着这些数字）不算机读来源
            try:
                s = open(p, encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            for name, sigs in signatures.items():
                if all(x in s for x in sigs):
                    hits.setdefault(name, []).append(os.path.relpath(p, ROOT).replace("\\", "/"))
    return hits


def binary_filehold_files():
    """从 scripts/binary_filehold.py 现解析它遍历的四个文件名。"""
    p = os.path.join(ROOT, "scripts", "binary_filehold.py")
    if not os.path.exists(p):
        return []
    s = open(p, encoding="utf-8").read()
    m = re.search(r"for fn in \(([^)]*)\)", s)
    if not m:
        return []
    return re.findall(r'"([^"]+\.jsonl)"', m.group(1))


def main():
    doc = parse_doc(DOC)
    readme = parse_readme(README)

    # ---- 口径 A：文档两行 vs README 当前表 ----
    cmp_rows = []
    for row in doc["tier_a"]:
        key = "tier1" if row["lang"] == "zh" else "en"
        r = readme.get(key)
        entry = {"lang": row["lang"], "doc": row, "readme_row": r}
        if r:
            entry["matches_readme"] = bool(
                row["n"] == r["n_total"]
                and abs(row["recall_pct"] - r["recall_pct"]) <= 0.005
                and abs(row["fpr_pct"] - r["fpr_pct"]) <= 0.005)
            entry["readme_f1_implied"] = r["f1_implied"]
            # 用 README 同一语言的 AI 条数反推文档那行的 TP/FP（文档没给分类别条数）
            n_ai = r["n_ai"]
            n_h = row["n"] - n_ai
            tp = int(round(n_ai * row["recall_pct"] / 100.0))
            fp = int(round(n_h * row["fpr_pct"] / 100.0)) if n_h > 0 else 0
            derived_f1 = round(f1_from_counts(tp, fp, n_ai - tp), 4)
            entry["derived"] = {
                "assumed_n_ai": n_ai, "n_human": n_h, "tp": tp, "fp": fp,
                "recall_check_pct": round(100.0 * tp / n_ai, 2),
                "fpr_check_pct": round(100.0 * fp / n_h, 2) if n_h > 0 else None,
                "f1_from_counts": derived_f1,
            }
            entry["f1_reconstructable"] = abs(derived_f1 - row["f1"]) <= 0.0005
            entry["readme_f1_gap"] = round(row["f1"] - r["f1_implied"], 4)
        else:
            entry["matches_readme"] = False
            entry["f1_reconstructable"] = None
        cmp_rows.append(entry)

    # ---- 口径 B：四个文件 + 脚本 ----
    b_files = [r["file"] for r in doc["tier_b"]]
    harness_files = binary_filehold_files()
    data_presence = {}
    if os.path.isdir(DATA_DIR):
        for f in b_files:
            data_presence[f] = os.path.exists(os.path.join(DATA_DIR, f))

    refs = []
    for x in doc["py_refs"]:
        r = find_script(os.path.basename(x))
        r["ref"] = x
        refs.append(r)
    dead_refs = [r["name"] for r in refs if not r["exists"]]

    # ---- 机读产物里有没有这组数字 ----
    zh_row = next((r for r in doc["tier_a"] if r["lang"] == "zh"), None)
    signatures = {}
    if zh_row:
        signatures["tier_a_zh"] = [str(zh_row["n"]), "%.4f" % zh_row["f1"]]
    signatures["tier_b_short"] = [r["label"] for r in doc["tier_b"] if r["acc_pct"] < 100]
    artifact_hits = scan_json_artifacts(signatures)

    # ---- 时间戳 ----
    doc_commit = _git("log", "-1", "--format=%h %ci", "--", "docs/能力边界说明.md")
    zh_report_commit = _git("log", "-1", "--format=%h %ci", "--", "ckpt/detector_zh_final/report.json")
    zh_report = {}
    try:
        zh_report = json.load(open(os.path.join(ROOT, "ckpt/detector_zh_final/report.json"),
                                   encoding="utf-8"))
    except Exception:
        pass

    # ---- README 里引用这份文档的两处 ----
    rtxt = open(README, encoding="utf-8").read().split("\n")
    readme_refs = []
    for i, line in enumerate(rtxt, 1):
        if "能力边界说明" in line:
            readme_refs.append({"line": i, "text": line.strip()[:200]})

    zh_cmp = next((c for c in cmp_rows if c["lang"] == "zh"), None)
    en_cmp = next((c for c in cmp_rows if c["lang"] == "en"), None)

    summary = {
        "tier_a_rows": len(doc["tier_a"]),
        "tier_b_rows": len(doc["tier_b"]),
        "tier_a_en_matches_readme": bool(en_cmp and en_cmp.get("matches_readme")),
        "tier_a_zh_matches_readme": bool(zh_cmp and zh_cmp.get("matches_readme")),
        "tier_a_en_f1_reconstructable": bool(en_cmp and en_cmp.get("f1_reconstructable")),
        "tier_a_zh_f1_reconstructable": bool(zh_cmp and zh_cmp.get("f1_reconstructable")),
        "tier_a_zh_artifact_in_repo": "tier_a_zh" in artifact_hits,
        "tier_b_artifact_in_repo": "tier_b_short" in artifact_hits,
        "tier_b_files_match_binary_filehold": sorted(b_files) == sorted(harness_files),
        "dead_script_refs": dead_refs,
        "verdict": "",
    }
    parts = []
    if en_cmp and en_cmp.get("matches_readme"):
        parts.append("口径A 英文行与 README 当前表一致")
    if zh_cmp and not zh_cmp.get("matches_readme"):
        parts.append("口径A 中文行与 README 当前表不一致（文档 %d 条 / 召回 %.2f%% / 误报 %.2f%% vs README %s 条 / %.2f%% / %.2f%%）"
                     % (zh_cmp["doc"]["n"], zh_cmp["doc"]["recall_pct"], zh_cmp["doc"]["fpr_pct"],
                        (zh_cmp.get("readme_row") or {}).get("n_total"),
                        (zh_cmp.get("readme_row") or {}).get("recall_pct", -1),
                        (zh_cmp.get("readme_row") or {}).get("fpr_pct", -1)))
    if not summary["tier_a_zh_artifact_in_repo"]:
        parts.append("口径A 中文那组数字全仓无机读产物")
    if not summary["tier_b_artifact_in_repo"]:
        parts.append("口径B 四行无机读产物")
    if dead_refs:
        parts.append("文档点名的脚本已不在仓库：%s" % ", ".join(dead_refs))
    summary["verdict"] = "；".join(parts) if parts else "全部对得上"

    out = {
        "audited_at": "2026-12-30 00:00 回检#70",
        "doc": "docs/能力边界说明.md",
        "n_lines": doc["lines"],
        "doc_commit": doc_commit,
        "claimed_tier_a": doc["tier_a"],
        "claimed_tier_b": doc["tier_b"],
        "readme_comparison": cmp_rows,
        "readme_rows_parsed": readme,
        "readme_refs": readme_refs,
        "scripts_referenced": refs,
        "tier_b_harness": {
            "doc_files": b_files,
            "script_files": harness_files,
            "same_file_list": sorted(b_files) == sorted(harness_files),
            "retrains_per_file": True,
            "is_shipped_weights": False,
            "data_files_present": data_presence,
            "note": ("`scripts/binary_filehold.py` 的 holdout() 每次排除一个 AI 文件后**重训** "
                     "TF-IDF(2,5)+LR(C=30, balanced)，用它单独测该文件 —— 所以口径B 是「每次重训的"
                     "研究读数」，不是 ckpt/ 里那套发布权重；文档点名的 source_filehold.py 已不在仓库"),
        },
        "artifacts": {
            "signatures": signatures,
            "hits": artifact_hits,
            "zh_artifact_in_repo": "tier_a_zh" in artifact_hits,
            "tier_b_artifact_in_repo": "tier_b_short" in artifact_hits,
        },
        "shipped_zh": {
            "report": "ckpt/detector_zh_final/report.json",
            "commit": zh_report_commit,
            "model": zh_report.get("model"),
            "f1": zh_report.get("f1"),
            "ind_n": zh_report.get("ind_n"),
            "fpr": zh_report.get("fpr"),
        },
        "summary": summary,
        "not_a_claim": ("本 JSON 是文档对账产物：不发布任何新能力数字，不改 ckpt / 指标 JSON / 切分 / "
                        "训练数据。唯一结论是「能力边界说明.md 是 2026-11 期口径、其口径A中文行与 README "
                        "当前表不一致且无盘上产物、口径B 是研究脚本每次重训的读数、点名脚本已不在仓库」。"),
        "reads_only": True,
    }
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote", OUT)
    print("summary:", json.dumps(summary, ensure_ascii=False))
    for c in cmp_rows:
        print(" -", c["lang"], "doc", c["doc"], "matches_readme", c.get("matches_readme"),
              "f1_reconstructable", c.get("f1_reconstructable"))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    main()
