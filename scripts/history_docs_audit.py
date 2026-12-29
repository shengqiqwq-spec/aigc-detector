# -*- coding: utf-8 -*-
"""历史叙述类文档（运行报告_*.md / 训练日志_*.md）的对账（回检#71，§1.61）

**为什么查**：这类「那一夜干了什么」的文档 5 份，从来不在任何审计的名单里 ——
`p4_docs_audit.py` 的 scope 只有 README.md / README_EN.md / docs/MODEL_CARD.md，
`p4_walkthrough_verify.py` 只扫 5 份入门文档，`ext_val_audit.py` 只对 README 的外部验证表，
`ability_boundary_audit.py` 只对 `能力边界说明.md`。而它们里面写着**发出去的模型叫什么、
F1 多少、多大** 这类会被 GitHib 搜索/目录浏览直接读到的「交付清单」。

本轮只读对账（唯一写操作 = 本脚本自己的 JSON）：

  1. 从 docs/ 里发现全部历史叙述文档，记行数 / 首末提交时间；
  2. 谁引用了它（全仓 tracked 文本扫文件名主干），谁声称它「已归档/已加说明」；
  3. 前 20 行有没有**历史归档 blockquote**；
  4. 解析文档里的「交付清单」表：模型名 + F1 + 体积，与**当前发出去的权重**
     （`ckpt/detector_zh_final/report.json` / `ckpt/detector_en_v10/metrics.json` /
     `ckpt/detector_tier0` / `ckpt/detector_en_tier0` / `ckpt/detector_cnn_full`）逐槽位比；
  5. README / README_EN 目录树里对这类文档的**相对时间措辞**（「最近一次」/「Latest」）

结论口径：这是**文档对账**，不发布任何能力数字；`not_a_claim` 写死。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/history_docs_audit.py [--snapshot-before]
    --snapshot-before  把「本轮开工时」的缺陷快照写到 docs/history_docs_audit_found.json
输出:
    docs/history_docs_audit.json（现状） / docs/history_docs_audit_found.json（缺陷快照，可选）
"""
import datetime
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOCS = os.path.join(ROOT, "docs")
OUT = os.path.join(DOCS, "history_docs_audit.json")
OUT_FOUND = os.path.join(DOCS, "history_docs_audit_found.json")

HISTORY_RE = re.compile(r"^(运行报告|训练日志)_.*\.md$")
BANNER_MARKERS = ("历史归档", "已被后续", "早于泄漏修复", "历史记录")
# 「| 中文检测器 | zh_v5, F1=0.9927, 12MB |」
CLAIM_ROW_RE = re.compile(r"^\|\s*(?P<label>[^|]+?)\s*\|\s*(?P<body>[^|]+?)\s*\|\s*$")
F1_RE = re.compile(r"F1\s*=\s*(?P<f1>[\d.]+)")
SIZE_RE = re.compile(r"(?P<mb>[\d.]+)\s*MB")
ID_RE = re.compile(r"(?<![A-Za-z0-9_])(?P<id>[a-z][a-z0-9]*(?:_[a-z0-9]+)*)")
ARCHIVE_CLAIM_RE = re.compile(
    r"(?P<name>(?:运行报告|训练日志)_[^`\s）)]*?\.md)[^\n]{0,30}?并加说明")
RELATIVE_TIME_RE = re.compile(r"最近一次通宵调试|Latest overnight session")

SLOTS = (("中文", "zh"), ("英文", "en"), ("手机", "tier0"), ("极速", "cnn"))
# 这两类文件是对账记录本身（不是给读者的对文档声明），不参与「谁声称谁已归档」的扫描
CLAIM_SKIP = ("docs/DEV_PLAN_GENRE_ROUTER.md",)
# 也不参与「谁引用了这份历史文档」的扫描：本轮的审计产物 + 工作日志 —— 否则
# 「这份 JSON 提交前/提交后」会让 referenced_by 在 CI（全新 clone）与本机之间漂移
REF_SKIP = ("docs/DEV_PLAN_GENRE_ROUTER.md", "docs/history_docs_audit.json",
            "docs/history_docs_audit_found.json", "scripts/history_docs_audit.py",
            "tests/test_history_docs_audit.py")
TEXT_EXT = (".md", ".py", ".json", ".txt", ".yml", ".yaml", ".toml", ".bat")
SHIPPED_READERS = (
    ("zh", ("ckpt/detector_zh_final/report.json", "f1")),
    ("en", ("ckpt/detector_en_v10/metrics.json", "ind_f1")),
    ("tier0", ("ckpt/detector_tier0/report.json", "f1")),
    ("en_tier0", ("ckpt/detector_en_tier0/report.json", "f1")),
    ("cnn", ("ckpt/detector_cnn_full/report.json", "f1")),
)


def read(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def git(*args):
    r = subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return r.stdout.strip() if r.returncode == 0 else ""


def tracked_text_files():
    out = git("ls-files", "-z")
    names = [p for p in out.split("\0") if p]
    if not names:
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache")]
            for fn in files:
                names.append(os.path.relpath(os.path.join(base, fn), ROOT))
    return [n for n in names if n.lower().endswith(TEXT_EXT) and os.path.exists(os.path.join(ROOT, n))]


def shipped_ground_truth():
    gt = {}
    for slot, (rel, key) in SHIPPED_READERS:
        p = os.path.join(ROOT, *rel.split("/"))
        d = json.loads(read(p)) if os.path.exists(p) else {}
        gt[slot] = {"source": rel, "key": key, "f1": d.get(key), "model": d.get("model")}
    ckpt_dirs = sorted(d for d in os.listdir(os.path.join(ROOT, "ckpt"))
                       if os.path.isdir(os.path.join(ROOT, "ckpt", d)))
    gt["_ckpt_dirs"] = ckpt_dirs
    return gt


def slot_of(label):
    for needle, slot in SLOTS:
        if needle in label:
            return slot
    return None


def parse_claims(text, gt):
    claims = []
    for ln, line in enumerate(text.splitlines(), 1):
        m = CLAIM_ROW_RE.match(line.strip())
        if not m:
            continue
        body = m.group("body")
        fm = F1_RE.search(body)
        if not fm:
            continue
        slot = slot_of(m.group("label"))
        ids = [x for x in ID_RE.findall(body.replace("F1", "").replace("=", " "))]
        ids = [x for x in ids if not x.endswith("mb") and not x.startswith("f1")]
        f1 = float(fm.group("f1"))
        sm = SIZE_RE.search(body)
        ref = gt.get(slot, {}) if slot else {}
        ref_f1 = ref.get("f1")
        claim = {
            "line": ln,
            "label": m.group("label"),
            "slot": slot,
            "model_ids_in_cell": ids,
            "claimed_f1": f1,
            "claimed_size_mb": float(sm.group("mb")) if sm else None,
            "shipped_f1": ref_f1,
            "matches_shipped_f1": (ref_f1 is not None and abs(f1 - float(ref_f1)) < 5e-4),
        }
        model = ref.get("model") or ""
        claim["matches_shipped_model_id"] = bool(ids) and any(i and i in model for i in ids)
        claims.append(claim)
    return claims


def scan_history_docs(gt, files):
    docs = sorted(f for f in os.listdir(DOCS) if HISTORY_RE.match(f))
    contents = {n: read(os.path.join(ROOT, n)) for n in files}
    out = []
    for name in docs:
        rel = "docs/" + name
        text = read(os.path.join(DOCS, name))
        stem = name[:-3]
        refs = sorted(n for n in files
                      if n != rel and n not in REF_SKIP and stem in contents.get(n, ""))
        head = "\n".join(text.splitlines()[:20])
        banner = any(x in head for x in BANNER_MARKERS)
        claims = parse_claims(text, gt)
        out.append({
            "file": rel,
            "lines": len(text.splitlines()),
            # LF 归一后的字节数：autocrlf 让工作区 CRLF、CI ubuntu 是 LF，
            # os.path.getsize 会在两个平台给出不同数字（回检#71 CI 第二次红就是这个）
            "bytes": len(text.replace("\r\n", "\n").encode("utf-8")),
            "first_commit": git("log", "--diff-filter=A", "--format=%h %ad", "--date=short", "--", rel).splitlines()[:1],
            "has_archive_banner": banner,
            "banner_line": next((l.strip() for l in head.splitlines() if l.strip().startswith(">")), None),
            "referenced_by": refs,
            "in_readme_tree": any("README" in r for r in refs),
            "n_claims": len(claims),
            "n_stale_claims": sum(1 for c in claims if c["slot"] and not c["matches_shipped_f1"]),
            "claims": claims,
        })
    archive_claims = []
    for n in files:
        if not n.lower().endswith(".md") or n in CLAIM_SKIP:
            continue
        for ln, line in enumerate(contents[n].splitlines(), 1):
            m = ARCHIVE_CLAIM_RE.search(line)
            if m and ("docs/" + m.group("name")) not in n:
                target = "docs/" + m.group("name")
                if os.path.exists(os.path.join(ROOT, target)):
                    archive_claims.append({"claimant": n, "line": ln, "line_text": line.strip()[:160],
                                           "target": target})
    rel_time = []
    for n in ("README.md", "README_EN.md"):
        for ln, line in enumerate(contents.get(n, "").splitlines(), 1):
            if RELATIVE_TIME_RE.search(line):
                rel_time.append({"file": n, "line": ln, "line_text": line.strip()[:160]})
    return out, archive_claims, rel_time


def build(snapshot_before=False):
    gt = shipped_ground_truth()
    files = tracked_text_files()
    docs, archive_claims, rel_time = scan_history_docs(gt, files)

    banner_of = {d["file"]: d["has_archive_banner"] for d in docs}
    defects = []

    unbacked = [c for c in archive_claims if not banner_of.get(c["target"], False)]
    defects.append({
        "id": "unbacked_archive_claim",
        "detail": "文档声称「<历史报告> 归档并加说明」，被指的目标文档前 20 行没有任何历史归档说明",
        "evidence": unbacked,
        "present_now": bool(unbacked),
    })

    orphan_stale = [d["file"] for d in docs
                    if d["n_stale_claims"] > 0 and not d["has_archive_banner"] and not d["in_readme_tree"]]
    defects.append({
        "id": "stale_deliverable_table_without_banner",
        "detail": "历史文档里有「交付清单」表（模型名+F1），与当前发出去的权重不符，却没有归档说明",
        "evidence": orphan_stale,
        "present_now": bool(orphan_stale),
    })

    defects.append({
        "id": "relative_recency_wording",
        "detail": "README 目录树用「最近一次」/「Latest」描述 2026-11-20 的旧报告 —— 相对时间会随日期失效",
        "evidence": rel_time,
        "present_now": bool(rel_time),
    })

    out = {
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "round": "回检#71 (§1.61)",
        "snapshot_before": snapshot_before,
        "scope": [d["file"] for d in docs],
        "ground_truth": gt,
        "history_docs": docs,
        "archive_claims": archive_claims,
        "relative_time_wording": rel_time,
        "orphans_no_nav": [d["file"] for d in docs if not d["referenced_by"]],
        "defects": defects,
        "defects_still_present": [d["id"] for d in defects if d["present_now"]],
        "not_a_claim": ("文档对账产物：不发布任何新能力数字、不改 ckpt / 指标 JSON / 切分 / 训练数据。"
                        "结论只是「这 5 份历史叙述文档此前不在任何审计名单里；其中一份的交付清单是泄漏修复前的读数且没加归档说明，"
                        "另一份文档却写着它已经加了」。" ),
        "reads_only": True,
    }
    return out


def main():
    snapshot_before = "--snapshot-before" in sys.argv[1:]
    out = build(snapshot_before=snapshot_before)
    path = OUT_FOUND if snapshot_before else OUT
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", path)
    print("history docs:", len(out["scope"]), [os.path.basename(x) for x in out["scope"]])
    print("defects still present:", out["defects_still_present"] or "none")
    for d in out["history_docs"]:
        print(" -", os.path.basename(d["file"]), "banner", d["has_archive_banner"],
              "claims", d["n_claims"], "stale", d["n_stale_claims"], "refs", len(d["referenced_by"]))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    main()
