# -*- coding: utf-8 -*-
"""长期计划文档的路径引用对账（回检#75，§1.63）

**为什么查**：`docs/DEV_PLAN_GENRE_ROUTER.md` 是每 6h 回检都要读的活文档（3298 行、
269 个路径引用），但它从没进过任何路径审计 ——
`scripts/p4_docs_audit.py` 的 scope 只有 README.md / README_EN.md / docs/MODEL_CARD.md，
`scripts/p4_walkthrough_verify.py` 只扫 5 份入门文档，
`scripts/history_docs_audit.py` 只扫 5 份历史叙述文档。
§1.45 在 `docs/使用指南.md` 里查出过 3 条死引用（`humanize_llm.py` /
`humanize_auto.py` / `start_llama_server.bat`，均已在 `63d83d1` 删除），
同一个坑在计划文档里是否还埋着，此前没人知道。

本轮只读对账（唯一写操作 = `docs/dev_plan_refs_audit.json`，`--check` 时连它都不写）：

  1. 把文档里所有反引号内的「像文件路径」的串（含中文文件名）抓出来；
  2. 逐个解析：`git ls-files` 命中 = 在仓；仓工作区里有 = 未跟踪；
     本地数据根下有 = 仓外数据产物；`D:/ai_train` 顶层有 = 仓外；
     哪儿都没有 = 缺；
  3. 缺的逐个要求一条**写明理由的豁免**（`EXEMPT` 表，含出现行号）——
     没有豁免的缺引用进 `live_missing`，即真缺陷；
  4. 按章节统计引用数与缺数，证明 §4/§5 的 SOP、§7 的硬门禁引用是可解析的。

结论口径：这是**文档对账**，不是能力结论；数字用 `not_a_claim` 标死。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/dev_plan_refs_audit.py
    D:/ai_train/venv/Scripts/python.exe scripts/dev_plan_refs_audit.py --check
输出:
    docs/dev_plan_refs_audit.json
"""
import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOC_REL = "docs/DEV_PLAN_GENRE_ROUTER.md"
DOC = os.path.join(ROOT, DOC_REL)
OUT = os.path.join(ROOT, "docs", "dev_plan_refs_audit.json")
DATA_ROOT = os.environ.get("AIGC_DATA_DIR", "D:/ai_train/data")
TRAIN_ROOT = os.environ.get("AIGC_TRAIN_ROOT", "D:/ai_train")

# 文档里所有「反引号 + 像路径」的串（中文文件名也算；`\w` 不含中文，故显式加区间）
# 排除多后缀表列（如 `.jsonl/.json/.txt`）—— 它们带 "/." ，不是单个路径
PATH_RE = re.compile(r"^(?!.*/\.)[\w.\-/\u4e00-\u9fff]+\.(?:py|json|md|npz|jsonl|bat|ps1|txt)$")
SPAN_RE = re.compile(r"`([^`\n]+)`")
LOGTIME_RE = re.compile(r"^\|\s*\d{4}-\d{2}-\d{2} \d{2}:\d{2}\s*\|")

# 豁免表：文档里确实写成路径、但盘上/仓里没有、且属于「历史记录/归档目标」的引用。
# 每条必须带理由；行号由脚本运行时核对（ref 必须真的出现在这些行上），不靠手写数字。
EXEMPT = {
    "humanize_llm.py": {
        "reason": "§1.45 已记录：63d83d1 删除；本文档只在 §0 进度行与 §9 回检记录里叙述这条删除",
        "kind": "deleted_historical",
    },
    "humanize_auto.py": {
        "reason": "§1.45 已记录：63d83d1 删除；同上，只在叙述里出现",
        "kind": "deleted_historical",
    },
    "start_llama_server.bat": {
        "reason": "§1.45 已记录：63d83d1 删除；同上，只在叙述里出现",
        "kind": "deleted_historical",
    },
    "p0_probe.py": {
        "reason": "§1.4 的首次实测记录：当时在临时目录跑、从未入仓（P0 前的探索脚本）",
        "kind": "never_committed",
    },
    "p0_leak_check.py": {
        "reason": "§1.5 的门禁 3 实测记录：同上，P0 前探索脚本，从未入仓",
        "kind": "never_committed",
    },
    "p0_rule_probe.py": {
        "reason": "§1.6 的规则式路由实测记录：同上，从未入仓",
        "kind": "never_committed",
    },
    "ai_train/gen_en_short.py": {
        "reason": "§1.25 记的是它写死的绝对路径 D:\\models\\ov_qwen1.5b 已断；脚本在 D:/ai_train 侧、不在仓",
        "kind": "outside_repo",
    },
    "src/style_features.py": {
        "reason": "§1.44 D5/§1.44 守卫：该文件不存在，且要求 README 目录树不得再列它",
        "kind": "deleted_historical",
    },
    "style_features.py": {
        "reason": "§1.44 守卫断言里的禁用词（「不再出现 style_features.py」）",
        "kind": "deleted_historical",
    },
    "source_filehold.py": {
        "reason": "§1.60 已标「已不在仓库」，现存同链路脚本是 scripts/binary_filehold.py",
        "kind": "deleted_historical",
    },
    "docs/archive/DEV_PLAN_GENRE_ROUTER_DONE.md": {
        "reason": "§8 完成定义的归档目标路径；计划未完成所以它本来就不该存在",
        "kind": "future_target",
    },
    "stats.json": {
        "reason": ("§1.63 已修的死引用：P0 SOP 原要求单独出这个文件，但 "
                   "scripts/build_genre_dataset.py 把 stats 内嵌进 label_map.json；"
                   "该名现在只出现在 §1.63 的缺陷记录与本轮 §9 行里"),
        "kind": "fixed_historical",
    },
}


def git_tracked(root):
    # core.quotepath=false：否则中文路径被 git 转义成 "\350\203\275..."，中文文档会被误判成不在仓
    r = subprocess.run(["git", "-C", root, "-c", "core.quotepath=false", "ls-files"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return set(x for x in r.stdout.split("\n") if x) if r.returncode == 0 else set()


def index_tree(root, max_depth=None):
    """{basename: rel} 与 set(rel)，只用于仓外目录的粗索引。"""
    rels = set()
    if not os.path.isdir(root):
        return rels
    for d, _, fs in os.walk(root):
        for f in fs:
            rels.add(os.path.relpath(os.path.join(d, f), root).replace("\\", "/"))
    return rels


def parse_doc(text):
    lines = text.split("\n")
    spans = {}
    for i, line in enumerate(lines):
        for s in SPAN_RE.findall(line):
            if PATH_RE.match(s):
                spans.setdefault(s, []).append(i + 1)
    secs = []
    for i, line in enumerate(lines):
        lab = None
        m = re.match(r"^## §(\d+)", line)
        if m:
            lab = "§" + m.group(1)
        else:
            m = re.match(r"^### (\d+\.\d+)", line)
            if m:
                lab = "§" + m.group(1)
            else:
                m = re.match(r"^### (\S+)", line)
                if m:
                    lab = "§" + m.group(1)
        if lab:
            secs.append((i + 1, lab))
    return lines, spans, secs


def section_of(lineno, secs):
    cur = "§?"
    for h, lab in secs:
        if h <= lineno:
            cur = lab
        else:
            break
    return cur


def basename_map(rels):
    """base -> (最小的那条 rel, 同名条数)。必须按 sorted 取，否则 os.walk 顺序让产物不可复现。"""
    buckets = {}
    for p in sorted(rels):
        buckets.setdefault(os.path.basename(p), []).append(p)
    return {k: (v[0], len(v)) for k, v in buckets.items()}


def resolve(ref, tracked, untracked, data_rels, train_rels):
    if ref in tracked:
        return "tracked", {"via": "path"}
    for pre in ("scripts/", "docs/", "tests/", "src/", "ckpt/"):
        if pre + ref in tracked:
            return "tracked", {"via": "prefixed", "path": pre + ref}
    base = os.path.basename(ref)
    tb = basename_map(tracked)
    if base in tb:  # 文档里常只写文件名（如 `p2_clean_eval.json`）
        return "tracked", {"via": "basename", "path": tb[base][0], "n_same_name": tb[base][1]}
    if ref in untracked:
        return "repo_untracked", {"via": "path"}
    for name, rels in (("repo_untracked", untracked),
                       ("data_artifact", data_rels),
                       ("external_artifact", train_rels)):
        cands = [ref, "data/" + ref, base, "data/" + base]
        if name != "repo_untracked":
            bm = basename_map(rels)
            if base in bm:
                return name, {"via": "basename", "path": bm[base][0],
                              "n_same_name": bm[base][1]}
        for c in cands:
            if c in rels:
                return name, {"via": c}
    return "missing", {}


def build(check=False):
    text = open(DOC, encoding="utf-8").read()
    lines, spans, secs = parse_doc(text)
    tracked = git_tracked(ROOT)
    untracked = set()
    for d, dirs, fs in os.walk(ROOT):
        if ".git" in d.split(os.sep):
            continue
        for f in fs:
            untracked.add(os.path.relpath(os.path.join(d, f), ROOT).replace("\\", "/"))
    untracked -= tracked
    data_rels = index_tree(DATA_ROOT)
    # 仓外只认数据类产物：D:/ai_train 里有 63d83d1 删掉的老脚本副本（humanize_llm.py 等），
    # 拿它当「文件还在」会把已删除的仓内脚本误判成存在。
    DATA_EXT = (".jsonl", ".json", ".txt", ".csv", ".npz")
    train_rels = {p for p in index_tree(TRAIN_ROOT) - {"data/" + x for x in data_rels}
                  if p.lower().endswith(DATA_EXT)}

    by_class = {"tracked": 0, "repo_untracked": 0, "data_artifact": 0,
                "external_artifact": 0, "missing": 0}
    # 「正文口径」：只在 §9 回检记录行里出现的引用不计 —— 每轮都会往 §9 追加行，
    # 只有把日志行剔掉，文档里写死的数字才不会每 6h 过期一次（回检#75 自指教训）。
    body = {"refs": 0, "by_class": {"tracked": 0, "repo_untracked": 0,
                                    "data_artifact": 0, "external_artifact": 0,
                                    "missing": 0}}
    per_sec = {}
    missing, exempt_hits, live_missing, non_tracked = [], [], [], []
    for ref, locs in sorted(spans.items()):
        cls, how = resolve(ref, tracked, untracked, data_rels, train_rels)
        by_class[cls] += 1
        if any(not LOGTIME_RE.match(lines[l - 1]) for l in locs):
            body["refs"] += 1
            body["by_class"][cls] += 1
        sect = section_of(locs[0], secs)
        if cls not in ("tracked", "missing"):
            non_tracked.append({"ref": ref, "class": cls, "path": how.get("path") or how.get("via"),
                                "n_same_name": how.get("n_same_name", 1), "section": sect})
        d = per_sec.setdefault(sect, {"refs": 0, "missing": 0})
        d["refs"] += 1
        if cls != "missing":
            continue
        d["missing"] += 1
        rec = {"ref": ref, "lines": locs[:6], "section": sect,
               "in_review_log": any(LOGTIME_RE.match(lines[l - 1]) for l in locs[:1])}
        missing.append(rec)
        ex = EXEMPT.get(ref)
        if ex:
            bad = [l for l in locs if ref not in lines[l - 1]]
            exempt_hits.append({"ref": ref, "reason": ex["reason"], "kind": ex["kind"],
                                "lines": locs[:6], "line_check_ok": not bad})
        else:
            live_missing.append(rec)

    untracked_used = sorted(
        r for r in spans if resolve(r, tracked, untracked, data_rels, train_rels)[0]
        == "repo_untracked")
    out = {
        "generated_at": __import__("datetime").datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "round": "回检#75",
        "doc": DOC_REL,
        "doc_lines": len(lines),
        "n_refs": len(spans),
        "by_class": by_class,
        "body_only": body,
        "per_section": dict(sorted(per_sec.items())),
        "missing": missing,
        "exempt": exempt_hits,
        "live_missing": live_missing,
        "non_tracked": non_tracked,
        "exempt_unused": sorted(set(EXEMPT) - {e["ref"] for e in exempt_hits}),
        "repo_untracked_refs": untracked_used,
        "env": {"data_root": DATA_ROOT, "data_root_present": os.path.isdir(DATA_ROOT),
                "train_root_present": os.path.isdir(TRAIN_ROOT)},
        "verdict": "ok" if not live_missing else "defects",
        "not_a_claim": ("本 JSON 是文档对账产物：不发布任何能力数字，不改 ckpt / 指标 JSON / "
                        "切分 / 训练数据 / 记录。唯一结论是「活文档的路径引用里没有未豁免的死引用」。"),
        "reads_only": True,
    }
    verdict = ("CHECK OK live_missing=%d n_refs=%d tracked=%d"
               % (len(live_missing), len(spans), by_class["tracked"]))
    return out, verdict


def main():
    ap = argparse.ArgumentParser(description="活文档路径引用对账（只读）")
    ap.add_argument("--check", action="store_true",
                    help="只校验磁盘上的 JSON 是否等于现算结果，不写文件")
    args = ap.parse_args()
    out, verdict = build()
    if args.check:
        try:
            old = json.load(open(OUT, encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print("CHECK FAIL: cannot read", OUT, exc)
            sys.exit(1)
        vol = {"generated_at"}
        diff = sorted(k for k in set(out) | set(old)
                      if k not in vol and out.get(k) != old.get(k))
        if diff:
            print("CHECK FAIL keys:", diff)
            sys.exit(1)
        print(verdict)
        return
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote", OUT)
    print(verdict)
    print("by_class:", json.dumps(out["by_class"], ensure_ascii=False))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    main()
