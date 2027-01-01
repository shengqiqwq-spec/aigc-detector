# -*- coding: utf-8 -*-
"""`scripts/README.md` 对账（回检#80，§1.67）

**为什么查**：`git ls-files '*.md'` 里 21 份受跟踪 markdown，回检#79 把
`CHANGELOG.md` 对账掉之后，只剩 `scripts/README.md` 还没有 scope owner ——
它既不在 `p4_docs_audit`（README/README_EN/MODEL_CARD）、`p4_walkthrough_verify`
（5 份入门文档）、`history_docs_audit`（5 份历史叙述）、`ability_boundary_audit`、
`contributing_security_audit`、`github_templates_audit`、`changelog_audit` 的
范围里，也没有任何机读产物。它是**代码索引**：读者拿它找脚本、找产出目录、
决定自训模型怎么接进线上，写错了就是把训练成果导进一个加载器不读的文件。

**实跑查出（修前，2026-12-31 22:xx UTC）**：

  1. **索引覆盖 45/76**：盘上（受跟踪）`scripts/*.py` 共 76 个，README 只列了
     45 个，**31 个（41%）没有任何一行说明** —— 包括本轮之前所有审计脚本
     （`p4_docs_audit` / `history_docs_audit` / `changelog_audit` …）与
     `export_fast.py`（仓库只发 npz，它正是那个导出器）。
  2. **两张表的「当前线上版本」是错的**（与 §1.44 同一个病灶，那轮只改了
     README/README_EN/MODEL_CARD，没动这里）：
       * `train_zh_v7.py` → 写成 `ckpt/detector_zh_final/`，脚本自己的 `OUT` 是
         `detector_zh_v7`；线上 `pred_tier1` 读的才是 `detector_zh_final`
         （`report.json` 的 `model` = `zh_v12_short_aug`，仓库里**没有**产出它的脚本）。
       * `train_en_v8.py` → 写成「英文检测器 v8（当前线上版本）」、产出
         `ckpt/detector_en_v5/`，脚本 `OUT` 是 `detector_en_v8`，而 `pred_en`
         读的是 `detector_en_v10`（`metrics.json` ind_f1）。
       * 训练配置表：中文独立集 F1 写的 0.9802（现 0.9823）、英文 0.9905（现
         0.9899）、tier0 0.9144 且模型写 Hashing+NB（现状是 Hashing+SGD(log_loss)
         0.9579）、英文 `C=10`（产物 `C=30`）、英文特征 200k+100k=300k（产物
         `n_features` 491,315）。
  3. **模型格式说明整体过期**：写着「线上加载器**优先读 `.pkl`**，训练完请转换，
     否则改动不生效」。§1.39 之后仓库只发 `fast.npz` / `fast_nb.npz`（`git ls-files`
     里 **0 个 `.pkl`/`.joblib`**），`model_zoo` 快路径先读 npz、没有才回退 sklearn；
     自训模型的正确出口是 `scripts/export_fast.py <dir> [--dual|--nb]`。
     照这段做会把模型导成加载器第二顺位才碰、仓库又根本不发的格式。
  4. 路径引用：修前 **2 条未解析**，都在上面那段 `.pkl` 指示里（`ckpt/xxx/clf.pkl`
     / `clf.joblib` 是占位示例）。

修法：补 31 行索引（新开「审计 / 探针脚本」一节，按用途分组）；两张表改成
**产物里读得出来的值**（线上权重目录以 `src/model_zoo.py` 为准，指标以
`ckpt/*/report.json|metrics.json` 为准，脚本产出以脚本自己的 `OUT` 行为准）；
`.pkl` 那段换成 npz 导出指示。**不猜训练数据条数**（§1.44 已把它列进
`not_checked`：三份文档 3,440 / 3,040 / 3,375 不一致，盘上无产物可判）。

本脚本只读 `scripts/README.md` / `src/model_zoo.py` / `ckpt/*/report.json` /
`scripts/*.py` / `git ls-files`（唯一写操作 = 自己的两个 JSON，`--check` 不写盘），
不改 ckpt / 指标 JSON / 切分 / 训练数据 / 规则。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/scripts_readme_audit.py
    D:/ai_train/venv/Scripts/python.exe scripts/scripts_readme_audit.py --check
    D:/ai_train/venv/Scripts/python.exe scripts/scripts_readme_audit.py --found
输出:
    docs/scripts_readme_audit.json（`--found` 写 docs/scripts_readme_audit_found.json）
"""
import argparse
import datetime
import fnmatch
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
README = os.path.join(ROOT, "scripts", "README.md")
MODEL_ZOO = os.path.join(ROOT, "src", "model_zoo.py")
OUT = os.path.join(ROOT, "docs", "scripts_readme_audit.json")
FOUND = os.path.join(ROOT, "docs", "scripts_readme_audit_found.json")

SCRIPT_NAME_RE = re.compile(r"`([A-Za-z0-9_]+\.py)`")
PATH_RE = re.compile(
    r"(?<![\w/.-])((?:scripts|src|docs|ckpt|data|tests)/[A-Za-z0-9_./*{}|,\-]+)")
PKL_PRIORITY_RE = re.compile(r"优先读\s*`?\.pkl`?")
OUT_LINE_RE = re.compile(r"^OUT\s*=\s*(.+)$", re.M)

# 训练配置表：tier -> (产物, 字段)。与 scripts/p4_docs_audit.py 的 TIER_REPORT 同源，
# 守卫会静态核对两边指向同一份产物。
TIER_REPORT = {
    "tier1": ("ckpt/detector_zh_final/report.json", "f1"),
    "en": ("ckpt/detector_en_v10/metrics.json", "ind_f1"),
    "tier0": ("ckpt/detector_tier0/report.json", "f1"),
    "en_tier0": ("ckpt/detector_en_tier0/report.json", "f1"),
}
# model_zoo 里真正被 pred_* 读的 ckpt 目录（守卫会从源码重新 grep 核对）
SHIPPED_DIRS = {
    "tier1": "detector_zh_final",
    "en": "detector_en_v10",
    "tier0": "detector_tier0",
    "en_tier0": "detector_en_tier0",
}


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _load_json(rel):
    return json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))


def _tracked():
    """受跟踪文件集合。git 输出必须按 UTF-8 解码（#79 的 CI 教训）。"""
    try:
        r = subprocess.run(["git", "-c", "core.quotepath=false", "ls-files"],
                           cwd=ROOT, capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        if r.returncode == 0:
            return set(x for x in r.stdout.split("\n") if x)
    except Exception:  # noqa: BLE001
        pass
    return set()


def _out_dir(script):
    """从脚本源码的 `OUT = ...` 行里抽出它真正写进去的 ckpt 目录名。

    形态有 `CKPT_DIR + r"\\detector_zh_v7"` / `os.path.join(CKPT, "detector_en_v8")` /
    `"genre_zh" + ("_3class" if ...)` —— 带拼接的记为前缀通配。
    """
    try:
        src = _read(os.path.join(ROOT, "scripts", script))
    except OSError:
        return None
    m = OUT_LINE_RE.search(src)
    if not m:
        return None
    rhs = m.group(1)
    toks = re.findall(r"[A-Za-z][A-Za-z0-9_]*", rhs)
    cand = next((t for t in toks
                 if t.startswith(("detector_", "genre_", "p2_"))), None)
    if not cand:
        return None
    # 目录名后面还有字符串拼接（`"detector_zh_v8_w" + os.environ...`）→ 前缀通配
    after = rhs[rhs.find(cand) + len(cand):].lstrip("\"' ")
    if after.startswith("+"):
        return cand + "*"
    return cand


def _first_table_rows(text):
    """`## 文件说明` 那段表：返回 [(脚本格, 产出格)]。"""
    head = text.find("## 文件说明")
    if head < 0:
        return []
    end = text.find("\n## ", head + 5)
    block = text[head:end if end > 0 else len(text)]
    rows = []
    for ln in block.split("\n"):
        if not ln.startswith("|") or set(ln) <= set("|-: "):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) >= 3:
            rows.append((cells[0], cells[2]))
    return rows


def _coverage(text, tracked):
    # 盘上（scripts/ 目录里实际存在的 .py）。不用 git 跟踪集：新增脚本在提交前
    # 就已被文档收录时不该被当成 phantom（路径引用对账另用 tracked）。
    sdir = os.path.join(ROOT, "scripts")
    on_disk = sorted(f for f in os.listdir(sdir)
                     if f.endswith(".py") and os.path.isfile(os.path.join(sdir, f)))
    # 反引号里的名字 + 代码块里 `python scripts/xxx.py` 这种写法都算被文档提到了
    mentioned = sorted(set(SCRIPT_NAME_RE.findall(text))
                       | set(re.findall(r"scripts/([A-Za-z0-9_]+\.py)", text)))
    undoc = [s for s in on_disk if s not in mentioned]
    phantom = [s for s in mentioned if s not in on_disk]
    return {
        "n_on_disk": len(on_disk),
        "n_mentioned": len(mentioned),
        "n_undocumented": len(undoc),
        "uncovered_ratio": round(len(undoc) / len(on_disk), 4) if on_disk else 0.0,
        "undocumented": undoc,
        "phantom": phantom,
    }


def _out_dir_claims(text):
    """文件说明表：每行声明的产出目录 vs 脚本自己的 OUT。"""
    items = []
    for scripts_cell, out_cell in _first_table_rows(text):
        claimed = re.findall(r"ckpt/([A-Za-z0-9_*]+)", out_cell)
        names = SCRIPT_NAME_RE.findall(scripts_cell)
        for name in names:
            actual = _out_dir(name)
            if not actual:
                items.append({"script": name, "claimed": claimed,
                              "actual": None, "checked": False})
                continue
            lit = [c for c in claimed if "*" not in c]
            matched = any(fnmatch.fnmatch(c, actual) for c in (lit or claimed))
            items.append({"script": name, "claimed": claimed, "actual": actual,
                          "checked": bool(claimed), "ok": (matched if claimed else True)})
    return items


def _shipped_config(text):
    """`## 训练配置（当前线上版本）` 表里的数字 vs ckpt 产物。"""
    head = text.find("## 训练配置（当前线上版本）")
    if head < 0:
        return {"found": False, "mismatches": [], "claims": {}, "truth": {}}
    end = text.find("\n## ", head + 5)
    block = text[head:end if end > 0 else len(text)]
    rowmap = {}
    for ln in block.split("\n"):
        if not ln.startswith("|") or set(ln) <= set("|-: "):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) >= 3:
            rowmap[cells[0]] = (cells[1], cells[2])

    def _got(key):
        return rowmap.get(key, ("", ""))

    truth = {}
    for tier, (rel, field) in TIER_REPORT.items():
        j = _load_json(rel)
        truth[tier] = {
            "report": rel, "field": field, "f1": j[field],
            "f1_str": f"{j[field]:.4f}",
            "model": j.get("model"),
            "C": j.get("C"),
            "n_features": j.get("features", j.get("n_features")),
            "dir": SHIPPED_DIRS[tier],
        }
    claims = {}
    mismatches = []

    def _num(cell):
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", cell.replace(",", ""))
        return m.group(1) if m else None

    f1_cell = _got("独立集 F1")
    claims["zh_f1"] = {"claimed": _num(f1_cell[0]), "cell": f1_cell[0]}
    claims["en_f1"] = {"claimed": _num(f1_cell[1]), "cell": f1_cell[1]}
    for key, tier in (("zh_f1", "tier1"), ("en_f1", "en")):
        claims[key]["truth"] = truth[tier]["f1_str"]
        claims[key]["source"] = truth[tier]["report"]
        claims[key]["ok"] = claims[key]["claimed"] == truth[tier]["f1_str"]

    lite = _got("轻量档 tier0 F1")
    claims["tier0_f1"] = {"claimed": _num(lite[0]), "cell": lite[0],
                          "truth": truth["tier0"]["f1_str"],
                          "source": truth["tier0"]["report"]}
    claims["tier0_f1"]["ok"] = claims["tier0_f1"]["claimed"] == truth["tier0"]["f1_str"]
    claims["tier0_model"] = {
        "claimed": ("NB" if re.search(r"\bNB\b|MultinomialNB", lite[0]) else None),
        "cell": lite[0], "truth": truth["tier0"]["model"],
        "source": truth["tier0"]["report"]}
    claims["tier0_model"]["ok"] = bool(
        claims["tier0_model"]["truth"]
        and re.search(r"SGD", str(claims["tier0_model"]["truth"]))
        and claims["tier0_model"]["claimed"] != "NB")

    model_cell = _got("模型")
    claims["zh_C"] = {"claimed": _num(re.search(r"C=([0-9]+)", model_cell[0]).group(1))
                      if re.search(r"C=([0-9]+)", model_cell[0]) else None,
                      "cell": model_cell[0], "truth": truth["tier1"]["C"],
                      "source": truth["tier1"]["report"]}
    claims["zh_C"]["ok"] = (claims["zh_C"]["claimed"] is not None
                            and int(claims["zh_C"]["claimed"]) == truth["tier1"]["C"])
    m_en = re.search(r"C=([0-9]+)", model_cell[1])
    claims["en_C"] = {"claimed": m_en.group(1) if m_en else None,
                      "cell": model_cell[1], "truth": truth["en"]["C"],
                      "source": truth["en"]["report"]}
    claims["en_C"]["ok"] = (claims["en_C"]["claimed"] is not None
                            and int(claims["en_C"]["claimed"]) == truth["en"]["C"])

    feat = _got("特征")
    # 特征数：格子里必须出现产物里的那个数（带千分位或不带都认；k 缩写也算）
    for key, tier in (("zh_features", "tier1"), ("en_features", "en")):
        cell = feat[0] if tier == "tier1" else feat[1]
        n = truth[tier]["n_features"]
        if not isinstance(n, (int, float)):
            claims[key] = {"claimed": None, "cell": cell, "truth": n,
                           "source": truth[tier]["report"], "ok": False}
            continue
        n = int(n)
        forms = {str(n), f"{n:,}", f"{n // 1000}k", f"{n / 1000:.0f}k"}
        found = next((f for f in forms if f in cell.replace(" ", "")), None)
        claims[key] = {"claimed": found, "cell": cell, "truth": n,
                       "source": truth[tier]["report"], "ok": found is not None}

    for k, v in claims.items():
        if not v.get("ok", True):
            mismatches.append({"key": k, "claimed": v.get("claimed",
                                                          v.get("claimed_total")),
                               "truth": v.get("truth"), "source": v.get("source")})
    return {"found": True, "claims": claims, "truth": truth,
            "mismatches": mismatches}


def _pkl_instruction(text, tracked):
    tracked_m = [t for t in tracked if t.endswith((".pkl", ".joblib"))]
    claims = bool(PKL_PRIORITY_RE.search(text)) and "clf.pkl" in text
    zoo = _read(MODEL_ZOO)
    # 发出去的四个 pred_* 函数体里，`_fast(...)` / `_fast_nb(...)` 必须排在
    # `_load_joblib(...)` 之前（DEPRECATED 的 pred_*o 不算：它们指向已不存在的目录）
    pred_fns = {"tier1": "pred_tier1", "en": "pred_en",
                "tier0": "pred_tier0", "en_tier0": "pred_en_tier0"}
    chunks = {b.split("(")[0]: b for b in re.split(r"\ndef ", zoo)[1:]}
    fast_first = True
    n_checked = 0
    for fn in pred_fns.values():
        body = chunks.get(fn)
        if not body or "_load_joblib(" not in body:
            continue
        n_checked += 1
        pos_npz = min([p for p in (body.find("_fast("), body.find("_fast_nb(")) if p >= 0] or [10 ** 9])
        if pos_npz > body.find("_load_joblib("):
            fast_first = False
    fast_first = bool(fast_first and n_checked == len(pred_fns))
    return {
        "claims_pkl_priority": claims,
        "tracked_pkl_joblib": tracked_m,
        "n_tracked_pkl_joblib": len(tracked_m),
        "loader_reads_npz_first": bool(fast_first),
        "export_script": "scripts/export_fast.py",
        "present_now": bool(claims and not tracked_m and fast_first),
    }


def _path_refs(text, tracked):
    refs = []
    for m in PATH_RE.finditer(text):
        tok = m.group(1).rstrip(".,")
        if tok not in refs:
            refs.append(tok)
    items = []
    has_wild = lambda t: ("*" in t or "{" in t)  # noqa: E731
    for tok in refs:
        if tok in tracked:
            how = "exact"
        elif any(t.startswith(tok.rstrip("/") + "/") for t in tracked):
            how = "dir_prefix"
        elif tok.startswith("data/"):
            how = "data_external"
        elif tok.startswith("ckpt/"):
            # 训练脚本声明它自己会写出来的目录（仓库不发成 ckpt）：表里的对不对
            # 由 `table_output_dir_mismatch`（脚本 OUT 行）把关，这里不算死引用
            how = "output_dir_not_shipped"
        elif has_wild(tok):
            how = "wildcard"
        else:
            how = "unresolved"
        items.append({"ref": tok, "how": how})
    summary = {}
    for it in items:
        summary[it["how"]] = summary.get(it["how"], 0) + 1
    return {"n_refs": len(items), "by_how": summary,
            "unresolved": [it["ref"] for it in items if it["how"] == "unresolved"],
            "items": items}


def build():
    text = _read(README)
    tracked = _tracked()
    cov = _coverage(text, tracked)
    out_claims = _out_dir_claims(text)
    cfg = _shipped_config(text)
    pkl = _pkl_instruction(text, tracked)
    refs = _path_refs(text, tracked)

    defects = []
    if cov["n_undocumented"]:
        defects.append({
            "id": "undocumented_scripts",
            "present_now": True,
            "where": "scripts/README.md",
            "summary": (f"{cov['n_undocumented']}/{cov['n_on_disk']} 个受跟踪脚本"
                        f"（{cov['uncovered_ratio'] * 100:.0f}%）在索引里没有任何一行说明"),
            "evidence": cov["undocumented"],
            "fix": "补一节索引（审计/探针/导出脚本），每行写作用与产出",
        })
    if cov["phantom"]:
        defects.append({
            "id": "phantom_scripts",
            "present_now": True,
            "where": "scripts/README.md",
            "summary": f"{len(cov['phantom'])} 个被列出的脚本盘上不存在",
            "evidence": cov["phantom"],
        })
    bad_out = [it for it in out_claims
               if it.get("checked") and it.get("ok") is False]
    if bad_out:
        defects.append({
            "id": "table_output_dir_mismatch",
            "present_now": True,
            "where": "scripts/README.md 文件说明表",
            "summary": (f"{len(bad_out)} 行声明的产出目录与脚本自己的 OUT 行不一致"
                        "（读者会去 ckpt 里找错目录）"),
            "evidence": bad_out,
            "fix": "按 OUT 行写实际产出；线上权重目录另列一张表（以 model_zoo 为准）",
        })
    if cfg["mismatches"]:
        defects.append({
            "id": "shipped_model_claim_stale",
            "present_now": True,
            "where": "scripts/README.md 训练配置（当前线上版本）表",
            "summary": (f"{len(cfg['mismatches'])} 项「当前线上版本」数字与发出去的权重"
                        "产物不一致："
                        + ", ".join(m["key"] for m in cfg["mismatches"])),
            "evidence": cfg["mismatches"],
            "fix": "改成 ckpt 产物里读得出来的值（见 evidence.source）",
        })
    if pkl["present_now"]:
        defects.append({
            "id": "pkl_priority_instruction_stale",
            "present_now": True,
            "where": "scripts/README.md 模型文件格式一段",
            "summary": ("文档教读者把模型导成 `.pkl` 并说「线上加载器优先读 .pkl」，"
                        "而仓库只发 fast.npz/fast_nb.npz（tracked 0 个 pkl/joblib），"
                        "model_zoo 快路径也是先读 npz"),
            "evidence": {"n_tracked_pkl_joblib": pkl["n_tracked_pkl_joblib"],
                         "loader_reads_npz_first": pkl["loader_reads_npz_first"]},
            "fix": "改成 `scripts/export_fast.py <dir> [--dual|--nb]` 导出 npz 的指示",
        })
    if refs["unresolved"]:
        defects.append({
            "id": "unresolved_path_refs",
            "present_now": True,
            "where": "scripts/README.md",
            "summary": f"{len(refs['unresolved'])} 个反引号/正文路径引用解析不到",
            "evidence": refs["unresolved"],
        })

    out = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "round": "回检#80",
        "scope": {
            "file": "scripts/README.md",
            "lines": len(text.split("\n")),
            "n_scripts_on_disk": cov["n_on_disk"],
            "why_this_file": ("21 份受跟踪 md 里最后一份既没有脚本解析、也没有机读产物的一份；"
                              "它是代码索引（找脚本 / 找产出目录 / 自训接线上）"),
        },
        "coverage": cov,
        "script_out_dir_claims": out_claims,
        "shipped_config": cfg,
        "pkl_instruction": pkl,
        "path_refs_summary": {"n_refs": refs["n_refs"], "by_how": refs["by_how"],
                              "n_unresolved": len(refs["unresolved"])},
        "not_checked": [
            {"item": "训练数据条数（当代 AI 补充 3,217 / 1,695）",
             "why": "§1.44 已列入 not_checked：中文 README 3,440 / 英文 3,040 / "
                    "MODEL_CARD 3,375 三份不一致，盘上没有可判的产物"},
            {"item": "英文档特征组成（char_wb + word 各自的维度）",
             "why": "metrics.json 只落 n_features 总数，不落两个 vectorizer 各自的维度"},
        ],
        "defects": defects,
        "defects_still_present": [d["id"] for d in defects],
        "verdict": "ok" if not defects else "DEFECTS",
        "not_a_claim": ("本产物只对 scripts/README.md 的索引与声明做对账，不得当能力数字"
                        "引用；它不评估任何模型效果"),
        "reads_only": True,
    }
    verdict = (f"defects={out['defects_still_present']} undoc={cov['n_undocumented']}"
               f"/{cov['n_on_disk']} refs={refs['n_refs']} verdict={out['verdict']}")
    return out, verdict


def _strip_volatile(o):
    """`--check` 比对前剥掉随环境变的字段（时间戳；CI 与本机无其他差异）。"""
    o = dict(o)
    o.pop("generated_at", None)
    return o


def main():
    ap = argparse.ArgumentParser(description="scripts/README.md 对账（只读）")
    ap.add_argument("--check", action="store_true",
                    help="只校验磁盘 JSON 是否等于现算结果，不写盘")
    ap.add_argument("--found", action="store_true",
                    help="把本次结果写到 docs/scripts_readme_audit_found.json（修复前快照）")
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
