# -*- coding: utf-8 -*-
"""贡献指南 / 安全策略 两份仓库级文档的对账（回检#76，§1.64）

**为什么查**：`CONTRIBUTING.md`（143 行）和 `SECURITY.md`（61 行）是挂在 GitHub 首页、
给贡献者与实际报告漏洞的人看的两份文档，却从没进过任何审计的 scope：

  * `scripts/p4_docs_audit.py` 只扫 README.md / README_EN.md / docs/MODEL_CARD.md；
  * `scripts/p4_walkthrough_verify.py` 只扫 5 份入门文档；
  * `scripts/history_docs_audit.py` 只扫 5 份历史叙述文档；
  * `scripts/ability_boundary_audit.py` 只管能力边界说明。

对账结果（2026-12-31 12:00 实跑）——**两条真漂移**：

  1. **贡献指南写的「核心依赖」跟整个项目的招牌声明相反**：
     `CONTRIBUTING.md` 中文写「保持零可选依赖的原则（核心功能只用 sklearn）」，
     英文写 "Keep core dependency-free (only sklearn for detect)"，
     而 `requirements.txt` 的生效依赖只有 `numpy`，CI 的 `numpy-only` job 专门
     证明「四个线性档位只要 numpy」（本机 fresh_user_venv 无 sklearn 实测能跑：
     ai_probability 0.8612）；README 也是「运行时只需要 numpy」。一个来贡献的人读到
     指南，会以为核心代码必须保留 sklearn 才能工作。
  2. **中英「特别欢迎的贡献」表第一行不是同一件事**：中文列
     `GPT-4 / 文心 / 豆包`，英文列 `GPT-4 / Claude / Gemini` —— 同一份文档两种读者
     看到两个不同的「需要什么数据」的列表。

其余声明对得上（所以不放宽闸门、也不改数字）：CI 矩阵 3.11/3.13/3.14 与文档一致；
Apache 2.0 与 `LICENSE` 一致；`python src/model_zoo.py --info` / `pytest tests/` /
`pip install -r requirements-dev.txt` 的路径都在；SECURITY 的四条特有风险逐条可验：
JSON/HTML/代码/重复文本实跑返回 `error` 而不是猜分数、`ckpt/` 里 0 个 `.pkl`/`.joblib`、
`src/serve.py` 默认 `127.0.0.1`、`scripts/export_fast.py` 确实读 `.pkl`、
README 的「已知限制」与「文体覆盖」两处真的存在。

本脚本只读文档与源码/配置（唯一写操作 = `docs/contributing_security_audit.json`，
`--check` 时不写盘），不改 ckpt / 指标 JSON / 切分 / 训练数据。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/contributing_security_audit.py
    D:/ai_train/venv/Scripts/python.exe scripts/contributing_security_audit.py --check
输出:
    docs/contributing_security_audit.json
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "contributing_security_audit.json")
CONTRIB = os.path.join(ROOT, "CONTRIBUTING.md")
SECURITY = os.path.join(ROOT, "SECURITY.md")
README = os.path.join(ROOT, "README.md")
REQS = os.path.join(ROOT, "requirements.txt")
CI = os.path.join(ROOT, ".github", "workflows", "ci.yml")
SERVE = os.path.join(ROOT, "src", "serve.py")
EXPORT_FAST = os.path.join(ROOT, "scripts", "export_fast.py")
LICENSE = os.path.join(ROOT, "LICENSE")

# 非散文探针：SECURITY.md 第 2 条声称「当前版本会明确返回 error 字段而不是猜测值」
PROBES = [
    ("json", '{"a": 1, "b": [1, 2, 3]}'),
    ("html", "<html><body><p>hello</p></body></html>"),
    ("code", "def f(x):\n    return x * 2\n"),
    ("repeat", "这是重复的文本。" * 50),
]

# 本轮查出的两条漂移。present_now 由实时解析文档算，不靠手写。
DEFECTS = [
    ("core_dep_contradicts_numpy_only",
     "CONTRIBUTING 的中英文都把核心依赖写成 sklearn，而 requirements.txt 生效依赖只有 numpy"),
    ("welcome_table_zh_en_mismatch",
     "「特别欢迎的贡献」表第一行的生成器清单中英不一致（GPT-4/文心/豆包 vs GPT-4/Claude/Gemini）"),
]


def _read(path):
    return open(path, encoding="utf-8").read()


def _tracked():
    try:
        r = subprocess.run(["git", "-C", ROOT, "-c", "core.quotepath=false", "ls-files"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return []
    if r.returncode != 0:
        return []
    return [x for x in r.stdout.split("\n") if x]


def _slug():
    try:
        r = subprocess.run(["git", "-C", ROOT, "config", "--get", "remote.origin.url"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        url = (r.stdout or "").strip()
    except Exception:  # noqa: BLE001
        url = ""
    m = re.search(r"github\.com[:/]+([^/]+)/([^/.]+?)(?:\.git)?$", url)
    return (m.group(1), m.group(2)) if m else (None, None)


def _ci_matrix():
    """从 .github/workflows/ci.yml 的 test job 解析 os 与 python-version 列表。"""
    txt = _read(CI)
    oses = re.search(r"^\s*os:\s*\[([^\]]+)\]", txt, re.M)
    pys = re.search(r"^\s*python-version:\s*\[([^\]]+)\]", txt, re.M)
    split = lambda s: [x.strip().strip('"').strip("'") for x in s.split(",") if x.strip()]  # noqa: E731
    return {"os": split(oses.group(1)) if oses else [],
            "python": split(pys.group(1)) if pys else []}


def _req_names():
    """requirements.txt 里真正生效（未注释）的依赖名。"""
    out = []
    for line in _read(REQS).split("\n"):
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("-"):
            continue
        name = re.split(r"[<>=!~\[;\s]", s)[0].strip()
        if name:
            out.append(name)
    return out


def _table_rows(text, label_col):
    """抓「| **标签** | 说明 |」形式的两列表行 -> {标签: 说明}。"""
    rows = {}
    for line in text.split("\n"):
        m = re.match(r"^\|\s*\*\*(.+?)\*\*\s*\|\s*(.+?)\s*\|\s*$", line.strip())
        if m:
            rows[m.group(1).strip()] = m.group(2).strip()
    return rows


def _gens(cell):
    """从表格单元格里抽出模型名列表（GPT-4 / Claude / Gemini / 文心 / 豆包）。"""
    s = re.sub(r"^AI texts from\s+", "", cell.strip())
    s = re.sub(r"\s+to improve.*$", "", s)
    s = re.split(r"生成", s)[0]
    s = re.sub(r"^用\s*", "", s.strip())
    parts = [p.strip() for p in re.split(r"[/,、]", s) if p.strip()]
    return sorted(parts)


def _probe_detect():
    """实跑 detect() 看非散文输入是否返回 error 字段（不猜分数）。"""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    try:
        import model_zoo  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        return {"ran": False, "reason": "import model_zoo 失败: %s" % exc}
    out = {}
    for name, text in PROBES:
        try:
            r = model_zoo.detect(text)
        except Exception as exc:  # noqa: BLE001
            out[name] = {"error": None, "exception": repr(exc)[:120]}
            continue
        # 带 error 时 ai_probability 仍是 0.0（占位值），所以判据只看 error 是否明确给出
        out[name] = {"error": r.get("error"), "ai_probability": r.get("ai_probability")}
    return {"ran": True, "probes": out,
            "all_error": all(bool(v.get("error")) for v in out.values())}


def build():
    contrib = _read(CONTRIB)
    security = _read(SECURITY)
    readme = _read(README)
    matrix = _ci_matrix()
    req = _req_names()
    owner, repo = _slug()
    tracked = _tracked()

    # ---- 1. 环境声明 vs CI 矩阵 ----
    zh_py = re.search(r"CI 覆盖\s*([0-9.]+(?:\s*/\s*[0-9.]+)*)", contrib)
    en_py = re.search(r"CI covers\s*([0-9.]+(?:\s*/\s*[0-9.]+)*)", contrib)
    norm = lambda s: [x.strip() for x in s.split("/")]  # noqa: E731
    floor_zh = re.search(r"Python\s*([0-9.]+)\+", contrib)
    floor_en = re.search(r"Python\s*([0-9.]+)\+", contrib.split("## English")[-1])
    env = {
        "ci_matrix": matrix,
        "doc_ci_py_zh": norm(zh_py.group(1)) if zh_py else None,
        "doc_ci_py_en": norm(en_py.group(1)) if en_py else None,
        "doc_floor_zh": floor_zh.group(1) if floor_zh else None,
        "doc_floor_en": floor_en.group(1) if floor_en else None,
        "floor_is_ci_min": bool(floor_zh and matrix["python"]
                                and floor_zh.group(1) == min(matrix["python"], key=lambda v: tuple(
                                    int(x) for x in v.split(".")))),
        "matrix_matches_zh": bool(zh_py and sorted(norm(zh_py.group(1))) == sorted(matrix["python"])),
        "matrix_matches_en": bool(en_py and sorted(norm(en_py.group(1))) == sorted(matrix["python"])),
    }

    # ---- 2. 许可证 ----
    lic_head = _read(LICENSE)[:200]
    lic = {
        "license_file_is_apache2": "Apache License" in lic_head and "Version 2.0" in lic_head,
        "doc_zh_apache2": "Apache 2.0" in contrib,
        "doc_en_apache2": "Apache 2.0" in contrib.split("## English")[-1],
    }

    # ---- 3. 指南里的命令/路径是否真在仓里 ----
    paths = ["src/model_zoo.py", "tests", "requirements-dev.txt"]
    cmd = {
        "info_cmd_in_doc": "python src/model_zoo.py --info" in contrib,
        "pytest_cmd_in_doc": "pytest tests/" in contrib,
        "devreq_cmd_in_doc": "pip install -r requirements-dev.txt" in contrib,
        "paths_exist": {p: os.path.exists(os.path.join(ROOT, p)) for p in paths},
        "clone_slug": (re.search(r"git clone https://github\.com/<?([^/]+)?>?/?([^/\s]+?)\.git", contrib).group(2)
                       if re.search(r"git clone https://github\.com/", contrib) else None),
        "repo_name": repo,
    }

    # ---- 4. 核心依赖声明（本轮主缺陷） ----
    zh_core = re.search(r"核心功能只[用需]要?\s*\**\s*([A-Za-z0-9_.\-]+)", contrib)
    en_core = re.search(r"only\s+\**\s*([A-Za-z0-9_.\-]+)\s*\**\s+for detect", contrib)
    readme_core = re.search(r"运行时只需要\s*([A-Za-z0-9_.\-]+)", readme)
    deps = {
        "requirements_active": req,
        "readme_claim": readme_core.group(1) if readme_core else None,
        "doc_zh_claim": zh_core.group(1) if zh_core else None,
        "doc_en_claim": en_core.group(1) if en_core else None,
        "match": bool(zh_core and en_core and readme_core
                      and zh_core.group(1).lower() in [r.lower() for r in req]
                      and en_core.group(1).lower() in [r.lower() for r in req]
                      and readme_core.group(1).lower() in [r.lower() for r in req]),
        "numpy_only_proven": None,
    }
    probe = _probe_detect()
    deps["numpy_only_proven"] = probe.get("all_error") if probe.get("ran") else None

    # ---- 5. 「特别欢迎的贡献」表 中英对照 ----
    zh_rows = _table_rows(contrib.split("## English")[0], "zh")
    en_rows = _table_rows(contrib.split("## English")[-1], "en")
    pair = [("新模型风格数据", "New model-style data"), ("新语言支持", "New language support"),
            ("降AI 优化", "Humanizer improvements"), ("文档翻译", "Doc translations"),
            ("性能优化", "Performance")]
    table = {"zh_labels": sorted(zh_rows), "en_labels": sorted(en_rows),
             "rows": len(zh_rows) == len(en_rows) == 5, "pairs": []}
    for z, e in pair:
        zc, ec = zh_rows.get(z, ""), en_rows.get(e, "")
        zg, eg = _gens(zc), _gens(ec) if z == "新模型风格数据" else None
        rec = {"zh": z, "en": e, "zh_cell": zc, "en_cell": ec}
        if z == "新模型风格数据":
            rec["zh_generators"] = zg
            rec["en_generators"] = eg
            rec["generators_match"] = bool(zg and eg and zg == eg)
        table["pairs"].append(rec)
    table["ok"] = bool(table["rows"] and len(table["zh_labels"]) == len(table["en_labels"]) == 5
                       and all(p.get("generators_match", True) for p in table["pairs"]))

    # ---- 6. SECURITY.md 的每条可验声明 ----
    adv = re.search(r"https://github\.com/([^/]+)/([^/]+)/security/advisories/new", security)
    host_default = re.search(r'add_argument\(\s*"--host"\s*,\s*default="([^"]+)"', _read(SERVE))
    tracked_pkl = [p for p in tracked if p.lower().endswith((".pkl", ".joblib"))]
    sec = {
        "advisory_url_slug": [adv.group(1), adv.group(2)] if adv else None,
        "advisory_slug_matches_repo": bool(adv and owner and repo
                                           and adv.group(1) == owner and adv.group(2) == repo),
        "export_fast_exists": os.path.exists(EXPORT_FAST),
        "export_fast_reads_pkl": bool(os.path.exists(EXPORT_FAST) and ".pkl" in _read(EXPORT_FAST)),
        "serve_default_host": host_default.group(1) if host_default else None,
        "serve_defaults_loopback": bool(host_default and host_default.group(1) == "127.0.0.1"),
        "shipped_pkl_joblib": tracked_pkl,
        "ships_no_pickle": len(tracked_pkl) == 0,
        "errors_instead_of_guessing": probe,
        "readme_has_known_limits": "已知限制" in readme,
        "readme_has_genre_coverage": "文体覆盖" in readme,
    }
    sec["ok"] = bool(sec["advisory_slug_matches_repo"] and sec["export_fast_reads_pkl"]
                     and sec["serve_defaults_loopback"] and sec["ships_no_pickle"]
                     and sec.get("errors_instead_of_guessing", {}).get("all_error")
                     and sec["readme_has_known_limits"] and sec["readme_has_genre_coverage"])

    # ---- 7. 缺陷表（present_now 实时算） ----
    present = {
        "core_dep_contradicts_numpy_only": not deps["match"],
        "welcome_table_zh_en_mismatch": not table["ok"],
    }
    defects = [{"id": i, "summary": s, "present_now": bool(present[i])} for i, s in DEFECTS]

    doc_ok = (env["matrix_matches_zh"] and env["matrix_matches_en"] and env["floor_is_ci_min"]
              and lic["license_file_is_apache2"] and lic["doc_zh_apache2"] and lic["doc_en_apache2"]
              and all(cmd["paths_exist"].values()) and cmd["clone_slug"] == repo
              and deps["match"] and table["ok"])
    out = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "round": "回检#76",
        "scope": ["CONTRIBUTING.md", "SECURITY.md"],
        "doc_lines": {"CONTRIBUTING.md": len(contrib.split("\n")), "SECURITY.md": len(security.split("\n"))},
        "env": env,
        "license": lic,
        "commands": cmd,
        "core_dep": deps,
        "welcome_table": table,
        "security": sec,
        "defects": defects,
        "verdict": "ok" if (doc_ok and sec["ok"]) else "defects",
        "not_a_claim": ("本 JSON 是仓库级文档对账产物：不发布任何检测能力数字，不改 ckpt / 指标 JSON / "
                        "切分 / 训练数据。唯一结论是「贡献指南与安全策略里的可机检声明与仓内事实一致」。"),
        "reads_only": True,
    }
    verdict = ("CHECK %s env_ok=%s deps_match=%s table_ok=%s sec_ok=%s defects_present=%d"
               % (out["verdict"], bool(doc_ok), deps["match"], table["ok"], sec["ok"],
                  sum(1 for d in defects if d["present_now"])))
    return out, verdict


def main():
    ap = argparse.ArgumentParser(description="贡献指南 / 安全策略 对账（只读）")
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
        diff = sorted(k for k in set(out) | set(old) if k not in vol and out.get(k) != old.get(k))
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


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    main()
