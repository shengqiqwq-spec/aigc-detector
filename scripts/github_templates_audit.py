# -*- coding: utf-8 -*-
"""`.github/` 三份贡献者模板的对账（回检#77，§1.65）

**为什么查**：仓库里最后一组从没进过任何审计的受跟踪 markdown 是
`.github/` 下的三份模板 —— `PULL_REQUEST_TEMPLATE.md`、`ISSUE_TEMPLATE/bug_report.md`、
`ISSUE_TEMPLATE/feature_request.md`：

  * `scripts/p4_docs_audit.py` 只扫 README.md / README_EN.md / docs/MODEL_CARD.md；
  * `scripts/p4_walkthrough_verify.py` 只扫 5 份入门文档；
  * `scripts/history_docs_audit.py` 只扫 5 份历史叙述文档；
  * `scripts/ability_boundary_audit.py` 只管能力边界说明；
  * `scripts/contributing_security_audit.py`（回检#76）只管 CONTRIBUTING / SECURITY。

对账结果（2026-12-31 18:00 实跑）——**两条真漂移**：

  1. **PR 模板第 18 行写的依赖口径跟上一轮刚修好的 CONTRIBUTING 相反**：
     「没有引入必选的新依赖（核心功能保持零依赖）」。上一个回检#76 刚把
     CONTRIBUTING 的「核心功能只用 sklearn」改成 numpy 口径，PR 模板却还在说
     「零依赖」；`requirements.txt` 的生效依赖是 `numpy>=1.24`，CI 的 `numpy-only`
     job 专门证明「四个线性档位只要 numpy」—— 提交 PR 的人按这条打勾，等于被告知
     核心可以不要 numpy。
  2. **PR 模板检查清单缺少 CI 真正会挂的那一步**：CI 的 lint 步
     `ruff check src scripts --select F,E9 --line-length 120` 排在 `pytest` 之前，
     项目自己的记录是 11 个未使用变量/导入让 6/6 矩阵全挂在 lint、pytest 一周没跑过。
     模板只让贡献者跑 `pytest tests/ -v`，照做的人本地全绿、CI 照样红。

（推送后 CI 查出：探针的原始版本号写进 JSON 会让本机 2.4.6 / CI 2.6.0 的 `--check` 必红，
已改成只记 `rc` + `version_ok`。）

其余声明对得上（所以不放宽闸门、也不改数字）：bug 报告模板的环境清单
（Python 3.11 / 3.13 / 3.14）与 CI 矩阵一致；`numpy` 版本探针命令实跑 rc=0；
「是否安装 torch」与 tier3 CNN 是可选项一致；模板里的反引号路径引用全部存在；
PR 模板的 `pytest tests/ -v` 与 CI 的测试命令逐字相同。

修法（数字一个没改）：PR 模板依赖行改成 numpy 口径（「没有引入 numpy 之外的新必选
依赖（核心功能运行时只需要 numpy）」）+ 检查清单补一行 lint 命令（逐字取自 ci.yml）。
因为直接改 PR 模板会把「修复前」的证据抹掉，修之前先落了一份修复前快照
`docs/github_templates_audit_found.json`。

本脚本只读文档与 CI 配置（唯一写操作 = 自己的两个 JSON，`--check` 不写盘），
不改 ckpt / 指标 JSON / 切分 / 训练数据。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/github_templates_audit.py
    D:/ai_train/venv/Scripts/python.exe scripts/github_templates_audit.py --check
输出:
    docs/github_templates_audit.json
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "github_templates_audit.json")
PR = os.path.join(ROOT, ".github", "PULL_REQUEST_TEMPLATE.md")
BUG = os.path.join(ROOT, ".github", "ISSUE_TEMPLATE", "bug_report.md")
FEAT = os.path.join(ROOT, ".github", "ISSUE_TEMPLATE", "feature_request.md")
CI = os.path.join(ROOT, ".github", "workflows", "ci.yml")
REQS = os.path.join(ROOT, "requirements.txt")
README = os.path.join(ROOT, "README.md")

SCOPE = [".github/PULL_REQUEST_TEMPLATE.md",
         ".github/ISSUE_TEMPLATE/bug_report.md",
         ".github/ISSUE_TEMPLATE/feature_request.md"]

# 本轮查出的两条漂移。present_now 由实时解析模板算，不靠手写。
DEFECTS = [
    ("pr_template_dep_claims_zero_dep",
     "PR 模板的依赖检查项写「核心功能保持零依赖」，而 requirements.txt 生效依赖是 numpy"),
    ("pr_template_missing_lint_step",
     "PR 模板只让跑 pytest，缺 CI 排在 pytest 之前的 ruff lint 那一步"),
]

# 模板里允许出现但不该按路径解析的反引号片段（命令而非文件）
CMD_HINTS = ("pytest", "pip ", "python ", "git ", "ruff ", "cd ", "start ")


def _read(path):
    return open(path, encoding="utf-8", errors="replace").read()


def _ci_matrix():
    """从 ci.yml 的 test job 解析 os 与 python-version 列表。"""
    txt = _read(CI)
    oses = re.search(r"^\s*os:\s*\[([^\]]+)\]", txt, re.M)
    pys = re.search(r"^\s*python-version:\s*\[([^\]]+)\]", txt, re.M)
    split = lambda s: [x.strip().strip('"').strip("'") for x in s.split(",") if x.strip()]  # noqa: E731
    return {"os": split(oses.group(1)) if oses else [],
            "python": split(pys.group(1)) if pys else []}


def _ci_commands():
    """ci.yml 里真正会跑的 lint 与 pytest 命令（逐字，便于和模板对账）。"""
    txt = _read(CI)
    lint = re.search(r"^\s*run:\s*(ruff check[^\n]*)$", txt, re.M)
    test = re.search(r"^\s*run:\s*(pytest[^\n]*)$", txt, re.M)
    return {"lint": lint.group(1).strip() if lint else None,
            "pytest": test.group(1).strip() if test else None}


def _req_active():
    """requirements.txt 里生效（未注释）的依赖名与是否含可选 torch。"""
    active, commented = [], []
    for line in _read(REQS).split("\n"):
        s = line.strip()
        if not s or s.startswith("-"):
            continue
        name = re.split(r"[<>=!~\[;,\s]", s.lstrip("#").strip())[0].strip()
        if s.startswith("#"):
            if name:
                commented.append(name)
        elif name:
            active.append(name)
    return active, commented


def _checklist(text):
    return [re.sub(r"^[-*]\s*\[\s*\]\s*", "", ln).strip()
            for ln in text.split("\n") if re.match(r"^[-*]\s*\[[ xX]\]\s+", ln.strip())]


def _dep_line(pr):
    for ln in pr.split("\n"):
        if "依赖" in ln and re.match(r"^[-*]\s*\[", ln.strip()):
            return ln.strip()
    return None


def _backtick_paths(text):
    """反引号里像仓库文件路径的片段（命令类直接跳过）。"""
    out = []
    for tok in re.findall(r"`([^`\n]+)`", text):
        s = tok.strip()
        if any(s.startswith(h) for h in CMD_HINTS):
            continue
        if re.fullmatch(r"[\w./\-\u4e00-\u9fff]+\.(py|md|txt|yml|yaml|json|bat|sh|jsonl)", s):
            out.append(s)
    return out


def _probe_numpy():
    """实跑 bug 模板里的版本探针命令。

    注意：**只记 rc 与「输出像不像版本号」，不把版本号本身写进 JSON** ——
    本机 numpy 2.4.6、CI 3.13/3.14 是 2.6.0，写进 JSON 会让 `--check` 跨环境必红
    （回检#77 推送后 CI run `52945425548` 5/6 test job 就是这么挂的）。
    """
    cmd = 'import numpy; print(numpy.__version__)'
    try:
        r = subprocess.run([sys.executable, "-c", cmd], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=60)
    except Exception as exc:  # noqa: BLE001
        return {"ran": False, "rc": None, "version_ok": False, "reason": repr(exc)[:120]}
    out = (r.stdout or "").strip()
    return {"ran": True, "rc": r.returncode,
            "version_ok": bool(re.fullmatch(r"\d+\.\d+(?:\.\d+)?", out))}


def build():
    pr = _read(PR)
    bug = _read(BUG)
    feat = _read(FEAT)
    matrix = _ci_matrix()
    cmds = _ci_commands()
    active, commented = _req_active()
    core = active[0].lower() if active else None

    checklist = _checklist(pr)
    dep = _dep_line(pr)
    dep_text = dep or ""
    dep_flags = {
        "zero_dep_claim": bool(re.search(r"零依赖|zero[- ]dep|dependency[- ]free", dep_text, re.I)),
        "mentions_core_dep": bool(core and core in dep_text.lower()),
    }

    pytest_in = re.search(r"`(pytest[^`]*)`", pr)
    pytest_cmd = pytest_in.group(1).strip() if pytest_in else None
    lint_in = bool(cmds["lint"] and cmds["lint"] in pr)

    py_line = re.search(r"Python:\s*\(([^)]+)\)", bug)
    os_line = re.search(r"系统:\s*\(([^)]+)\)", bug)
    bug_py = [x.strip() for x in py_line.group(1).split("/")] if py_line else []
    bug_os = [x.strip() for x in os_line.group(1).split("/")] if os_line else []

    paths = {}
    for label, txt in (("PULL_REQUEST_TEMPLATE.md", pr), ("bug_report.md", bug), ("feature_request.md", feat)):
        for p in _backtick_paths(txt):
            paths["%s::%s" % (label, p)] = os.path.exists(os.path.join(ROOT, p))

    probe = _probe_numpy()
    torch_question = "torch" in bug.lower()
    torch_optional = ("torch" in commented) and ("torch" not in active)

    pr_block = {
        "n_checklist": len(checklist),
        "checklist": checklist,
        "dep_line": dep,
        "dep_flags": dep_flags,
        "pytest_cmd": pytest_cmd,
        "pytest_cmd_matches_ci": bool(pytest_cmd and cmds["pytest"] and pytest_cmd == cmds["pytest"]),
        "lint_step_present": lint_in,
        "lint_cmd_expected": cmds["lint"],
    }
    bug_block = {
        "python_list": bug_py,
        "ci_matrix_python": matrix["python"],
        "python_list_matches_ci": bool(bug_py and sorted(bug_py) == sorted(matrix["python"])),
        "os_list": bug_os,
        "ci_matrix_os": matrix["os"],
        "os_is_user_env_not_matrix": True,          # 模板问的是用户环境，不要求等于 CI 矩阵
        "numpy_probe": probe,
        "numpy_probe_ok": bool(probe.get("ran") and probe.get("rc") == 0 and probe.get("version_ok")),
        "asks_torch": torch_question,
        "torch_is_optional": torch_optional,
        "asks_torch_consistent": bool((not torch_question) or torch_optional),
    }
    feat_block = {
        "has_scene_section": "**使用场景**" in feat,
        "has_expect_section": "**期望的行为**" in feat,
        "has_title_fm": "title:" in feat and "labels:" in feat,
        "is_valid_frontmatter": feat.startswith("---") and feat.count("---") >= 2,
    }
    files_block = {p: os.path.exists(os.path.join(ROOT, p)) for p in SCOPE}

    present = {
        "pr_template_dep_claims_zero_dep": bool(dep_flags["zero_dep_claim"]
                                                or (core and not dep_flags["mentions_core_dep"])),
        "pr_template_missing_lint_step": not lint_in,
    }
    defects = [{"id": i, "summary": s, "present_now": bool(present[i])} for i, s in DEFECTS]

    ok = (all(files_block.values()) and dep_flags["mentions_core_dep"] and not dep_flags["zero_dep_claim"]
          and pr_block["pytest_cmd_matches_ci"] and pr_block["lint_step_present"]
          and bug_block["python_list_matches_ci"] and bug_block["numpy_probe_ok"]
          and bug_block["asks_torch_consistent"] and feat_block["is_valid_frontmatter"]
          and feat_block["has_scene_section"] and feat_block["has_expect_section"]
          and all(paths.values()))

    out = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "round": "回检#77",
        "scope": SCOPE,
        "file_lines": {"PULL_REQUEST_TEMPLATE.md": len(pr.split("\n")),
                       "bug_report.md": len(bug.split("\n")),
                       "feature_request.md": len(feat.split("\n"))},
        "ci_commands": cmds,
        "requirements_active": active,
        "pr_template": pr_block,
        "bug_report": bug_block,
        "feature_request": feat_block,
        "files_present": files_block,
        "path_refs": paths,
        "defects": defects,
        "verdict": "ok" if ok else "defects",
        "not_a_claim": ("本 JSON 是 .github/ 贡献者模板的对账产物：不发布任何检测能力数字，"
                        "不改 ckpt / 指标 JSON / 切分 / 训练数据。唯一结论是「模板里的可机检声明"
                        "与仓内事实（requirements.txt / ci.yml / 文件路径）一致」。"),
        "reads_only": True,
    }
    verdict = ("CHECK %s pr_dep_ok=%s pytest_match=%s lint_step=%s bug_py=%s probe=%s defects_present=%d"
               % (out["verdict"], dep_flags["mentions_core_dep"] and not dep_flags["zero_dep_claim"],
                  pr_block["pytest_cmd_matches_ci"], lint_in, bug_block["python_list_matches_ci"],
                  bug_block["numpy_probe_ok"], sum(1 for d in defects if d["present_now"])))
    return out, verdict


def main():
    ap = argparse.ArgumentParser(description=".github/ 贡献者模板对账（只读）")
    ap.add_argument("--check", action="store_true",
                    help="只校验磁盘上的 JSON 是否等于现算结果，不写文件")
    ap.add_argument("--found", action="store_true",
                    help="把本次结果写到 docs/github_templates_audit_found.json（修复前快照）")
    args = ap.parse_args()
    out, verdict = build()
    target = os.path.join(ROOT, "docs", "github_templates_audit_found.json") if args.found else OUT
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
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    main()
