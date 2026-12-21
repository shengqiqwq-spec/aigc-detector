# -*- coding: utf-8 -*-
"""P4-S3 文档命令实测（2026-12-22 回检#39）

skill 里那条：「Write the newcomer walkthrough into the repo, and execute every
command in it once ... an untested command in a guide is the same lie as an
untested metric.」

回检#38 只对了文档里的**数字**（F1/体积/用例数）。本轮对的是**命令**：
把 README / README_EN / 新手跑起来 / 使用指南 / 怎么用好 里的每个
`python src/xxx.py ...` 抽出来，逐条核：

  1. 文档提到的每个文件（src/*.py、scripts/*.py、*.bat、ckpt/*）在盘上真的在
     —— 查出 `docs/使用指南.md` 还在教人跑 v0.5.0 前已删除的
     `humanize_llm.py` / `humanize_auto.py` / `start_llama_server.bat`。
  2. 文档里的 `--flag` 必须是入口真的认识的 flag。
  3. 每个入口 `--help` 必须 exit 0、打印用法、且**不能**把 `--help` 当文本去检测
     —— 查出 model_zoo / humanize2 / evasion_engine / humanize_pro 四个入口
     全都静默把 `--help` 当待检测文本（model_zoo 还输出了一段像模像样的 JSON）。
  4. 文档里可安全重放的命令在**纯 numpy 环境**（无 sklearn / 无 gradio）里真跑一遍：
     detect zh/en、--info、--tier tier0、--genre、--benchmark、humanize2、
     evasion_engine，以及 serve.py 起服务后 /health /info /detect(/detect+use_genre)。

只读：除自己的 JSON 外不改任何东西（HTTP 检查会起一个临时 serve，跑完就关）。

用法：
    D:/ai_train/venv/Scripts/python.exe scripts/p4_walkthrough_verify.py
输出：
    docs/p4_walkthrough_verify.json
"""
import datetime
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p4_walkthrough_verify.json")
RUN_DATE = "2026-12-22"
DOCS = ["README.md", "README_EN.md", "docs/新手跑起来.md", "docs/使用指南.md",
        "docs/怎么用好.md"]

# 纯 numpy 解释器：文档承诺「都只需要 numpy」。本机这条路已经建好（回检#38 之前）。
NUMPY_ONLY_PY = os.environ.get("WALK_PY", r"D:/ai_train/fresh_user_venv/Scripts/python.exe")

ENTRY_POINTS = ["src/model_zoo.py", "src/humanize2.py", "src/evasion_engine.py",
                "src/humanize_pro.py", "src/serve.py", "scripts/export_fast.py"]

# 每个入口真正实现的 flag（改入口时必须同步这里；守卫测试会核 usage 文本）
SUPPORTED_FLAGS = {
    "src/model_zoo.py": {"--tier", "--genre", "--benchmark", "--info", "--help", "-h"},
    "src/humanize2.py": {"--help", "-h", "--batch"},
    "src/evasion_engine.py": {"--help", "-h"},
    "src/humanize_pro.py": {"--help", "-h", "--target", "--batch"},
    "src/serve.py": {"--help", "-h", "--port", "--host"},
    "scripts/export_fast.py": {"--help", "-h", "--dual", "--nb"},
    # app_gradio.py 是 Gradio 界面（requirements-ui），没有 CLI flag
    "src/app_gradio.py": set(),
}

PATH_RE = re.compile(
    r"(?:src|scripts|ckpt|tests|docs)/[A-Za-z0-9_./-]+\.(?:py|md|json|npz|jsonl|pt|html|txt)"
    r"|[A-Za-z0-9_\u4e00-\u9fff]+\.bat")
FENCE_RE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.S)
CMD_RE = re.compile(r"^\s*python\s+((?:src|scripts)/[A-Za-z0-9_]+\.py)\b(.*)$")
FLAG_RE = re.compile(r"(?<!\S)(--[A-Za-z][A-Za-z0-9-]*|-[a-z])(?!\S)")


def read(rel):
    return open(os.path.join(ROOT, rel), encoding="utf-8").read()


def _env(py_path=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run(argv, timeout=600, py_path=None):
    py = py_path or NUMPY_ONLY_PY
    t0 = time.perf_counter()
    try:
        r = subprocess.run([py] + argv, cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout,
                           env=_env(py))
        return {"rc": r.returncode, "stdout": r.stdout, "stderr": r.stderr,
                "sec": round(time.perf_counter() - t0, 2), "timeout": False}
    except subprocess.TimeoutExpired:
        return {"rc": None, "stdout": "", "stderr": f"timeout {timeout}s",
                "sec": round(time.perf_counter() - t0, 2), "timeout": True}


def interpreter_facts(py):
    if not os.path.exists(py):
        return {"path": py, "exists": False}
    code = ("import json,sys\n"
            "import numpy\n"
            "d={'python':sys.version.split()[0],'numpy':numpy.__version__}\n"
            "for m in ('sklearn','gradio','torch'):\n"
            "    try:\n"
            "        __import__(m); d['has_'+m]=True\n"
            "    except Exception:\n"
            "        d['has_'+m]=False\n"
            "print(json.dumps(d))")
    r = subprocess.run([py, "-c", code], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    try:
        d = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:                                   # noqa: BLE001
        return {"path": py, "exists": True, "error": repr(e)}
    d["path"] = py
    d["exists"] = True
    return d


def part_paths():
    missing, seen = [], 0
    for d in DOCS:
        t = read(d)
        refs = sorted(set(PATH_RE.findall(t)))
        seen += len(refs)
        for r in refs:
            if r.endswith(".jsonl"):          # 数据文件按约定不入库
                continue
            if not os.path.exists(os.path.join(ROOT, r)):
                missing.append({"doc": d, "ref": r})
    # 同一缺失文件在多个文档出现时记全；按 ref 归并方便阅读
    by_ref = {}
    for m in missing:
        by_ref.setdefault(m["ref"], []).append(m["doc"])
    return {"n_refs": seen, "missing": by_ref, "ok": not by_ref}


def part_flag_audit():
    """文档里用到的 python src/xxx.py --flag 必须在 SUPPORTED_FLAGS 里。"""
    used, unknown = {}, []
    for d in DOCS:
        for block in FENCE_RE.findall(read(d)):
            for line in block.splitlines():
                if line.lstrip().startswith("#"):
                    continue
                m = CMD_RE.match(line)
                if not m:
                    continue
                script, rest = m.group(1), m.group(2)
                used.setdefault(script, set())
                for f in FLAG_RE.findall(rest):
                    if f in ("--tier", "--target", "--port", "--host"):
                        # 带值的 flag 也算；值里不会有 --
                        pass
                    used[script].add(f)
                    if f not in SUPPORTED_FLAGS.get(script, set()):
                        unknown.append({"doc": d, "script": script, "flag": f})
    used = {k: sorted(v) for k, v in sorted(used.items())}
    # 列在文档里但不在 ENTRY_POINTS 的脚本也要报（说明文档教了一个不存在的入口）
    ghost = sorted(set(used) - set(SUPPORTED_FLAGS))
    return {"used_flags": used, "unknown": unknown, "ghost_scripts": ghost,
            "ok": not unknown and not ghost}


def part_help_contract():
    out = []
    for ep in ENTRY_POINTS:
        r = run([ep, "--help"], timeout=120)
        so = r["stdout"] or ""
        looks_like_usage = ("用法" in so or "usage" in so.lower())
        leaked_detection = ("ai_probability" in so) or ("原文:" in so)
        out.append({"script": ep, "rc": r["rc"], "usage": looks_like_usage,
                    "leaked_detection": leaked_detection,
                    "first_line": so.strip().splitlines()[0][:80] if so.strip() else "",
                    "ok": r["rc"] == 0 and looks_like_usage and not leaked_detection})
    return {"entries": out, "ok": all(e["ok"] for e in out)}


def _json_of(so):
    try:
        return json.loads(so)
    except Exception:                                        # noqa: BLE001
        return None


def part_commands():
    zh = ("人工智能技术正在深刻改变各行各业的发展格局。在医疗领域，AI 辅助诊断能够提高效率；"
          "在教育领域，个性化学习系统可以因材施教。")
    en = ("Artificial intelligence has fundamentally transformed modern society. "
          "In healthcare, diagnostic systems improve efficiency; in education, "
          "personalized learning adapts to each student.")
    cmds = []

    def add(label, argv, check, timeout=600):
        r = run(argv, timeout=timeout)
        try:
            ok, detail = check(r)
        except Exception as e:                               # noqa: BLE001
            ok, detail = False, f"check raised {e!r}"
        cmds.append({"label": label, "argv": argv, "rc": r["rc"], "sec": r["sec"],
                     "ok": bool(ok), "detail": detail})

    def want_json(lang):
        def _c(r):
            j = _json_of(r["stdout"])
            ok = (r["rc"] == 0 and isinstance(j, dict) and j.get("language") == lang
                  and 0.0 <= float(j.get("ai_probability", -1)) <= 1.0)
            return ok, ({"language": j.get("language"), "tier": j.get("tier"),
                         "ai_probability": j.get("ai_probability")} if j else "not json")
        return _c

    add("README 快速开始: model_zoo 中文", ["src/model_zoo.py", zh], want_json("zh"))
    add("README 快速开始: model_zoo 英文", ["src/model_zoo.py", en], want_json("en"))
    add("README 快速开始: model_zoo --info", ["src/model_zoo.py", "--info"],
        lambda r: (r["rc"] == 0 and all(k in (_json_of(r["stdout"]) or {})
                                        for k in ("cores", "mem_gb", "recommended")),
                   "profile keys"))
    add("使用指南: 指定档位 --tier tier0", ["src/model_zoo.py", zh, "--tier", "tier0"],
        lambda r: (r["rc"] == 0 and (_json_of(r["stdout"]) or {}).get("tier") == "tier0",
                   "tier==tier0"))
    add("README: --genre 路由", ["src/model_zoo.py", "--genre",
                                "1. Preheat the oven. 2. Mix the flour. 3. Bake for 20 minutes."],
        lambda r: (r["rc"] == 0 and (_json_of(r["stdout"]) or {}).get("genre") == "instructional"
                   and (_json_of(r["stdout"]) or {}).get("router_decision") == "genre_used",
                   "genre=instructional"))
    add("使用指南: --benchmark", ["src/model_zoo.py", "--benchmark"],
        lambda r: (r["rc"] == 0 and "tier1" in r["stdout"] and "en" in r["stdout"]
                   and "0.00ms" not in r["stdout"].replace(" ", ""), "tier1+en rows"))
    add("使用指南: humanize2 规则改写", ["src/humanize2.py",
                                   "首先，人工智能的发展是一个重要话题。其次，从多个角度看都有意义。"],
        lambda r: (r["rc"] == 0 and "首先" in r["stdout"] and r["stdout"].strip() != "",
                   "改写输出非空"))
    add("使用指南: evasion_engine 程序化引擎", ["src/evasion_engine.py",
                                        "首先，人工智能的发展是一个重要话题。其次，从多个角度看都有意义。"],
        lambda r: (r["rc"] == 0 and "原文:" in r["stdout"] and "改写:" in r["stdout"],
                   "原文/改写/报告"))
    add("README: 未知参数必须报错而不是当文本", ["src/model_zoo.py", "--definitely-not-a-flag"],
        lambda r: (r["rc"] == 2 and "未知参数" in (r["stderr"] or ""), "rc=2"))
    return {"commands": cmds, "ok": all(c["ok"] for c in cmds)}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _post(url, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def part_http():
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([NUMPY_ONLY_PY, "src/serve.py", "--port", str(port),
                             "--host", "127.0.0.1"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=_env())
    res = {"port": port, "ok": False}
    try:
        health = None
        for _ in range(120):
            if proc.poll() is not None:
                break
            try:
                health = _get(base + "/health")
                break
            except Exception:                                # noqa: BLE001
                time.sleep(0.5)
        res["health"] = health
        if health is None:
            res["error"] = "server not healthy"
            res["server_log"] = (proc.stdout.read() if proc.stdout else "")[-500:]
            return res
        info = _get(base + "/info")
        zh = _post(base + "/detect", {"text": "人工智能技术正在深刻改变各行各业的发展格局。"
                                              "在医疗领域，AI 辅助诊断能够提高效率。"})
        en = _post(base + "/detect", {"text": "Artificial intelligence has fundamentally "
                                              "transformed modern society and continues to "
                                              "reshape how we work and learn."})
        gen = _post(base + "/detect", {"text": "1. Preheat the oven. 2. Mix the flour. "
                                               "3. Bake for 20 minutes.", "use_genre": True})
        res["info_keys"] = sorted(info.keys())[:12]
        res["detect_zh"] = {"language": zh.get("language"),
                            "ai_probability": zh.get("ai_probability")}
        res["detect_en"] = {"language": en.get("language"),
                            "ai_probability": en.get("ai_probability")}
        res["detect_en_genre"] = {"genre": gen.get("genre"),
                                  "router_decision": gen.get("router_decision"),
                                  "reliable": gen.get("reliable")}
        res["ok"] = (health.get("status") == "ok"
                     and zh.get("language") == "zh"
                     and en.get("language") == "en"
                     and gen.get("genre") == "instructional"
                     and gen.get("router_decision") == "genre_used")
    except urllib.error.HTTPError as e:
        res["error"] = f"HTTP {e.code}: {e.read()[:200]!r}"
    except Exception as e:                                   # noqa: BLE001
        res["error"] = repr(e)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:                                    # noqa: BLE001
            proc.kill()
    return res


def main():
    interp = interpreter_facts(NUMPY_ONLY_PY)
    refs = part_paths()
    flags = part_flag_audit()
    helps = part_help_contract()
    cmds = part_commands()
    http = part_http()
    ok = (interp.get("exists") and interp.get("has_sklearn") is False
          and refs["ok"] and flags["ok"] and helps["ok"] and cmds["ok"] and http["ok"])
    out = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "run_date": RUN_DATE,
        "interpreter": interp,
        "docs": DOCS,
        "path_refs": refs,
        "flag_audit": flags,
        "help_contract": helps,
        "commands": cmds,
        "http": http,
        "ok": bool(ok),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({"ok": out["ok"], "path_missing": refs["missing"],
                      "help_bad": [e["script"] for e in helps["entries"] if not e["ok"]],
                      "cmd_bad": [c["label"] for c in cmds["commands"] if not c["ok"]],
                      "http_ok": http["ok"],
                      "interpreter": {k: interp.get(k) for k in
                                      ("path", "numpy", "has_sklearn", "has_gradio")}},
                     ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
