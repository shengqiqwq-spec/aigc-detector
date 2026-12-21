# -*- coding: utf-8 -*-
"""P4-S3 文档命令实测守卫（回检#39）

锁住两件事：
1. docs/p4_walkthrough_verify.json 的结论（路径引用都在、flag 都对、--help 契约、
   纯 numpy 环境实跑、HTTP 端到端）不能被后来的改动悄悄推翻；
2. 入口本身的行为：`--help` 必须 exit 0 + 打印用法 + 不输出检测结果，
   未知 `--flag` 必须报错（rc 2）而不是被当成待检测文本。
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "p4_walkthrough_verify.json")
SCRIPT = os.path.join(ROOT, "scripts", "p4_walkthrough_verify.py")


@pytest.fixture(scope="module")
def report():
    return json.load(open(OUT, encoding="utf-8"))


def _run(*args, timeout=120):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run([sys.executable, os.path.join(ROOT, args[0]), *args[1:]],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, env=env)


class TestReport:
    def test_report_ok(self, report):
        assert report["ok"] is True
        assert report["run_date"] == "2026-12-22"

    def test_all_doc_path_refs_exist(self, report):
        assert report["path_refs"]["missing"] == {}
        assert report["path_refs"]["n_refs"] >= 30

    def test_flag_audit_clean(self, report):
        fa = report["flag_audit"]
        assert fa["unknown"] == []
        assert fa["ghost_scripts"] == []
        assert "--genre" in fa["used_flags"]["src/model_zoo.py"]
        assert "--tier" in fa["used_flags"]["src/model_zoo.py"]

    def test_help_contract_all_six(self, report):
        entries = report["help_contract"]["entries"]
        assert len(entries) == 6
        for e in entries:
            assert e["ok"], e
            assert e["leaked_detection"] is False

    def test_documented_commands_ran(self, report):
        cmds = report["commands"]["commands"]
        labels = " | ".join(c["label"] for c in cmds)
        for needle in ("model_zoo 中文", "model_zoo 英文", "--info", "--tier tier0",
                       "--genre", "--benchmark", "humanize2", "evasion_engine", "未知参数"):
            assert needle in labels, needle
        for c in cmds:
            assert c["ok"], c

    def test_http_end_to_end_numpy_only(self, report):
        h = report["http"]
        assert h["ok"] is True
        assert h["health"]["status"] == "ok"
        assert h["detect_zh"]["language"] == "zh"
        assert h["detect_en"]["language"] == "en"
        assert h["detect_en_genre"]["genre"] == "instructional"
        assert h["detect_en_genre"]["router_decision"] == "genre_used"

    def test_numpy_only_interpreter_really_lacks_sklearn(self, report):
        it = report["interpreter"]
        assert it["exists"] is True
        assert it["has_sklearn"] is False
        assert it["has_gradio"] is False
        assert it["numpy"]


class TestGuideFixed:
    def test_guide_no_dead_commands(self):
        t = open(os.path.join(ROOT, "docs", "使用指南.md"), encoding="utf-8").read()
        assert "python src/humanize_llm.py" not in t
        assert "python src/humanize_auto.py" not in t
        assert "start_llama_server" not in t

    def test_guide_points_at_shipped_rewriter(self):
        t = open(os.path.join(ROOT, "docs", "使用指南.md"), encoding="utf-8").read()
        assert "python src/humanize_pro.py" in t


class TestHelpLive:
    def test_model_zoo_help(self):
        r = _run("src/model_zoo.py", "--help")
        assert r.returncode == 0, r.stderr[-300:]
        assert "用法" in r.stdout
        assert "ai_probability" not in r.stdout

    def test_model_zoo_short_help(self):
        r = _run("src/model_zoo.py", "-h")
        assert r.returncode == 0
        assert "用法" in r.stdout

    def test_model_zoo_unknown_flag_is_rejected(self):
        r = _run("src/model_zoo.py", "--not-a-real-flag")
        assert r.returncode == 2
        assert "未知参数" in (r.stderr or "")
        assert "ai_probability" not in (r.stdout or "")

    def test_humanize2_help(self):
        r = _run("src/humanize2.py", "--help")
        assert r.returncode == 0
        assert "用法" in r.stdout

    def test_evasion_engine_help(self):
        r = _run("src/evasion_engine.py", "--help")
        assert r.returncode == 0
        assert "用法" in r.stdout
        assert "原文:" not in r.stdout

    def test_humanize_pro_help_without_backend(self):
        r = _run("src/humanize_pro.py", "--help")
        assert r.returncode == 0
        assert "用法" in r.stdout
        assert "没有可用的 LLM 后端" not in r.stdout


class TestScriptReadOnly:
    def test_only_writes_its_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert src.count('open(OUT, "w"') == 1
        assert src.count('open(') >= 1
        for bad in ("np.save", "joblib.dump", "pickle.dump", "torch.save"):
            assert bad not in src
