# -*- coding: utf-8 -*-
"""本地 lint 守卫：CI 的 lint 步骤排在 pytest 之前，红了整轮 test job 都跑不到测试。

2026-12-21 18:00 回检#37 查实：自 2026-12-15 起每次 push 的 6/6 test job 全红，
全部停在 `ruff check src scripts --select F,E9 --line-length 120`（11 个未使用的
变量/导入），pytest 在 CI 上一次都没执行过 —— 本地 575 绿、CI 全红的假象持续一周。
这条守卫把 CI 的同一条命令搬到本地，破坏面与 CI 一致时本地先红。
"""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _ruff_cmd():
    exe = shutil.which("ruff")
    if exe:
        return [exe]
    try:
        import ruff  # noqa: F401
    except ImportError:
        return None
    return [sys.executable, "-m", "ruff"]


def test_ci_lint_command_is_clean():
    cmd = _ruff_cmd()
    if not cmd:
        pytest.skip("ruff not installed")
    r = subprocess.run(
        cmd + ["check", "src", "scripts", "--select", "F,E9", "--line-length", "120"],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
        encoding="utf-8", errors="replace",
    )
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
