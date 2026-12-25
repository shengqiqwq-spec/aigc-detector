# -*- coding: utf-8 -*-
"""§9 回检记录表的结构守卫（2026-12-25 回检#53 加）。

背景：回检#52 那一行被写成 `|| 2026-12-25 12:00 | ...` —— 多了一个前导竖线，
6 列表格变成 7 列，任何 markdown 渲染器都会把这行排乱（甚至当成新的表头）。
这类损坏是手写编辑引入的，609 条 pytest 全绿也不会报，只能靠对文档本身断言。
"""
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PLAN = os.path.join(ROOT, "docs", "DEV_PLAN_GENRE_ROUTER.md")

# 6 列 → 7 个未转义竖线（首尾各 1 + 列间 5）
EXPECTED_PIPES = 7
TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")


def _rows():
    text = open(PLAN, encoding="utf-8").read()
    assert "## §9 回检记录表" in text, "§9 回检记录表 不见了（活文档不得删除/改名）"
    tail = text.split("## §9 回检记录表", 1)[1]
    rows = [ln.rstrip("\r") for ln in tail.split("\n") if ln.strip().startswith("|")]
    assert len(rows) > 10, f"§9 表行数异常少：{len(rows)}"
    return rows


def _pipes(row):
    """未转义的竖线数 —— 单元格里的 `\\|` 不算分隔符。"""
    return re.sub(r"\\\|", "", row).count("|")


def test_every_row_has_exactly_six_cells():
    bad = [(r[:60], _pipes(r)) for r in _rows() if _pipes(r) != EXPECTED_PIPES]
    assert not bad, f"§9 有行不是 6 列（竖线数 != {EXPECTED_PIPES}）：{bad}"


def test_no_double_leading_pipe():
    bad = [r[:40] for r in _rows() if r.lstrip().startswith("||")]
    assert not bad, f"§9 有行多了前导竖线（回检#52 同款损坏）：{bad}"


def test_header_and_time_column_intact():
    rows = _rows()
    assert rows[0].startswith("| 时间 | 触发 | 各阶段状态 |"), rows[0][:60]
    assert set(rows[1].replace("|", "").replace("-", "").strip()) == set(), rows[1]
    stamps = [r.split("|")[1].strip() for r in rows[2:]]
    bad = [s for s in stamps if not TIME_RE.match(s)]
    assert not bad, f"§9 时间列不是 `YYYY-MM-DD HH:MM`：{bad[:5]}"
    assert len(stamps) == len(set(stamps)), "§9 出现重复时间戳"
