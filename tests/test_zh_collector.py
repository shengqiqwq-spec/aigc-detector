# -*- coding: utf-8 -*-
"""中文真人补采守卫 (2026-12-13)

锁死三件容易悄悄坏掉的事:
  1. GENRE_NODES 里一个节点只能属于一个文体, 且文体名必须是 §3.1 的顶层 5 类
     —— 同一节点同时进两个文体, 会让"配平"变成重复计数, 也会让中文的
     "文体猜 AI" 门禁失真。
  2. strip_md 必须真的清掉围栏代码块/图片/URL: 否则检测器/路由器学的是 markdown
     格式噪声, 而不是文体(§1.8 的清理口径)。
  3. _write_row 必须拒绝短文本与重复文本, 并且 norm() 对空白差异稳定
     —— 跨次采集续跑的取舍一致性靠它。
"""
import importlib.util
import os

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")

TOP5 = {"formal", "colloquial", "instructional", "academic", "descriptive"}


def _load_mod(name):
    p = os.path.join(SCRIPTS, name + ".py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None, f"无法加载 {p}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


col = _load_mod("collect_human_genres_zh")


def test_genre_nodes_no_duplicate_and_valid_genres():
    seen = {}
    for genre, nodes in col.GENRE_NODES.items():
        assert genre in TOP5, f"未知顶层文体 {genre}"
        assert nodes, f"{genre} 没有候选节点"
        for n in nodes:
            assert n not in seen, f"节点 {n} 同时被映射到 {seen[n]} 和 {genre}"
            seen[n] = genre
    assert col.NODE2GENRE == seen


def test_strip_md_removes_formatting_noise():
    raw = ("看这个 ![img](http://x/a.png)\n```\ncode_block_should_go\n```\n"
           "参考 [文档](https://example.com/doc) 和 https://bare.url/x 然后再说两句正文。")
    out = col.strip_md(raw)
    for bad in ("```", "code_block_should_go", "http://x/a.png", "https://example.com", "bare.url", "![img]"):
        assert bad not in out, f"清洗后仍残留 {bad!r}: {out!r}"
    assert "参考 文档" in out or "参考" in out
    assert "然后再说两句正文" in out


def test_write_row_rejects_short_and_duplicate(tmp_path):
    fp = tmp_path / "raw_test.jsonl"
    seen = set()
    good = {"content": "这是一段足够长的中文正文，" * 12, "id": 1}
    short = {"content": "太短了", "id": 2}
    with open(fp, "a", encoding="utf-8") as f:
        assert col._write_row(f, seen, good, "qna", "colloquial") == 1
        assert col._write_row(f, seen, good, "qna", "colloquial") == 0, "重复文本必须被拒"
        assert col._write_row(f, seen, short, "qna", "colloquial") == 0, "短文本必须被拒"
        # 同一文本加空白差异, 仍应视为重复
        dup_ws = {"content": "这是一段足够长的中文正文，  " * 6 + "这是一段足够长的中文正文，" * 6}
        assert col._write_row(f, seen, dup_ws, "qna", "colloquial") == 0, "空白差异必须归一后去重"
    rows = [l for l in open(fp, encoding="utf-8") if l.strip()]
    assert len(rows) == 1
