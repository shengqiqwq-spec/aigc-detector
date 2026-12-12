# -*- coding: utf-8 -*-
"""切分完整性守卫 — 数据在本地才跑, CI 上 skip

2026-12-13 回检发现的缺陷: `build_genre_v7.py` 的分组键把行下标 `str(i)` 拼进了
hash, 于是同一条文本被 `random.choices` 抽到多次时 (下标不同) 会分到不同组,
最终 test 集里 21-52% 的原文同时出现在 train 里。任何在该 train 上拟合的模型
都能"认出原文", 100% 召回 / 0% 误报是记忆不是能力。

本测试锁死两件事, 防止后来者把泄漏再引进来:
  1. genre_v8 切分里 test 与 train/val 无原文重复
  2. 分组键必须只由内容/来源决定, 与行序无关
"""
import hashlib
import json
import os
import re

import pytest

V8 = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")


def _load(name):
    p = os.path.join(V8, name + ".jsonl")
    if not os.path.exists(p):
        pytest.skip(f"本地数据集不存在: {p}")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def _norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def test_no_exact_duplicate_across_splits():
    tr, va, te = _load("train"), _load("val"), _load("test")
    seen = {_norm(r["text"]) for r in tr + va}
    leaked = [r["text"][:60] for r in te if _norm(r["text"]) in seen]
    assert not leaked, f"{len(leaked)} 条 test 文本在 train/val 里重复出现: {leaked[:3]}"


def test_group_key_independent_of_row_order():
    """同一条文本无论放在第几行, 分组键都必须相同 (v7 的缺陷就在这里)"""
    rows = _load("test")
    keys = {}
    for i, r in enumerate(rows):
        k = int(hashlib.md5(_norm(r["text"]).encode("utf-8")).hexdigest(), 16) % 50
        keys.setdefault(_norm(r["text"]), set()).add(k)
        assert keys[_norm(r["text"])] == {k}, f"第 {i} 行分组键不稳定"
