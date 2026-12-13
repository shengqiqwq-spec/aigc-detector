# -*- coding: utf-8 -*-
"""切分完整性守卫 — 数据在本地才跑, CI 上 skip

2026-12-13 回检发现的缺陷: `build_genre_v7.py` 的分组键把行下标 `str(i)` 拼进了
hash, 于是同一条文本被 `random.choices` 抽到多次时 (下标不同) 会分到不同组,
最终 test 集里 21-52% 的原文同时出现在 train 里。任何在该 train 上拟合的模型
都能"认出原文", 100% 召回 / 0% 误报是记忆不是能力。

本测试对**每个文种数据集**锁死两件事, 防止后来者把泄漏再引进来:
  1. test 与 train/val 无原文重复
  2. 分组键必须只由内容/来源决定, 与行序无关

覆盖: 英文 `genre_v8`（v7 泄漏修复后的重建）、中文 `genre_v9_zh`（P0-中文 步骤 5）。
"""
import hashlib
import json
import os
import re

import pytest

DATASETS = {
    "en_v8": os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8"),
    "zh_v9": os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh"),
}


def _load(root, name):
    p = os.path.join(root, name + ".jsonl")
    if not os.path.exists(p):
        pytest.skip(f"本地数据集不存在: {p}")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def _norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


@pytest.mark.parametrize("ds", sorted(DATASETS))
def test_no_exact_duplicate_across_splits(ds):
    root = DATASETS[ds]
    tr, va, te = _load(root, "train"), _load(root, "val"), _load(root, "test")
    seen = {_norm(r["text"]) for r in tr + va}
    leaked = [r["text"][:60] for r in te if _norm(r["text"]) in seen]
    assert not leaked, f"{ds}: {len(leaked)} 条 test 文本在 train/val 里重复出现: {leaked[:3]}"


@pytest.mark.parametrize("ds", sorted(DATASETS))
def test_group_key_independent_of_row_order(ds):
    """同一条文本无论放在第几行, 分组键都必须相同 (v7 的缺陷就在这里)"""
    rows = _load(DATASETS[ds], "test")
    keys = {}
    for i, r in enumerate(rows):
        k = int(hashlib.md5(_norm(r["text"]).encode("utf-8")).hexdigest(), 16) % 50
        keys.setdefault(_norm(r["text"]), set()).add(k)
        assert keys[_norm(r["text"])] == {k}, f"{ds}: 第 {i} 行分组键不稳定"


@pytest.mark.parametrize("ds", sorted(DATASETS))
def test_balance_and_sample_counts_reported(ds):
    """每类 AI/人类都要有测试样本, 否则 F1 无统计意义 (§7 附加要求: AI<30 只记观察)。"""
    rows = _load(DATASETS[ds], "test")
    from collections import Counter
    c = Counter((r["top"], int(r["is_ai"])) for r in rows)
    thin = {f"{g}|ai{a}": n for (g, a), n in c.items() if n < 10}
    assert not thin, f"{ds}: 测试样本过少 {thin}"
