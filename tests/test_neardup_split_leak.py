# -*- coding: utf-8 -*-
"""跨切分**近重复**泄漏守卫（2026-12-26 回检#54 加）。

`tests/test_split_integrity.py` 只挡**逐字**重复（归一化后全文相等）。
回检#54 查实：中文 `genre_v9_zh` 里 `ai_zh_blindspots.jsonl` 与
`ai_zh_blindspots_clean.jsonl` 是同一批生成文本的 raw / clean 两份，
长度差几个字 → 全文不相等，但前 160 字相同、整段相似度 0.97~0.999；
两份的 gkey 又带不同文件名 → 不同组 → 被分到 train 与 val/test 两侧。
结果：11 组近重复跨切分，7 条 test / 7 条 val 各有 ≥0.97 的双胞胎在 train。
（§1.46 有实测；口径：前 160 字归一化相同 → 算候选，再用 SequenceMatcher
算全文相似度，≥0.95 记一条泄漏。）

判据只许降不许升：
- 英文 `genre_v8` 是已发布的在跑路径 → 必须 0 条；
- 中文 `genre_v9_zh` 切分已冻结（等主人拍板 A/B/C）→ 锁在已记录的 11 组，
  重建中文切分时应该降到 0 并同步把这里的常数改小。
"""
import json
import os
import re
from collections import defaultdict
from difflib import SequenceMatcher

import pytest

DATASETS = {
    "en_v8": (os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8"), 0, 0.95),
    # zh 已记录的近重复级数（§1.46）：11 组跨切分；en 为 0
    "zh_v9": (os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh"), 11, 0.95),
}
SPLITS = ("train", "val", "test")


def _norm(t):
    return re.sub(r"\s+", " ", str(t).strip())


def _load_split(root, name):
    p = os.path.join(root, name + ".jsonl")
    if not os.path.exists(p):
        pytest.skip(f"本地数据集不存在: {p}")
    return [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]


def _cross_split_neardups(root, thresh):
    """返回 [(similarity, splitA, splitB, top, is_ai, preview)]，只留 sim >= thresh。"""
    buckets = defaultdict(list)
    for s in SPLITS:
        for r in _load_split(root, s):
            buckets[_norm(r["text"])[:160]].append((s, r))
    out = []
    for rows in buckets.values():
        if len({s for s, _ in rows}) < 2:
            continue
        # 逐对比较（同 prefix 的组最多两三条，无所谓 O(n^2)）
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                sa, ra = rows[i]
                sb, rb = rows[j]
                if sa == sb:
                    continue
                sim = SequenceMatcher(None, ra["text"], rb["text"]).ratio()
                if sim >= thresh:
                    out.append((round(sim, 4), sa, rb.get("top") or ra.get("top"),
                                int(ra.get("is_ai", -1)), ra["text"][:40]))
    return out


@pytest.mark.parametrize("ds", sorted(DATASETS))
def test_no_new_cross_split_neardup(ds):
    root, baseline, thresh = DATASETS[ds]
    found = _cross_split_neardups(root, thresh)
    assert len(found) <= baseline, (
        f"{ds}: 跨切分近重复 {len(found)} 组 > 已记录基线 {baseline}（§1.46）。"
        f" 样例：{found[:3]}"
    )


def test_en_v8_ships_zero_neardup():
    """英文是已发布路径，这条不接受任何近重复（§1.46 实测最大跨切分相似度 0.724）。"""
    root = DATASETS["en_v8"][0]
    if not os.path.exists(os.path.join(root, "test.jsonl")):
        pytest.skip("genre_v8 不在本地")
    found = _cross_split_neardups(root, 0.95)
    assert found == [], f"genre_v8 出现跨切分近重复：{found[:3]}"
