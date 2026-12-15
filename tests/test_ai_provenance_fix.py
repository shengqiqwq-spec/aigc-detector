# -*- coding: utf-8 -*-
"""provenance 落地守卫（scripts/fix_ai_provenance.py → docs/ai_provenance_fix.json）

2026-12-15 12:00 回检#12 落地了 §1.16 预演过的修复: 把 genre_v8 里 267 条 AI 行
gkey 的生成器位 `?` 换成源文件 `src` 的真名（qwen2.5-1.5b 238 / qwen15 29）。

守四件事:
1. 修复报告数字自洽（267 行、剩余 0、切分不变、0 泄漏、总数 2867）。
2. 数据在本地时: 三个切分里没有 AI 行生成器仍是占位符；切分规模与冻结值一致（train 2006/val 287/test 574）。
3. 修复脚本先备份再写，且切分一旦移动就必须中止（非零退出、不写文件）。
4. 数据在本地时备份目录存在（可一行回滚）。
"""
import collections
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIX = os.path.join(ROOT, "docs", "ai_provenance_fix.json")
SCRIPT = os.path.join(ROOT, "scripts", "fix_ai_provenance.py")
DATA = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
UNKNOWN = {"?", "", "none", "None", "unknown"}


@pytest.fixture(scope="module")
def fix():
    if not os.path.exists(FIX):
        pytest.skip("docs/ai_provenance_fix.json 未生成")
    return json.load(open(FIX, encoding="utf-8"))


def _load(split):
    p = os.path.join(DATA, split + ".jsonl")
    if not os.path.exists(p):
        pytest.skip("本地数据集不存在: %s" % p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


class TestFixReport:
    def test_counts_add_up(self, fix):
        assert fix["rows_total"] == 2867
        assert fix["fixed_rows"] == 267 and fix["remaining_unknown"] == 0
        total = sum(sum(v.values()) for v in fix["fixed_by_genre_split"].values())
        assert total == fix["fixed_rows"] == 267
        # 只有 formal / instructional 有占位符行（与 §1.15 审计一致）
        assert {k.split("|")[0] for k in fix["fixed_by_genre_split"]} == {"formal", "instructional"}

    def test_split_untouched_and_backup_recorded(self, fix):
        assert fix["split_invariant"] is True and fix["rows_moved_by_refix"] == 0
        assert fix["leak_check"] == 0
        assert fix["sha256_before"]["test"] != fix["sha256_after"]["test"], "gkey 改了, 文件 hash 必须变"
        assert "bak" in fix["backup_dir"] and "restore_cmd" in fix

    def test_script_shape(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert "shutil.copy2" in src, "必须先备份再写"
        assert "split_of(" in src and "raise SystemExit" in src, "切分移动必须中止"
        assert "--check" in src


class TestDataAfterFix:
    def test_no_placeholder_generator_in_ai_rows(self):
        for s in ("train", "val", "test"):
            for r in _load(s):
                if int(r["is_ai"]) == 1:
                    gen = r["gkey"].split("|")[-1]
                    assert gen not in UNKNOWN, "%s: %s 行生成器仍为 %r" % (s, r["top"], gen)
                    assert r["gkey"].startswith("AI|") and len(r["gkey"].split("|")) == 3

    def test_split_sizes_and_ai_counts_match_frozen(self):
        sizes = {s: len(_load(s)) for s in ("train", "val", "test")}
        assert sizes == {"train": 2006, "val": 287, "test": 574}
        c = collections.Counter((r["top"], int(r["is_ai"])) for r in _load("test"))
        assert {g: c[(g, 1)] for g in ("formal", "instructional", "descriptive", "colloquial")} == \
            {"formal": 53, "instructional": 13, "descriptive": 82, "colloquial": 16}

    def test_backup_dir_has_three_splits(self, fix):
        bd = fix["backup_dir"]
        if not os.path.isdir(bd):
            pytest.skip("备份目录不在本地: %s" % bd)
        for s in ("train", "val", "test"):
            assert os.path.getsize(os.path.join(bd, s + ".jsonl")) > 0
