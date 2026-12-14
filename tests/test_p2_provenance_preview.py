# -*- coding: utf-8 -*-
"""provenance 预演（scripts/p2_provenance_preview.py → docs/p2_provenance_preview.json）守卫

回检#10 的发现：把 gkey 的 `?` 换成真实生成器名 **不会** 改变切分。
原因：每个源文件恰好只有一个生成器（ai_en_functional.jsonl→qwen2.5-1.5b，
ai_en_func_fresh.jsonl→qwen15 …），gkey 排序在文件块内仍按 md5(norm(text))，
排序列逐行不变 → 分组不变 → 旧 test 574/574 原地不动。
所以 §1.15 写的"改 gkey 会重排分组、冻结数字全部失效"是错的，修 provenance 不必重切分。

守四件事:
1. 预演结论必须是"切分不变"（有人改了分组键/种子，这里会红）。
2. 修完 gkey 后的跨生成器召回：formal 从无效变有效（n=42, 真名 qwen2.5-1.5b），
   descriptive 复现冻结值 96%(75)。
3. AI test <30 的文体（instructional 13 / colloquial 16）仍然不算有效结论。
4. 预演脚本只读：唯一写操作是写自己的 docs/*.json。
"""
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PREV = os.path.join(ROOT, "docs", "p2_provenance_preview.json")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_provenance_preview.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(PREV), reason="p2_provenance_preview.json 未生成（需 genre_v8 数据）")


@pytest.fixture(scope="module")
def prev():
    return json.load(open(PREV, encoding="utf-8"))


class TestProvenancePreview:
    def test_fix_does_not_change_split(self, prev):
        """核心结论：修 gkey 不重排 → 冻结数字继续可比。"""
        assert prev["order_preserving"]["rows_in_identical_order"] is True
        assert prev["compat"]["old_test_retention"] == 1.0
        assert prev["compat"]["old_test_now_in_train_or_val"] == 0
        assert prev["leak_check"]["exact_dup_in_train_val"] == 0
        assert prev["deduped"] == 2867

    def test_each_source_file_has_one_generator(self, prev):
        """切分不变的原因必须成立：每个源文件单一生成器。"""
        for f, gens in prev["order_preserving"]["files_with_single_generator"].items():
            assert len(gens) == 1, "%s 有多个生成器 %s → 排序不再保持, 结论要重算" % (f, gens)

    def test_formal_cross_generator_becomes_valid(self, prev):
        cg = prev["cross_generator_after_fix"]["formal"]
        assert cg["valid"] is True
        assert cg["held_out_generator"] == "qwen2.5-1.5b"
        assert cg["n"] == 42 and cg["test_ai_n"] == 53
        assert cg["recall"] >= 0.95

    def test_descriptive_reproduces_frozen_number(self, prev):
        """预演脚本与 p2_clean_eval.py 同口径 → descriptive 必须复现 96%(75)。"""
        cg = prev["cross_generator_after_fix"]["descriptive"]
        assert cg["valid"] is True and cg["n"] == 75 and cg["held_out_generator"]
        assert cg["recall"] == pytest.approx(0.96, abs=0.011)

    def test_small_ai_genres_stay_unclaimed(self, prev):
        for g in ("instructional", "colloquial"):
            cg = prev["cross_generator_after_fix"][g]
            assert cg["enough_ai_for_claim"] is False, "%s AI test 仍 <30, 不得据此立项" % g
            assert not cg.get("valid")

    def test_frozen_metrics_unchanged(self, prev):
        """desc ckpt 在新切分(=旧切分)上的数字必须等于冻结值。"""
        nt = prev["descriptive_ckpt_on_new_test"]["new_test"]
        frozen = json.load(open(CLEAN, encoding="utf-8"))["sections"]["specialist"]["descriptive"]
        assert nt["n_ai"] == frozen["n_ai"] and nt["n_human"] == frozen["n_human"]
        assert nt["f1"] == pytest.approx(frozen["specialist"]["f1"], abs=1e-4)
        assert abs(nt["fpr"] - frozen["specialist"]["fpr"]) < 1e-3

    def test_preview_script_is_read_only(self):
        src = open(SCRIPT, encoding="utf-8").read()
        assert src.count('"w"') == 1, "预演脚本只允许一处写文件(输出 JSON): %d 处" % src.count('"w"')
        assert 'open(OUT, "w"' in src
        for bad in ("os.remove", "shutil.move", "os.rename"):
            assert bad not in src
