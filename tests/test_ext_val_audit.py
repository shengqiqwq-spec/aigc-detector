# -*- coding: utf-8 -*-
"""README「外部验证」表是 2026-11-20 旧权重读数、7 行里只有 1 行可复测（回检#69，§1.59）

回检#68 留下一个审计项：`docs/MODEL_CARD.md` 把外部验证拍平成「跨生成器样本（召回 100%）」，
盘上找不到任何机读产物。本轮补上 `scripts/ext_val_audit.py` → `docs/ext_val_audit.json`：

  * README 的表是**唯一数字真源**（守卫从 README 现读，文档改数不重跑审计即红）；
  * 7 行里只有中文 Qwen3-VL-30B 那 23 条原始数据还在盘上 → 用当前发布权重 tier1 重测
    **100%（23/23，均分 0.965）**，与表里的 95.7% / 均分 0.867 不一致；
  * 表（`881e903` 2026-11-20 05:11）比当前中文权重 `zh_v12_short_aug`（`6efbd9a` 23:05）早一版；
  * MODEL_CARD 的「召回 100%」被删掉（README 自己的表里最弱一行只有 95.7%，还有 99.6%）。

这不是新能力结论 —— JSON 里 `not_a_claim` 写死了。
"""
import importlib.util
import json
import os
import re

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "scripts", "ext_val_audit.py")
AUDIT = os.path.join(ROOT, "docs", "ext_val_audit.json")
README = os.path.join(ROOT, "README.md")
README_EN = os.path.join(ROOT, "README_EN.md")
CARD = os.path.join(ROOT, "docs", "MODEL_CARD.md")
DATA_DIR = os.environ.get("AIGC_DATA_DIR", "D:/ai_train/data")
VL_FILE = os.path.join(DATA_DIR, "ai_zh_vl30b.jsonl")


def _script():
    spec = importlib.util.spec_from_file_location("ext_val_audit", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(path):
    return open(path, encoding="utf-8").read()


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(AUDIT):
        pytest.skip("ext_val_audit.json 未生成（scripts/ext_val_audit.py）")
    return json.load(open(AUDIT, encoding="utf-8"))


class TestAuditShape:
    def test_header(self, rep):
        assert "回检#69" in rep["audited_at"]
        assert rep["reads_only"] is True
        assert "不发布任何新能力数字" in rep["not_a_claim"]

    def test_seven_rows_and_counts_self_consistent(self, rep):
        rows = rep["rows"]
        assert len(rows) == 7
        s = rep["summary"]
        assert s["n_rows_doc"] == 7
        assert s["n_on_disk"] == sum(1 for r in rows if r["on_disk"])
        assert s["n_reproduced"] == sum(1 for r in rows if r["reproduces"] is True)
        assert s["n_mismatched"] == sum(1 for r in rows if r["reproduces"] is False)
        assert s["mismatched"] == [r["label"] for r in rows if r["reproduces"] is False]
        # 本轮实测：盘上只剩下 1 行数据，且这 1 行不一致
        assert (s["n_on_disk"], s["n_mismatched"]) == (1, 1)

    def test_doc_numbers_are_read_from_readme_not_copied(self, rep):
        """README 表改了数字而审计没重跑 → 这条红（防止两边各自漂）。"""
        mod = _script()
        live = mod.parse_readme_table(README)
        assert len(live) == len(rep["rows"])
        for doc_row, row in zip(live, rep["rows"]):
            assert row["label"] == doc_row["label"]
            assert row["doc"]["n"] == doc_row["n"]
            assert row["doc"]["pct"] == doc_row["pct"]
            assert row["doc"]["mean"] == doc_row["mean"]

    def test_en_readme_parity(self, rep):
        for r in rep["rows"]:
            assert r["en_doc_present"], "README_EN 缺行: %s" % r["label"]
            assert r["en_doc_same_numbers"], "README_EN 数字与中文档不一致: %s" % r["label"]

    def test_only_zh_vl30b_row_was_measurable_and_it_mismatches(self, rep):
        rows = {r["label"]: r for r in rep["rows"]}
        r = rows["中文 Qwen3-VL-30B（跨模型）"]
        assert r["on_disk"] is True and r["tier"] == "tier1"
        assert r["data_file"] == "ai_zh_vl30b.jsonl"
        assert (r["doc"]["n"], r["doc"]["pct"], r["doc"]["mean"]) == (23, 95.7, 0.867)
        m = r["measured"]
        assert (m["n"], m["n_flagged"], m["recall_pct"]) == (23, 23, 100.0)
        assert abs(m["mean"] - 0.965) <= 0.002
        assert r["reproduces"] is False
        # 其余 6 行全部不可复测
        for label, row in rows.items():
            if label != "中文 Qwen3-VL-30B（跨模型）":
                assert row["on_disk"] is False and row["measured"] is None

    def test_provenance_says_table_predates_shipped_weights(self, rep):
        p = rep["provenance"]
        assert p["table_predates_shipped_weights"] is True
        assert p["readme_table_commit"].startswith("881e903")
        assert p["shipped_zh_report_commit"].startswith("6efbd9a")
        assert p["shipped_zh_model"] == "zh_v12_short_aug"
        assert p["readme_table_date"] < p["shipped_zh_report_date"]
        assert "版本口径" in p["rule"]

    def test_model_card_flattening_recorded(self, rep):
        f = rep["model_card_flattening"]
        assert f["old_text"] == "跨生成器样本（召回 100%）"
        assert "95.7" in f["problem"]


class TestDocsCarryTheCaveat:
    def test_readme_caveat_sits_under_the_table(self):
        lines = _text(README).split("\n")
        idx = [i for i, l in enumerate(lines) if "95.7% 判高" in l]
        assert idx, "README 的外部验证表行不见了"
        window = "\n".join(lines[idx[0]:idx[0] + 14])
        assert "ext_val_audit.json" in window
        assert "881e903" in window and "zh_v12_short_aug" in window
        assert "100%（23/23" in window

    def test_readme_en_caveat_sits_under_the_table(self):
        lines = _text(README_EN).split("\n")
        idx = [i for i, l in enumerate(lines) if "95.7% flagged" in l]
        assert idx, "README_EN 的外部验证表行不见了"
        window = "\n".join(lines[idx[0]:idx[0] + 16])
        assert "ext_val_audit.json" in window
        assert "881e903" in window and "zh_v12_short_aug" in window
        assert "100% (23/23" in window

    def test_model_card_no_longer_flattens(self):
        text = _text(CARD)
        assert "跨生成器样本（召回 100%）" not in text
        assert "不是单一召回" in text
        assert "ext_val_audit.json" in text
        assert "95.7%" in text


class TestAuditScriptContract:
    def test_script_does_not_hardcode_measured_numbers(self):
        src = _text(SRC)
        for lit in ("0.965", "23/23", "95.7", "0.867"):
            assert lit not in src, "审计脚本不许把实测/文档数字抄成字面量: %s" % lit
        # 只读契约：唯一写操作 = 自己的 JSON
        assert len(re.findall(r'open\([^)]*"w"', src)) == 1

    def test_script_reads_numbers_from_docs(self):
        src = _text(SRC)
        assert "parse_readme_table" in src
        assert "model_zoo.detect" in src
        assert "MEAN_RE" in src


@pytest.mark.skipif(not os.path.exists(VL_FILE), reason="盘上没有 ai_zh_vl30b.jsonl（CI 无数据）")
class TestLiveRecompute:
    def test_shipped_tier1_matches_audit_json(self, rep):
        import sys
        sys.path.insert(0, ROOT)
        from src import model_zoo
        rows = [json.loads(x) for x in open(VL_FILE, encoding="utf-8") if x.strip()]
        probs = [model_zoo.detect(r["text"], tier="tier1")["ai_probability"] for r in rows]
        flagged = sum(1 for p in probs if p >= 0.5)
        rec = next(r for r in rep["rows"] if r["label"] == "中文 Qwen3-VL-30B（跨模型）")
        assert len(rows) == rec["measured"]["n"] == 23
        assert flagged == rec["measured"]["n_flagged"] == 23
        assert abs(sum(probs) / len(probs) - rec["measured"]["mean"]) <= 0.002
