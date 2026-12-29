# -*- coding: utf-8 -*-
"""引用 P2 `cross_generator.recall` 的**每一处**公开文档都必须同写 `n_keep_ai` + 阈值口径（回检#68，§1.58）

回检#67 把「引用 cross_generator.recall 必须同写拟合侧 AI 条数 n_keep_ai」写进了
`p2_clean_eval.json` 的顶层 `cross_generator_fit_side_note.rule`，但**只有两处合规**：
该 JSON 自己的 `cross_generator.n_keep_ai` 与指标卡第三节那一条 bullet。同一条 recall
还在别的地方被引用，那些地方都没写拟合侧规模：

| 位置 | 引用的数 | 缺什么 |
|---|---|---|
| `CHANGELOG.md` 未发布节 | descriptive 跨生成器 96.00%（75 条）/ 82.67% | `n_keep_ai` 27 |
| `scripts/README.md` 两行 | formal 正式留出 100%(42) ×2 | `n_keep_ai` 36、in-sample 阈值口径 |
| 指标卡 选项④ 预览行 | 跨生成器 90.59% (85) | 拟合侧 28 条；**阈值口径**（换 oof 只剩 65.88%） |

规则写在 JSON 里只算落地一半 —— 读 CHANGELOG / 脚本索引的人看不到它。本文件锁死：

1. 六份对外文档里任何一行「跨生成器 + 百分比」（或 `100%(42)` 写法）必须在前后窗口内
   同时出现拟合侧披露（`n_keep_ai` / 拟合侧）与阈值口径（in-sample / 阈值口径）；
   例外只有两类，且写明理由：通用模型的外部验证集（不是 P2 的 leave-one-generator-out）
   与 colloquial 的迁移口径。
2. 冻结数字不许被顺手改：option④ 预览 descriptive 90.59%(85) / formal 100%(38) 不变，
   claim_gate 仍 `['descriptive']`。
3. 选项④ 预览的 `cross_generator` 现在自带 `n_keep_ai` / `n_keep_ai_by_gen` /
   `cthr_in_sample` / `cthr_oof` / `recall_oof` / `threshold_caveat`，账目自洽。
4. 字段是**从 keep 行算出来的**（脚本里不许有 28 / 40 字面量）。
"""
import json
import os
import re

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OPT4 = os.path.join(ROOT, "docs", "p2_option4_resplit_preview.json")
OPT4_SRC = os.path.join(ROOT, "scripts", "p2_option4_resplit_preview.py")
CARD = os.path.join(ROOT, "docs", "P2_DESCRIPTIVE_SPECIALIST.md")

DOCS = ["README.md", "README_EN.md", "CHANGELOG.md", "docs/MODEL_CARD.md",
        "docs/P2_DESCRIPTIVE_SPECIALIST.md", "scripts/README.md"]

# 例外：不是 P2 的 leave-one-generator-out 数字，不适用 n_keep_ai 这一口径
EXEMPT = [
    ("docs/MODEL_CARD.md", "跨生成器样本（召回 100%）",
     "通用模型（detector_en_v10）的外部验证集，不是 P2 specialist 的 leave-one-generator-out"),
    ("scripts/README.md", "跨生成器迁移",
     "冻结模型对暂存 66 条 colloquial 行的迁移口径，没有拟合动作 → 无 n_keep_ai"),
]

PCT = re.compile(r"\d+(\.\d+)?\s?%")
FIT = re.compile(r"n_keep_ai|拟合侧")
THR = re.compile(r"in-sample|阈值口径")


def _lines(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read().split("\n")


def _is_quote(line):
    if not ("跨生成器" in line or "100%(42)" in line or "100%（42）" in line):
        return False
    return bool(PCT.search(line) or "(42)" in line)


def _exempt(path, line):
    return any(path == p and marker in line for p, marker, _ in EXEMPT)


class TestEveryQuoteCarriesDisclosure:
    def test_no_naked_cross_generator_quote_in_public_docs(self):
        bad = []
        for path in DOCS:
            lines = _lines(path)
            for i, line in enumerate(lines):
                if not _is_quote(line) or _exempt(path, line):
                    continue
                window = "\n".join(lines[max(0, i - 2):i + 5])
                if not FIT.search(window):
                    bad.append("%s:%d 缺拟合侧披露 → %s" % (path, i + 1, line[:80]))
                if not THR.search(window):
                    bad.append("%s:%d 缺阈值口径 → %s" % (path, i + 1, line[:80]))
        assert not bad, "跨生成器 recall 引用不合规（§1.58）：\n" + "\n".join(bad)

    def test_exemptions_are_still_real_and_reasoned(self):
        for path, marker, reason in EXEMPT:
            text = "\n".join(_lines(path))
            assert marker in text, "例外条目 %s 的 marker 已不在文档里：%s" % (path, marker)
            assert reason, "例外必须写理由"

    def test_changelog_states_fit_side_count(self):
        text = open(os.path.join(ROOT, "CHANGELOG.md"), encoding="utf-8").read()
        assert "拟合侧 AI 只有 27 条" in text
        assert "n_keep_ai" in text

    def test_scripts_readme_states_fit_side_count(self):
        text = open(os.path.join(ROOT, "scripts", "README.md"), encoding="utf-8").read()
        assert text.count("拟合侧 AI 36 条") == 2
        # 这两行原本连阈值口径也没有
        assert text.count("in-sample 阈值口径") >= 2

    def test_card_first_line_and_weak_spots(self):
        card = open(CARD, encoding="utf-8").read()
        assert "拟合侧 AI 仅 27 条" in card
        assert "拟合侧 AI 仅 28 条" in card
        assert "拟合侧 AI 条数 27" in card


@pytest.fixture(scope="module")
def rep():
    if not os.path.exists(OPT4):
        pytest.skip("p2_option4_resplit_preview.json 未生成")
    with open(OPT4, encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.skipif(not os.path.exists(OPT4), reason="p2_option4_resplit_preview.json 未生成")
class TestOption4PreviewDiscloses:

    @pytest.mark.parametrize("g,held,n_ai,n_keep", [
        ("formal", "qwen2.5-1.5b", 40, 411),
        ("descriptive", "Qwen2.5-1.5B-OV-GPU", 28, 357)])
    def test_fit_side_fields_present_and_consistent(self, rep, g, held, n_ai, n_keep):
        cg = rep["specialists_new_split"][g]["cross_generator"]
        assert cg["held_out_generator"] == held
        for k in ("n_keep", "n_keep_ai", "n_keep_human", "n_keep_ai_by_gen",
                  "threshold_method", "cthr_in_sample", "cthr_oof", "recall_oof",
                  "threshold_caveat"):
            assert k in cg, "缺 %s（§1.58）" % k
        assert (cg["n_keep"], cg["n_keep_ai"]) == (n_keep, n_ai)
        assert cg["n_keep_ai"] + cg["n_keep_human"] == cg["n_keep"]
        assert sum(cg["n_keep_ai_by_gen"].values()) == cg["n_keep_ai"]
        assert held not in cg["n_keep_ai_by_gen"], "留出生成器不该出现在拟合侧分布里"
        assert cg["threshold_method"] == "in_sample_pick_threshold"
        assert "n_keep_ai" in cg["threshold_caveat"]["rule"]
        assert "oof" in cg["threshold_caveat"]["rule"]

    def test_oof_threshold_is_stricter_and_costs_recall(self, rep):
        for g in ("formal", "descriptive"):
            cg = rep["specialists_new_split"][g]["cross_generator"]
            assert cg["cthr_oof"] >= cg["cthr_in_sample"]
            assert cg["recall_oof"] <= cg["recall"]
            assert cg["recall_drop_pp_oof_minus_in"] == round(
                100 * (cg["recall_oof"] - cg["recall"]), 2)

    def test_option4_headline_numbers_unchanged(self, rep):
        """加披露字段不许改任何指标（#67 的 flat diff 口径同样适用于本预览）。"""
        d = rep["specialists_new_split"]["descriptive"]
        f = rep["specialists_new_split"]["formal"]
        assert (d["cross_generator"]["recall"], d["cross_generator"]["n"]) == (0.9059, 85)
        assert (f["cross_generator"]["recall"], f["cross_generator"]["n"]) == (1.0, 38)
        assert d["specialist"]["f1"] == 1.0 and d["test_n"] == 182
        assert f["verdict"] != "✅通过" and f["claim_eligible"] is False
        assert rep["claim_gate"]["eligible_genres"] == ["descriptive"]
        assert rep["added_humans"] == 145 and rep["split"]["sizes"]["test"] == 602

    def test_top_level_note_states_the_rule(self, rep):
        note = rep["cross_generator_note"]
        assert "n_keep_ai" in note["rule"]
        assert "in-sample" in note["rule"] and "oof" in note["rule"]
        assert "回检#68" in note["annotated_at"]


class TestComputedNotHardcoded:
    def test_script_derives_from_keep_rows(self):
        src = open(OPT4_SRC, encoding="utf-8").read()
        assert "keep_ai" in src and "thrprev.oof_probs(keep)" in src
        # 不许把 28 / 40 / 357 / 411 抄成字面量
        assert not re.search(r"n_keep_ai\"?\s*[:=]\s*(28|40)\b", src)
        assert not re.search(r"n_keep\"?\s*[:=]\s*(357|411)\b", src)
        # 只读契约不变：唯一写操作 = 自己的 JSON
        assert len(re.findall(r'open\([^)]*"w"', src)) == 1

    def test_card_is_generated_from_json(self):
        card = open(CARD, encoding="utf-8").read()
        assert "由 `scripts/p2_descriptive_card.py` 生成" in card
        assert "回检#68" in card
