# -*- coding: utf-8 -*-
"""中英 README 的 P2 / 文体路由声明对账（回检#62）

回检#62 查出四条「中文写了、英文没写 / 写的是旧话」的声明缺陷（P4 步骤 1-2「中英文档一致」）：
  A. README_EN 完全没有 P2 分文体子项目的状态句（中文有），英文读者看不到 P2 进度；
  B. README_EN 的文体路由章节停在 v0.5.0：没写 v0.5.1 的接入（`use_genre` / `--genre` /
     库调用），也没写非英文输入的 `router_decision="not_applicable"`；
  C. README.md 写「分文体检测器还没做」—— 实际 descriptive 专用检测器 2026-12-14 已落盘达标
     （只是未接入 detect()），这句是旧话，会让人以为 P2 一个都没做；
  D. README.md 的 P2 结论只写 `F1 0.9878`，没附 AI/人类样本条数（§7 附加要求）；也没有样本量
     与已冻结 test 的口径。

所以这个测试锁的是「两边都得说、都得说对」：
1. 两份 README 都指向 `docs/P2_DESCRIPTIVE_SPECIALIST.md`，且该卡在盘上；
2. 指向卡片的那段里必须带 冻结 test 的 n / AI 条数 / 人类条数 / F1 / 误报，**数字从
   `docs/p2_clean_eval.json` 现读**（重新评估后这里会红 → 提醒同步文档）；
3. 两份都必须写明「未接入 detect()」（英文用 not wired into `detect()`）；
4. 两份都必须写 v0.5.1 的接线（`use_genre` + `--genre`）与非英文拒识（`not_applicable`）；
5. 不得再出现「分文体检测器还没做」这类「一个子项目都没有」的旧话；
6. 版本标签不得再写成只在 v0.5.0（历史段里引用 v0.5.0 的行为是允许的，只查小标题/亮点标签）。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ZH = os.path.join(ROOT, "README.md")
EN = os.path.join(ROOT, "README_EN.md")
CARD = os.path.join(ROOT, "docs", "P2_DESCRIPTIVE_SPECIALIST.md")
CLEAN_EVAL = os.path.join(ROOT, "docs", "p2_clean_eval.json")

CARD_LINK = "P2_DESCRIPTIVE_SPECIALIST.md"


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def zh():
    return _read(ZH)


@pytest.fixture(scope="module")
def en():
    return _read(EN)


@pytest.fixture(scope="module")
def desc():
    """冻结口径的 descriptive 专用检测器数字（不手写）。"""
    with open(CLEAN_EVAL, encoding="utf-8") as f:
        d = json.load(f)
    s = d["sections"]["specialist"]["descriptive"]
    return {
        "n": s["specialist"]["n"],
        "n_ai": s["specialist"]["n_ai"],
        "n_human": s["specialist"]["n_human"],
        "f1": s["specialist"]["f1"],
        "fpr": s["specialist"]["fpr"],
    }


def _window(text, needle, before=2, after=3):
    """needle 所在行 ± 若干行的上下文（指向卡片的那一句/段）。"""
    lines = text.splitlines()
    idx = [i for i, ln in enumerate(lines) if needle in ln]
    assert idx, f"没找到 {needle!r}"
    lo = max(0, idx[0] - before)
    hi = min(len(lines), idx[0] + after + 1)
    return "\n".join(lines[lo:hi])


class TestCardPointer:
    @pytest.mark.parametrize("name", ["README.md", "README_EN.md"])
    def test_both_readmes_link_the_specialist_card(self, name):
        text = _read(ZH if name == "README.md" else EN)
        assert CARD_LINK in text, f"{name} 没有指向 P2 指标卡"
        assert os.path.exists(CARD), "docs/P2_DESCRIPTIVE_SPECIALIST.md 必须在盘上"

    @pytest.mark.parametrize("name", ["README.md", "README_EN.md"])
    def test_pointer_bullet_carries_sample_sizes(self, name, desc):
        """§7 附加要求：P2 结论必须附 AI/人类样本条数 —— 数字从 JSON 现读。"""
        text = _read(ZH if name == "README.md" else EN)
        win = _window(text, CARD_LINK)
        assert str(desc["n"]) in win, f"{name}: 指向卡片的那段没有冻结 test 的 n={desc['n']}"
        assert str(desc["n_ai"]) in win, f"{name}: 缺 AI 条数 {desc['n_ai']}"
        assert str(desc["n_human"]) in win, f"{name}: 缺人类条数 {desc['n_human']}"
        assert f"{desc['f1']:.4f}" in win, f"{name}: F1 应为 {desc['f1']:.4f}"
        assert f"{desc['fpr'] * 100:.2f}%" in win, f"{name}: 误报应为 {desc['fpr'] * 100:.2f}%"

    def test_zh_and_en_agree_on_not_wired(self, zh, en):
        assert "未接入 `detect()`" in _window(zh, CARD_LINK), "中文缺「未接入 detect()」"
        win = _window(en, CARD_LINK)
        assert "not wired into" in win and "`detect()`" in win, \
            "英文必须写 not wired into `detect()`"


class TestRouterWiringDocumented:
    @pytest.mark.parametrize("name", ["README.md", "README_EN.md"])
    def test_both_readmes_document_use_genre_switch(self, name):
        """v0.5.1 的接线是三处可得（库 / CLI / HTTP），两份 README 都得写。"""
        text = _read(ZH if name == "README.md" else EN)
        assert "use_genre" in text, f"{name}: 没有 use_genre（P3 接线没写）"
        assert "--genre" in text, f"{name}: 没有 CLI --genre"
        assert "detect(text, use_genre=True)" in text, f"{name}: 没有库调用示例"
        assert "router_decision" in text, f"{name}: 没有 router_decision 字段"

    @pytest.mark.parametrize("name", ["README.md", "README_EN.md"])
    def test_both_readmes_document_non_english_rejection(self, name):
        """v0.5.1 的拉丁字母守卫（非英文 → not_applicable）必须两边都写。"""
        text = _read(ZH if name == "README.md" else EN)
        assert "not_applicable" in text, f"{name}: 没有 router_decision=\"not_applicable\""


class TestNoStaleClaims:
    @pytest.mark.parametrize("name", ["README.md", "README_EN.md"])
    def test_no_claim_that_no_sub_project_exists(self, name):
        """旧话「分文体检测器还没做」会让人以为 P2 一个都没做 —— 禁用。"""
        text = _read(ZH if name == "README.md" else EN)
        assert "分文体检测器还没做" not in text, f"{name}: 还留着「分文体检测器还没做」"
        low = text.lower()
        for bad in ("no per-genre detector", "specialist not built yet",
                    "per-genre detectors are not built"):
            assert bad not in low, f"{name}: 还留着旧话 {bad!r}"

    @pytest.mark.parametrize("name", ["README.md", "README_EN.md"])
    def test_router_version_label_not_stuck_at_v050(self, name):
        """历史段可以提 v0.5.0 的行为，但小标题/亮点不得把当前版本写成 v0.5.0。"""
        text = _read(ZH if name == "README.md" else EN)
        assert not re.search(r"Genre router \(v0\.5\.0", text), \
            f"{name}: 小标题仍写 v0.5.0（当前是 v0.5.x / v0.5.1 接线）"
        assert "(experimental, v0.5.0)" not in text, f"{name}: 亮点里版本标签仍写 v0.5.0"

    def test_zh_still_references_the_v050_bug_in_history(self, zh):
        """不允许为了『修版本号』把 v0.5.0 的历史说明删掉（那份记录是给下游看的）。"""
        assert "v0.5.0" in zh and "reliable=True" in zh
