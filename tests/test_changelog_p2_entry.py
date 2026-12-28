# -*- coding: utf-8 -*-
"""CHANGELOG 必须记录 P2 分文体子项目 + 跨生成器阈值口径（2026-12-28 回检#65）

P4 步骤 3 写的是「CHANGELOG 汇总版本」。`ckpt/p2_descriptive/desc.npz` 2026-12-14 就落盘，
2026-12-22 写的「未发布」一节却一个字没提 —— 只看 CHANGELOG 的人不知道仓库里多了一个
已落盘的 P2 子项目，也看不到跨生成器那格的阈值口径（§1.50-§1.52 只在指标卡 / JSON 里补过）。

本守卫钉三件事：
  1. 条目在，且指向真产物（ckpt + 指标卡）
  2. 引用数字全部从 docs/p2_clean_eval.json 现读 —— 重新评估后这里会红，逼文档同步
  3. 「未接入 detect()」与跨生成器 in-sample / oof 两个数都在（不许只写 96.00%）
"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _changelog():
    with open(os.path.join(ROOT, "CHANGELOG.md"), encoding="utf-8") as f:
        return f.read()


def _eval():
    with open(os.path.join(ROOT, "docs", "p2_clean_eval.json"), encoding="utf-8") as f:
        return json.load(f)


def _desc():
    return _eval()["sections"]["specialist"]["descriptive"]


def test_changelog_points_at_shipped_p2_artifacts():
    txt = _changelog()
    assert "ckpt/p2_descriptive/desc.npz" in txt
    assert "docs/P2_DESCRIPTIVE_SPECIALIST.md" in txt
    assert os.path.isfile(os.path.join(ROOT, "ckpt", "p2_descriptive", "desc.npz"))
    assert os.path.isfile(os.path.join(ROOT, "docs", "P2_DESCRIPTIVE_SPECIALIST.md"))


def test_changelog_quotes_descriptive_frozen_numbers():
    d = _desc()
    txt = _changelog()
    sp = d["specialist"]
    assert f"{sp['f1']:.4f}" in txt, sp["f1"]
    assert f"{d['test_n']} 条（AI {d['n_ai']} / 人类 {d['n_human']}）" in txt
    assert f"{sp['fpr'] * 100:.2f}%" in txt, sp["fpr"]
    assert f"{d['general_calibrated']['f1']:.4f}" in txt
    assert f"{d['general_calibrated']['fpr'] * 100:.2f}%" in txt
    assert f"{d['delta_f1']:.4f}" in txt


def test_changelog_says_not_wired_into_detect():
    assert "未接入 `detect()`" in _changelog()


def test_changelog_carries_cross_generator_threshold_caveat():
    d = _desc()["cross_generator"]
    cav = d["threshold_caveat"]
    txt = _changelog()
    assert f"{d['recall'] * 100:.2f}%" in txt          # in-sample 96.00%
    assert f"{cav['recall_oof'] * 100:.2f}%" in txt    # oof 82.67%
    assert f"{cav['cthr_in_sample']:.2f}" in txt
    assert f"{cav['cthr_oof']:.2f}" in txt
    assert f"{abs(cav['recall_drop_pp']):.2f} pp" in txt
    assert "in-sample" in txt and "oof" in txt


def test_changelog_marks_failed_and_observation_only_genres():
    sp = _eval()["sections"]["specialist"]
    txt = _changelog()
    assert f"{sp['formal']['delta_f1']:.4f}" in txt
    assert str(sp["instructional"]["n_ai"]) in txt
    assert str(sp["colloquial"]["n_ai"]) in txt
    assert "只记观察" in txt
