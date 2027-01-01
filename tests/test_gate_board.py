# -*- coding: utf-8 -*-
"""§7 八道硬门禁机读状态板守卫（回检#81，§1.68）

背景：§7 的 8 条硬门禁，证据散在 6 份 JSON 里，「今天哪道门禁卡谁」只写在 §0/§9
的散文里；每次 6 小时回检第 4 步都要手抄一遍。`scripts/gate_board.py` 把已落盘的判定
聚到 `docs/gate_board.json` —— 只聚合、不重评、不改数字。

这组守卫盯三件事：
  1. 状态板的每一格都能追回源产物（数字逐个与 `p2_clean_eval.json` 等对得上）；
  2. 判定线（0.15 / 30% / 80% / 0.5 点）是从计划文档正文里读到的，不是脚本编的；
  3. 门禁 7 那条字面冲突（§3.3 规则 1 与已发布路由器类别列表）被显式记成
     `needs_decision`，不许被静默吞掉。
"""
import copy
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "scripts", "gate_board.py")
BOARD = os.path.join(ROOT, "docs", "gate_board.json")
PLAN = os.path.join(ROOT, "docs", "DEV_PLAN_GENRE_ROUTER.md")
CLE = os.path.join(ROOT, "docs", "p2_clean_eval.json")

STATES = {"pass", "partial", "blocked", "observation_only", "prose_only", "needs_decision",
          "regressed"}


def _script():
    spec = importlib.util.spec_from_file_location("gate_board", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(p):
    return open(p, encoding="utf-8", errors="replace").read()


def _json(p):
    return json.load(open(p, encoding="utf-8"))


@pytest.fixture(scope="module")
def board():
    if not os.path.exists(BOARD):
        pytest.skip("gate_board.json 未生成（scripts/gate_board.py）")
    return _json(BOARD)


@pytest.fixture(scope="module")
def cle():
    return _json(CLE)


def _gate(board, gid):
    return next(g for g in board["gates"] if g["id"] == gid)


class TestEightGates:
    def test_all_eight_present_with_known_states(self, board):
        ids = [g["id"] for g in board["gates"]]
        assert ids == [1, 2, 3, 4, 5, 6, 7, 8]
        for g in board["gates"]:
            assert g["state"] in STATES, g["id"]
            assert len(g["title"]) > 8
            assert g["sources"] and all(os.path.exists(os.path.join(ROOT, s.split(" ")[0]))
                                        for s in g["sources"])

    def test_gate1_matches_clean_eval(self, board, cle):
        g = _gate(board, 1)
        assert g["state"] == "partial"
        assert g["blocked_genres"] == ["formal"]
        assert g["clear_genres"] == ["descriptive"]
        assert set(g["observation_only_genres"]) == {"instructional", "colloquial"}
        for genre, v in g["per_genre"].items():
            src = cle["sections"]["specialist"][genre]
            assert v["delta_f1"] == src["delta_f1"]
            assert v["n_ai"] == src["n_ai"]
            assert v["gate_f1"] == src["gate_f1"]
            assert v["n_ai_ok"] == src["n_ai_ok"]
        # formal 是「差 0.02 线一点点」的那格：ΔF1 必须真的低于 0.02，否则结论就该翻
        assert g["per_genre"]["formal"]["delta_f1"] < 0.02

    def test_gate2_no_fpr_rise(self, board):
        g = _gate(board, 2)
        assert g["state"] == "pass"
        assert g["blocked_genres"] == []
        assert g["max_delta_fpr"] <= 0
        assert g["margin_to_line"] >= 0.005

    def test_gate3_en_passes_zh_blocked(self, board):
        g = _gate(board, 3)
        assert g["state"] == "partial"
        assert g["en_v7"]["gap_le_line"] is True
        assert g["en_v7"]["genre_guesses_ai_lt_line"] is True
        assert g["en_v7"]["classes"] == ["colloquial", "descriptive", "formal", "instructional"]
        # 中文 4 类 v1：gap 0.0988 虽 ≤0.15，但人类 F1 0.7282 < 0.80 → gate3 判 False
        assert g["zh"]["zh_v1_4class"]["gate3"]["gap_le_015"] is True
        assert g["zh"]["zh_v1_4class"]["gate3"]["human_f1_ge_080"] is False
        # 3 类域：gate3 三个判据全过 → 但它没接线（文类外探针的产物不在仓库）
        assert g["zh_pass"] == ["zh_3class"]
        assert g["zh"]["zh_3class"]["gate3"]["human_f1_ge_080"] is True
        assert g["zh"]["zh_3class"]["out_of_taxonomy_probe"] is None
        assert "gitignore" in g["zh"]["zh_3class"]["out_of_taxonomy_probe_note"]

    def test_gate4_is_prose_only(self, board):
        g = _gate(board, 4)
        assert g["state"] == "prose_only"
        assert g["evidence"]["n_hits"] >= 1
        rep = _text(os.path.join(ROOT, g["evidence"]["file"]))
        assert "第二批" in rep and "已回退" in rep
        for ln in g["evidence"]["lines"]:
            assert ln[:20] in rep

    def test_gate5_baseline_and_last_recorded(self, board):
        g = _gate(board, 5)
        assert g["state"] == "pass"
        b, last = g["baseline_from_plan_s7"], g["last_recorded_from_s9"]
        assert b and last
        assert b["n_entries"] >= 40
        assert b["passed"] > b["first"]
        assert last["passed"] >= b["passed"]
        # 基线就是 §7 那一行里的最后一个数
        txt = _text(PLAN)
        line = next(ln for ln in txt.split("\n") if "随阶段上调" in ln)
        nums = re.findall(r"(\d+)\s*passed\s*/\s*(\d+)\s*skipped", line)
        assert (b["passed"], b["skipped"]) == (int(nums[-1][0]), int(nums[-1][1]))

    def test_gate6_share_below_line(self, board):
        g = _gate(board, 6)
        assert g["state"] == "pass"
        assert g["n"] == sum(v["n"] for v in g["per_category"].values())
        assert g["hits"] == sum(v["hits"] for v in g["per_category"].values())
        assert g["share"] < 0.30
        assert g["indomain_false_reject"]["test"] < 0.01

    def test_gate7_flags_the_literal_conflict(self, board):
        g = _gate(board, 7)
        assert g["state"] == "needs_decision"
        assert g["mixed_routers"] == ["en_v7", "zh_v1_4class", "zh_3class"]
        for key in g["mixed_routers"]:
            v = g["per_router"][key]
            assert v["mixed"] is True
            assert v["register_words"] and v["domain_words"]
        assert g["per_router"]["zh_3class"]["classes"] == ["descriptive", "formal", "instructional"]
        assert "豁免" in g["note"]

    def test_gate8_en_clean_zh_blocked(self, board):
        g = _gate(board, 8)
        assert g["state"] == "partial"
        assert g["en"]["unknown_gen_total"] == 0
        assert g["en"]["all_genres_claim_valid"] is True
        assert g["zh"]["unknown_gen_total"] > 0
        assert g["zh"]["all_invalid"] is True
        assert g["zh"]["claim_valid_genres"] == []
        # 阈值口径：两个已声明 cross_generator 的文体都必须带 in-sample 与 oof 两个数
        for genre in ("formal", "descriptive"):
            v = g["threshold_caveat"]["by_genre"][genre]
            assert v["recall_in_sample"] is not None and v["recall_oof"] is not None
            assert v["recall_oof"] <= v["recall_in_sample"]


class TestBoardShape:
    def test_p2_claims_mirror_claim_gate(self, board, cle):
        cg = cle["claim_gate"]
        p = board["p2_claims"]
        assert p["eligible_genres"] == cg["eligible_genres"] == ["descriptive"]
        assert p["observation_only"] == cg["observation_only"]
        assert p["min_ai_for_claim"] == cg["min_ai_for_claim"]
        assert p["p3_precondition_met"] is False
        assert p["p3_precondition"] == cg["p3_precondition"]

    def test_findings_expose_the_three_items(self, board):
        ids = {f["id"] for f in board["findings"]}
        assert ids == {"gate7_literal_label_axis", "gate4_no_machine_record",
                       "gate8_zh_provenance_blocked"}
        sev = {f["id"]: f["severity"] for f in board["findings"]}
        assert sev["gate8_zh_provenance_blocked"] == "blocker"
        assert sev["gate7_literal_label_axis"] == "observation"

    def test_summary_and_verdict(self, board):
        s = board["summary"]
        assert s["by_state"]["pass"] == [2, 5, 6]
        assert s["by_state"]["partial"] == [1, 3, 8]
        assert s["blocked_gates"] == [1, 3, 7, 8]
        assert board["verdict"] == "blocked"

    def test_not_a_claim(self, board):
        assert "不得把表里的数字当能力宣称引用" in board["not_a_claim"]
        assert board["read_only"] is True
        assert board["plan"] == "docs/DEV_PLAN_GENRE_ROUTER.md"


class TestRulesComeFromPlan:
    """判定线不是脚本发明的：每个常量都要能在计划文档正文里找到那句话。"""

    def test_thresholds_are_quoted_in_plan(self):
        mod = _script()
        txt = _text(PLAN)
        assert "差>%.2f" % mod.GATE3_GAP_MAX in txt
        assert "必须 < %d%%" % round(mod.GATE6_SHARE_MAX * 100) in txt
        assert "<%d%%" % round(mod.GATE3_GUESS_AI_MAX * 100) in txt
        assert "> %.1f 点" % (mod.FPR_LINE * 100) in txt
        assert "不得同时出现 register 词" in txt
        assert mod.REGISTER_WORDS == ("formal", "colloquial")
        assert set(mod.DOMAIN_WORDS) == {"instructional", "descriptive", "academic"}

    def test_gitignored_ckpts_are_not_read(self, board):
        """CI 上没有 `ckpt/genre_zh*`（.gitignore 明确挡在仓外）→ 状态板一个都不许引用。"""
        srcs = [x for g in board["gates"] for x in g["sources"]]
        for bad in ["ckpt/genre_zh", "genre_zh_3class", "genre_zh_v3"]:
            assert not [x for x in srcs if bad in x], bad
        gi = _text(os.path.join(ROOT, ".gitignore"))
        assert "ckpt/genre_zh/" in gi and "ckpt/genre_zh_3class/" in gi
        mod = _script()
        for rel in (mod.EN_ROUTER, mod.ZH_PREVIEW):
            assert os.path.exists(os.path.join(ROOT, rel)), rel


class TestScriptDiscipline:
    def test_recompute_matches_disk(self, board):
        mod = _script()
        a, b = mod.build(), mod.build()
        cur = copy.deepcopy(board)
        for d in (a, b, cur):
            d.pop("generated_at", None)
        assert a == b == cur

    def test_no_hardcoded_metric_literals(self):
        body = _text(SRC).split('"""', 2)[-1]
        for lit in ["0.9878", "0.0192", "0.8267", "937", "0.0503", "0.9184", "2.36"]:
            assert lit not in body, lit

    def test_only_writes_own_json(self):
        src = _text(SRC)
        for bad in ["np.save", "joblib", "pickle.dump"]:
            assert bad not in src
        assert src.count('open(OUT, "w"') == 1
        assert 'open(OUT, encoding="utf-8")' in src

    def test_check_and_help(self):
        r = subprocess.run([sys.executable, SRC, "--check"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout + r.stderr
        r = subprocess.run([sys.executable, SRC, "--help"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0
        assert "门禁" in r.stdout and "wrote" not in r.stdout

    def test_help_survives_cp1252_console(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        r = subprocess.run([sys.executable, SRC, "--help"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env=env)
        assert r.returncode == 0, r.stderr

    def test_strip_volatile_ignores_only_timestamp(self, board):
        mod = _script()
        other = copy.deepcopy(board)
        other["generated_at"] = "1999-01-01T00:00:00"
        assert mod._strip_volatile(board) == mod._strip_volatile(other)
