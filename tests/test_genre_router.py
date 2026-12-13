# -*- coding: utf-8 -*-
"""P1 文体路由器测试 (v7: HC3真人语料扩充版)"""
import os, json, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import genre_router as G

REAL_SAMPLES = {
    "colloquial": 'It is to prevent vigilantism , death threats and all that junk .',
    "descriptive": 'Electric vehicles are powered by electric motors instead of internal combustion engines.',
    "instructional": 'version 3.0.9+ has a flag, which shows progress per file: of any version has a flag, which shows the overall percentage:',
    "formal": "You just ignore that sort of thing and eventually your colleague goes to bug someone else. Don't feed him and don't let it impact your morale; it's not important.",
}

class TestGenreRouter:
    def test_model_loads_pure_numpy(self):
        r = G.detect_genre("The electric kettle is not designed for this, the main issue is the milk.")
        assert r["genre"] in G._load()["classes"]
        assert 0.0 <= r["confidence"] <= 1.0
        assert isinstance(r["reliable"], bool)

    def test_empty_input(self):
        r = G.detect_genre("   ")
        assert r["genre"] == "unknown" and r["reliable"] is False

    def test_four_classes_reachable(self):
        seen = {G.detect_genre(t)["genre"] for t in REAL_SAMPLES.values()}
        assert seen == set(REAL_SAMPLES), "4类都应可区分: 期望%s 实得%s"%(set(REAL_SAMPLES), seen)

    def test_report_metrics_locked(self):
        p = os.path.join(os.path.dirname(__file__), "..", "ckpt", "genre_en_v7", "report.json")
        r = json.load(open(p, encoding="utf-8"))
        assert r["macro_f1"] >= 0.94, "v7质量门禁: macro F1 >= 0.94"
        assert r["human_f1"] >= 0.88, "v7质量门禁: 人类F1 >= 0.88"
        assert set(r["classes"]) == {"colloquial", "descriptive", "formal", "instructional"}

    def test_whitespace_collapse_matches_sklearn(self):
        """sklearn 的 char analyzer 会先把连续空白折叠成一个空格; numpy 路径必须一致。

        漏这一步时, 同一段话带空行与不带空行会给出不同分数(实测最大差 0.039,
        genre_v8/test 574 条里 81 条受影响, 1 条标签翻转), numpy 就不再等价于
        它导出的 sklearn 模型。
        """
        a = "The kettle switches off automatically.\n\nThe base keeps it warm for an hour."
        b = "The kettle switches off automatically. The base keeps it warm for an hour."
        ra, rb = G.detect_genre(a), G.detect_genre(b)
        assert ra["genre"] == rb["genre"]
        assert abs(ra["confidence"] - rb["confidence"]) < 1e-9

    def test_keymap_cached_not_rebuilt_per_call(self):
        """词表->列号映射必须缓存在模型对象上(68k 词表每次重建 = 12.7ms -> 2.5ms)"""
        m = G._load()
        assert "keymap" in m, "keymap 应随模型加载一次建好"
        first = m["keymap"]
        G.detect_genre("A short english sentence about electric kettles and milk.")
        assert m["keymap"] is first, "detect_genre 不得在调用中重建 keymap"

    def test_latency_under_bound(self):
        """单次路由耗时上界(实测 2.5ms/条)。只防回退到 O(vocab) 重建, 不是性能指标"""
        import time, statistics
        G.detect_genre("warm up the model loader with one english sentence.")
        ts = []
        for s in list(REAL_SAMPLES.values()) * 10:
            t0 = time.perf_counter()
            G.detect_genre(s)
            ts.append((time.perf_counter() - t0) * 1000)
        med = statistics.median(ts)
        assert med < 8.0, "路由中位耗时 %.2fms 超界(应 ~2.5ms, 回退征兆是 ~12ms)" % med

class TestFormGuard:
    """门禁 6（文类外拒识）——2026-12-14。

    实测（scripts/gate6_openness_eval.py，550 条负样本 / 861 条 in-domain）：
    不加守卫时路由器给代码 70.8%、对白转录 91.3%、碎片 90%、JSON 61.5% 都打了 >=0.45 的
    自信标签；加守卫后负样本整体 53.3% -> 2.4%，in-domain 误拒 0.35%。

    这里锁死两件事：(1) 非散文形态必须拒；(2) 真实散文一条都不能被拒。
    """

    CODE = "def add(a, b):\n    return a + b\n\nclass Foo:\n    def bar(self):\n        return 1"
    TABLE = "| stage | status |\n|---|---|\n| P0 | done |\n| P1 | done |"
    JSONTXT = '{"macro_f1": 0.9482, "human_f1": 0.8939, "classes": ["formal", "colloquial"]}'
    TRANSCRIPT = ("Interviewer: Why do cats purr?\n"
                  "Respondent: Cats purr when they are content or asking for food.")
    MEMO = ("Subject: Introduction of new travel booking process\n\n"
            "From: [Your Name], Product Development Manager\n"
            "Date: April 5, 2024\n\n"
            "Dear colleagues, I am excited to inform you that from next month every trip "
            "will be booked through the new system.")
    REPORT = ("Revenue grew 23.5% last quarter (see Appendix B). Three drivers stood out: "
              "pricing, retention, and a new distribution channel.")

    def test_code_rejected(self):
        r = G.detect_genre(self.CODE)
        assert r["genre"] == "unknown" and r["reason"] == "code", r

    def test_table_rejected(self):
        r = G.detect_genre(self.TABLE)
        assert r["genre"] == "unknown" and r["reason"] == "table", r

    def test_json_rejected(self):
        r = G.detect_genre(self.JSONTXT)
        assert r["genre"] == "unknown" and r["reason"] == "json", r

    def test_transcript_rejected(self):
        r = G.detect_genre(self.TRANSCRIPT)
        assert r["genre"] == "unknown" and r["reason"] == "transcript", r

    def test_fragment_rejected(self):
        r = G.detect_genre("How do magnets work")
        assert r["genre"] == "unknown" and r["reason"] == "fragment_short", r

    def test_guard_runs_before_scoring(self):
        """守卫必须在打分前, 否则会先给出一个自信的假标签再改口。"""
        for t in (self.CODE, self.TABLE, self.JSONTXT, self.TRANSCRIPT):
            r = G.detect_genre(t)
            assert r["confidence"] == 0.0 and r["reliable"] is False

    def test_email_headers_are_not_a_transcript(self):
        """Subject:/From:/Date: 是邮件表头, 不是说话人标签 —— 这组误拒过 13 条 formal。"""
        assert G._form_guard(self.MEMO) is None
        r = G.detect_genre(self.MEMO)
        assert r["genre"] != "unknown", r

    def test_prose_with_numbers_colons_brackets_passes(self):
        """带百分号/冒号/括号/项目符号的真实报告必须照常路由。"""
        assert G._form_guard(self.REPORT) is None
        assert G.detect_genre(self.REPORT)["genre"] != "unknown"

    def test_short_but_complete_sentence_passes(self):
        s = "The kettle switches off automatically when the water boils."
        assert G._form_guard(s) is None

    def test_indomain_false_reject_budget(self):
        """真实散文的误拒率上界: 1%（实测 val 0.35% / test 0.17%）。"""
        import glob
        p = "D:/ai_train/data/genre_v8/val.jsonl"
        if not os.path.exists(p):
            import pytest
            pytest.skip("本地无 genre_v8 数据（CI 环境）")
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        rej = [r for r in rows if G._form_guard(r["text"])]
        assert len(rej) / len(rows) < 0.01, "误拒 %d/%d 超 1%%" % (len(rej), len(rows))
