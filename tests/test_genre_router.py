# -*- coding: utf-8 -*-
"""P1 文体路由器测试 (fixture为配平测试集中预测正确的真实样本)"""
import os, json, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import genre_router as G

REAL_SAMPLES = {
    "colloquial": "It can do . It 's rare but it does happen . It 's called [ thundersnow ] ( URL_0 ) .",
    "descriptive": 'Cloud storage is the practice of storing data on remote servers accessible via the internet.',
    "instructional": 'On all POSIX-compliant systems, and with Linux, you can use : Here, the process is selected by its PID with . The option specifies the output format, meaning the command name. For the full command, not just the name of the program, use: See also: – The Open Group Base Specifications Issue 6',
    "formal": 'Ask your investor friends if you already owned the house, would they be advising you to take out a mortgage in order to invest elsewhere. If not, ask them to explain the difference between taking out a mortgage on the day you buy the house and taking the same mortgage out the day afterwards.',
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
        p = os.path.join(os.path.dirname(__file__), "..", "ckpt", "genre_en", "report.json")
        r = json.load(open(p, encoding="utf-8"))
        assert r["macro_f1"] >= 0.80
        assert set(r["classes"]) == {"colloquial", "descriptive", "formal", "instructional"}
