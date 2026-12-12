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
