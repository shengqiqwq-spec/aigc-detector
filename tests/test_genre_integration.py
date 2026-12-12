# -*- coding: utf-8 -*-
"""v0.5.1: 文体路由器接入主链路后的行为回归。

v0.5.0 发布了 genre_router, 但 detect() 没收它 —— 库在那儿摆着, CLI/HTTP
都拿不到。这个文件锁三件事:

1. detect(use_genre=True) 真的会多出 genre 字段, 且不改变 ai_probability
2. 中文文本不会被英文文体模型硬套标签 (v0.5.0 会给 descriptive/reliable=True)
3. HTTP 层: use_genre 开关生效, 超大 Content-Length 返回 413 而不是硬读内存
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import genre_router as G  # noqa: E402
import model_zoo as M  # noqa: E402

EN_INSTRUCTIONAL = (
    "1. Preheat the oven to 180C. 2. Mix the flour and sugar. "
    "3. Bake for 20 minutes."
)
ZH_HUMAN = (
    "今天下午去超市买了点菜，回来路上碰到老同学，聊了半个多小时。"
    "他说最近换了工作，离家近了不少。"
)


# ---------- 路由器层: 语言守卫 ----------

class TestGenreRouterLanguageGuard:
    def test_chinese_is_not_forced_into_an_english_genre(self):
        r = G.detect_genre(ZH_HUMAN)
        assert r["genre"] == "unknown"
        assert r["reliable"] is False
        assert r["reason"] == "english_model_only"

    def test_chinese_ai_text_is_also_rejected(self):
        # v0.5.0: descriptive / 0.6569 / reliable=True —— 这是最危险的谎报
        r = G.detect_genre(
            "人工智能技术正在深刻改变各行各业。在医疗领域，AI辅助诊断能提高效率；"
            "在教育领域，个性化学习系统能够因材施教。"
        )
        assert r["genre"] == "unknown"
        assert r["reliable"] is False

    def test_english_still_classified(self):
        r = G.detect_genre(EN_INSTRUCTIONAL)
        assert r["genre"] in {"colloquial", "descriptive", "formal", "instructional"}
        assert r["lang_hint"] == "en"
        assert "reason" not in r

    def test_empty_input_has_reason(self):
        assert G.detect_genre("   ")["reason"] == "empty_input"

    def test_router_is_fast(self):
        """keymap 缓存后应该 ~0.5ms/call; 重建版是 ~11ms。给 5ms 余量。"""
        G.detect_genre(EN_INSTRUCTIONAL)  # warm
        t0 = time.perf_counter()
        for _ in range(20):
            G.detect_genre(EN_INSTRUCTIONAL)
        per_call = (time.perf_counter() - t0) * 1000 / 20
        assert per_call < 5.0, f"genre router 单次 {per_call:.1f}ms, keymap 大概又在重建"


# ---------- detect() 层: 开关不改变主结果 ----------

class TestDetectGenreSwitch:
    def test_off_by_default(self):
        r = M.detect(EN_INSTRUCTIONAL)
        assert "genre" not in r and "router_decision" not in r

    def test_on_adds_fields(self):
        r = M.detect(EN_INSTRUCTIONAL, use_genre=True)
        assert r["router_decision"] in {"genre_used", "fallback_generic"}
        assert r["genre"] in {"colloquial", "descriptive", "formal", "instructional"}
        assert 0.0 <= r["genre_confidence"] <= 1.0

    def test_score_is_identical_with_and_without_genre(self):
        a = M.detect(EN_INSTRUCTIONAL, use_genre=False)
        b = M.detect(EN_INSTRUCTIONAL, use_genre=True)
        assert a["ai_probability"] == b["ai_probability"]
        assert a["tier"] == b["tier"]

    def test_chinese_gets_not_applicable(self):
        r = M.detect(ZH_HUMAN, use_genre=True)
        assert r["router_decision"] == "not_applicable"
        assert r["genre"] is None
        assert r["ai_probability"] > 0.0  # 主检测照常给分

    def test_rejected_inputs_do_not_get_genre(self):
        """被拒的输入走 early return, 不能因为加了开关就崩。"""
        r = M.detect('{"a": 1, "b": 2}', use_genre=True)
        assert r.get("error") == "not_natural_language"
        assert "genre" not in r


# ---------- HTTP 层 ----------

def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    proc = subprocess.Popen(
        [sys.executable, "-c", f"""
import sys, socketserver
sys.path.insert(0, {os.path.join(ROOT, 'src')!r})
import serve
srv = socketserver.ThreadingTCPServer(("127.0.0.1", {port}), serve.Handler)
srv.daemon_threads = True
srv.allow_reuse_address = True
print("READY", flush=True)
srv.serve_forever()
"""],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=env, text=True, bufsize=1,
    )
    deadline = time.time() + 90
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            out = (proc.stdout.read() if proc.stdout else "") or ""
            pytest.skip(f"服务启动失败: {out[-400:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                ready = True
                break
        except Exception:
            time.sleep(0.4)
    if not ready:
        proc.kill()
        pytest.skip("服务 90 秒内未就绪")
    yield f"http://127.0.0.1:{port}"
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def _post(base, payload):
    req = urllib.request.Request(
        base + "/detect",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, {"raw": body.decode("utf-8", "replace")}


class TestHttpGenreSwitch:
    def test_use_genre_true(self, server):
        status, body = _post(server, {"text": EN_INSTRUCTIONAL, "use_genre": True})
        assert status == 200
        assert body["router_decision"] in {"genre_used", "fallback_generic"}
        assert "genre_confidence" in body

    def test_use_genre_absent(self, server):
        status, body = _post(server, {"text": EN_INSTRUCTIONAL})
        assert status == 200
        assert "genre" not in body


class TestRequestBodyLimit:
    def test_oversized_content_length_returns_413(self, server):
        """只声明巨大 Content-Length, 不真的发 body。

        修复前: 服务会阻塞在 rfile.read(2^31) 上, 并尝试分配 2GB。
        修复后: 头部检查直接拒绝。
        """
        import http.client
        host = server.replace("http://", "").split(":")[0]
        port = int(server.rsplit(":", 1)[1])
        conn = http.client.HTTPConnection(host, port, timeout=15)
        try:
            conn.putrequest("POST", "/detect")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(64 * 1024 * 1024))
            conn.endheaders()
            resp = conn.getresponse()
            payload = json.loads(resp.read() or b"{}")
            assert resp.status == 413
            assert payload["limit_bytes"] == 4 * 1024 * 1024
        finally:
            conn.close()

    def test_invalid_content_length_returns_400(self, server):
        import http.client
        host = server.replace("http://", "").split(":")[0]
        port = int(server.rsplit(":", 1)[1])
        conn = http.client.HTTPConnection(host, port, timeout=15)
        try:
            conn.putrequest("POST", "/detect")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", "abc")
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == 400
        finally:
            conn.close()
