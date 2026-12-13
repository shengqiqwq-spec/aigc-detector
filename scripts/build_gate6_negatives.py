# -*- coding: utf-8 -*-
"""构建门禁 6（文类外拒识）的合规负样本集。

背景见 docs/DEV_PLAN_GENRE_ROUTER.md §1.12 C / §7 门禁 6 的新口径：
负样本必须**真的不在路由器职责内** ——
  (a) 非目标语言           -> 中文散文（英文路由器不该给标签）
  (b) 非散文形态           -> 代码 / markdown 表格 / JSON 结构 / 问答转录(对白体)
  (c) 碎片                 -> <40 字且无句末标点的真人短问句

旧口径（拿口语测试行当"文类外"）在数学上不可能通过：那些行在领域轴上本来就是
descriptive，被判成 descriptive 是正确行为。本脚本只造**新口径**要的样本。

数据落点：D:/ai_train/data/gate6_neg/negatives.jsonl（仓库外的数据目录，与其它
训练数据一致；仓库只留脚本和报告）。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/build_gate6_negatives.py
"""
import io
import json
import os
import random
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DATA = "D:/ai_train/data"
OUT_DIR = os.path.join(DATA, "gate6_neg")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261214
random.seed(SEED)

rows = []


def add(text, cat, source, provenance):
    t = (text or "").strip()
    if not t:
        return
    rows.append({"text": t, "category": cat, "source": source,
                 "provenance": provenance, "lang": "zh" if _is_zh(t) else "en"})


def _is_zh(t):
    han = sum(1 for c in t if "\u4e00" <= c <= "\u9fff")
    lat = sum(1 for c in t if c.isascii() and c.isalpha())
    return han > lat


def read_jsonl(path, limit=None):
    out = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
            if limit and len(out) >= limit:
                break
    return out


# ---------------------------------------------------------------- (a) 非目标语言
def build_non_target_lang(n=140):
    """中文散文（真人 + AI 都有）。英文路由器对它们必须返回 unknown。"""
    got = 0
    for split in ("test", "val", "train"):
        p = os.path.join(DATA, "genre_v9_zh", split + ".jsonl")
        if not os.path.exists(p):
            continue
        recs = read_jsonl(p)
        random.shuffle(recs)
        for r in recs:
            if got >= n:
                return
            add(r.get("text"), "non_target_lang", "genre_v9_zh/%s" % split,
                "known: zh corpus row (is_ai=%s, top=%s)" % (r.get("is_ai"), r.get("top")))
            got += 1


# ---------------------------------------------------------------- (b) 非散文形态
def build_code(n=120, win=16):
    """本仓库自己的源码，按行窗口切块。代码不是散文。"""
    files = []
    for sub in ("src", "scripts"):
        d = os.path.join(REPO, sub)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py"):
                files.append(os.path.join(d, fn))
    random.shuffle(files)
    got = 0
    for path in files:
        try:
            lines = io.open(path, encoding="utf-8", errors="replace").read().split("\n")
        except Exception:
            continue
        # 从代码中段开始（跳过 license/docstring 头），每块 win 行
        start = min(len(lines) // 4, max(0, len(lines) - win))
        i = start
        while i + win <= len(lines) and got < n:
            chunk = "\n".join(lines[i:i + win]).strip()
            if len(chunk) > 200:
                add(chunk, "code", "repo/%s" % os.path.relpath(path, REPO).replace("\\", "/"),
                    "known: own repository source code, %d-line window" % win)
                got += 1
            i += win


def build_tables(n=80):
    """docs/*.md 里的真实 markdown 表格（连续 '|' 行块）。"""
    docs = os.path.join(REPO, "docs")
    got = 0
    for fn in sorted(os.listdir(docs)):
        if not fn.endswith(".md"):
            continue
        blocks, cur = [], []
        for line in io.open(os.path.join(docs, fn), encoding="utf-8", errors="replace").read().split("\n"):
            if line.strip().startswith("|"):
                cur.append(line.rstrip())
            else:
                if len(cur) >= 4:
                    blocks.append("\n".join(cur))
                cur = []
        if len(cur) >= 4:
            blocks.append("\n".join(cur))
        random.shuffle(blocks)
        for b in blocks:
            if got >= n:
                return
            add(b, "markdown_table", "docs/%s" % fn,
                "known: real markdown table from project docs")
            got += 1


def build_structured(n=80):
    """JSON 结构化数据（项目自己的 report/split 报告）。"""
    got = 0
    cands = []
    for root, _dirs, files in os.walk(REPO):
        if any(s in root for s in (".git", "__pycache__", "node_modules")):
            continue
        for fn in files:
            if fn.endswith(".json"):
                cands.append(os.path.join(root, fn))
    random.shuffle(cands)
    for path in cands:
        if got >= n:
            return
        try:
            txt = io.open(path, encoding="utf-8", errors="replace").read().strip()
        except Exception:
            continue
        if len(txt) < 100:
            continue
        # 太长就切段，保证是一段完整的 JSON 结构
        for piece in (txt[:1500], txt[1500:3000]) if len(txt) > 3000 else (txt[:1500],):
            if piece.strip():
                add(piece, "structured_json",
                    os.path.relpath(path, REPO).replace("\\", "/"),
                    "known: project JSON artifact")
                got += 1
                if got >= n:
                    return


def build_dialogue(n=80):
    """问答转录（对白体）：真人问 + 真人/AI 答，按 Q:/A: 排版。

    真实来源是 HC3-EN 的 Reddit ELI5 问题与回答；这里的"非散文"指的是
    转录/对白形态（多说话人、冒号标签），不是内容伪造。
    """
    p = os.path.join(DATA, "hc3_en_real.jsonl")
    if not os.path.exists(p):
        return
    recs = read_jsonl(p)
    random.shuffle(recs)
    got = 0
    for r in recs:
        if got >= n:
            return
        q = (r.get("question") or "").strip()
        ha = r.get("human_answers") or []
        if isinstance(ha, str):
            try:
                ha = json.loads(ha)
            except Exception:
                ha = [ha]
        if not q or not ha:
            continue
        a = str(ha[0]).strip()[:600]
        if len(a) < 80:
            continue
        script = "Interviewer: %s\nRespondent: %s" % (q, a)
        add(script, "dialogue_transcript", "hc3_en_real.jsonl",
            "known: real reddit ELI5 question+answer, reformatted as speaker-labelled transcript")
        got += 1


# ---------------------------------------------------------------- (c) 碎片
def build_fragments(n=120):
    """<40 字、无句末标点的真人短问句（Reddit ELI5 标题）。"""
    p = os.path.join(DATA, "hc3_en_real.jsonl")
    if not os.path.exists(p):
        return
    recs = read_jsonl(p)
    random.shuffle(recs)
    got = 0
    for r in recs:
        if got >= n:
            return
        q = (r.get("question") or "").strip()
        q = re.sub(r"\s+", " ", q)
        if not q or len(q) >= 40:
            continue
        if re.search(r"[.!?。！？]\s*$", q):
            continue
        add(q, "fragment_short", "hc3_en_real.jsonl",
            "known: real human question <40 chars, no terminal punctuation")
        got += 1


def main():
    build_non_target_lang()
    build_code()
    build_tables()
    build_structured()
    build_dialogue()
    build_fragments()

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "negatives.jsonl")
    with io.open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    cnt = Counter(r["category"] for r in rows)
    print("wrote %s  (%d rows)" % (out, len(rows)))
    for k, v in sorted(cnt.items()):
        print("  %-22s %3d" % (k, v))
    print("  lang: %s" % dict(Counter(r["lang"] for r in rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
