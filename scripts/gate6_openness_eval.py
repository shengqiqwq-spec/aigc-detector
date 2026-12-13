# -*- coding: utf-8 -*-
"""门禁 6（文类外拒识）实测：路由器面对"不归它管的输入"会不会硬给标签。

负样本集由 scripts/build_gate6_negatives.py 生成（D:/ai_train/data/gate6_neg/）。
判定口径（§7 门禁 6 新口径）：
  负样本 = (a) 非目标语言 (b) 非散文形态(代码/表格/JSON/对白转录) (c) <40字无句末标点的碎片；
  share(conf >= CONF_THRESHOLD) 必须 < 30% —— **分母是全部负样本**，被守卫拒掉的记为
  "未给标签"，不算命中（早先版本把被拒样本从分母剔掉，会让整类被拒的类别在 1 条残留上
  显示 100%，是假的）。
反方向必须同时测：真实散文不能被拒（in-domain val/test 误拒率≈0）。

跑三块，打印 + 落 docs/gate6_openness.json：
  1. 按负样本类统计 share / attempted / 中位置信度 / 拒识原因
  2. 信号分布（语言比/字母比/词表覆盖度/logit margin）——解释为什么形态守卫比
     "调高置信度阈值"更对路（softmax 总会给某个类高分）
  3. in-domain 误拒率与准确率变化

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/gate6_openness_eval.py
"""
import io
import json
import os
import sys
from collections import Counter

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import genre_router as G  # noqa: E402

NEG = "D:/ai_train/data/gate6_neg/negatives.jsonl"
VAL = "D:/ai_train/data/genre_v8/val.jsonl"
TEST = "D:/ai_train/data/genre_v8/test.jsonl"
OUT = os.path.join(REPO, "docs", "gate6_openness.json")
CONF = G.CONF_THRESHOLD


def read_jsonl(p):
    out = []
    with io.open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def summarize(items):
    """分母 = 全部样本；被守卫拒掉的记为"未给标签"，不是命中。"""
    hits, confs = 0, []
    reasons = Counter()
    for it in items:
        r = G.detect_genre(it["text"])
        if r["genre"] == "unknown":
            reasons[r.get("reason") or "unknown"] += 1
            continue
        confs.append(r["confidence"])
        if r["confidence"] >= CONF:
            hits += 1
    n = max(1, len(items))
    attempted = len(confs)
    return {"n": len(items), "hits": hits, "share": round(hits / n, 4),
            "attempted": attempted,
            "share_of_attempted": round(hits / attempted, 4) if attempted else 0.0,
            "median_conf": round(float(np.median(confs)), 4) if confs else 0.0,
            "reject_reasons": dict(reasons)}


def signals(text):
    """候选拒识信号（阈值一律在 in-domain val 上定，不用负样本定阈）"""
    m = G._load()
    letters = [c for c in text if c.isalpha()]
    latin = sum(1 for c in letters if c.isascii())
    nonspace = [c for c in text if not c.isspace()] or [""]
    g = G._ngrams(text, m)
    km = m["keymap"]
    types = set(g)
    cov = (sum(1 for x in types if x in km) / len(types)) if types else 0.0
    tf = {}
    for x in g:
        tf[x] = tf.get(x, 0) + 1
    vec = np.zeros(len(m["keys"]), dtype=np.float64)
    for x, c in tf.items():
        j = km.get(x)
        if j is None:
            continue
        v = 1.0 + np.log(c) if m["sublinear"] else float(c)
        vec[j] = v * (m["idf"][j] if m["use_idf"] else 1.0)
    nrm = np.linalg.norm(vec)
    if nrm > 0:
        vec /= nrm
    sc = np.sort(m["coef"] @ vec + m["intercept"])[::-1]
    return {"latin_ratio": round(latin / len(letters), 4) if letters else 0.0,
            "alpha_ratio": round(len(letters) / len(nonspace), 4),
            "coverage": round(cov, 4), "margin": round(float(sc[0] - sc[1]), 4)}


def main():
    negs = read_jsonl(NEG)
    val = read_jsonl(VAL)
    test = read_jsonl(TEST)
    cats = {}
    for r in negs:
        cats.setdefault(r["category"], []).append(r)

    report = {"conf_threshold": CONF, "negatives_file": NEG,
              "guard": "genre_router: 语言守卫 + _form_guard(碎片/表格/对白/JSON/代码)",
              "generated": "2026-12-14T06:00+08:00 cron review #7",
              "categories": {}, "indomain": {}, "signals": {}}

    print("== 门禁6 负样本（分母=全部负样本）==")
    tot_hits = tot = 0
    for cat, items in sorted(cats.items()):
        s = summarize(items)
        report["categories"][cat] = s
        tot_hits += s["hits"]
        tot += s["n"]
        print("  %-22s n=%3d share=%6.2f%%  attempted=%3d (其中 %6.2f%%)  median=%.3f  拒:%s"
              % (cat, s["n"], 100 * s["share"], s["attempted"],
                 100 * s["share_of_attempted"], s["median_conf"], s["reject_reasons"]))
    overall = round(tot_hits / max(1, tot), 4)
    report["overall"] = {"n": tot, "hits": tot_hits, "share": overall}
    print("  %-22s n=%3d share=%6.2f%%" % ("ALL", tot, 100 * overall))

    print("== in-domain（真实散文不能拒）==")
    for name, rows in (("val", val), ("test", test)):
        rej = Counter()
        for r in rows:
            g = G._form_guard(r["text"])
            if g:
                rej[g] += 1
        kept = [r for r in rows if not G._form_guard(r["text"])]
        acc_b = np.mean([G.detect_genre(r["text"])["genre"] == r["top"] for r in rows])
        acc_a = np.mean([G.detect_genre(r["text"])["genre"] == r["top"] for r in kept])
        n = len(rows)
        report["indomain"][name] = {"n": n, "rejected": dict(rej), "n_kept": len(kept),
                                    "false_reject_rate": round((n - len(kept)) / n, 4),
                                    # acc_all: 被守卫拒掉的也算错（保守口径，含守卫代价）
                                    # acc_kept: 只统计守卫放行的样本；与"守卫上线前"的准确率对比就用这个
                                    "acc_all_incl_rejects": round(float(acc_b), 4),
                                    "acc_kept": round(float(acc_a), 4)}
        print("  %-5s n=%3d 误拒 %.2f%% (%s)  准确率(放行样本) %.4f  含拒识记错 %.4f"
              % (name, n, 100 * (n - len(kept)) / n, dict(rej), acc_a, acc_b))

    print("== 信号分布（中位数；解释为什么不拿置信度当拒识）==")
    for cat, items in sorted(cats.items()):
        sg = [signals(it["text"]) for it in items[:80]]
        med = {k: round(float(np.median([x[k] for x in sg])), 4) for k in sg[0]}
        report["signals"][cat] = med
        print("  %-22s %s" % (cat, med))
    sgv = [signals(r["text"]) for r in val]
    medv = {k: round(float(np.median([x[k] for x in sgv])), 4) for k in sgv[0]}
    report["signals"]["_indomain_val"] = medv
    print("  %-22s %s" % ("indomain_val", medv))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    io.open(OUT, "w", encoding="utf-8", newline="\n").write(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("wrote", OUT)

    fr = report["indomain"]["val"]["false_reject_rate"]
    ok = overall < 0.30 and fr < 0.01
    print("门禁6(新口径) share=%.2f%% / val误拒=%.2f%% -> %s"
          % (100 * overall, 100 * fr, "PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
