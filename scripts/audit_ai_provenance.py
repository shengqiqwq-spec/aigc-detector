# -*- coding: utf-8 -*-
"""AI 侧生成器来源审计（只读）—— 哪些"跨生成器"结论其实是无效的？

背景（2026-12-14 18:00 回检#9 发现）
----------------------------------
skill 的硬规则是"AI 类必须包含多个生成器，并且要在一个**留出的生成器**上量召回"。
p2_clean_eval.py 用 `gkey.split("|")[-1]` 当生成器名来做这件事。但 genre_v8 里
`AI|ai_en_functional.jsonl|?` 这一批（train 190 条：formal 162 / instructional 28；
test 53 条：formal 44 / instructional 9）**生成器字段是 "?"**，而源文件
`D:/ai_train/data/ai_en_functional.jsonl` 里明明写着 `src: qwen2.5-1.5b`。

后果：
* 对 formal 来说 test AI 里 44/53 是 "?"、9 条是 Qwen3-VL-30B → "留出最常见生成器"
  实际留出的是 "?"（一个占位符），跨生成器召回数字没有意义；
* instructional 同理（9/13 是 "?"）；
* descriptive 不受影响（全部带真实生成器标签），所以 descriptive 的发布依据仍然成立。

本脚本只读 v8 三个切分 + 反查源文件，**不改任何数据文件、不重切分**。
（2026-12-15 已由 scripts/fix_ai_provenance.py 落地修复：只把 AI 行 gkey 的生成器位换成真名。
 §1.16 预演已证明每源文件单生成器 → 切分逐行不变，所以不是重切分。修完本脚本应报 0 未知。）

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/audit_ai_provenance.py
输出: docs/ai_provenance_audit.json
"""
import collections
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
DATA_ROOT = os.environ.get("AI_TRAIN_DATA", r"D:/ai_train/data")
OUT = os.path.join(ROOT, "docs", "ai_provenance_audit.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
UNKNOWN = {"?", "", "none", "None", "unknown"}


def load(split):
    p = os.path.join(D, split + ".jsonl")
    if not os.path.exists(p):
        raise SystemExit("缺数据: %s（设 GENRE_DIR_V8）" % p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def find_source(fname):
    """在 D:/ai_train/data 及其一层子目录里找源文件。"""
    cand = os.path.join(DATA_ROOT, fname)
    if os.path.exists(cand):
        return cand
    hits = glob.glob(os.path.join(DATA_ROOT, "*", fname)) + \
        glob.glob(os.path.join(DATA_ROOT, "*", "*", fname))
    return hits[0] if hits else None


_SRC_CACHE = {}


def src_map(path):
    """normalised text -> src 字段（只在拿不到生成器时才建, 避免全量加载）。"""
    if path in _SRC_CACHE:
        return _SRC_CACHE[path]
    m = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        t = " ".join((r.get("text") or "").split())
        if t:
            m[t] = str(r.get("src") or "?")
    _SRC_CACHE[path] = m
    return m


def main():
    rows = []
    for split in ("train", "val", "test"):
        for r in load(split):
            r["_split"] = split
            rows.append(r)

    per = collections.defaultdict(lambda: collections.Counter())
    unknown_rows = []
    for r in rows:
        if r["is_ai"] != 1:
            continue
        parts = r["gkey"].split("|")
        gen = parts[-1] if parts else "?"
        fname = parts[1] if len(parts) > 1 else ""
        known = gen not in UNKNOWN
        per[(r["top"], r["_split"])]["known" if known else "unknown"] += 1
        per[(r["top"], r["_split"])][gen] += 1
        if not known:
            # 反查源文件: 生成器到底是哪个模型？
            sp = find_source(fname) if fname else None
            got = src_map(sp).get(" ".join(r["text"].split())) if sp else None
            unknown_rows.append(dict(genre=r["top"], split=r["_split"], source_file=fname,
                                     source_path=sp, recovered_gen=got,
                                     recoverable=bool(got and got not in UNKNOWN)))

    genres = {}
    for g in GENRES:
        tot = sum(1 for r in rows if r["is_ai"] == 1 and r["top"] == g)
        unk = sum(1 for r in unknown_rows if r["genre"] == g)
        by_split = {s: dict(per[(g, s)]) for s in ("train", "val", "test")}
        genres[g] = {
            "ai_rows_total": tot,
            "unknown_gen": unk,
            "unknown_share": round(unk / tot, 4) if tot else 0.0,
            "by_split": by_split,
            "cross_generator_claim_valid": unk == 0,
            "note": ("跨生成器/生成器留出结论可用" if unk == 0 else
                     "部分 AI 行生成器缺失, 『留出生成器』结论不可解释（需先修 provenance）"),
        }

    recovered = collections.Counter(x["recovered_gen"] for x in unknown_rows if x["recoverable"])
    res = {
        "generated_from": "scripts/audit_ai_provenance.py",
        "data": D, "ai_rows": sum(v["ai_rows_total"] for v in genres.values()),
        "genres": genres,
        "unknown_gen_total": len(unknown_rows),
        "recoverable_from_source": sum(1 for x in unknown_rows if x["recoverable"]),
        "recovered_gen_counter": dict(recovered),
        "affected_claims": [g for g, v in genres.items() if not v["cross_generator_claim_valid"]],
        "why_not_fixed_here": ("2026-12-15 已由 scripts/fix_ai_provenance.py 落地修复（§1.16 预演证明"
                               "每源文件单生成器 → 切分逐行不变, 不是重切分）; 本脚本只做只读审计, "
                               "不写数据文件"),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("== AI 生成器来源审计 (genre_v8) ==")
    for g in GENRES:
        v = genres[g]
        flag = "OK" if v["cross_generator_claim_valid"] else "⚠ 结论无效"
        print("%-14s AI %4d  未知生成器 %3d (%5.1f%%)  %s" %
              (g, v["ai_rows_total"], v["unknown_gen"], 100 * v["unknown_share"], flag))
    print("未知生成器共 %d 条, 其中 %d 条可从源文件 src 字段反查出: %s" %
          (len(unknown_rows), res["recoverable_from_source"], dict(recovered)))
    print("影响结论: %s" % (", ".join(res["affected_claims"]) or "无"))
    print("写出", OUT)


if __name__ == "__main__":
    if "--help" in sys.argv:
        print(__doc__)
        sys.exit(0)
    main()
