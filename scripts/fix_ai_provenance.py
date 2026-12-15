# -*- coding: utf-8 -*-
"""落实 AI provenance 修复: 把 genre_v8 里 AI 行 gkey 的生成器位从 '?' 换成真实 src

背景（§1.15 B / §7 门禁 8）: `ai_en_functional.jsonl`(238 行) 与 `ai_en_func_fresh.jsonl`(29 行)
的源文件里有 `src` 字段，但 build_genre_v8_split.py 没把它写进 gkey 的生成器位，
于是 267 条 AI 行的 gkey 尾巴是占位符 `?`，p2_clean_eval.py 用
`gkey.split("|")[-1]` 当生成器名 → "留出生成器" 留出的是 `?`，formal / instructional
的跨生成器召回（100%(44) / 100%(9)）是假数字。

§1.16 的只读预演（scripts/p2_provenance_preview.py）已证明: 每个源文件恰好只有一个
生成器 → 把最后一个字段从 `?` 换成真名后，排序在文件块内仍按 md5(norm(text)) →
排序键序列逐行不变 → 分组/切分逐行不变（旧 test 574/574 原地、0 泄漏）。

所以本脚本**不是重切分**，只做三件事:
  1. 备份原始 genre_v8 三个 jsonl 到 <GENRE_DIR>_bak_20261215_pre_provenance/（可一行回滚）
  2. 改写 AI 行 gkey 的生成器位（其它字段、行序、切分归属逐字不变）
  3. 用 builder 同一规则在内存里复算切分，断言与现切分逐行相同（不一致就非零退出、不写文件）

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/fix_ai_provenance.py --check   # 只读校验
    D:/ai_train/venv/Scripts/python.exe scripts/fix_ai_provenance.py           # 落地修复
输出: docs/ai_provenance_fix.json
"""
import collections
import hashlib
import json
import os
import random
import re
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(ROOT, "docs", "ai_provenance_fix.json")
BAK = D.rstrip("/\\") + "_bak_20261215_pre_provenance"
UNKNOWN = {"?", "", "none", "None", "unknown"}
SPLITS = ("train", "val", "test")
TGT = {"train": 0.7, "val": 0.1, "test": 0.2}
SEED = 23


def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(split):
    p = os.path.join(D, split + ".jsonl")
    if not os.path.exists(p):
        raise SystemExit("缺数据: %s（设 GENRE_DIR_V8）" % p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def split_of(pool, fixed):
    """与 build_genre_v8_split.py 完全相同的分组+贪心分配（只在内存里）。

    fixed=True 用修复后的 gkey（r['_gk']），False 用现文件里的 gkey。
    """
    groups = collections.defaultdict(list)
    for r in pool:
        n = norm(r["text"])
        g = (r["_gk"] if fixed else r["gkey"])
        groups[g + "|" + h(n)[:8] + "|" + str(int(h(n), 16) % 50)].append(r)
    gk = sorted(groups)
    random.Random(SEED).shuffle(gk)
    sp = {k: [] for k in TGT}
    sz = {k: 0 for k in TGT}
    for k in gk:
        arr = groups[k]
        pick = min(sp, key=lambda s: (sz[s] - TGT[s] * len(pool)) / max(TGT[s] * len(pool), 1))
        sp[pick].extend(arr)
        sz[pick] += len(arr)
    return {id(r): s for s, arr in sp.items() for r in arr}


def main(check_only=False):
    import audit_ai_provenance as audit

    rows = []
    for s in SPLITS:
        for r in load(s):
            r["_split"] = s
            rows.append(r)

    for r in rows:
        gk = r["gkey"]
        if int(r["is_ai"]) == 1:
            parts = gk.split("|")
            gen = parts[-1] if parts else "?"
            if gen in UNKNOWN:
                fname = parts[1] if len(parts) > 1 else ""
                sp = audit.find_source(fname) if fname else None
                got = audit.src_map(sp).get(" ".join(r["text"].split())) if sp else None
                if not got or got in UNKNOWN:
                    raise SystemExit("无法反查生成器: split=%s genre=%s file=%s" % (s, r["top"], fname))
                parts[-1] = got
                r["_gk"] = "|".join(parts)
            else:
                r["_gk"] = gk
        else:
            r["_gk"] = gk  # 人类行原样

    fixed_rows = [r for r in rows if r["_gk"] != r["gkey"]]
    if check_only:
        ok = not fixed_rows
        print("check: %d/%d AI 行仍是占位符生成器 -> %s" %
              (sum(1 for r in rows if int(r["is_ai"]) == 1 and r["gkey"].split("|")[-1] in UNKNOWN),
               sum(1 for r in rows if int(r["is_ai"]) == 1), "OK(已修)" if ok else "需修复"))
        return 0 if ok else 1

    if not fixed_rows:
        print("已经是修复后的状态，无需改写。")
        return 0

    # ---- 切分不变断言（与预演同一规则）: 用修复后的 gkey 复算，必须与现切分逐行相同 ----
    old_map = {id(r): r["_split"] for r in rows}
    new_map = split_of(rows, fixed=True)
    moved = sum(1 for k in old_map if old_map[k] != new_map[k])
    if moved:
        raise SystemExit("修复后切分发生变化 %d/574+ -> 中止, 未写任何文件" % moved)

    # ---- 备份（只在第一次落地时建，避免覆盖原始备份）----
    os.makedirs(BAK, exist_ok=True)
    before_sha = {}
    for s in SPLITS:
        src = os.path.join(D, s + ".jsonl")
        dst = os.path.join(BAK, s + ".jsonl")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        before_sha[s] = sha256(src)

    # ---- 写回（只改 gkey 字段，行序不变）----
    counts = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        if r["_gk"] != r["gkey"]:
            counts[(r["top"], r["_split"])][r["gkey"].split("|")[-1] + " -> " + r["_gk"].split("|")[-1]] += 1
    for s in SPLITS:
        arr = [r for r in rows if r["_split"] == s]
        tmp = os.path.join(D, s + ".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in arr:
                out = {k: v for k, v in r.items() if k not in ("_split", "_gk")}
                if r["_gk"] != r["gkey"]:
                    out["gkey"] = r["_gk"]
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        os.replace(tmp, os.path.join(D, s + ".jsonl"))

    after_sha = {s: sha256(os.path.join(D, s + ".jsonl")) for s in SPLITS}

    # ---- 回读校验: 行数/切分/Label 不变, gkey 里再无 '?' ----
    back = []
    for s in SPLITS:
        for r in load(s):
            r["_split"] = s
            back.append(r)
    assert len(back) == len(rows), (len(back), len(rows))
    assert sum(1 for r in back if int(r["is_ai"]) == 1 and r["gkey"].split("|")[-1] in UNKNOWN) == 0
    assert collections.Counter((r["_split"], r["top"], int(r["is_ai"]), norm(r["text"])) for r in back) == \
        collections.Counter((r["_split"], r["top"], int(r["is_ai"]), norm(r["text"])) for r in rows), \
        "改写改变了切分归属/标签/文本"
    leak = len({norm(r["text"]) for r in back if r["_split"] == "test"} &
               {norm(r["text"]) for r in back if r["_split"] in ("train", "val")})

    res = {
        "generated_from": "scripts/fix_ai_provenance.py",
        "data": D, "backup_dir": BAK,
        "rows_total": len(rows), "fixed_rows": len(fixed_rows),
        "fixed_by_genre_split": {"%s|%s" % k: dict(v) for k, v in sorted(counts.items())},
        "remaining_unknown": 0,
        "split_invariant": True, "rows_moved_by_refix": 0, "leak_check": leak,
        "sha256_before": before_sha, "sha256_after": after_sha,
        "restore_cmd": ("cp %s/%s.jsonl %s/" % (BAK, "%s", D)),
        "note": ("只改 AI 行 gkey 的生成器位（? -> 源文件 src），行序/切分/其它字段不变; "
                 "§1.16 预演已证明切分逐行不变; 回滚: 从 backup_dir 拷回三个 jsonl 即可"),
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("fixed %d rows; split invariant OK; leak=%d; wrote %s" % (len(fixed_rows), leak, OUT))
    return 0


if __name__ == "__main__":
    if "--help" in sys.argv:
        print(__doc__)
        sys.exit(0)
    sys.exit(main(check_only="--check" in sys.argv))
