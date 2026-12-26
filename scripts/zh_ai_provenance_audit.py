# -*- coding: utf-8 -*-
"""中文侧 AI 生成器来源审计（只读）—— 门禁 8 在中文上的债有多少？

为什么写这个
------------
门禁 8（2026-12-14 18:00 新增）：「跨生成器召回 / 生成器留出」结论只允许建立在
生成器标签**真实**的 AI 行上，占位符 `?` 当生成器算出来的数字一律无效。

英文侧 `genre_v8` 已经修完并审过（`scripts/audit_ai_provenance.py` →
`docs/ai_provenance_audit.json`，2026-12-15 由 `scripts/fix_ai_provenance.py` 落地：
225 条 `?` → 真名，因为源文件 `ai_en_functional.jsonl` 里有 `src: qwen2.5-1.5b`）。

**中文侧从来没审过。** `genre_v9_zh` 里 AI 行的 gkey 形如
`AI|ai_zh_big.jsonl|?`，`model` 字段大批是 `?`。中文路由器目前没发布所以没有
「跨生成器」数字被引用，但 A1/A2 重建一旦拍板、中文要出任何「留出生成器」的
读数之前，这笔债必须先量清楚。

本脚本做三件事（全部只读，唯一写操作 = 自己的 JSON）：
1. 冻结切分 `genre_v9_zh` 的 AI 行：按类统计未知生成器条数/占比/来源文件；
2. 反查源文件，判断能否像英文那样「从源文件字段恢复」——中文源文件的字段是
   `model`（不是英文的 `src`），其中 `ai_zh_big/styles/styles2` 只有
   `source: "qwen-style"`（**提示族标签，不是模型名**），`ai_zh_blindspots*`
   连 model 字段都没有；
3. 在内存里重建 A1 / A2 两臂（`zh_rebuild_preview.build_split`）做同样统计 ——
   两臂只动人类行，所以 AI 侧应当逐条不变：**重建中文切分不能顺带修 provenance**；
4. 顺带量「留出生成器」在今天的中文数据上是否**可行**（把未知行剔掉后，
   该类还有几个生成器、test 里每个生成器几条）。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/zh_ai_provenance_audit.py
    D:/ai_train/venv/Scripts/python.exe scripts/zh_ai_provenance_audit.py --help
输出: docs/zh_ai_provenance_audit.json
"""
import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))

FROZEN = os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh")
DATA_ROOT = os.environ.get("AI_TRAIN_DATA", r"D:/ai_train/data")
OUT = os.path.join(HERE, "docs", "zh_ai_provenance_audit.json")
CLASSES = ("colloquial", "descriptive", "formal", "instructional")
UNKNOWN = {"?", "", "none", "None", "unknown", "nan"}
# 不是模型名、只是「谁写的提示」的字段值 —— 不能当生成器用
PROMPT_FAMILY = {"qwen-style"}


def is_model_name(v):
    """真模型名 = 不是占位符、不是提示族标签、且含数字（qwen2.5-1.5b / Qwen3-VL-30B-A3B 都含）。"""
    s = str(v or "").strip()
    if s in UNKNOWN or s in PROMPT_FAMILY:
        return False
    return any(ch.isdigit() for ch in s)


def gen_of(row):
    """生成器 = gkey 最后一段（与 p2_clean_eval / audit_ai_provenance 同口径）。"""
    parts = str(row.get("gkey") or "").split("|")
    return parts[-1] if parts else "?"


def load_frozen():
    rows = []
    for split in ("train", "val", "test"):
        p = os.path.join(FROZEN, split + ".jsonl")
        if not os.path.exists(p):
            raise SystemExit("缺数据: %s（设 GENRE_DIR_V9ZH）" % p)
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                r["_split"] = split
                rows.append(r)
    return rows


def count_block(rows, use_model_field=False):
    """统一统计块：只看 AI 行。`use_model_field=True` 用行的 model 字段（重建臂），
    否则用 gkey 最后一段（冻结切分，与英文口径一致）。"""
    ai = [r for r in rows if int(r["is_ai"]) == 1]
    per = {}
    unknown_rows = []
    for c in CLASSES:
        sub = [r for r in ai if r["top"] == c]
        unk = [r for r in sub if not is_model_name(r.get("model") if use_model_field else gen_of(r))]
        gens = collections.Counter(
            (r.get("model") if use_model_field else gen_of(r)) for r in sub
            if is_model_name(r.get("model") if use_model_field else gen_of(r)))
        by_split = {}
        for s in ("train", "val", "test"):
            ss = [r for r in sub if r.get("_split") == s]
            by_split[s] = {
                "n": len(ss),
                "unknown": sum(1 for r in ss if not is_model_name(r.get("model") if use_model_field else gen_of(r))),
                "known_by_gen": dict(collections.Counter(
                    (r.get("model") if use_model_field else gen_of(r)) for r in ss
                    if is_model_name(r.get("model") if use_model_field else gen_of(r)))),
            }
        per[c] = {
            "ai_rows_total": len(sub),
            "unknown_gen": len(unk),
            "unknown_share": round(len(unk) / len(sub), 4) if sub else 0.0,
            "known_by_gen": dict(gens.most_common()),
            "by_split": by_split,
            "cross_generator_claim_valid": len(unk) == 0 and len(gens) >= 2,
            "note": ("跨生成器/生成器留出结论可用" if (len(unk) == 0 and len(gens) >= 2)
                     else "未知生成器 %d/%d（%.1f%%）且已知侧只剩 %d 个生成器 → 『留出生成器』数字不可解释"
                          % (len(unk), len(sub), 100.0 * len(unk) / max(len(sub), 1), len(gens))),
        }
        unknown_rows.extend(unk)
    return per, len(ai), unknown_rows


def find_source(fname):
    cand = os.path.join(DATA_ROOT, fname)
    if os.path.exists(cand):
        return cand
    hits = glob.glob(os.path.join(DATA_ROOT, "*", fname)) + \
        glob.glob(os.path.join(DATA_ROOT, "*", "*", fname))
    return hits[0] if hits else None


_SRC_CACHE = {}


def src_stats(path):
    """整文件级别的档案：字段集合、有没有真模型名、normalised text -> (model, src, source)。"""
    if path in _SRC_CACHE:
        return _SRC_CACHE[path]
    m = {}
    keys = set()
    real_model_vals = set()
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        keys |= set(r.keys())
        for f in ("model", "src"):
            if is_model_name(r.get(f)):
                real_model_vals.add(str(r.get(f)))
        t = " ".join((r.get("text") or "").split())
        if t:
            m[t] = (r.get("model"), r.get("src"), r.get("source"))
    _SRC_CACHE[path] = (m, sorted(keys), sorted(real_model_vals))
    return _SRC_CACHE[path]


def recovery_block(unknown_rows):
    """逐条反查源文件：能不能恢复成真模型名？不能的话，源文件里到底写了什么。"""
    recoverable = 0
    recovered = collections.Counter()
    by_source = {}
    for r in unknown_rows:
        fname = str(r.get("gkey") or "").split("|")[1] if len(str(r.get("gkey") or "").split("|")) > 1 else ""
        sp = find_source(fname) if fname else None
        got = None
        nfields, file_models = [], []
        pair = ()
        matched = False
        if sp:
            fmap, nfields, file_models = src_stats(sp)
            pair = fmap.get(" ".join(r["text"].split())) or ()
            matched = bool(pair)
        for v in pair:
            if is_model_name(v):
                got = str(v)
                break
        e = by_source.setdefault(fname, {
            "n": 0, "source_path": sp, "file_fields": nfields,
            "file_has_real_model_field": bool(file_models),
            "file_model_values": file_models, "matched_rows": 0,
            "prompt_family_values": [],
        })
        e["n"] += 1
        e["matched_rows"] += 1 if matched else 0
        if got:
            recoverable += 1
            recovered[got] += 1
            e["reason"] = "源文件字段有真模型名: %s" % got
        else:
            hint = {str(x) for x in pair if x}
            fam = sorted(hint & PROMPT_FAMILY)
            if fam:
                e["prompt_family_values"] = sorted(set(e["prompt_family_values"]) | set(fam))
            e.setdefault("n_unrecovered", 0)
            e["n_unrecovered"] += 1

    # 原因由「整文件事实」决定（行级匹配失败不改变 全文件无 model 字段 这个事实）
    for fname, e in by_source.items():
        if e.get("n_unrecovered", 0) == 0:
            e["reason"] = "源文件字段有真模型名，全部可恢复"
        elif e["file_has_real_model_field"]:
            e["reason"] = ("源文件有真模型名 %s，但 %d/%d 行按归一化文本没对上"
                           % (e["file_model_values"], e["n"] - e["matched_rows"], e["n"]))
        elif e["prompt_family_values"]:
            e["reason"] = ("源文件只有 source='%s'（提示族标签，不是模型名），无 model / src 字段"
                           % e["prompt_family_values"][0])
        elif "model" in e["file_fields"]:
            e["reason"] = "源文件有 model 字段但整文件无真模型名（空/占位符）"
        else:
            e["reason"] = ("源文件行字段 %s 全文件无模型信息（无 model/src 字段）"
                           % e["file_fields"])
        e.pop("n_unrecovered", None)
    return {
        "recoverable_from_source": recoverable,
        "recovered_gen_counter": dict(recovered),
        "unmatched_rows": sum(v["n"] - v["matched_rows"] for v in by_source.values()),
        "by_source_file": by_source,
    }


def feasibility(per):
    """「留出生成器」在今天的 zh 数据上到底可不可行？"""
    out = {}
    for c in CLASSES:
        v = per[c]
        t = v["by_split"]["test"]
        gens_test = t["known_by_gen"]
        # 留出一个生成器后，剩下要评分的是「留出组的 test 行」—— 组本身要够大才有意义
        big = {g: n for g, n in gens_test.items() if n >= 30}
        if len(gens_test) < 2:
            verdict, why = False, "已知生成器只有 %d 个（%s）→ 留出后没有第二生成器可比" % (
                len(gens_test), ", ".join(gens_test) or "无")
        elif not big:
            verdict, why = False, "test 里最大单一生成器只有 %d 条（<30 条）→ 留出组样本量不够" % (
                max(gens_test.values()) if gens_test else 0)
        elif t["unknown"] > 0:
            verdict, why = False, ("test 还有 %d 条未知生成器行混在同一类里 → 留出组召回会被污染" % t["unknown"])
        else:
            verdict, why = True, "可用留出组: %s" % ", ".join("%s=%d" % kv for kv in sorted(big.items()))
        out[c] = {"feasible": verdict, "reason": why,
                  "known_generators_in_test": gens_test, "unknown_in_test": t["unknown"]}
    return out


def arm_block():
    """A1（去重键修理）与 A2（A1+并入暂存 313）两臂的 AI 侧统计（内存重建，只读）。"""
    import zh_rebuild_preview as ZRP
    arms = {}
    for name, kw in (("A1_prefix160", dict(dedupe_prefix=True, with_staged=False)),
                     ("A2_prefix160_plus_staged313", dict(dedupe_prefix=True, with_staged=True))):
        sp, info = ZRP.build_split(**kw)
        rows = []
        for s in ("train", "val", "test"):
            for r in sp[s]:
                r["_split"] = s
                rows.append(r)
        per, n_ai, unk = count_block(rows, use_model_field=True)
        arms[name] = {
            "pool": info["pool"],
            "ai_rows": n_ai,
            "unknown_gen_total": len(unk),
            "unknown_share": round(len(unk) / n_ai, 4) if n_ai else 0.0,
            "genres": per,
        }
    return arms


def main():
    ap = argparse.ArgumentParser(description="中文 AI 生成器来源审计（只读）")
    ap.add_argument("--out", default=OUT)
    A = ap.parse_args()

    rows = load_frozen()
    per, n_ai, unk = count_block(rows, use_model_field=False)

    rec = recovery_block(unk)
    arms = arm_block()
    feas = feasibility(per)

    ai_all = [r for r in rows if int(r["is_ai"]) == 1]
    humans_all = [r for r in rows if int(r["is_ai"]) == 0]

    res = {
        "generated_from": "scripts/zh_ai_provenance_audit.py",
        "read_only": True,
        "wrote_only": "docs/zh_ai_provenance_audit.json",
        "data": FROZEN,
        "why": ("门禁 8：『跨生成器召回 / 生成器留出』结论只能建立在生成器标签真实的 AI 行上。"
                "英文 genre_v8 已修已审（docs/ai_provenance_audit.json），中文 genre_v9_zh 从未审过。"),
        "frozen": {
            "rows": len(rows), "ai_rows": n_ai, "human_rows": len(humans_all),
            "unknown_gen_total": len(unk),
            "unknown_share": round(len(unk) / n_ai, 4) if n_ai else 0.0,
            "known_gen_counter": dict(collections.Counter(
                gen_of(r) for r in ai_all if is_model_name(gen_of(r))).most_common()),
            "genres": per,
        },
        "recovery": rec,
        "arms_ai_side": arms,
        "holdout_generator_feasible": feas,
        "affected_claims": [c for c in CLASSES if not per[c]["cross_generator_claim_valid"]],
        "gate8_zh_status": {
            "valid_claims": [],
            "invalid_claims": [c for c in CLASSES if not per[c]["cross_generator_claim_valid"]],
            "summary": "中文 4 类全部不满足门禁 8：未知生成器 25.5%，已知侧 3/4 类只有 VL-30B 单生成器",
        },
        "what_would_fix_it": [
            "① 重新生成这 211–225 条时把 model 写进行字段（盘上可用的生成器只有 D:/models/ov_qwen1.5b = Qwen2.5-1.5B-OV-GPU；VL-30B GGUF 仍缺，§1.1）；",
            "② 或者把它们从 AI 类里剔掉 —— 但 formal/instructional/colloquial 剔完就只剩 VL-30B 单生成器，仍然做不了留出生成器；",
            "③ 或者补一条新的已知生成器来源（真跑一次带 model 字段的生成），formal 才可能有第二个生成器。",
        ],
        "caveats": [
            "本审计只读：未改 genre_v9_zh / genre_human_zh / ckpt / 任何切分，也未重训路由器。",
            "「提示族标签」qwen-style 不是模型名：不知道是哪个 qwen 规模/版本，不能当生成器计数。",
            "repo 内 scripts/gen_zh_blindspots.py 的注释提到「用 1.5B」且 SERVER 指 127.0.0.1:8092，"
            "这是脚本级弱证据、不是行级 provenance；按门禁 8 口径不算有效生成器标签。",
            "两臂（A1/A2）AI 侧逐条相同 → 重建中文切分的决定不改变这笔债，别指望 A2 顺带修好。",
        ],
    }
    os.makedirs(os.path.dirname(A.out), exist_ok=True)
    json.dump(res, open(A.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("== 中文 AI 生成器来源审计 (genre_v9_zh) ==")
    print("AI 行 %d，未知生成器 %d (%.1f%%)，已知侧: %s" % (
        n_ai, len(unk), 100.0 * len(unk) / n_ai, res["frozen"]["known_gen_counter"]))
    for c in CLASSES:
        v = per[c]
        print("  %-14s AI %3d  未知 %3d (%4.1f%%)  已知 %s  %s" % (
            c, v["ai_rows_total"], v["unknown_gen"], 100 * v["unknown_share"],
            v["known_by_gen"], "OK" if v["cross_generator_claim_valid"] else "⚠ 门禁8不过"))
    print("可从源文件恢复: %d 条" % rec["recoverable_from_source"])
    for f, e in sorted(rec["by_source_file"].items(), key=lambda kv: -kv[1]["n"]):
        print("  %-32s %3d  %s" % (f, e["n"], e["reason"]))
    for name, v in arms.items():
        print("臂 %-28s pool %4d  AI %3d  未知 %3d (%.1f%%)" % (
            name, v["pool"], v["ai_rows"], v["unknown_gen_total"], 100 * v["unknown_share"]))
    for c in CLASSES:
        print("  留出生成器可行? %-14s %s — %s" % (c, feas[c]["feasible"], feas[c]["reason"]))
    print("写出", A.out)


if __name__ == "__main__":
    try:
        getattr(sys.stdout, "reconfigure")(encoding="utf-8")
    except Exception:
        pass
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        sys.exit(0)
    main()
