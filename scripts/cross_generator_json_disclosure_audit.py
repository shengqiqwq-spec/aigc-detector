# -*- coding: utf-8 -*-
"""跨生成器披露规则在**机读产物**上的落地审计（回检#72，§1.62）

规则出处：`docs/p2_clean_eval.json` 顶层 `cross_generator_fit_side_note.rule`（回检#67）——
「引用 cross_generator.recall 必须同写 n_keep_ai」。回检#68 只把这条规则扫进了**六份对外文档**
（`tests/test_cross_generator_claim_disclosure_sweep.py` 是逐行窗口扫描，只看 prose），
回检#68 本人修了 2 个 JSON（`p2_clean_eval.json` / `p2_option4_resplit_preview.json`）。

**机读产物本身从来没被扫过。** 本轮扫出来：4 个 JSON 里 8 个 `cross_generator` 块没有 `n_keep_ai`
也没有阈值口径，其中 `p2_colloquial_merge_preview.json` 的 4 个 `specialists_new_split.*.cross_generator`
是**过期产物** —— 它复用的 `p2_option4_resplit_preview.genre_eval()` 在回检#68 被升级成带披露字段，
option4 的 JSON 重跑了、合并预演的 JSON 没重跑（2026-12-16 的旧形状）。重跑后 54 键新增 / 0 改。

本脚本：遍历 `docs/*.json` 每一个「跨生成器声明块」（含 `held_out_generator` 与 `recall` 的 dict），
判定 `disclosed`（带 `n_keep_ai` + 阈值口径）/ `exempt`（写死理由的例外）/ `bare`（裸奔，必须为 0）。

只读：唯一写操作是本脚本自己的 JSON（`--check` 时连它都不写）。
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOCS = os.path.join(ROOT, "docs")
OUT = os.path.join(DOCS, "cross_generator_json_disclosure_audit.json")

# 例外：不是「leave-one-generator-out 的拟合/留出声明」，或有等价披露但字段名不同。
# 每条都必须写理由，否则等于把规则撕了。
EXEMPT = [
    {"file": "p2_colloquial_merge_preview.json", "path": "/cross_generator_transfer",
     "reason": ("冻结模型对暂存 66 条的迁移口径（无拟合动作），拟合侧与阈值写在自有字段里："
                "fit_ai 48 / fit_generators / threshold 0.18 / caveat，等价披露、只是不叫 n_keep_ai")},
    {"file": "p2_provenance_preview.json", "path": "/cross_generator_after_fix/formal",
     "reason": ("修复前预演快照（§1.18 C 明确保留原样，重跑它已无意义：数据已修好）。"
                "该数字已被 p2_clean_eval.json 正式字段取代并与之一致，n_keep_ai 36 记在那里")},
    {"file": "p2_provenance_preview.json", "path": "/cross_generator_after_fix/descriptive",
     "reason": ("同上：修复前预演快照；正式字段在 p2_clean_eval.json，n_keep_ai 27")},
    {"file": "p2_cross_generator_thr_preview.json", "path": "/genres/formal/frozen_claim",
     "reason": ("被比较的「冻结声明」副本；同一文件 genres.formal 父块自带 n_keep_ai / n_keep_human / "
                "cthr_in_sample / cthr_oof / recall_oof")},
    {"file": "p2_cross_generator_thr_preview.json", "path": "/genres/descriptive/frozen_claim",
     "reason": "同上：父块 genres.descriptive 自带 n_keep_ai / cthr_in_sample / cthr_oof / recall_oof"},
    {"file": "p2_cross_generator_thr_preview.json", "path": "/summary/published_claims/formal",
     "reason": "summary 副本（脚本里就是 {g: genres[g]['frozen_claim']}）；披露在同文件 genres.formal"},
    {"file": "p2_cross_generator_thr_preview.json", "path": "/summary/published_claims/descriptive",
     "reason": "同上：披露在同文件 genres.descriptive"},
]

TIMEOUT_FIELDS = ("n_keep_ai", "n_keep", "n_keep_human", "threshold_method",
                  "cthr_in_sample", "cthr_oof", "recall_oof", "recall_drop_pp_oof_minus_in")


def walk_blocks(obj, path=""):
    """产出 (json 路径, dict)：任何含 held_out_generator + recall 的 dict 都是跨生成器声明块。"""
    if isinstance(obj, dict):
        if "held_out_generator" in obj and "recall" in obj:
            yield path, obj
        for k, v in obj.items():
            yield from walk_blocks(v, path + "/" + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk_blocks(v, path + "[%d]" % i)


def is_exempt(fname, path):
    for e in EXEMPT:
        if e["file"] == fname and e["path"] == path:
            return e
    return None


def classify(fname, path, block):
    if "n_keep_ai" in block and ("threshold_method" in block or "threshold_caveat" in block):
        return "disclosed", None
    e = is_exempt(fname, path)
    if e:
        return "exempt", e["reason"]
    return "bare", None


def build():
    files = [f for f in sorted(glob.glob(os.path.join(DOCS, "*.json")))
             if os.path.basename(f) != os.path.basename(OUT)]   # 自己的产物不进扫描（否则首跑/次跑步数不一致）
    blocks = []
    for jf in files:
        fname = os.path.basename(jf)
        with open(jf, encoding="utf-8") as f:
            doc = json.load(f)
        for path, b in walk_blocks(doc):
            status, reason = classify(fname, path, b)
            rec = {"file": fname, "path": path,
                   "held_out_generator": b.get("held_out_generator"),
                   "n": b.get("n"), "recall": b.get("recall"),
                   "status": status}
            if reason:
                rec["reason"] = reason
            for k in TIMEOUT_FIELDS:
                if k in b:
                    rec[k] = b[k]
            blocks.append(rec)

    bare = [b for b in blocks if b["status"] == "bare"]
    exempt = [b for b in blocks if b["status"] == "exempt"]
    disclosed = [b for b in blocks if b["status"] == "disclosed"]

    return {
        "what": ("跨生成器披露规则（引用 cross_generator.recall 必须同写 n_keep_ai + 阈值口径）"
                 "在 docs/*.json 机读产物上的落地审计"),
        "rule_source": "docs/p2_clean_eval.json → cross_generator_fit_side_note.rule（回检#67）",
        "why": ("回检#68 的披露扫描是**逐行窗口扫描六份 prose 文档**，机读产物从未被扫；"
                "本轮扫出 p2_colloquial_merge_preview.json 的 4 个 specialists_new_split.cross_generator "
                "块是 2026-12-16 旧形状（共用的 genre_eval 在 #68 升级为带披露，option4 重跑了、合并预演没重跑）"),
        "read_only": True,
        "not_a_claim": "本文件是披露口径审计，不是能力数字；引用任何 recall 仍须带 n_keep_ai 与 in-sample/oof 双口径",
        "scope": {"json_files_scanned": len(files), "blocks": len(blocks)},
        "counts": {"disclosed": len(disclosed), "exempt": len(exempt), "bare": len(bare)},
        "bare": [{"file": b["file"], "path": b["path"]} for b in bare],
        "exempt": [{"file": b["file"], "path": b["path"], "reason": b["reason"]} for b in exempt],
        "blocks": blocks,
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description="跨生成器披露规则在 docs/*.json 机读产物上的落地审计（只读，只写自己的 JSON）")
    ap.add_argument("--check", action="store_true", help="只校验磁盘上的 JSON 是否等于现算结果，不写文件")
    args = ap.parse_args()

    rep = build()
    print("blocks: %d  disclosed %d / exempt %d / bare %d"
          % (rep["scope"]["blocks"], rep["counts"]["disclosed"],
             rep["counts"]["exempt"], rep["counts"]["bare"]))
    for b in rep["bare"]:
        print("  BARE:", b["file"], b["path"])
    for b in rep["blocks"]:
        if b["status"] == "disclosed":
            print("  ok: %-38s %-52s n=%s recall=%s n_keep_ai=%s cthr %s→%s oof %s"
                  % (b["file"], b["path"], b["n"], b["recall"], b.get("n_keep_ai"),
                     b.get("cthr_in_sample"), b.get("cthr_oof"), b.get("recall_oof")))

    if args.check:
        with open(OUT, encoding="utf-8") as f:
            disk = json.load(f)
        if disk != rep:
            print("CHECK FAILED: docs/cross_generator_json_disclosure_audit.json 与现算结果不一致")
            raise SystemExit(1)
        print("CHECK OK")
        return

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
