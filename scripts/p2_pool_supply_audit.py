# -*- coding: utf-8 -*-
"""只读盘点『已在本地磁盘上的候选池』还剩多少没用上的样本（回检#15）

背景：§1.17 / §1.20 量出三个缺口（都卡在等主人拍板，不是等采集）：
  * descriptive 人类 test 59 条、1 误报 → 「误报≤5%」要统计成立需 ≥110 条（补 ≥51）
  * instructional AI test 13 条 → 按 test 占比需池内补 AI +79
  * colloquial AI test 16 条、全池唯一生成器 VL-30B → 补 +56 且必须第二生成器
  * formal 真人多样性（§1.14 D：判死原因是 oof→test 阈值迁移，加 AI 无用）

本脚本**只读**：按 build_genre_v7.py 的同一规则（clean、len>=40、md5 去重、同一
FINE2TOP 映射、AI 生成器名用 model/src 真名 = provenance 修复后的口径）在内存里重建
候选池，再与磁盘上的 genre_v8/(train|val|test).jsonl 逐条按归一化文本对账，
回答一件事：**这些缺口能不能靠已经躺在 D:/ai_train/data 里的行补上，而不用新采集？**

输出 docs/p2_pool_supply_audit.json。不写数据、不改 genre_v8、不训练。
"""
import collections
import glob
import hashlib
import json
import os
import re
import sys

D = r"D:\ai_train\data"
V8 = os.path.join(D, "genre_v8")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs",
                   "p2_pool_supply_audit.json")

FINE2TOP = {
    "公文通知": "formal", "内部邮件": "formal", "会议纪要": "formal", "求职信": "formal",
    "正式": "formal", "个人观点": "formal", "教师评语": "formal", "memo": "formal",
    "minutes": "formal", "support": "formal", "support_reply": "formal", "writing": "formal",
    "workplace": "formal", "politics": "formal",
    "微博吐槽": "colloquial", "朋友圈动态": "colloquial", "口语": "colloquial",
    "知乎回答": "colloquial", "点评短评": "colloquial", "论坛求助": "colloquial",
    "casual_post": "colloquial", "forum_post": "colloquial", "social_post": "colloquial",
    "personal_opinion": "colloquial", "casual_chat": "colloquial",
    "教程": "instructional", "学习方法": "instructional", "guide": "instructional",
    "how_to": "instructional", "问答回复": "instructional", "stackoverflow": "instructional",
    "superuser": "instructional", "unix": "instructional", "cooking": "instructional",
    "通俗": "descriptive", "产品介绍": "descriptive", "旅游攻略": "descriptive",
    "影评": "descriptive", "marketing": "descriptive", "客服话术": "descriptive",
    "产品评论": "descriptive", "简历自评": "descriptive", "meeting_notes": "descriptive",
    "product_review": "descriptive", "short": "descriptive", "review": "descriptive",
    "photo": "descriptive", "travel": "descriptive", "movies": "descriptive",
}


def clean(t):
    t = re.sub(r"^```.*?\n", "", t)
    t = re.sub(r"```", "", t)
    return t.replace("**", "").strip()


def h(t):
    return hashlib.md5(t.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def build_candidates():
    """与 build_genre_v7.py 同顺序、同规则，只统计不采样。"""
    seen = set()
    ai, human = [], []
    for f in sorted(glob.glob(os.path.join(D, "ai_*.jsonl"))):
        base = os.path.basename(f)
        if "en_" not in base:
            continue
        for line in open(f, encoding="utf-8", errors="ignore"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            lab = d.get("genre") or d.get("style")
            top = FINE2TOP.get(lab) or FINE2TOP.get(d.get("model", ""))
            if not top:
                continue
            t = clean(d.get("text") or "")
            if len(t) < 40:
                continue
            k = h(t)
            if k in seen:
                continue
            seen.add(k)
            gen = d.get("model") or d.get("src") or "?"   # provenance 修复后的口径
            ai.append({"top": top, "text": t, "file": base, "gen": gen})

    for f in sorted(glob.glob(os.path.join(D, "genre_human", "en", "raw_*.jsonl"))):
        site = os.path.basename(f).replace("raw_", "").replace(".jsonl", "")
        top = FINE2TOP.get(site)
        if not top:
            continue
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            t = clean(d["text"])
            if len(t) < 40:
                continue
            k = h(t)
            if k in seen:
                continue
            seen.add(k)
            human.append({"top": top, "text": t, "source": "se:" + site})

    n_hc3 = 0
    for line in open(os.path.join(D, "hc3_en_real.jsonl"), encoding="utf-8", errors="ignore"):
        if n_hc3 >= 1800:
            break
        try:
            d = json.loads(line)
        except Exception:
            continue
        for a in (d.get("human_answers") or []):
            if not isinstance(a, str):
                continue
            t = clean(a)
            if not (60 <= len(t) <= 1200):
                continue
            k = h(t)
            if k in seen:
                continue
            seen.add(k)
            human.append({"top": "colloquial", "text": t, "source": "hc3"})
            n_hc3 += 1
            if n_hc3 >= 1800:
                break
    return ai, human


def load_v8():
    used_ai = collections.defaultdict(set)
    used_h = collections.defaultdict(set)
    for split in ("train", "val", "test"):
        for line in open(os.path.join(V8, split + ".jsonl"), encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            (used_ai if int(r["is_ai"]) else used_h)[r["top"]].add(norm(r["text"]))
    return used_ai, used_h


# §1.17 / §1.20 已量出的缺口（冻结口径，不在本脚本内重算）
GAP_BUDGET = {
    "descriptive_human_test": {"now": 59, "required": 110, "need": 51,
                               "why": "1 误报下 Wilson 上界≤5% 需 110 条人类 (回检#14 §1.20)"},
    "instructional_ai_test": {"now": 13, "required": 92, "need": 79,
                              "why": "按 test 占比反推池内 AI 60→139 (回检#11 §1.17)"},
    "colloquial_ai_test": {"now": 16, "required": 72, "need": 56,
                           "why": "池内 64→120 且必须第二生成器（现全池唯一 VL-30B）"},
    "formal_human": {"now": None, "required": None, "need": None,
                     "why": "判死原因是 oof→test 阈值迁移，要的是真人多样性，不定量"},
}


def main():
    if not os.path.isdir(V8):
        sys.exit("genre_v8 不存在，跳过（CI 无本地数据）")
    ai, human = build_candidates()
    used_ai, used_h = load_v8()

    report = {"read_only": True, "candidates": {}, "genres": {}, "gap_budget": GAP_BUDGET}
    report["candidates"] = {"ai_rows": len(ai), "human_rows": len(human)}

    for top in ("formal", "instructional", "colloquial", "descriptive"):
        A = [r for r in ai if r["top"] == top]
        H = [r for r in human if r["top"] == top]
        usedA_txt = used_ai.get(top, set())
        usedH_txt = used_h.get(top, set())
        A_used = [r for r in A if norm(r["text"]) in usedA_txt]
        H_used = [r for r in H if norm(r["text"]) in usedH_txt]

        by_gen = collections.Counter(r["gen"] for r in A)
        by_gen_used = collections.Counter(r["gen"] for r in A_used)
        by_src = collections.Counter(r["source"].split(":")[0] for r in H)
        by_src_used = collections.Counter(r["source"].split(":")[0] for r in H_used)

        report["genres"][top] = {
            "ai": {
                "candidates": len(A), "in_v8": len(A_used), "unused": len(A) - len(A_used),
                "by_generator": dict(by_gen),
                "in_v8_by_generator": dict(by_gen_used),
                "unused_by_generator": {g: n - by_gen_used.get(g, 0) for g, n in by_gen.items()},
                "n_generators": len(by_gen),
            },
            "human": {
                "candidates": len(H), "in_v8": len(H_used), "unused": len(H) - len(H_used),
                "by_source": dict(by_src), "in_v8_by_source": dict(by_src_used),
                "unused_by_source": {s: n - by_src_used.get(s, 0) for s, n in by_src.items()},
            },
        }

    # 能用盘上存量补多少 test 行：按 genre_v8 实测 test 占比估算
    import math
    test_share = {}
    for top in ("formal", "instructional", "colloquial", "descriptive"):
        n_test = n_all = 0
        for line in open(os.path.join(V8, "test.jsonl"), encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["top"] == top:
                n_test += 1
        for split in ("train", "val", "test"):
            for line in open(os.path.join(V8, split + ".jsonl"), encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["top"] == top:
                    n_all += 1
        test_share[top] = n_test / n_all if n_all else 0.0
        report["genres"][top]["test_share"] = round(test_share[top], 4)

    report["projected_extra_test_rows"] = {
        top: {
            "human": math.floor(report["genres"][top]["human"]["unused"] * test_share[top] + 0.5),
            "ai": math.floor(report["genres"][top]["ai"]["unused"] * test_share[top] + 0.5),
        }
        for top in report["genres"]
    }
    # 明确写一句结论口径，别让读者拿 floor 估算当承诺
    report["note"] = ("unused 行是磁盘上已存在、按 v7 规则可入池却未被抽中的候选；"
                      "projected_extra_test_rows 是『全部加进去后 test 按当前占比能多出多少行』的估算，"
                      "加行会改变贪心分组 → genre_v8 冻结切分作废，发布数字需在新切分重测（ckpt 不重训）。")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report["genres"], ensure_ascii=False, indent=2))
    print("projected:", json.dumps(report["projected_extra_test_rows"], ensure_ascii=False))
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
