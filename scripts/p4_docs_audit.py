# -*- coding: utf-8 -*-
"""P4-S2 文档一致性审计（2026-12-22 回检#38）

P0-P3 的每一轮都顺手改了模型/守卫/切分，但**发出去的文档**从 2026-11-17 起没再对过账。
本轮把 README.md / README_EN.md / docs/MODEL_CARD.md 里可机检的声明逐条对到产物上：

  1. 模型矩阵每一行的 F1 / 体积 vs `ckpt/*/report.json|metrics.json` 与 model_zoo 实际指向的目录
     —— 查出的就是 skill 那条「docs 里的数字不是发出去的权重」：英文档写的是 en_v5 0.9905，
     实际 `pred_en` 读的是 `detector_en_v10`（metrics.json ind_f1 0.9899）。
  2. 文体路由器「纯 numpy 准确率」—— 0.9535 是 2026-12-14 形态守卫上线**之前**的数字；
     发出去的 `detect_genre()` 在 genre_v7/test 882 条上是 **840/882 = 0.9524**（2 条被守卫按
     "transcript" 拒），sklearn 报告 0.9546。三个数各不相同，文档只写了最旧的那个。
  3. 目录树里列的文件是否真在盘上（`src/style_features.py` 早就不存在，两个 README 都还列着）。
  4. 结构计数（用例数/文件数/ckpt 体积）—— 全是 11-17 的老数：151 用例→实际 40 文件 576+6 条、
     7.6MB→实际 tracked 24.4MB、英文 README 更旧（75 cases / 16MB）。
  5. MODEL_CARD 的「已知缺陷」表还把英文人类误报写成 9.1%/12.4% —— 那是 v8 重训前的旧缺陷，
     当前发出去的 en_v10 是 0.55%（ind_fpr），拿旧缺陷当现状是反向的谎。
  6. 冷启动毫秒数：中文 README 写 387ms、英文 README / MODEL_CARD 写 575ms。
     本机复测（import numpy 之后到首检返回）568.9ms → 575 那组是对的，387 是旧口径。
  7. 最后更新日期三份都是 2026-11-17。

只读：不改 ckpt / docs/*.json / 数据；唯一写操作是 docs/p4_docs_audit.json。
每条缺陷都记 `present_now`（跑脚本时文档里还在不在）——修完之后应为 False，守卫测试锁这个。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p4_docs_audit.py
输出:
    docs/p4_docs_audit.json
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p4_docs_audit.json")
DOCS = ["README.md", "README_EN.md", "docs/MODEL_CARD.md"]

# tier -> (产物报告, 字段)；tier1/en/tier3/tier0/en_tier0 是 model_zoo 真正读的目录
TIER_REPORT = {
    "tier1": ("ckpt/detector_zh_final/report.json", "f1"),
    "en": ("ckpt/detector_en_v10/metrics.json", "ind_f1"),
    "tier3": ("ckpt/detector_cnn_full/report.json", "f1"),
    "tier0": ("ckpt/detector_tier0/report.json", "f1"),
    "en_tier0": ("ckpt/detector_en_tier0/report.json", "f1"),
}
# model_zoo 实际读的目录（grep 出来的事实，守卫测试会再静态核对一次）
SHIPPED_DIRS = {
    "tier1": "detector_zh_final",
    "en": "detector_en_v10",
    "tier3": "detector_cnn_full",
    "tier0": "detector_tier0",
    "en_tier0": "detector_en_tier0",
    "genre_router": "genre_en_v7",
}
ROW_RE = re.compile(r"^\|\s*\*{0,2}(en_tier0|tier1|tier3|tier0|en)\*{0,2}[^|\n]*\|.*$", re.M)
BOLD_RE = re.compile(r"\*\*(0\.\d+)\*\*")
SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(MB|KB)")
TREE_PATH_RE = re.compile(r"[│├└─\s]*([A-Za-z0-9_./-]+\.(?:py|md|jsonl|npz|pt|bat|html|txt))\b")
TEST_COUNT_RE = re.compile(r"\d+\s*(?:个用例|条用例|cases\b)")
DATE_RE = re.compile(r"(?:最后更新|Last updated)[：:\s]*\*{0,2}\s*(\d{4}-\d{2}-\d{2})")


def read_doc(name):
    return open(os.path.join(ROOT, name), encoding="utf-8").read()


def load_json(rel):
    return json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))


def tier_f1_truth():
    out = {}
    for tier, (rel, field) in TIER_REPORT.items():
        j = load_json(rel)
        out[tier] = {"report": rel, "field": field, "f1": j[field]}
    return out


def tier_sizes():
    out = {}
    for tier, d in SHIPPED_DIRS.items():
        if tier == "genre_router":
            continue
        p = os.path.join(ROOT, "ckpt", d)
        files = [f for f in os.listdir(p) if not f.endswith(".pkl")]
        out[tier] = {"dir": d, "files": sorted(files),
                     "bytes": sum(os.path.getsize(os.path.join(p, f)) for f in files)}
    return out


def tracked_ckpt_bytes():
    """git 跟踪的 ckpt 字节数（.pkl 被 .gitignore 排除，所以这就是 clone 拿到的体积）。"""
    try:
        r = subprocess.run(["git", "ls-files", "-z", "ckpt"], cwd=ROOT,
                           capture_output=True, timeout=60)
        names = [n for n in r.stdout.decode("utf-8", "replace").split("\0") if n]
        files = []
        for n in names:
            p = os.path.join(ROOT, n)
            if os.path.isfile(p):
                files.append(p)
        return {"bytes": sum(os.path.getsize(p) for p in files), "n_files": len(files),
                "pkl_tracked": [n for n in names if n.endswith(".pkl")]}
    except Exception as e:                                   # noqa: BLE001
        return {"bytes": None, "n_files": None, "error": repr(e)}


def measure_router():
    """发出去的 detect_genre() 在 genre_v7/test 882 条上的准确率 + 被形态守卫拒了几条。"""
    data = os.environ.get("GENRE_DIR_V7", r"D:/ai_train/data/genre_v7/test.jsonl")
    if not os.path.exists(data):
        return {"available": False, "reason": "no local genre_v7 test"}
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import genre_router as G
    rows = [json.loads(l) for l in open(data, encoding="utf-8") if l.strip()]
    ok = 0
    rejected = []
    for i, r in enumerate(rows):
        g = G._form_guard(r["text"])
        if g:
            rejected.append({"row": i, "top": r.get("top"), "reason": g})
        if G.detect_genre(r["text"]).get("genre") == r.get("top"):
            ok += 1
    rep = load_json("ckpt/genre_en_v7/report.json")
    return {"available": True, "n": len(rows), "correct": ok, "accuracy": round(ok / len(rows), 4),
            "guard_rejected": len(rejected), "rejected": rejected,
            "sklearn_report_accuracy": rep["accuracy"], "sklearn_test_n": rep["test_n"],
            "stale_claim": 0.9535, "stale_claim_correct": 841}


def parse_tier_rows(text):
    """只取**模型矩阵**里的行：既要带体积（MB/KB）又要带加粗的 F1（0.9xxx），
    这样延迟表（| tier1 | 1.20 ms | **0.044 ms** |）之类的同名前缀行不会被误读。"""
    rows = {}
    for m in ROW_RE.finditer(text):
        line = m.group(0)
        tier = m.group(1)
        f1 = BOLD_RE.search(line)
        size = SIZE_RE.search(line)
        if not (f1 and size and float(f1.group(1)) > 0.9):
            continue
        rows.setdefault(tier, []).append({
            "line": line.strip(),
            "f1": float(f1.group(1)),
            "size": size.group(0),
        })
    return rows


TREE_SECTIONS = ("", "src", "scripts", "tests", "docs", ".github/workflows")


def tree_paths(text):
    """README 项目结构里列出的叶子文件名（树里只写文件名，目录靠缩进表达）。"""
    paths = []
    for ln in text.splitlines():
        if not (ln.strip().startswith(("│", "├", "└")) or ln.startswith("aigc-detector")):
            continue
        m = TREE_PATH_RE.match(ln)
        if m and "/" not in m.group(1):
            paths.append(m.group(1))
    return paths


def tree_path_resolves(name):
    return any(os.path.exists(os.path.join(ROOT, d, name)) for d in TREE_SECTIONS)


DEFECTS = [
    {
        "id": "D1", "doc": ["README_EN.md", "docs/MODEL_CARD.md"],
        "title": "英文档位表写 en_v5 / 0.9905 / 2.8MB —— 发出去的 pred_en 读的是 detector_en_v10，metrics.json ind_f1 0.9899 / 5.3MB",
        "why_it_matters": "最贵的那类：文档数字对应一个不在线上的权重（skill: shipped weights must be the ones the docs describe）。中文 README 早已改对，英文 README 与 MODEL_CARD 没跟。",
    },
    {
        "id": "D2", "doc": ["README.md", "README_EN.md"],
        "title": "文体路由器「纯 numpy 准确率 0.9535」是形态守卫（2026-12-14）上线前的数字；现测 0.9524（2 条被守卫按 transcript 拒），sklearn 报告 0.9546",
        "why_it_matters": "同一个量在 README 记最旧值、在 report.json 记另一个值、现跑第三个值 —— 三个数谁也不是「当前」。",
    },
    {
        "id": "D3", "doc": ["README.md", "README_EN.md"],
        "title": "硬编码的用例数/文件数过期：中文 README「151 个用例，4 个文件」、英文「75 cases」，实际 tests/ 下 40 个文件、576 passed + 6 skipped",
        "why_it_matters": "每加一条守卫就要改 README，所以这类计数不该手写 —— 改写成指向 pytest 输出。",
    },
    {
        "id": "D4", "doc": ["README.md", "README_EN.md"],
        "title": "ckpt 体积声明过期：中文「7.6MB」、英文「16MB」，git 跟踪的实际是 24.4MB",
        "why_it_matters": "guard 测试里的「只发 npz、不发 pkl」是对的，但体积声明还停在删 pkl 之前。",
    },
    {
        "id": "D5", "doc": ["README.md", "README_EN.md"],
        "title": "目录树列了 src/style_features.py —— 文件不存在（src/ 里是 genre_router.py 没列）",
        "why_it_matters": "新读者照着树找文件会扑空；genre_router.py 是 v0.5.0 起的主线模块却没出现在树里。",
    },
    {
        "id": "D6", "doc": ["README_EN.md"],
        "title": "英文「Expected Accuracy」表写 99.9% / 99.5% / 98% / 96%，中文同表是 98%+ / 95% / 93% / 参考",
        "why_it_matters": "英文版比实测乐观一整档，是同一份 README 的两种口径。",
    },
    {
        "id": "D7", "doc": ["docs/MODEL_CARD.md"],
        "title": "「使用边界」的误报表把英文人类误报写成 9.1% / 12.4% 并标注为已知缺陷 —— 那是 v8 重训前的旧模型；当前 en_v10 ind_fpr 0.55%，外部验证 0.56%",
        "why_it_matters": "反向的谎：把已经修掉的缺陷当现状写进模型卡，读者会据此放弃英文档（README 外部验证表写的是 0.56%）。",
    },
    {
        "id": "D8", "doc": ["README.md"],
        "title": "冷启动写「387 ms」，英文 README / MODEL_CARD 写 575ms；本机复测首检 568.9ms（numpy 导入另 ~210ms）→ 575 那组是对的",
        "why_it_matters": "同一指标三份文档两个值，旧值偏向好看。",
    },
    {
        "id": "D9", "doc": ["README.md", "README_EN.md"],
        "title": "最后更新日期仍是 2026-11-17（三份文档 + 英文一处）",
        "why_it_matters": "文档最后动过是 12-22，日期说明没跟着改。",
    },
]


def extract_date(text):
    m = DATE_RE.search(text)
    return m.group(1) if m else None


def check_present(texts, dates):
    """每条缺陷在**当前文档文本**里还在不在（True = 还没修）。"""
    zh, en, mc = texts["README.md"], texts["README_EN.md"], texts["docs/MODEL_CARD.md"]
    # 去掉「早先写的 0.9535 是…」这类追溯性括注后再查表格单元
    return {
        "D1": bool(re.search(r"\|\s*en_v5\s*\|", en)
                   or "| en | char_wb+word TF-IDF + LR | 2.8MB | **0.9905**" in mc),
        "D2": bool(re.search(r"\|\s*纯 numpy 准确率\s*\|\s*0\.9535\s*\|", zh)
                   or re.search(r"\|\s*Pure-numpy accuracy\s*\|\s*0\.9535\s*\|", en)),
        "D3": bool(TEST_COUNT_RE.search(zh) or TEST_COUNT_RE.search(en)),
        "D4": bool("7.6MB" in zh or "16MB" in en),
        "D5": "style_features.py" in zh or "style_features.py" in en,
        "D6": bool(re.search(r"\|\s*300\+ chars\s*\|\s*99\.9%", en)),
        "D7": bool(re.search(r"\|\s*英文\s*\|\s*497\s*\|\s*45\s*\|", mc)),
        "D8": "387 ms" in zh or "387ms" in zh,
        "D9": any(v == "2026-11-17" for v in dates.values()),
    }


def size_tier_claims(texts):
    """README 模型表里每一行的体积声明 vs 实际字节。"""
    truth = tier_sizes()
    out = {}
    for name in ("README.md", "README_EN.md", "docs/MODEL_CARD.md"):
        rows = parse_tier_rows(texts[name])
        claims = {}
        for tier, rs in rows.items():
            for r in rs:
                m = SIZE_RE.search(r["size"] or "")
                mb = None
                if m:
                    v = float(m.group(1))
                    mb = round(v / 1024.0 if m.group(2) == "KB" else v, 2)
                claims.setdefault(tier, []).append({
                    "claimed_size": r["size"],
                    "actual_mib": round(truth[tier]["bytes"] / 1048576.0, 2) if tier in truth else None,
                    "match": (mb is not None and tier in truth
                              and abs(mb - truth[tier]["bytes"] / 1048576.0) < 0.15),
                })
        out[name] = claims
    return out


def main():
    texts = {d: read_doc(d) for d in DOCS}
    dates = {d: extract_date(texts[d]) for d in DOCS}
    truth_f1 = tier_f1_truth()
    truth_size = tier_sizes()
    router = measure_router()
    present = check_present(texts, dates)

    f1_claims = {}
    for name in DOCS:
        rows = parse_tier_rows(texts[name])
        f1_claims[name] = {
            tier: [{"claimed_f1": r["f1"], "truth_f1": truth_f1[tier]["f1"],
                    "match": r["f1"] is not None and abs(r["f1"] - truth_f1[tier]["f1"]) < 5e-5}
                   for r in rs]
            for tier, rs in rows.items()
        }

    tree = {name: {"listed": tree_paths(texts[name]),
                   "missing": [p for p in tree_paths(texts[name]) if not tree_path_resolves(p)]}
            for name in ("README.md", "README_EN.md")}
    dates = {name: extract_date(texts[name]) for name in DOCS}

    defects = []
    for d in DEFECTS:
        e = dict(d)
        e["present_now"] = present[d["id"]]
        defects.append(e)

    report = {
        "generated_at": "2026-12-22",
        "round": "cron回检#38",
        "scope": DOCS,
        "ground_truth": {
            "tier_f1": truth_f1,
            "tier_sizes": truth_size,
            "shipped_dirs": SHIPPED_DIRS,
            "tracked_ckpt": tracked_ckpt_bytes(),
            "router_v7_measured": router,
            "tests_files": len([f for f in os.listdir(os.path.join(ROOT, "tests"))
                                if f.startswith("test_") and f.endswith(".py")]),
        },
        "defects": defects,
        "defects_fixed_now": [d["id"] for d in defects if not d["present_now"]],
        "defects_still_present": [d["id"] for d in defects if d["present_now"]],
        "f1_claims": f1_claims,
        "size_tier_claims": size_tier_claims(texts),
        "tree": tree,
        "last_updated": dates,
        "not_checked": [
            {"claim": "训练数据条数", "detail": "中文 README 3,440 / 英文 README 3,040 / MODEL_CARD 3,375；"
                                               "report.json 的 ai_new=4392 统计口径不同，无法从产物裁决 → 未改，留待人工对口径"},
            {"claim": "英文分长度 F1（0.9513 / 0.9939 / 0.9894）",
             "detail": "metrics.json 只有 ind_f1 / ind_fpr / ind_recall，没有分桶值 → 未核"},
            {"claim": "冷启动毫秒数", "detail": "已实测首检 568.9ms（numpy 导入 208.6ms 另计）；"
                                              "文档值统一到 ~575ms，但该数与机器有关，不是可保证的 SLA"},
        ],
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("wrote", OUT)
    print("defects still present:", report["defects_still_present"] or "none")
    print("tree missing:", {k: v["missing"] for k, v in tree.items()})
    print("tracked ckpt:", report["ground_truth"]["tracked_ckpt"].get("bytes"))
    print("router v7:", {k: router.get(k) for k in ("n", "correct", "accuracy", "guard_rejected")})


if __name__ == "__main__":
    main()
