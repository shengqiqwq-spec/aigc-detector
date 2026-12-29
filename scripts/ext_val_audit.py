# -*- coding: utf-8 -*-
"""README「外部验证」表的落盘复测（回检#69，§1.59）

**为什么查**：`README.md` / `README_EN.md` 的「外部验证（未参与训练的数据）」表有 7 行数字，
`docs/MODEL_CARD.md` 又把它拍平成一句「跨生成器样本（召回 100%）」。整张表**没有任何机读产物**
（回检#68 的遗留审计项），也没写是哪一版权重测的。

本轮做的三件事（只读，唯一写操作 = `docs/ext_val_audit.json`）：

  1. 从 README.md 的表里把 7 行数字解析出来（文档是唯一真源，不抄字面量）；
  2. 对盘上真能找到原始数据的行，用**当前发布权重**（tier1 / en）重测，逐行比对；
  3. 记录表的时间戳与发布权重的时间戳（git 历史），说清「表描述的是不是发出去的权重」。

实测（2026-12-29）：7 行里只有 **1 行**（中文 Qwen3-VL-30B 那 23 条 = `ai_zh_vl30b.jsonl`）
原始数据还在盘上；用当前 tier1 重测是**全部判高**，而表里写的是 22/23 —— 数字见本脚本产出的
JSON。表是 2026-11-20 05:11（`881e903`）的读数，`ckpt/detector_zh_final/report.json`（zh_v12）在
当天 23:05 才提交（`6efbd9a`），表比发出去的权重要早一版。其余 6 行原始数据不在盘上 → 不可复测。

注意：这是**文档与发布权重口径**的对账，不是新能力结论。数字本身用 `not_a_claim` 标死。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/ext_val_audit.py
输出:
    docs/ext_val_audit.json
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "ext_val_audit.json")
README = os.path.join(ROOT, "README.md")
README_EN = os.path.join(ROOT, "README_EN.md")
DATA_DIR = os.environ.get("AIGC_DATA_DIR", "D:/ai_train/data")

# 文档表里 label 的模型关键词 -> 生成器名（用于和数据文件的 model 字段对账）
MODEL_KEYWORDS = {
    "GPT-3.5": ["gpt-3.5", "gpt35", "chatgpt"],
    "Qwen-1.5B": ["qwen2.5-1.5b", "qwen-1.5b", "qwen1.5b"],
    "Qwen3-VL-30B": ["qwen3-vl-30b"],
}

ROW_RE = re.compile(
    r"^\|\s*(?P<label>[^|]+?)\s*\|\s*(?P<n>\d+)\s*\|\s*\*\*(?P<pct>[\d.]+)%\s*(?P<kind>误判|判高|false positive|flagged)\*\*"
    r"(?P<rest>[^|]*)\|"
)
MEAN_RE = re.compile(r"(?:均分|mean)\s*(?P<mean>[\d.]+)")
NUM_RE = re.compile(r"[（(]\s*(?P<hit>\d+)\s*/\s*(?P<n2>\d+)")


def _git(*args):
    r = subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return r.stdout.strip() if r.returncode == 0 else ""


def parse_readme_table(path):
    """解析 README 的「外部验证」表，返回 7 行 dict（数字全部来自文档）。"""
    text = open(path, encoding="utf-8").read().split("\n")
    start = None
    for i, line in enumerate(text):
        if "外部验证" in line or "External Validation" in line:
            start = i
            break
    if start is None:
        raise SystemExit("README 里找不到「外部验证」小节: %s" % path)
    rows = []
    for line in text[start:start + 30]:
        m = ROW_RE.match(line.strip())
        if not m:
            continue
        rest = m.group("rest")
        mm = MEAN_RE.search(rest)
        hit = NUM_RE.search(rest)
        rows.append({
            "label": m.group("label").strip(),
            "n": int(m.group("n")),
            "pct": float(m.group("pct")),
            "kind": m.group("kind"),
            "mean": float(mm.group("mean")) if mm else None,
            "hit_in_doc": int(hit.group("hit")) if hit else None,
        })
    return rows


def lang_of(label):
    if "中文" in label or "Chinese" in label:
        return "zh"
    if "英文" in label or "English" in label:
        return "en"
    return "?"


def model_keyword(label):
    for k in MODEL_KEYWORDS:
        if k in label:
            return k
    return None


def scan_data(model_kw, n_doc):
    """在盘上找：行数 == n_doc 且 model 字段命中关键词的单个 jsonl。"""
    if not os.path.isdir(DATA_DIR):
        return None, "data_dir_absent"
    keys = MODEL_KEYWORDS[model_kw]
    hits = []
    for fn in sorted(os.listdir(DATA_DIR)):
        if not fn.endswith(".jsonl"):
            continue
        p = os.path.join(DATA_DIR, fn)
        try:
            rows = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
        except Exception:
            continue
        if len(rows) != n_doc:
            continue
        models = {str(r.get("model", "")).lower() for r in rows}
        if len(models) == 1 and any(k in next(iter(models)) for k in keys):
            hits.append((p, next(iter(models)), len(rows)))
    if not hits:
        return None, "no_file_with_matching_model_and_row_count"
    return hits[0], None


def measure(path, tier):
    sys.path.insert(0, ROOT)
    from src import model_zoo  # 延迟导入：只有真找到数据才需要
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    probs = [model_zoo.detect(r["text"], tier=tier)["ai_probability"] for r in rows]
    return {
        "n": len(probs),
        "n_flagged": sum(1 for p in probs if p >= 0.5),
        "recall_pct": round(100.0 * sum(1 for p in probs if p >= 0.5) / len(probs), 2),
        "mean": round(sum(probs) / len(probs), 3),
        "min": round(min(probs), 3),
        "max": round(max(probs), 3),
    }


def main():
    doc_rows = parse_readme_table(README)
    en_rows = parse_readme_table(README_EN)
    # README_EN 的 label 是英文的 → 按行序配对（两张表顺序一致），不按 label 查
    en_by_index = {i: r for i, r in enumerate(en_rows)}

    out_rows = []
    for i, r in enumerate(doc_rows):
        en_row = en_by_index.get(i)
        lang = lang_of(r["label"])
        kw = model_keyword(r["label"])
        entry = {
            "label": r["label"],
            "lang": lang,
            "doc": {"n": r["n"], "pct": r["pct"], "mean": r["mean"],
                    "hit": r["hit_in_doc"], "kind": r["kind"]},
            "en_doc_present": en_row is not None,
            "en_doc_same_numbers": bool(
                en_row is not None
                and en_row["n"] == r["n"]
                and en_row["pct"] == r["pct"]
                and en_row["mean"] == r["mean"]),
            "on_disk": False, "data_file": None, "data_model": None,
            "tier": None, "measured": None,
            "reproduces": None, "note": "",
        }
        if kw is None:
            entry["note"] = "人类文本行：盘上没有可判定为该外部人类集的文件"
            out_rows.append(entry)
            continue
        hit, why = scan_data(kw, r["n"])
        if hit is None:
            entry["note"] = "盘上找不到 %d 行、model 命中 %s 的文件（%s）" % (r["n"], kw, why)
            out_rows.append(entry)
            continue
        path, model, n = hit
        tier = "tier1" if lang == "zh" else "en"
        meas = measure(path, tier)
        entry.update({
            "on_disk": True,
            "data_file": os.path.relpath(path, DATA_DIR).replace("\\", "/"),
            "data_model": model,
            "tier": tier,
            "measured": meas,
            "reproduces": (round(meas["recall_pct"], 1) == round(r["pct"], 1)
                           and (r["mean"] is None or abs(meas["mean"] - r["mean"]) <= 0.002)),
        })
        if entry["reproduces"]:
            entry["note"] = "逐位复现（当前发布权重 %s）" % tier
        else:
            entry["note"] = (
                "**不一致**：文档 %.1f%% / 均分 %s，当前发布权重 %s 实测 %.2f%%（%d/%d）/ 均分 %.3f"
                % (r["pct"], r["mean"], tier, meas["recall_pct"],
                   meas["n_flagged"], meas["n"], meas["mean"]))
        out_rows.append(entry)

    # 文档表 / 发布权重 的时间戳（说清「表描述的是不是发出去的权重」）
    table_commit = _git("log", "-S0.52% 误判", "--format=%h %ci", "--", "README.md")
    table_commit = table_commit.split("\n")[-1] if table_commit else ""
    zh_report_commit = _git("log", "-1", "--format=%h %ci", "--",
                            "ckpt/detector_zh_final/report.json")
    zh_report = {}
    try:
        zh_report = json.load(open(os.path.join(ROOT, "ckpt/detector_zh_final/report.json"),
                                  encoding="utf-8"))
    except Exception:
        pass

    def _date(s):
        m = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", s or "")
        return m.group(1) if m else ""

    provenance = {
        "readme_table_commit": table_commit,
        "readme_table_date": _date(table_commit),
        "shipped_zh_report_commit": zh_report_commit,
        "shipped_zh_report_date": _date(zh_report_commit),
        "shipped_zh_model": zh_report.get("model"),
        "shipped_zh_f1": zh_report.get("f1"),
        "table_predates_shipped_weights": bool(
            _date(table_commit) and _date(zh_report_commit)
            and _date(table_commit) < _date(zh_report_commit)),
        "rule": "README「外部验证」表的数字必须写清是哪一版权重测的；表早于发布权重时，引用要带版本口径",
    }

    mismatched = [r["label"] for r in out_rows if r["reproduces"] is False]
    summary = {
        "n_rows_doc": len(out_rows),
        "n_on_disk": sum(1 for r in out_rows if r["on_disk"]),
        "n_reproduced": sum(1 for r in out_rows if r["reproduces"] is True),
        "n_mismatched": len(mismatched),
        "mismatched": mismatched,
        "verdict": ("文档表与当前发布权重不一致的行：%s（%d 行）；其余 %d 行原始数据不在盘上、不可复测"
                    % (", ".join(mismatched) or "无", len(mismatched),
                       len(out_rows) - sum(1 for r in out_rows if r["on_disk"]))),
    }

    # 「拍平成 100%」的反例，数字从刚解析出的文档表里取（不抄字面量）
    non_full = [(r["label"], r["doc"]["pct"]) for r in out_rows
                if r["doc"]["pct"] < 100 and r["label"] not in ("中文人类文本", "英文人类文本")]
    flatten_problem = (
        "README 自己的外部验证表里非满分的行：" +
        "、".join("%s %.1f%%" % (l, p) for l, p in non_full) +
        " —— MODEL_CARD 拍平成「召回 100%」把最弱的那一行抹掉了")

    doc = {
        "audited_at": "2026-12-29 18:00 回检#69",
        "source_docs": ["README.md", "README_EN.md", "docs/MODEL_CARD.md"],
        "data_dir": DATA_DIR,
        "rows": out_rows,
        "summary": summary,
        "provenance": provenance,
        "model_card_flattening": {
            "old_text": "跨生成器样本（召回 100%）",
            "problem": flatten_problem,
            "fixed_in": "docs/MODEL_CARD.md 改为指向 README 表 + 本 JSON",
        },
        "not_a_claim": ("本 JSON 是文档对账产物：不发布任何新能力数字，不改 ckpt / 指标 JSON / "
                        "切分 / 训练数据。唯一结论是「README 外部验证表是 2026-11-20 旧权重读数、"
                        "且只有 1 行可复测」。"),
        "reads_only": True,
    }
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote", OUT)
    print("summary:", json.dumps(summary, ensure_ascii=False))
    print("provenance:", json.dumps(provenance, ensure_ascii=False))
    for r in out_rows:
        print(" -", r["label"], "| doc", r["doc"]["pct"], "|", r["note"])


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
