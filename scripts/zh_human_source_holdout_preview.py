# -*- coding: utf-8 -*-
"""中文人类侧「留出来源」预演（只读）

§1.33 量过英文侧：descriptive 的 1.69% 误报是「见过来源」的数字，换一个没见过的
真人站点是 5.09%（越过 ≤5% 目标线）。同一节也写死了中文的债：
> 中文 formal 151 条全 `v2ex:jobs`（§1.31），一旦并入更多源，§1.14 那套
> 「留出来源」检查必须重跑。

§1.47 的 A2 预演臂把暂存 313 并入后，formal 人类 151→226、来源 1→4
（v2ex 116 / jwc_jnu 69 / moe 39 / chinatax 2），colloquial 人类多出 douban 43
（另加 v2ex 45 + hc3 27）→ **这两个类现在真的可以逐源留出了**。本脚本在内存里
重建 A2 池，对每个 ≥20 条的真人来源做：

  LOSO  : 把该来源的**全部**真人行（train∪val∪test）抽走 → 只用剩余 train 重拟合
          固定配置（= §1.47 A2 在 val 上选出的那个：char(2,5) 80k min_df=2 C=30）
          → 在该来源全部行上量「仍被判回本类」的比例
  对照  : 同配置，从 train 的该类真人里**随机留出 1/3**（种子 0）重拟合 →
          在留出的那些行上量同一个比例 → 差值才是「来源泛化」的代价，不是样本量效应

只读：不改 `genre_v9_zh` / `genre_human_zh` / `zh_gap_candidates` / `ckpt`，
唯一写操作 = `docs/zh_human_source_holdout_preview.json`（`--out` 可改到别处）。
"""
import argparse
import collections
import json
import os
import random
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import zh_rebuild_preview as ZRP  # noqa: E402

OUT = os.path.join(HERE, "docs", "zh_human_source_holdout_preview.json")
PREVIEW = os.path.join(HERE, "docs", "zh_rebuild_preview.json")
ARM = "A2_prefix160_plus_staged313"
MIN_SRC_N = 20          # 单源 <20 条不单留（量不动）
CONTROL_SEED = 0
CONTROL_FRAC = 1.0 / 3.0


def source_of(gkey):
    """真人来源：hc3 按平台合并（题目 id 不拆）；其余取 gkey 的 `:` 前段（站点/栏目）。"""
    g = str(gkey or "?")
    if g.startswith("H|hc3"):
        return "hc3"
    return g.split(":")[0]


def fit_model(train_rows, cfg):
    vec = TfidfVectorizer(analyzer="char", ngram_range=tuple(cfg["ngram"]), sublinear_tf=True,
                          max_features=cfg["max_features"], min_df=cfg["min_df"])
    clf = LogisticRegression(C=cfg["C"], max_iter=2000, class_weight="balanced")
    clf.fit(vec.fit_transform([r["text"] for r in train_rows]), [r["top"] for r in train_rows])
    return vec, clf


def predict(vec, clf, rows):
    return clf.predict(vec.transform([r["text"] for r in rows]))


def fit_predict(train_rows, eval_rows, cfg):
    vec, clf = fit_model(train_rows, cfg)
    return predict(vec, clf, eval_rows)


def _macro(y, p):
    return round(float(f1_score(y, p, average="macro")), 4)


def test_scores(pred, test_rows):
    """整体口径：test 的 macro F1 与「只看人类行」的 macro F1（4 类）。"""
    y = [r["top"] for r in test_rows]
    ai = np.array([int(r["is_ai"]) for r in test_rows])
    p = np.array(pred)
    y_a = np.array(y)
    return {
        "test_n": len(test_rows),
        "macro_f1": _macro(y, pred),
        "human_f1": round(float(f1_score(y_a[ai == 0], p[ai == 0], average="macro")), 4),
        "ai_f1": round(float(f1_score(y_a[ai == 1], p[ai == 1], average="macro")), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="中文人类侧留出来源预演（只读，只写自己的 JSON）")
    ap.add_argument("--out", default=OUT)
    A = ap.parse_args()

    prev = json.load(open(PREVIEW, encoding="utf-8"))
    cfg = prev["arms"][ARM]["router_4class"]["selected"]
    cfg = {"ngram": cfg["ngram"], "max_features": cfg["max_features"],
           "min_df": cfg["min_df"], "C": cfg["C"]}

    sp, info = ZRP.build_split(dedupe_prefix=True, with_staged=True)
    sp = {k: list(v) for k, v in sp.items()}
    all_rows = sp["train"] + sp["val"] + sp["test"]

    base_pred = fit_predict(sp["train"], sp["test"], cfg)
    base = test_scores(base_pred, sp["test"])
    base["human_recall_by_class"] = {}
    for c in ZRP.CLASSES:
        idx = [i for i, r in enumerate(sp["test"]) if int(r["is_ai"]) == 0 and r["top"] == c]
        if idx:
            base["human_recall_by_class"][c] = {
                "n": len(idx),
                "recall": round(float((base_pred[idx] == c).mean()), 4)}

    fp = prev["arms"][ARM]["router_4class"]
    assert base["macro_f1"] == fp["macro_f1"], (base["macro_f1"], fp["macro_f1"])
    assert base["human_f1"] == fp["human_f1"], (base["human_f1"], fp["human_f1"])

    report = {
        "script": "scripts/zh_human_source_holdout_preview.py",
        "read_only": True,
        "wrote_only": "docs/zh_human_source_holdout_preview.json",
        "arm": ARM,
        "rule": "在内存里用 zh_rebuild_preview.build_split(dedupe_prefix=True, with_staged=True) "
                "重建 A2 池（池 %d / train %d / val %d / test %d）；"
                "拟合配置固定为 §1.47 A2 在 val 上选出的那个，不重选、test 只报告"
                % (info["pool"], len(sp["train"]), len(sp["val"]), len(sp["test"])),
        "config": cfg,
        "base_reproduces_preview": True,
        "base_test": base,
        "min_source_n": MIN_SRC_N,
        "control_rule": "同配置从 train 的该类真人里随机留出 1/3（种子 %d）重拟合，"
                        "在留出的行上量同一比例" % CONTROL_SEED,
        "classes": {},
        "caveats": [],
    }

    for c in ZRP.CLASSES:
        hu = [r for r in all_rows if r["top"] == c and int(r["is_ai"]) == 0]
        src_ct = collections.Counter(source_of(r.get("gkey")) for r in hu)
        big = sorted([s for s, n in src_ct.items() if n >= MIN_SRC_N])
        entry = {"human_n": len(hu), "human_sources": dict(src_ct.most_common()),
                 "sources_ge_min": big}
        if len(big) < 2:
            entry["cannot_loso"] = "single_source" if len(src_ct) <= 1 else "only_one_source_ge_%d" % MIN_SRC_N
            report["classes"][c] = entry
            print("%-14s cannot_loso (%s) sources=%s" % (c, entry["cannot_loso"], dict(src_ct)))
            continue

        holdouts = {}
        for s in big:
            held = [r for r in hu if source_of(r.get("gkey")) == s]
            held_ids = {id(r) for r in held}
            train = [r for r in sp["train"] if id(r) not in held_ids]
            vec, clf = fit_model(train, cfg)
            pred = predict(vec, clf, held)
            test_excl = [r for r in sp["test"] if id(r) not in held_ids]
            tp = predict(vec, clf, test_excl)
            holdouts[s] = {
                "n_held": len(held),
                "n_removed_from_train": len(sp["train"]) - len(train),
                "n_removed_from_test": len(sp["test"]) - len(test_excl),
                "recall_own_class": round(float((pred == c).mean()), 4),
                "pred_dist": dict(collections.Counter(pred.tolist()).most_common()),
                "test_excl_source": test_scores(tp, test_excl),
            }
            print("%-14s LOSO %-10s n=%3d removed_train=%3d recall=%.4f  test_excl macro=%.4f"
                  % (c, s, len(held), len(sp["train"]) - len(train),
                     holdouts[s]["recall_own_class"],
                     holdouts[s]["test_excl_source"]["macro_f1"]), flush=True)

        # 对照：train 内该类真人随机留 1/3
        tr_hu = [r for r in sp["train"] if r["top"] == c and int(r["is_ai"]) == 0]
        rng = random.Random(CONTROL_SEED)
        picked = sorted(rng.sample(range(len(tr_hu)),
                                   max(1, int(round(len(tr_hu) * CONTROL_FRAC)))))
        held_c = [tr_hu[i] for i in picked]
        held_ids = {id(r) for r in held_c}
        train_c = [r for r in sp["train"] if id(r) not in held_ids]
        vec_c, clf_c = fit_model(train_c, cfg)
        pred_c = predict(vec_c, clf_c, held_c)
        tp_c = predict(vec_c, clf_c, sp["test"])
        control = {
            "seed": CONTROL_SEED,
            "n_held": len(held_c),
            "recall_own_class": round(float((pred_c == c).mean()), 4),
            "test": test_scores(tp_c, sp["test"]),
        }
        mean_loso = round(float(np.mean([v["recall_own_class"] for v in holdouts.values()])), 4)
        worst = min(holdouts.items(), key=lambda kv: kv[1]["recall_own_class"])[0]
        entry.update({
            "loso": holdouts,
            "control_random_third_of_train_humans": control,
            "mean_loso_recall_own_class": mean_loso,
            "worst_source": worst,
            "worst_source_recall": holdouts[worst]["recall_own_class"],
            "gap_loso_minus_control": round(mean_loso - control["recall_own_class"], 4),
        })
        report["classes"][c] = entry
        print("%-14s mean LOSO=%.4f worst=%s(%.4f) control=%.4f gap=%+.4f"
              % (c, mean_loso, worst, holdouts[worst]["recall_own_class"],
                 control["recall_own_class"], entry["gap_loso_minus_control"]), flush=True)

    report["caveats"] = [
        "只读预演：未并入暂存、未改 genre_v9_zh / genre_human_zh / ckpt、未落盘模型、未重切分冻结数据",
        "A2 是预演臂、未拍板（§1.47 新增待拍板 A1 vs A2）→ 本报告不是立项/发布依据",
        "来源粒度偏粗：v2ex 按平台合并（formal 全 jobs 节点 / colloquial 跨多个节点混算）、"
        "hc3 按平台合并（题目 id 不拆）→ 与 §1.33 英文的站点级留出相比更粗，数字只作上界参考",
        "formal 的 chinatax 只有 2 条（< min_source_n=%d）不单留，只在其它源的拟合里出现" % MIN_SRC_N,
        "留出来源是把该源从 train∪val∪test 一起抽走 → test_excl_source 的 macro/human_f1 是"
        "「去掉该源之后的子集」上的数字，与 base_test 不可直接相减",
        "对照只从 train 留 1/3（样本量比 LOSO 小）→ gap 里含样本量成分；§1.33 英文用同口径算过"
        "这个成分只有几 pt，不足以解释 8pt 以上的差",
        "门禁 3 结论不变：A2 的 4 类人类 F1 仍 <0.80（§1.47），本报告只回答「换来源掉多少」，不翻案",
        "colloquial 的人类召回在 base test 就只有 0.2222、对照也只有 0.0385 —— 它的短板是标签轴"
        "混淆（§1.11 / 门禁 7），留出来源这一维量不出东西（gap 只有 +0.01 点）→ 别读成「colloquial 没有来源问题」",
        "没有「留出」这回事的类（descriptive/instructional 人类全 v2ex）在本池上无法测跨来源泛化",
    ]

    with open(A.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("wrote", A.out)


if __name__ == "__main__":
    main()
