# -*- coding: utf-8 -*-
"""只读推演：把 §1.27 暂存的 66 条 colloquial AI（Qwen2.5-1.5B = 第二生成器）并入池 +
重切分之后，四个文体 / 路由器 / colloquial 跨生成器召回分别是什么样（回检#22，P2 准备）。

背景：§1.21/§1.25 量出 colloquial 池需要 +56 条 AI 且必须来自第二生成器（门禁 8），
§1.27 已把 **66 条唯一候选** 暂存到 D:/ai_train/data/p2_gap_candidates/colloquial.jsonl
（gkey 生成器 = Qwen2.5-1.5B-Instruct-int4-ov，池内现有 64 条全是 Qwen3-VL-30B）。
但暂存 ≠ 可立项：合并会改变贪心分组 → genre_v8 冻结切分作废（§1.17/§1.22），
「合并之后 colloquial 到底能不能过门禁 1/2/8、CV 是否还饱和、会不会把 descriptive 的发布依据弄坏」
还没有任何数字。本脚本在内存里把这一步完整跑一遍（**只读**：不改 genre_v8、不写数据、
不落盘 ckpt、不重训路由器）。

三块内容：
A. 跨生成器迁移（不重训、不重切）：用在 **冻结 v8** 的 colloquial train∪val（全 VL-30B，42 条）
   拟合的专用模型 + 同一准则定阈，直接去测 66 条暂存样本（全 Qwen2.5-1.5B，从未进过任何集）。
   这是门禁 8 最直接的证据：换一个模型家族还能不能认出来。
B. 并入 + 重切（同规则：gkey|md5(norm)[:8]|md5%50，seed 23 整组贪心 70/10/20）→ 泄漏自检、
   各文体样本量、路由器（不重训）门禁 3。
C. 四个文体在新切分上的专用 vs 通用（复用 p2_option4_resplit_preview 的同一套判定顺序：
   门禁1 → 门禁2 → n_ai≥30 → CV 未饱和）。必须一起读：新切分 = 新考卷，
   数字不能与冻结 v8 直接相减当能力提升。
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

import p2_clean_eval as pe  # noqa: E402
import p2_descriptive_human_sim as sim  # noqa: E402
import p2_option4_resplit_preview as o4  # noqa: E402

V8 = r"D:/ai_train/data/genre_v8"
STAGED = r"D:/ai_train/data/p2_gap_candidates/colloquial.jsonl"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs",
                   "p2_colloquial_merge_preview.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
SECOND_GEN = "Qwen2.5-1.5B-Instruct-int4-ov"
POOL_GEN = "Qwen3-VL-30B-A3B"


def load_staged():
    rows = []
    with open(STAGED, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def cross_generator_transfer(tr, va, te, staged):
    """冻结 v8 的 colloquial train∪val（全 VL-30B）拟合 → 直接测 66 条第二生成器样本。"""
    fit_rows = [r for r in (tr + va) if r["top"] == "colloquial"]
    fit_ai = [r for r in fit_rows if r["is_ai"] == 1]
    fit_hu = [r for r in fit_rows if r["is_ai"] == 0]
    fit_gens = collections.Counter(r["gkey"].split("|")[-1] for r in fit_ai)

    thr = pe.cv_threshold(fit_rows)
    tr_texts = [r["text"] for r in fit_rows]
    tr_y = np.array([r["is_ai"] for r in fit_rows])

    p_held = [float(p) for p in pe.fit_predict(tr_texts, tr_y, [r["text"] for r in staged])]
    p_ai_vl = [float(p) for p in pe.fit_predict(
        tr_texts, tr_y,
        [r["text"] for r in te if r["top"] == "colloquial" and r["is_ai"] == 1])]
    p_hu = [float(p) for p in pe.fit_predict(
        tr_texts, tr_y,
        [r["text"] for r in te if r["top"] == "colloquial" and r["is_ai"] == 0])]

    def rec(ps):
        return round(sum(1 for p in ps if p >= thr) / max(1, len(ps)), 4)

    def med(ps):
        return round(float(np.median(ps)), 4) if ps else None

    n_hit = sum(1 for p in p_held if p >= thr)
    return {
        "fit_on": "frozen_v8_colloquial_train+val（不重训、不重切）",
        "fit_rows": len(fit_rows), "fit_ai": len(fit_ai), "fit_human": len(fit_hu),
        "fit_generators": dict(fit_gens),
        "threshold": round(thr, 3),
        "held_out_generator": SECOND_GEN,
        "n": len(staged),
        "recall": round(n_hit / len(staged), 4) if staged else None,
        "hits": n_hit,
        "median_p": med(p_held),
        "min_p": round(min(p_held), 4) if p_held else None,
        "recall_wilson95": sim.wilson(n_hit, len(staged)) if staged else None,
        "valid": bool(len(staged) >= 30 and SECOND_GEN not in (POOL_GEN, "?", "")),
        "reference_same_pool_generator": {
            "frozen_test_ai_vl30b_n": len(p_ai_vl), "recall": rec(p_ai_vl), "median_p": med(p_ai_vl),
            "frozen_test_human_n": len(p_hu), "fpr": round(sum(1 for p in p_hu if p >= thr) / max(1, len(p_hu)), 4),
        },
        "caveat": ("迁移测的是「VL-30B 上拟合的模型能不能认出 1.5B 写的口语体」；"
                   "两只模型共享英文口语 register，所以这个数字高只说明不是纯指纹记忆，"
                   "不等于「任意未见模型都行」。阈值用的是冻结 v8 fit 行的 oof 阈值，未用暂存样本调过。"),
    }


def score_spread(tr, va, te, genre):
    """该文体在新切分上：专用模型 test 分分布（判「1.0 是排序可分还是阈值抽奖」，§1.14 C 同问）。"""
    fit = [r for r in (tr + va) if r["top"] == genre]
    tx = [r["text"] for r in fit]
    ty = np.array([r["is_ai"] for r in fit])
    te_g = [r for r in te if r["top"] == genre]
    ai = [r for r in te_g if r["is_ai"] == 1]
    hu = [r for r in te_g if r["is_ai"] == 0]
    p_ai = [float(p) for p in pe.fit_predict(tx, ty, [r["text"] for r in ai])]
    p_hu = [float(p) for p in pe.fit_predict(tx, ty, [r["text"] for r in hu])]
    if not p_ai or not p_hu:
        return None
    mn, mx = min(p_ai), max(p_hu)
    return {
        "min_ai_p": round(mn, 4), "max_human_p": round(mx, 4),
        "gap": round(mn - mx, 4),
        "perfectly_ranked": bool(mn > mx),
        "note": ("min(AI) > max(人类) = 排序完全可分，test 上的满分只是阈值落在区间里；"
                 "反之则存在重叠，满分靠的是阈值位置。"),
    }


def main():
    if not os.path.isdir(V8):
        sys.exit("genre_v8 不存在，跳过（CI 无本地数据）")
    if not os.path.exists(STAGED):
        sys.exit("暂存候选不存在（D:/ai_train/data/p2_gap_candidates/colloquial.jsonl）")

    tr, va, te = sim.load("train"), sim.load("val"), sim.load("test")
    pool = tr + va + te
    assert len(pool) == 2867, len(pool)

    staged = load_staged()
    for r in staged:
        assert r["top"] == "colloquial" and r["is_ai"] == 1, r.get("gkey")
    used = {sim.norm(r["text"]) for r in pool}
    overlap = [r for r in staged if sim.norm(r["text"]) in used]
    assert not overlap, "暂存里有跟冻结池重复的文本"
    staged_gens = collections.Counter(r["gkey"].split("|")[-1] for r in staged)
    print(f"[1] 暂存 {len(staged)} 条  colloquial AI  生成器={dict(staged_gens)}")

    # ---- A. 跨生成器迁移（不重训） ----
    xg = cross_generator_transfer(tr, va, te, staged)
    print(f"[2] 跨生成器迁移：冻结模型 → {xg['n']} 条 {SECOND_GEN} 召回 {xg['recall']:.1%} "
          f"({xg['hits']}/{xg['n']}, 中位 p={xg['median_p']}, thr={xg['threshold']})")

    # ---- B. 并入 + 重切 ----
    aug = pool + staged
    sp = sim.split_pool(aug, seed=23)
    tr2, va2, te2 = sp["train"], sp["val"], sp["test"]
    tr_va_norm = {sim.norm(r["text"]) for r in tr2 + va2}
    leak = sum(1 for r in te2 if sim.norm(r["text"]) in tr_va_norm)
    assert leak == 0, "新切分泄漏，推演无效"
    sizes = {k: len(v) for k, v in sp.items()}
    by_genre = {name: dict(collections.Counter(r["top"] for r in arr)) for name, arr in sp.items()}
    print(f"[3] 扩池 {len(aug)} → train {len(tr2)} / val {len(va2)} / test {len(te2)}  泄漏 {leak}")

    col_te = [r for r in te2 if r["top"] == "colloquial"]
    col_te_ai = [r for r in col_te if r["is_ai"] == 1]
    col_gens = collections.Counter(r["gkey"].split("|")[-1] for r in col_te_ai)
    print(f"    colloquial test: AI {len(col_te_ai)} 人 {len(col_te) - len(col_te_ai)}  "
          f"生成器={dict(col_gens)}")

    # ---- 路由器（不重训） ----
    router = o4.router_eval(te2)
    print(f"[4] 路由器(不重训): AI acc {router['acc_ai']:.4f} / 人类 {router['acc_human']:.4f} "
          f"gap {router['gap']:.3f}  混淆 {router['label_confound_genre_guesses_ai']:.1%}")

    # ---- C. 四个文体 ----
    spec = {}
    for g in GENRES:
        spec[g] = o4.genre_eval(g, tr2, va2, te2, None)
        s = spec[g]
        print(f"[5] {g:<14} n={s['test_n']:>4} AI={s['n_ai']:>4} 人={s['n_human']:>4} "
              f"thr={s['specialist_thr']:.2f} F1={s['specialist']['f1']:.4f} "
              f"误报={s['specialist']['fpr']:.1%} ΔF1={s['delta_f1']:+.4f}  {s['verdict']}")

    for g in GENRES:
        spec[g]["score_spread"] = score_spread(tr2, va2, te2, g)
        sp_g = spec[g]["score_spread"] or {}
        print(f"[6] {g:<14} minAI={sp_g.get('min_ai_p')}  max人={sp_g.get('max_human_p')}  "
              f"间距={sp_g.get('gap')}")

    eligible = [g for g in GENRES if spec[g]["claim_eligible"]]
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "p2_clean_eval.json")
    frozen_ref = {}
    if os.path.exists(p):
        fj = json.load(open(p, encoding="utf-8"))
        for g in GENRES:
            v = fj["sections"]["specialist"][g]
            frozen_ref[g] = {
                "test_n": v["test_n"], "n_ai": v["n_ai"], "n_human": v["n_human"],
                "thr": v["specialist_thr"], "f1": round(v["specialist"]["f1"], 4),
                "fpr": round(v["specialist"]["fpr"], 4), "verdict": v["verdict"],
            }
        frozen_ref["_router"] = {
            "acc_ai": fj["sections"]["router"]["acc_ai"],
            "acc_human": fj["sections"]["router"]["acc_human"],
            "gap": fj["sections"]["router"]["gap"],
        }

    report = {
        "read_only": True,
        "purpose": ("§1.27 暂存的 66 条 colloquial AI（第二生成器 Qwen2.5-1.5B）并入池 + 重切分后的"
                    "全量预览：A 冻结模型跨生成器迁移召回 / B 新切分 / C 四文体 + 路由器。"
                    "供主人拍板「合并 66 条」；本轮不改 genre_v8、不写数据、不落盘 ckpt、不重训路由器。"),
        "warning": ("新切分是新考卷 —— 新数字不能与冻结 v8 直接相减当能力提升；可比的只有同一考卷内的 "
                    "专用-通用差值（ΔF1 / ΔFPR）。冻结切分一旦被替换，descriptive 的发布口径 "
                    "0.9878/1.69%（docs/p2_clean_eval.json）要在新考卷上重新引用。"),
        "staged": {
            "path": STAGED, "n": len(staged), "all_colloquial_ai": True,
            "generators": dict(staged_gens), "second_generator": SECOND_GEN,
            "pool_colloquial_ai_generator": POOL_GEN,
            "overlap_with_frozen_pool": len(overlap),
        },
        "cross_generator_transfer": xg,
        "split": {
            "pool": len(aug), "added": len(staged), "sizes": sizes, "by_genre": by_genre,
            "leak_check": {"test_rows": len(te2), "exact_dup_in_train_val": leak},
            "colloquial_test": {"n_ai": len(col_te_ai),
                                "n_human": len(col_te) - len(col_te_ai),
                                "generators_in_test_ai": dict(col_gens)},
            "note": "加行改变整组贪心分配 → 四文体 test 构成全部重排；ckpt/pred_en/路由器都不重训",
        },
        "router_new_split": router,
        "specialists_new_split": spec,
        "claim_gate": {
            "min_ai_for_claim": pe.MIN_AI_FOR_CLAIM,
            "rule": ("verdict=✅通过 必须同时过门禁 1/2 且 AI 测试样本 ≥30 且 5 折 CV 未饱和"
                     "（§1.14 判例）；跨生成器结论另需门禁 8（生成器是真名、n≥30、留出行≥8）"),
            "eligible_genres": eligible,
            "p3_precondition": "P3 接入需 ≥2 个 eligible 子项目；当前 %d 个" % len(eligible),
            "cv_saturated_genres": [g for g in GENRES if spec[g]["cv_saturated"]],
        },
        "frozen_v8_reference": frozen_ref,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n[wrote]", os.path.abspath(OUT))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
