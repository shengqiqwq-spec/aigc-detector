# -*- coding: utf-8 -*-
"""规则 3 的分切分种子稳健性（回检#24, §1.30，只读）

背景（§1.29）:
  规则 2（argmax F1，`>` 严格大于）在 oof 完全可分时并列取**第一个**（最低）阈值 →
  阈值贴在 oof 间隙左缘；规则 3（oof 间隙中点）在冻结 genre_v8 上把 formal 从
  ΔF1 +0.0192（差 0.0008 没过门禁 1）翻成 +0.0467（过门禁 1/2）。
  但规则 3 是**看见 formal 差 0.0008 之后**才提出的候选 → 事后规则选择，
  multiple-testing 风险。主人选项 R3：先不改规则，在别的口径上复核。

本脚本就是那个「别的口径」：只换**切分的 shuffle 种子**（builder 同规则，同一池同一分组键），
在 7 个种子上把「规则 2 / 规则 3」两档都跑一遍，看：
  1. 种子 23 必须逐行复现冻结切分，且逐位复现冻结指标（formal 0.22/0.9725、
     descriptive 0.49/0.9878）→ 否则口径漂了，数字全作废。
  2. 规则 3 对 formal 的门禁翻转，是不是**只在种子 23 上**发生（单切分运气）？
  3. descriptive（oof 有重叠 → 规则 3 回退）在 7 个种子上是否稳定、会不会被新切分弄坏？
  4. 通用档是否一直 oof 重叠（规则 3 一直回退 → 对照数字不动）。

只读：不改 genre_v8、不写数据、不落盘 ckpt、不重训路由器。
用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_rule3_resplit_robustness.py
输出: docs/p2_rule3_resplit_robustness.json
"""
import collections
import hashlib
import json
import os
import random
import re
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import p2_second_specialist_preflight as P  # noqa: E402
import model_zoo  # noqa: E402

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(ROOT, "docs", "p2_rule3_resplit_robustness.json")
CLEAN = os.path.join(ROOT, "docs", "p2_clean_eval.json")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
SEEDS = [23, 101, 202, 303, 404, 505, 606]   # 跑之前写死：23=冻结切分，其余 6 个复核种子
CV_SEED = 13
MIN_AI_FOR_CLAIM = 30
FROZEN = {"formal": {"thr": 0.22, "f1": 0.9725},
          "descriptive": {"thr": 0.49, "f1": 0.9878}}


def load(n):
    p = os.path.join(D, n + ".jsonl")
    if not os.path.exists(p):
        raise SystemExit("缺数据: %s（设 GENRE_DIR_V8）" % p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def build_groups(pool):
    groups = collections.defaultdict(list)
    for r in pool:
        groups[r["gkey"] + "|" + md5(norm(r["text"]))[:8] + "|"
               + str(int(md5(norm(r["text"])), 16) % 50)].append(r)
    return groups


def build_split(groups, pool_len, seed):
    """与 build_genre_v8_split.py 完全同规则（只换 shuffle 种子）。"""
    gk = sorted(groups)
    random.Random(seed).shuffle(gk)
    tgt = {"train": 0.7, "val": 0.1, "test": 0.2}
    sp = {k: [] for k in tgt}
    sz = {k: 0 for k in tgt}
    for k in gk:
        arr = groups[k]
        pick = min(sp, key=lambda s: (sz[s] - tgt[s] * pool_len) / max(tgt[s] * pool_len, 1))
        sp[pick].extend(arr)
        sz[pick] += len(arr)
    return sp


def oof_scores(rows):
    texts = [r["text"] for r in rows]
    ys = np.array([int(r["is_ai"]) for r in rows])
    oof = np.zeros(len(rows))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=CV_SEED).split(texts, ys):
        oof[b] = P.fit_predict([texts[i] for i in a], ys[a], [texts[i] for i in b])
    return oof, ys


def extremes(scores, ys):
    h = [float(s) for s, y in zip(scores, ys) if int(y) == 0]
    a = [float(s) for s, y in zip(scores, ys) if int(y) == 1]
    return dict(max_human=round(max(h), 4), min_ai=round(min(a), 4),
                gap=round(min(a) - max(h), 4), separated=bool(min(a) > max(h)))


def rule3_thr(ext, thr2):
    if ext["separated"]:
        return dict(applicable=True, fallback=False,
                    thr=round((ext["max_human"] + ext["min_ai"]) / 2.0, 3))
    return dict(applicable=False, fallback=True, thr=round(thr2, 3))


def main():
    t0 = time.time()
    tr, va, te = load("train"), load("val"), load("test")
    frozen_split = {"train": tr, "val": va, "test": te}
    pool = tr + va + te
    groups = build_groups(pool)
    clean = json.load(open(CLEAN, encoding="utf-8"))

    # 通用检测器分数缓存（文本→分；模型固定，跨种子可复用）
    gen_cache = {}

    def gen_score(text):
        v = gen_cache.get(text)
        if v is None:
            v = float(model_zoo.pred_en(text))
            gen_cache[text] = v
        return v

    res = {
        "generated_from": "scripts/p2_rule3_resplit_robustness.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "data": D,
        "read_only": True,
        "purpose": "规则 3（oof 间隙中点）的 multiple-testing 缓解：在 7 个重切分种子上复核"
                   "「规则 3 对 formal 的门禁翻转」是不是只在冻结种子 23 上发生；"
                   "descriptive 与通用对照是否稳定。不替主人改规则。",
        "pre_registered": {
            "seeds": SEEDS,
            "cv": "StratifiedKFold(5, shuffle, random_state=13)（同 p2_clean_eval）",
            "threshold_rule2": "argmax(F1 - 4*max(0,FPR-0.05))，t 网格 0.05..0.95，`>` 取第一个",
            "threshold_rule3": "oof 完全可分 → (max_human + min_ai)/2；否则回退规则 2；两档同规则",
            "gate1_bar": "专用 F1 >= 通用(同准则校准) + 0.02",
            "gate2_bar": "专用人类误报 <= 通用",
            "min_test_ai": MIN_AI_FOR_CLAIM,
            "split_rebuild": "build_genre_v8_split.py 同规则（gkey|md5(norm)[:8]|md5%50，"
                             "整组贪心 70/10/20），只换 shuffle 种子",
            "controls_must_reproduce_on_seed23": FROZEN,
            "seed23_note": "种子 23 直接用冻结 genre_v8 的 train/val/test 行（含文件内行序），"
                           "保证 StratifiedKFold 的折与 p2_clean_eval 完全一致 → 冻结核对逐位成立",
        },
        "seed23_split_matches_frozen": {},
        "per_seed": {},
        "summary": {},
        "claim_gate": {},
        "warnings": [],
    }

    # ---- 0. 种子 23 必须逐行复现冻结切分 ----
    sp23 = build_split(groups, len(pool), 23)
    for n in ("train", "val", "test"):
        a = {norm(r["text"]) for r in sp23[n]}
        b = {norm(r["text"]) for r in frozen_split[n]}
        res["seed23_split_matches_frozen"][n] = dict(
            rebuilt=a.__len__(), frozen=len(b), symdiff=len(a ^ b), exact=bool(a == b))
    assert all(v["exact"] for v in res["seed23_split_matches_frozen"].values()), \
        "种子 23 重切分未能复现冻结切分 → 口径漂了"
    print("seed23 split replay: exact=%s n=%d" % (
        True, len(pool)), flush=True)

    for seed in SEEDS:
        # 种子 23 = 冻结切分本身（含文件内行序），才能逐位复现 p2_clean_eval 的冻结值；
        # 其余种子 = 同规则重切分（每 split 内部再按种子 shuffle，与 builder 一致）
        if seed == 23:
            sp = frozen_split
            src = "frozen_genre_v8_files"
        else:
            sp = build_split(groups, len(pool), seed)
            for arr in sp.values():
                random.Random(seed).shuffle(arr)
            src = "rebuilt_same_rule_new_seed"
        leak = len({norm(r["text"]) for r in sp["test"]}
                   & {norm(r["text"]) for r in sp["train"] + sp["val"]})
        assert leak == 0, "seed %d 泄漏 %d" % (seed, leak)
        res["per_seed"][str(seed)] = {"pool": len(pool), "split_source": src,
                                      "splits": {k: len(v) for k, v in sp.items()},
                                      "leak": leak, "genres": {}}
        for g in GENRES:
            fit = [r for r in sp["train"] if r["top"] == g] + [r for r in sp["val"] if r["top"] == g]
            tg = [r for r in sp["test"] if r["top"] == g]
            ys = np.array([int(r["is_ai"]) for r in fit])
            ytg = [int(r["is_ai"]) for r in tg]

            oof, _ = oof_scores(fit)
            gen_fit = [gen_score(r["text"]) for r in fit]
            gen_test = [gen_score(r["text"]) for r in tg]

            thr2_spec = P.pick_threshold(list(zip([float(x) for x in oof], list(ys))))
            thr2_gen = P.pick_threshold(list(zip(gen_fit, list(ys))))
            ext_spec = extremes(oof, ys)
            ext_gen = extremes(gen_fit, ys)
            r3_spec = rule3_thr(ext_spec, thr2_spec)
            r3_gen = rule3_thr(ext_gen, thr2_gen)

            sp_test = P.fit_predict([r["text"] for r in fit], ys, [r["text"] for r in tg])
            pairs_spec = list(zip([float(x) for x in sp_test], ytg))
            pairs_gen = list(zip(gen_test, ytg))

            oofm = P.metrics(list(zip([float(x) for x in oof], list(ys))), thr2_spec)
            m2s = P.metrics(pairs_spec, thr2_spec)
            m2g = P.metrics(pairs_gen, thr2_gen)
            m3s = P.metrics(pairs_spec, r3_spec["thr"])
            m3g = P.metrics(pairs_gen, r3_gen["thr"])

            def gates(s, g_):
                return dict(delta_f1=round(s["f1"] - g_["f1"], 4),
                            delta_fpr=round(s["fpr"] - g_["fpr"], 4),
                            gate_f1=bool(s["f1"] >= g_["f1"] + 0.02),
                            gate_fpr=bool(s["fpr"] <= g_["fpr"] + 1e-9),
                            n_ai_ok=bool(s["n_ai"] >= MIN_AI_FOR_CLAIM))

            gm2, gm3 = gates(m2s, m2g), gates(m3s, m3g)
            res["per_seed"][str(seed)]["genres"][g] = dict(
                n_fit=len(fit), n_test=len(tg), n_ai=m3s["n_ai"], n_human=m3s["n_human"],
                oof_spec=ext_spec, oof_gen=ext_gen,
                cv_oof=dict(thr=round(thr2_spec, 2), f1=oofm["f1"], fpr=oofm["fpr"],
                            saturated=bool(oofm["f1"] >= 0.9999 and oofm["fpr"] <= 1e-9)),
                rule2=dict(spec_thr=round(thr2_spec, 2), gen_thr=round(thr2_gen, 2),
                           spec_test=m2s, gen_test=m2g, gates=gm2),
                rule3=dict(spec=r3_spec, gen=r3_gen, spec_test=m3s, gen_test=m3g, gates=gm3),
            )
            print("  seed %d %-13s rule2 thr %.2f F1 %.4f FPR %.3f dF1 %+.4f | "
                  "rule3 %s thr %.3f F1 %.4f FPR %.3f dF1 %+.4f" % (
                      seed, g, thr2_spec, m2s["f1"], m2s["fpr"], gm2["delta_f1"],
                      "appl" if r3_spec["applicable"] else "N/A ",
                      r3_spec["thr"], m3s["f1"], m3s["fpr"], gm3["delta_f1"]), flush=True)

    # ---- 汇总 ----
    for g in GENRES:
        rows = [res["per_seed"][str(s)]["genres"][g] for s in SEEDS if g in res["per_seed"][str(s)]["genres"]]
        d2 = [r["rule2"]["gates"]["delta_f1"] for r in rows]
        d3 = [r["rule3"]["gates"]["delta_f1"] for r in rows]
        f1_2 = [r["rule2"]["spec_test"]["f1"] for r in rows]
        f1_3 = [r["rule3"]["spec_test"]["f1"] for r in rows]
        pass2 = [bool(r["rule2"]["gates"]["gate_f1"] and r["rule2"]["gates"]["gate_fpr"]
                      and r["rule2"]["gates"]["n_ai_ok"]) for r in rows]
        pass3 = [bool(r["rule3"]["gates"]["gate_f1"] and r["rule3"]["gates"]["gate_fpr"]
                      and r["rule3"]["gates"]["n_ai_ok"]) for r in rows]
        flips = [bool((not p2) and p3) for p2, p3 in zip(pass2, pass3)]
        res["summary"][g] = dict(
            n_seeds=len(rows),
            rule3_spec_applicable_seeds=int(sum(r["rule3"]["spec"]["applicable"] for r in rows)),
            rule3_gen_applicable_seeds=int(sum(r["rule3"]["gen"]["applicable"] for r in rows)),
            cv_saturated_seeds=int(sum(r["cv_oof"]["saturated"] for r in rows)),
            rule2_pass_seeds=int(sum(pass2)), rule3_pass_seeds=int(sum(pass3)),
            rule3_flips_fail_to_pass=int(sum(flips)),
            rule2_delta_f1=dict(min=min(d2), max=max(d2), mean=round(sum(d2) / len(d2), 4)),
            rule3_delta_f1=dict(min=min(d3), max=max(d3), mean=round(sum(d3) / len(d3), 4)),
            rule2_f1=dict(min=min(f1_2), max=max(f1_2)),
            rule3_f1=dict(min=min(f1_3), max=max(f1_3)),
            rule2_fpr=[r["rule2"]["spec_test"]["fpr"] for r in rows],
            rule3_fpr=[r["rule3"]["spec_test"]["fpr"] for r in rows],
            n_ai_per_seed=[r["n_ai"] for r in rows],
            per_seed_pass_rule2=pass2, per_seed_pass_rule3=pass3,
        )

    # 控制：种子 23 的规则 2 必须逐位复现冻结值
    s23 = res["per_seed"]["23"]["genres"]
    res["controls_frozen_seed23"] = {}
    for g, fr in FROZEN.items():
        m = s23[g]["rule2"]
        res["controls_frozen_seed23"][g] = dict(
            thr=m["spec_thr"], f1=m["spec_test"]["f1"], frozen_thr=fr["thr"], frozen_f1=fr["f1"],
            reproduced=bool(abs(m["spec_thr"] - fr["thr"]) <= 0.011
                            and abs(m["spec_test"]["f1"] - fr["f1"]) < 0.0002))
        assert res["controls_frozen_seed23"][g]["reproduced"], "种子23未复现冻结值 %s" % g

    current = [g for g in GENRES if clean["sections"]["specialist"][g].get("claim_eligible")]
    res["claim_gate"] = dict(
        min_ai_for_claim=MIN_AI_FOR_CLAIM,
        current_rule_eligible=current,
        note="规则 3 仍只是候选诊断：现行 §1.14「CV 饱和 → 无选择信号 → 只记观察」未改，"
             "eligible 仍是 current_rule_eligible。本脚本只量化规则 3 在重切分种子上的稳健性。",
    )
    res["warnings"] = [
        "规则 3 本身仍是事后规则选择（看见 formal 在冻结切分上差 0.0008 之后才提出）；"
        "本脚本的 7 个种子在跑之前写死，只缓解「单切分运气」，不能消除事后选择的 multiple-testing 瑕疵。",
        "重切分只换 shuffle 种子、同一池同一分组键：池子本身的偏差（人类侧同质、生成器单源）不在这里检验。",
        "本文件所有数字均为只读重算：未改 genre_v8、未落盘 ckpt、未重训路由器、未动规则。",
    ]
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", OUT, "in", res["elapsed_s"], "s")
    for g in GENRES:
        s = res["summary"][g]
        print("%-13s rule2 pass %d/7 | rule3 pass %d/7 | flips %d | "
              "rule3 applicable %d/7 | CV sat %d/7" % (
                  g, s["rule2_pass_seeds"], s["rule3_pass_seeds"], s["rule3_flips_fail_to_pass"],
                  s["rule3_spec_applicable_seeds"], s["cv_saturated_seeds"]))


if __name__ == "__main__":
    main()
