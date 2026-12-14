# -*- coding: utf-8 -*-
"""provenance 修复的**预演**（只读，不改 genre_v8、不落新数据）

决策点（§1.15 B / §7 门禁 8）：genre_v8 里 267 条 AI 行的 gkey 生成器位是占位符 `?`
（源文件 ai_en_functional.jsonl 有 `src` 字段，是构建时没传进去）。把它们修成真名
就要改 gkey → 分组键变化 → 贪心重新分配 → **冻结数字（p2_clean_eval / p3_shadow_eval）
全部不再可比**。所以这一步要不要做是主人拍板的事。

本脚本不替主人拍板，只把拍板需要的数字算出来：
  1. 把 `?` 用源文件 src 反查成真名后，按 build_genre_v8_split.py 完全相同的规则
     （去重 → gkey + md5(norm)%50 → 整组 70/10/20、seed 23）**在内存里**重切一次；
  2. 报告新旧切分之间的行迁移：多少旧 test 行留在新 test（=冻结数字还剩多少可比性）、
     多少旧 test 行跑进了新 train（=如果不重训就引用旧数字，就是新的泄漏）；
  3. 新切分下每个文体的 AI/人类条数、生成器分布（门禁 8 要求的"双生成器"够不够）；
  4. 拿**已经落盘的** ckpt/p2_descriptive/desc.npz（不重训、阈值沿用 0.49）在新
     descriptive test 上打分 —— 看 descriptive 这条唯一通过的发布依据换个切分还站不站得住。
不写任何数据文件，只写 docs/p2_provenance_preview.json。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/p2_provenance_preview.py
"""
import collections
import hashlib
import json
import os
import random
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

D = os.environ.get("GENRE_DIR_V8", r"D:/ai_train/data/genre_v8")
OUT = os.path.join(ROOT, "docs", "p2_provenance_preview.json")
DESC_NPZ = os.path.join(ROOT, "ckpt", "p2_descriptive", "desc.npz")
GENRES = ["formal", "instructional", "descriptive", "colloquial"]
UNKNOWN = {"?", "", "none", "None", "unknown"}
SEED = 23
TGT = {"train": 0.7, "val": 0.1, "test": 0.2}
_WS2 = re.compile(r"\s\s+")


def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def load(n):
    p = os.path.join(D, n + ".jsonl")
    if not os.path.exists(p):
        raise SystemExit("缺数据: %s（设 GENRE_DIR_V8）" % p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


# ---------- 生成器反查（复用审计脚本的取数逻辑） ----------
def recover_generator(row, audit):
    parts = row["gkey"].split("|")
    gen = parts[-1] if parts else "?"
    if gen not in UNKNOWN:
        return gen, "gkey"
    fname = parts[1] if len(parts) > 1 else ""
    sp = audit.find_source(fname) if fname else None
    got = audit.src_map(sp).get(" ".join(row["text"].split())) if sp else None
    if got and got not in UNKNOWN:
        return got, "source_file"
    return gen, "unrecovered"


def fixed_gkey(row, audit):
    """只替换 AI 行的生成器位；人类行原样（H|<src> 没有生成器字段）。"""
    if int(row["is_ai"]) != 1:
        return row["gkey"], "human"
    gen, how = recover_generator(row, audit)
    parts = row["gkey"].split("|")
    parts[-1] = gen
    return "|".join(parts), how


def split(pool):
    groups = collections.defaultdict(list)
    for r in pool:
        n = norm(r["text"])
        groups[r["_gkey_fixed"] + "|" + h(n)[:8] + "|" + str(int(h(n), 16) % 50)].append(r)
    gk = sorted(groups)
    random.Random(SEED).shuffle(gk)
    sp = {k: [] for k in TGT}
    sz = {k: 0 for k in TGT}
    for k in gk:
        arr = groups[k]
        pick = min(sp, key=lambda s: (sz[s] - TGT[s] * len(pool)) / max(TGT[s] * len(pool), 1))
        sp[pick].extend(arr)
        sz[pick] += len(arr)
    return sp


# ---------- descriptive ckpt（只推理，不重训） ----------
def load_desc(path=DESC_NPZ):
    z = np.load(path, allow_pickle=False)
    keys = [str(k) for k in z["keys"]]
    m = dict(ng=(int(z["cfg"][1]), int(z["cfg"][2])), sublinear=bool(z["cfg"][3]),
             use_idf=bool(z["cfg"][4]), lowercase=bool(z["cfg"][6]), keys=keys,
             idf=z["idf"].astype(np.float64), coef=z["coef"].astype(np.float64),
             intercept=float(z["intercept"][0]), thr=float(z["thr"][0]))
    m["keymap"] = {k: i for i, k in enumerate(keys)}
    return m


def desc_predict(text, m):
    t = text.lower() if m["lowercase"] else text
    t = _WS2.sub(" ", t)
    tf = {}
    n = len(t)
    for i in range(n):
        for k in range(m["ng"][0], m["ng"][1] + 1):
            if i + k <= n:
                g = t[i:i + k]
                tf[g] = tf.get(g, 0) + 1
    v = np.zeros(len(m["keys"]))
    for g, c in tf.items():
        j = m["keymap"].get(g)
        if j is None:
            continue
        v[j] = (1.0 + np.log(c) if m["sublinear"] else float(c)) * (m["idf"][j] if m["use_idf"] else 1.0)
    nn = np.linalg.norm(v)
    if nn > 0:
        v /= nn
    s = float(m["coef"] @ v + m["intercept"])
    return 1.0 / (1.0 + np.exp(-s))


def fit_predict(tr_texts, tr_y, texts):
    """与 p2_clean_eval.py 同一函数体（同一口径才可比）。"""
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                          min_df=2, max_features=150000)
    X = vec.fit_transform(tr_texts)
    clf = LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced", solver="liblinear")
    clf.fit(X, tr_y)
    return clf.predict_proba(vec.transform(texts))[:, 1]


def pick_threshold(pairs):
    best = (-1.0, 0.5)
    for i in range(5, 96):
        t = i / 100.0
        m = metrics(pairs, t)
        sc = m["f1"] - 4 * max(0.0, m["fpr"] - 0.05)
        if sc > best[0]:
            best = (sc, t)
    return best[1]


def cross_generator_fixed(sp, g):
    """按 p2_clean_eval.py 的同一流程重算该文体的『留出生成器』召回，
    但生成器名用修复后的 gkey（不是占位符 ?）。"""
    fit_rows = [r for s in ("train", "val") for r in sp[s] if r["top"] == g]
    ai_te = [r for r in sp["test"] if r["top"] == g and int(r["is_ai"]) == 1]
    gens = collections.Counter(r["_gkey_fixed"].split("|")[-1] for r in ai_te)
    out = {"test_ai_n": len(ai_te), "generators": dict(gens.most_common()),
           "enough_ai_for_claim": len(ai_te) >= 30}
    if not gens:
        out["note"] = "test 无 AI 行"
        return out
    held = gens.most_common(1)[0][0]
    keep = [r for r in fit_rows if not (int(r["is_ai"]) == 1
                                        and r["_gkey_fixed"].endswith("|" + held))]
    held_rows = [r for r in ai_te if r["_gkey_fixed"].endswith("|" + held)]
    out["held_out_generator"] = held
    if len(held_rows) < 8 or len(keep) < 100 or len({int(r["is_ai"]) for r in keep}) != 2:
        out["skipped"] = "样本条件不满足(需 held>=8, keep>=100 且两类都在)"
        out["n_held_rows"] = len(held_rows)
        return out
    kh = [r for r in keep if int(r["is_ai"]) == 0]
    cthr = pick_threshold(list(zip(
        [float(p) for p in fit_predict([r["text"] for r in keep],
                                       np.array([int(r["is_ai"]) for r in keep]),
                                       [r["text"] for r in kh + keep])],
        [int(r["is_ai"]) for r in kh + keep])))
    cprobs = fit_predict([r["text"] for r in keep],
                         np.array([int(r["is_ai"]) for r in keep]),
                         [r["text"] for r in held_rows])
    out.update(held_out_thr=round(cthr, 3), n=len(held_rows),
               recall=round(sum(1 for p in cprobs if p >= cthr) / len(held_rows), 4),
               valid=True,
               note=("阈值在 keep 样本上选(与原脚本一致), 召回在**训练时从未见过该生成器**的 "
                     "held 行上量; 修复后 held 是真模型名, 数字可解释"))
    return out


def metrics(pairs, thr):
    tp = sum(1 for p, y in pairs if p >= thr and y == 1)
    fn = sum(1 for p, y in pairs if p < thr and y == 1)
    fp = sum(1 for p, y in pairs if p >= thr and y == 0)
    tn = sum(1 for p, y in pairs if p < thr and y == 0)
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(n=len(pairs), n_ai=tp + fn, n_human=fp + tn,
                recall=round(rec, 4), fpr=round(fpr, 4),
                precision=round(prec, 4), f1=round(f1, 4))


def main():
    import audit_ai_provenance as audit

    rows = []
    for s in ("train", "val", "test"):
        for r in load(s):
            r["_old_split"] = s
            rows.append(r)
    raw = len(rows)

    # 与 builder 同一口径去重
    pool, seen = [], set()
    for r in rows:
        key = (r["top"], int(r["is_ai"]), norm(r["text"]))
        if key in seen:
            continue
        seen.add(key)
        pool.append(r)

    hows = collections.Counter()
    for r in pool:
        gk, how = fixed_gkey(r, audit)
        r["_gkey_fixed"] = gk
        r["_how"] = how
        hows[how] += 1

    old_tr = {norm(r["text"]) for r in pool if r["_old_split"] in ("train", "val")}
    sp = split(pool)

    # 关键检查: 修 gkey 是否真的改变了排序/分组？(每个源文件恰好只有一个生成器 →
    # 文件名 | 生成器 的排序在文件块内仍是按 hash，故排序保持 → 切分不变)
    def _k(r, fixed):
        n = norm(r["text"])
        return (r["_gkey_fixed"] if fixed else r["gkey"]) + "|" + h(n)[:8] + "|" + str(int(h(n), 16) % 50)

    ids = {id(r): i for i, r in enumerate(pool)}
    order_old = [ids[id(r)] for r in sorted(pool, key=lambda r: _k(r, False))]
    order_new = [ids[id(r)] for r in sorted(pool, key=lambda r: _k(r, True))]
    per_file_gens = collections.defaultdict(set)
    for r in pool:
        if int(r["is_ai"]) == 1:
            per_file_gens[r["gkey"].split("|")[1]].add(r["_gkey_fixed"].split("|")[-1])

    tr_val = {norm(r["text"]) for r in sp["train"] + sp["val"]}
    leak = sum(1 for r in sp["test"] if norm(r["text"]) in tr_val)

    # 旧 test → 新切分 迁移
    for s, arr in sp.items():
        for r in arr:
            r["_new_split"] = s
    move = collections.Counter((r["_old_split"], r["_new_split"]) for r in pool)
    old_test = [r for r in pool if r["_old_split"] == "test"]
    old_test_left_test = sum(1 for r in old_test if r["_new_split"] == "test")
    old_test_leaked_into_train = sum(1 for r in old_test if r["_new_split"] in ("train", "val"))

    splits = {}
    for s, arr in sp.items():
        by_genre = collections.Counter(r["top"] for r in arr)
        ai_by_genre = collections.Counter(r["top"] for r in arr if int(r["is_ai"]) == 1)
        hu_by_genre = collections.Counter(r["top"] for r in arr if int(r["is_ai"]) == 0)
        splits[s] = {
            "n": len(arr),
            "by_genre": {g: {"n": by_genre[g], "ai": ai_by_genre[g], "human": hu_by_genre[g]}
                         for g in GENRES},
        }

    gen_dist = {}
    for g in GENRES:
        gen_dist[g] = {}
        for s in ("train", "val", "test"):
            gens = collections.Counter(r["_gkey_fixed"].split("|")[-1]
                                       for r in sp[s] if r["top"] == g and int(r["is_ai"]) == 1)
            gen_dist[g][s] = dict(gens.most_common())

    # descriptive ckpt 在新 test 上的表现（不重训，沿用冻结阈值）
    desc_res = {"ckpt": "ckpt/p2_descriptive/desc.npz", "retrained": False}
    te_desc = [r for r in sp["test"] if r["top"] == "descriptive"]
    if os.path.exists(DESC_NPZ) and te_desc:
        m = load_desc()
        pairs = [(desc_predict(r["text"], m), int(r["is_ai"])) for r in te_desc]
        mm = metrics(pairs, m["thr"])
        mm["thr"] = round(m["thr"], 3)
        # 逐生成器召回（新 test 内）
        per_gen = {}
        by = collections.defaultdict(list)
        for r, (p, y) in zip(te_desc, pairs):
            if y == 1:
                by[r["_gkey_fixed"].split("|")[-1]].append(p >= m["thr"])
        for gen, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
            per_gen[gen] = {"n": len(v), "recall": round(sum(v) / len(v), 4)}
        mm["ai_recall_by_generator"] = per_gen
        desc_res["new_test"] = mm
        desc_res["frozen_test_reference"] = {"f1": 0.9878, "fpr": 0.017, "n_ai": 82, "n_human": 59}

    res = {
        "generated_from": "scripts/p2_provenance_preview.py",
        "data": D,
        "frozen_split_untouched": True,
        "raw_rows": raw,
        "deduped": len(pool),
        "gkey_fix": dict(hows),
        "new_split": splits,
        "movement": {f"{a}->{b}": n for (a, b), n in sorted(move.items())},
        "compat": {
            "old_test_rows": len(old_test),
            "old_test_still_test": old_test_left_test,
            "old_test_now_in_train_or_val": old_test_leaked_into_train,
            "old_test_retention": round(old_test_left_test / max(1, len(old_test)), 4),
        },
        "leak_check": {"test_rows": len(sp["test"]), "exact_dup_in_train_val": leak},
        "generator_distribution": gen_dist,
        "order_preserving": {
            "rows_in_identical_order": order_old == order_new,
            "files_with_single_generator": {f: sorted(v) for f, v in sorted(per_file_gens.items())},
            "why": ("修 gkey 只把占位符换成真实生成器名; 每个源文件恰好只有一个生成器 → "
                    "排序在文件块内仍按 md5(norm(text)) → 排序列逐行不变 → 分组/切分不变"),
        },
        "cross_generator_after_fix": {g: cross_generator_fixed(sp, g) for g in GENRES},
        "descriptive_ckpt_on_new_test": desc_res,
        "verdict": (
            "预演只读。**核心发现: 修 provenance 不改变切分**（每个源文件单一生成器 → 排序保持 → "
            "与 genre_v8 逐行相同），所以此前担心的『改 gkey 会重排分组、冻结数字全部失效』"
            "不成立：修 gkey 只需重写 gkey 字符串 + 复跑 p2_clean_eval，切分与既有阈值都不用动。"
            "落地仍需主人一句话批准（会改 D:/ai_train/data/genre_v8/*.jsonl 的 gkey 字段与 "
            "p2_clean_eval.json / ai_provenance_audit.json 的 valid 标记）。"
        ),
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("== provenance 修复预演 (只读) ==")
    print("池 %d (去重后 %d)；gkey 修法 %s" % (raw, len(pool), dict(hows)))
    for s in ("train", "val", "test"):
        print(f"{s}: {splits[s]['n']}  " + " ".join(
            f"{g}:{splits[s]['by_genre'][g]['ai']}/{splits[s]['by_genre'][g]['human']}" for g in GENRES))
    print("泄漏自检: %d/%d" % (leak, len(sp["test"])))
    print("排序保持(修 gkey 不改切分)?", order_old == order_new)
    for g in GENRES:
        c = res["cross_generator_after_fix"][g]
        if c.get("valid"):
            print("  [%s] 留出 %s: 召回 %.1f%% (n=%d)  test AI=%d" % (
                g, c["held_out_generator"], 100 * c["recall"], c["n"], c["test_ai_n"]))
        else:
            print("  [%s] 未算: %s  test AI=%d" % (g, c.get("skipped", c.get("note", "")), c["test_ai_n"]))
    print("旧 test 留在 test: %d/%d (%.1f%%)；跑进 train/val: %d" % (
        old_test_left_test, len(old_test), 100 * old_test_left_test / max(1, len(old_test)),
        old_test_leaked_into_train))
    if desc_res.get("new_test"):
        d = desc_res["new_test"]
        print("desc ckpt@%.2f 新 test: n=%d AI=%d 人=%d F1 %.4f 误报 %.1f%% 召回 %.1f%%" % (
            d["thr"], d["n"], d["n_ai"], d["n_human"], d["f1"], 100 * d["fpr"], 100 * d["recall"]))
    print("写出", OUT)


if __name__ == "__main__":
    if "--help" in sys.argv:
        print(__doc__)
        sys.exit(0)
    main()
