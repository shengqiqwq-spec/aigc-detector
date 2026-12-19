# -*- coding: utf-8 -*-
"""中文「长口语」正样本缺口探测：豆瓣影评长评能不能当口语轴的长正样本（只读）

背景（回检#29，§1.35）：
- 中文架构 A/B/C 未拍板；A 的另一半（「口语/书面」二分类头）上一轮实测**打不过一条
  长度规则**（分组 OOF AUC 0.9916 vs 只用长度 0.9986；len<=143 规则 F1 0.9899）。
- 根因是**构造属性**：豆瓣短评采集判据是 8–200 字（中位 29），负类 v2ex 中位 452 →
  「口语=短」。§1.35 记的新缺口：**长口语正样本（>200 字，≥100 条）**。

本轮要回答两个问题（**只读**：不改 genre_v9_zh / 不改暂存 / 不落盘任何语料 / 不训任何模型到磁盘）：

A. 供给：豆瓣影评**长评**（不是短评）能不能采到 >200 字的真人口语体长文？
   - 列表：`movie.douban.com/review/best/?start=N`（翻页上限）
   - 详情：`m.douban.com/rexxar/api/v2/review/<id>`（正文 HTML；需 UA + Referer）
   - 量：拉多少条、过稿率、长度分布、分组键（subject id）数量
B. 这批长口语进来以后，A 的那个头**能不能打过长度基线**？
   - 控制组 H1 = §1.35 现状（短评 150 vs 书面 553）→ 必须逐位复现上一轮的 AUC
   - H2 = 短评 150 + 长评 N（同为口语轴正类）vs 书面 553
   - H3 = 只用长评 N vs 书面 553（长度与负类中位接近，是最干净的检验）
   每个对照组同时给「分组 5 折 OOF AUC」和「只用长度 AUC」。

只给数字，不替主人拍板 A/B/C；不改规则 / 冻结切分 / 发布数字。
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
V9 = os.environ.get("GENRE_DIR_V9ZH", r"D:/ai_train/data/genre_v9_zh")
STAGE = os.environ.get("ZH_STAGE_DIR", r"D:/ai_train/data/zh_gap_candidates")
OUT = os.path.join(ROOT, "docs", "zh_long_colloquial_probe.json")

# ---- 与 §1.35 完全同口径（控制组要逐位复现） ----
SEEDS = [0, 1, 2]
N_FOLDS = 5
BINARY_GRID = dict(ngram=(2, 5), max_features=120000, min_df=2, C=10)
LEN_MATCH_MAX = 250

# ---- 长评判据 ----
LONG_MIN = 200          # §1.35 说的「>200 字」
LONG_MAX = 5000         # 超长评论（>5000）不要：多为搬运/专栏，且口语体少见
MIN_CJK = 50            # 汉字 ≥50
DETAIL_SLEEP = 0.25
UA = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"
REFERER = "https://movie.douban.com/"

BEST_PAGES = [0, 20, 40, 60, 80]        # /review/best/?start=N 实测翻页上限（100 起为空）
BEST_MOVIES = ["1292052", "1291546", "1292063", "1292720", "1291561"]  # 肖申克/霸王别姬/美丽人生/阿甘/千与千寻
MOVIE_REVIEWS_COUNT = 20
TOP_FEATURES = 15                       # 特征诊断：看正面/负面权重最大的 char n-gram

# ---- 口语特征词表（只做描述性统计，不当分类器标签） ----
PARTICLES = "吧啊呀呢哦啦哈嘛呗诶哎噢哟咧咯"
FIRST_PERSON = "我咱俺"
COLLOQUIAL_WORDS = ["说实话", "讲真", "反正", "简直", "挺", "超级", "笑死", "无语",
                    "破防", "绝了", "好家伙", "不得不说", "咋", "啥", "我觉得", "感觉",
                    "其实", "真的", "特别", "就是"]
# 题材词（影评域）：只用来诊断「AUC 是语域还是题材」，不是判据
MOVIE_TOPIC_WORDS = ["电影", "导演", "剧情", "演员", "片子", "镜头", "影片", "影评",
                     "主角", "编剧", "台词", "一部", "观影", "上映", "影院", "角色"]
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
SENT_RE = re.compile(r"[。！？!?…\n]+")


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def norm_ws(s):
    return WS_RE.sub(" ", s).strip()


def strip_html(s):
    return norm_ws(TAG_RE.sub("", s or ""))


def cjk_n(s):
    return len(CJK_RE.findall(s))


def colloquial_profile(text):
    """口语特征密度（每 100 汉字）—— 描述性统计，不做分类。"""
    n_cjk = max(1, cjk_n(text))
    part = sum(text.count(c) for c in PARTICLES)
    fp = sum(text.count(c) for c in FIRST_PERSON)
    words = sum(text.count(w) for w in COLLOQUIAL_WORDS)
    excl = text.count("!") + text.count("！")
    sents = [x for x in SENT_RE.split(text) if x.strip()]
    mean_sent = n_cjk / max(1, len(sents))
    return {
        "cjk": n_cjk,
        "particle_per_100": round(part * 100.0 / n_cjk, 2),
        "first_person_per_100": round(fp * 100.0 / n_cjk, 2),
        "colloq_word_per_100": round(words * 100.0 / n_cjk, 2),
        "excl_per_100": round(excl * 100.0 / n_cjk, 2),
        "mean_sentence_cjk": round(mean_sent, 1),
    }


def summarize_profiles(texts):
    profs = [colloquial_profile(t) for t in texts]
    keys = ["particle_per_100", "first_person_per_100", "colloq_word_per_100",
            "excl_per_100", "mean_sentence_cjk"]

    def med(k):
        return round(float(np.median([p[k] for p in profs])), 2)

    out = {k: med(k) for k in keys}
    out["n"] = len(texts)
    out["particle_ge_1_per_100_share"] = round(
        float(np.mean([p["particle_per_100"] >= 1.0 for p in profs])), 4)
    out["first_person_ge_2_per_100_share"] = round(
        float(np.mean([p["first_person_per_100"] >= 2.0 for p in profs])), 4)
    return out


# ---------------------------------------------------------------- 供给探测
def probe_douban_long(session, sleep=DETAIL_SLEEP, max_detail=130):
    """拉长评 id → 详情 → 过滤。返回候选行 + 账目（不落盘任何语料）。"""
    import requests  # noqa: F401  (session 已带 headers)

    acc = {"list_requests": [], "ids": [], "detail_requests": 0,
           "detail_ok": 0, "detail_err": 0, "errors": []}

    def list_page(url, label):
        try:
            r = session.get(url, timeout=15)
            if "rexxar" in url:
                # rexxar 的影片影评列表是 JSON（不是 HTML）→ 直接读 reviews[].id
                try:
                    ids = [str(x["id"]) for x in (r.json().get("reviews") or [])]
                except Exception:  # noqa: BLE001
                    ids = []
            else:
                ids = re.findall(r"/review/(\d+)/", r.text)
            acc["list_requests"].append({"label": label, "url": url,
                                         "status": r.status_code,
                                         "ids": len(set(ids))})
            return list(set(ids))
        except Exception as e:  # noqa: BLE001
            acc["list_requests"].append({"label": label, "url": url,
                                         "status": None, "ids": 0})
            acc["errors"].append({"label": label, "err": "%s: %s" % (type(e).__name__, e)})
            return []

    for start in BEST_PAGES:
        acc["ids"] += list_page(
            "https://movie.douban.com/review/best/?start=%d" % start, "best:%d" % start)
    for mid in BEST_MOVIES:
        acc["ids"] += list_page(
            "https://m.douban.com/rexxar/api/v2/movie/%s/reviews?count=%d&start=0"
            % (mid, MOVIE_REVIEWS_COUNT), "movie:%s" % mid)

    seen_ids, ids = set(), []
    for i in acc["ids"]:
        if i not in seen_ids:
            seen_ids.add(i)
            ids.append(i)
    acc["ids_unique"] = len(ids)

    rows, rejected = [], collections.Counter()
    seen_text = set()
    for rid in ids[:max_detail]:
        acc["detail_requests"] += 1
        try:
            r = session.get("https://m.douban.com/rexxar/api/v2/review/%s" % rid, timeout=15)
            if r.status_code != 200:
                acc["detail_err"] += 1
                rejected["http_%s" % r.status_code] += 1
                continue
            d = r.json()
        except Exception as e:  # noqa: BLE001
            acc["detail_err"] += 1
            acc["errors"].append({"review": rid, "err": "%s: %s" % (type(e).__name__, e)})
            continue
        acc["detail_ok"] += 1
        text = strip_html(d.get("content") or "")
        n = len(text)
        if n < LONG_MIN:
            rejected["too_short"] += 1
            continue
        if n > LONG_MAX:
            rejected["too_long"] += 1
            continue
        if cjk_n(text) < MIN_CJK:
            rejected["too_few_cjk"] += 1
            continue
        key = norm_ws(text)
        if key in seen_text:
            rejected["dup"] += 1
            continue
        seen_text.add(key)
        subj = (d.get("subject") or {}).get("id") or "movie:unknown"
        rows.append({
            "rid": rid, "text": text, "len": n,
            "gkey": "douban_review:%s" % subj,
            "subject_id": str(subj),
            "useful_count": d.get("useful_count"),
            "rating": d.get("rating"),
            "create_time": d.get("create_time"),
        })
        time.sleep(sleep)

    acc["rejected"] = dict(rejected)
    acc["accepted"] = len(rows)
    acc["pass_rate"] = round(len(rows) / max(1, acc["detail_requests"]), 4)
    return rows, acc


# ---------------------------------------------------------------- 头评估
def group_folds(groups, y, n_folds, seed):
    rng = random.Random(seed)
    g2 = collections.defaultdict(list)
    for i, g in enumerate(groups):
        g2[g].append(i)
    items = sorted(g2.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rng.shuffle(items)
    items.sort(key=lambda kv: -len(kv[1]))
    folds = [[] for _ in range(n_folds)]
    for g, idxs in items:
        k = min(range(n_folds), key=lambda j: (len(folds[j]), j))
        folds[k].extend(idxs)
    return folds


def oof_predict(xs, ys, groups, seed, row_idx=None):
    idx = list(range(len(xs))) if row_idx is None else list(row_idx)
    sx = [xs[i] for i in idx]
    sy = [ys[i] for i in idx]
    sg = [groups[i] for i in idx]
    folds = group_folds(sg, sy, N_FOLDS, seed)
    oof = np.zeros(len(sx))
    for k in range(N_FOLDS):
        te = folds[k]
        tr = [i for j, f in enumerate(folds) if j != k for i in f]
        vec = TfidfVectorizer(analyzer="char", ngram_range=BINARY_GRID["ngram"],
                              sublinear_tf=True, max_features=BINARY_GRID["max_features"],
                              min_df=BINARY_GRID["min_df"])
        Xtr = vec.fit_transform([sx[i] for i in tr])
        clf = LogisticRegression(C=BINARY_GRID["C"], max_iter=2000,
                                 class_weight="balanced")
        clf.fit(Xtr, np.array([sy[i] for i in tr]))
        oof[te] = clf.predict_proba(vec.transform([sx[i] for i in te]))[:, 1]
    return oof


def thr_metrics(y, p, thr):
    y = np.asarray(y)
    hit = p >= thr
    tp = int((hit & (y == 1)).sum())
    fp = int((hit & (y == 0)).sum())
    fn = int((~hit & (y == 1)).sum())
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, int((y == 0).sum()))
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return {"recall": round(rec, 4), "fpr": round(fpr, 4), "precision": round(prec, 4),
            "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def best_cutoff_length_rule(lens, y):
    best = None
    for cut in range(int(lens.min()), int(lens.max()) + 1):
        m = thr_metrics(y, (lens <= cut).astype(float), 0.5)
        if best is None or m["f1"] > best[0]:
            best = (m["f1"], cut, m)
    return {"cutoff_len": best[1], **best[2]}


def punct_norm(t):
    """排版归一：抹掉 ASCII 字母数字与空白（v2ex 负类的「。 」「 1」「： 」这类痕迹）。

    只用于对照实验：如果抹掉这些痕迹后 AUC 掉下来，说明头靠的是**排版**不是语域。
    """
    t = re.sub(r"[A-Za-z0-9]+", "x", t)
    return re.sub(r"\s+", "", t)


def eval_arm(name, pos_rows, neg_rows, seeds=SEEDS, transform=None):
    """一组「正类 vs 负类」的分组 OOF 评估（正=口语轴，负=书面）。"""
    fx = transform or (lambda s: s)
    xs = [fx(r["text"]) for r in pos_rows] + [fx(r["text"]) for r in neg_rows]
    ys = [1] * len(pos_rows) + [0] * len(neg_rows)
    groups = [r["gkey"] for r in pos_rows] + [r["gkey"] for r in neg_rows]
    lens = np.array([len(t) for t in xs])
    y = np.array(ys)
    is_pos = y == 1

    per_seed = []
    for seed in seeds:
        oof = oof_predict(xs, ys, groups, seed)
        per_seed.append({
            "seed": seed,
            "oof_auc": round(float(roc_auc_score(ys, oof)), 4),
            "length_only_auc": round(float(roc_auc_score(ys, -lens)), 4),
            "at_0_5": thr_metrics(ys, oof, 0.5),
        })
    mean_auc = round(float(np.mean([s["oof_auc"] for s in per_seed])), 4)
    len_auc = per_seed[0]["length_only_auc"]
    oof0 = oof_predict(xs, ys, groups, seeds[0])

    # 长度配平子集（负类只留 <= LEN_MATCH_MAX）
    lm = (~is_pos & (lens <= LEN_MATCH_MAX)) | is_pos
    lm_neg_n = int((~is_pos & (lens <= LEN_MATCH_MAX)).sum())
    lm_pos_n = int((lm & is_pos).sum())
    lm_model_auc = (round(float(roc_auc_score(y[lm], oof0[lm])), 4)
                    if lm_pos_n >= 5 and lm_neg_n >= 5 else None)
    lm_len_auc = (round(float(roc_auc_score(y[lm], -lens[lm])), 4)
                  if lm_pos_n >= 5 and lm_neg_n >= 5 else None)

    return {
        "arm": name,
        "pos_n": len(pos_rows), "pos_groups": len({r["gkey"] for r in pos_rows}),
        "neg_n": len(neg_rows), "neg_groups": len({r["gkey"] for r in neg_rows}),
        "runs": per_seed,
        "mean_oof_auc": mean_auc,
        "length_only_auc_seed0": len_auc,
        "head_beats_length_baseline": bool(mean_auc > len_auc),
        "auc_gap_vs_length": round(mean_auc - len_auc, 4),
        "length_matched_eval": {
            "neg_max_len": LEN_MATCH_MAX, "n_pos": lm_pos_n, "n_neg": lm_neg_n,
            "model_auc": lm_model_auc, "length_only_auc": lm_len_auc,
        },
        "length_rule_best": best_cutoff_length_rule(lens, y),
        "len_stats": {
            "pos_min": int(lens[is_pos].min()), "pos_median": int(np.median(lens[is_pos])),
            "pos_max": int(lens[is_pos].max()),
            "neg_min": int(lens[~is_pos].min()), "neg_median": int(np.median(lens[~is_pos])),
            "neg_max": int(lens[~is_pos].max()),
        },
    }


def top_features(pos_rows, neg_rows, k=TOP_FEATURES):
    """全量拟合一遍，把权重最大的 char n-gram 拉出来：看头学的是语域还是题材（影评词）。

    这是「高 AUC 是不是主题泄漏」的唯一直接证据 —— 若 pos_top 里全是 电影/导演/剧情 这类
    题材词，AUC 再高也只说明「这是豆瓣影评不是 v2ex 帖」，不是「这是口语」。
    """
    xs = [r["text"] for r in pos_rows] + [r["text"] for r in neg_rows]
    ys = np.array([1] * len(pos_rows) + [0] * len(neg_rows))
    vec = TfidfVectorizer(analyzer="char", ngram_range=BINARY_GRID["ngram"],
                          sublinear_tf=True, max_features=BINARY_GRID["max_features"],
                          min_df=BINARY_GRID["min_df"])
    X = vec.fit_transform(xs)
    clf = LogisticRegression(C=BINARY_GRID["C"], max_iter=2000,
                             class_weight="balanced").fit(X, ys)
    names = np.array(vec.get_feature_names_out())
    coef = clf.coef_[0]
    order = np.argsort(coef)
    pos_top = [{"g": str(names[i]), "w": round(float(coef[i]), 3)}
               for i in order[::-1][:k]]
    neg_top = [{"g": str(names[i]), "w": round(float(coef[i]), 3)} for i in order[:k]]
    movie_hits = [t for t in MOVIE_TOPIC_WORDS
                  if any(t in d["g"] for d in pos_top)]
    return {"pos_top": pos_top, "neg_top": neg_top,
            "movie_topic_words_in_pos_top": movie_hits,
            "n_movie_topic_tokens_in_pos_top": len(movie_hits)}


def main():
    ap = argparse.ArgumentParser(
        description="中文长口语正样本（豆瓣影评长评）供给 + 口语轴头可行性探测（只读）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--sleep", type=float, default=DETAIL_SLEEP)
    ap.add_argument("--max-detail", type=int, default=130)
    args = ap.parse_args()

    t0 = time.time()
    import requests

    # ---------- 读盘上两组基准（与 §1.35 同口径） ----------
    pos_short = load_jsonl(os.path.join(STAGE, "douban_short.jsonl"))
    v9 = []
    for name in ("train", "val", "test"):
        for r in load_jsonl(os.path.join(V9, name + ".jsonl")):
            r["_split"] = name
            v9.append(r)
    neg = [r for r in v9 if r["is_ai"] == 0 and r["top"] != "colloquial"]

    # ---------- A. 长评供给探测 ----------
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA, "Referer": REFERER})
    long_rows, acc = probe_douban_long(sess, sleep=args.sleep, max_detail=args.max_detail)

    lens_long = np.array([len(r["text"]) for r in long_rows])
    supply = {
        "source": "豆瓣影评长评（rexxar review API）",
        "list_endpoints": {
            "best": "https://movie.douban.com/review/best/?start=N (N=0..80)",
            "movie_reviews": "https://m.douban.com/rexxar/api/v2/movie/<id>/reviews?count=20&start=0",
            "detail": "https://m.douban.com/rexxar/api/v2/review/<id>  → content(HTML)",
            "headers": "User-Agent(手机) + Referer: https://movie.douban.com/",
            "gotcha": ("影评详情页 `movie.douban.com/review/<id>/` 直取会被 302 到 "
                       "sec.douban.com 验证页；rexxar JSON API 不走那个跳转，正文在 content 字段；"
                       "`movie.douban.com/j/review/<id>/full` 只给 HTML 摘要"),
        },
        "criteria": {"len_min": LONG_MIN, "len_max": LONG_MAX, "min_cjk": MIN_CJK,
                     "dedupe": "norm_ws 去重", "group_key": "douban_review:<subject_id>"},
        "probe": acc,
        "accepted_len": {
            "min": int(lens_long.min()) if len(lens_long) else None,
            "median": int(np.median(lens_long)) if len(lens_long) else None,
            "max": int(lens_long.max()) if len(lens_long) else None,
            "ge_200": int((lens_long >= LONG_MIN).sum()) if len(lens_long) else 0,
        },
        "n_groups": len({r["gkey"] for r in long_rows}),
        "n_distinct_subjects": len({r["subject_id"] for r in long_rows}),
        "probe_seconds": round(time.time() - t0, 1),
    }

    # ---------- B. 口语特征对照（短评 / 长评 / 书面负类） ----------
    markers = {
        "douban_short_150": summarize_profiles([r["text"] for r in pos_short]),
        "douban_long": summarize_profiles([r["text"] for r in long_rows]) if long_rows else None,
        "v2ex_written_553": summarize_profiles([r["text"] for r in neg]),
    }

    # ---------- C. 头的三组对照 ----------
    arms = []
    arms.append(eval_arm("H1_short_only", pos_short, neg))
    neg_topic = [r for r in neg if r["gkey"] in ("v2ex:movie", "v2ex:tv")]
    if long_rows:
        arms.append(eval_arm("H2_short_plus_long", pos_short + long_rows, neg))
        arms.append(eval_arm("H3_long_only", long_rows, neg))
        # 两个混淆对照（§D 特征诊断给出怀疑后加的）:
        arms.append(eval_arm("H4_long_vs_topic_matched_neg", long_rows, neg_topic))
        arms.append(eval_arm("H5_long_vs_neg_punct_norm", long_rows, neg,
                             transform=punct_norm))
    head = {a["arm"]: a for a in arms}

    h1 = head["H1_short_only"]
    h2 = head.get("H2_short_plus_long")
    h3 = head.get("H3_long_only")
    h4 = head.get("H4_long_vs_topic_matched_neg")
    h5 = head.get("H5_long_vs_neg_punct_norm")
    feat_diag = ({"H3_long_only": top_features(long_rows, neg),
                  "H2_short_plus_long": top_features(pos_short + long_rows, neg)}
                 if long_rows else {})

    res = {
        "generated_from": "scripts/zh_long_colloquial_probe.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "read_only": True,
        "collected_corpus": False,
        "data": {"genre_v9_zh": V9, "staging": STAGE},
        "purpose": ("§1.35 记的新缺口：选项 A 的「口语/书面」二分类头缺**长口语正样本**"
                    "（>200 字，≥100 条）。本报告量两件事：① 豆瓣影评长评能不能供给长口语"
                    "（供给率/长度/口语特征）；② 长评入池后头能不能打过长度基线。只读，不落盘语料。"),
        "control_vs_1_35": {
            "expected_from_1_35": {"mean_oof_auc": 0.9916, "length_only_auc": 0.9986,
                                   "length_rule_f1": 0.9899, "length_rule_cutoff": 143},
            "measured_H1": {"mean_oof_auc": h1["mean_oof_auc"],
                            "length_only_auc": h1["length_only_auc_seed0"],
                            "length_rule_f1": h1["length_rule_best"]["f1"],
                            "length_rule_cutoff": h1["length_rule_best"]["cutoff_len"]},
        },
        "A_supply": supply,
        "B_colloquial_markers": markers,
        "C_head_arms": head,
        "D_feature_diagnostic": feat_diag,
        "readout": {
            "supply_ok": bool(long_rows and len(long_rows) >= 100),
            "long_n": len(long_rows),
            "long_median_len": supply["accepted_len"]["median"],
            "short_median_len": int(np.median([len(r["text"]) for r in pos_short])),
            "neg_median_len": int(np.median([len(r["text"]) for r in neg])),
            "H1_head_beats_length": h1["head_beats_length_baseline"],
            "H2_head_beats_length": h2["head_beats_length_baseline"] if h2 else None,
            "H3_head_beats_length": h3["head_beats_length_baseline"] if h3 else None,
            "H1_mean_auc": h1["mean_oof_auc"], "H1_length_auc": h1["length_only_auc_seed0"],
            "H2_mean_auc": h2["mean_oof_auc"] if h2 else None,
            "H2_length_auc": h2["length_only_auc_seed0"] if h2 else None,
            "H3_mean_auc": h3["mean_oof_auc"] if h3 else None,
            "H3_length_auc": h3["length_only_auc_seed0"] if h3 else None,
            "H4_topic_matched_mean_auc": h4["mean_oof_auc"] if h4 else None,
            "H4_topic_matched_length_auc": h4["length_only_auc_seed0"] if h4 else None,
            "H4_neg_n": h4["neg_n"] if h4 else None,
            "H5_punct_norm_mean_auc": h5["mean_oof_auc"] if h5 else None,
            "H5_punct_norm_length_auc": h5["length_only_auc_seed0"] if h5 else None,
            "H3_movie_topic_tokens_in_pos_top": (
                len(feat_diag["H3_long_only"]["movie_topic_words_in_pos_top"]) if feat_diag else None),
            "markers_first_person_per_100": {
                "short": markers["douban_short_150"]["first_person_per_100"],
                "long": markers["douban_long"]["first_person_per_100"] if markers["douban_long"] else None,
                "written": markers["v2ex_written_553"]["first_person_per_100"]},
            "markers_colloq_word_per_100": {
                "short": markers["douban_short_150"]["colloq_word_per_100"],
                "long": markers["douban_long"]["colloq_word_per_100"] if markers["douban_long"] else None,
                "written": markers["v2ex_written_553"]["colloq_word_per_100"]},
            "markers_mean_sentence_cjk": {
                "short": markers["douban_short_150"]["mean_sentence_cjk"],
                "long": markers["douban_long"]["mean_sentence_cjk"] if markers["douban_long"] else None,
                "written": markers["v2ex_written_553"]["mean_sentence_cjk"]},
        },
        "does_not_change": ("不改 §1.11 E 的 A/B/C 决策状态、不改 §7 门禁、不改 claim_gate、"
                            "不动 genre_v9_zh 与暂存、不落盘语料、不落盘 ckpt、不接入 detect()"),
        "caveats": [
            "**本报告不落盘任何语料**：长评文本只在内存里用于统计与 OOF 评估，报告只留计数/分位/特征密度",
            "评分用的是 char(2,5) TF-IDF + LR(C=10, balanced)、分组 5 折 OOF、种子 0/1/2 —— 与 §1.35 同口径；"
            "H1 必须逐位复现上一轮（0.9916 / 0.9986 / 143）才说明口径没漂",
            "豆瓣长评是**影评**（域轴属 descriptive），口语轴要的是**语域**。二者是两条轴（§3.3）："
            "长评当「口语轴正类」只在其语域确实口语时才成立，B 段的口语特征密度是唯一证据；"
            "如果长评的口语特征密度接近书面负类，那它**不能**当口语轴正样本",
            "长度仍是强特征：H3（只用长评）的负类中位仍低于长评中位 → 必须与 length_only_auc 一起读；"
            "length_matched_eval 只把负类截到 ≤250 字，不等于完全配平",
            "分组 OOF 的组数少（正类=影片 id / 负类=11 个 v2ex 节点）→ AUC 波动比一般 5 折大",
            "长度规则（best_cutoff_length_rule）的截断是在同一批样本上挑的 → in-sample 上限，不是模型成绩",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("supply: detail_ok=%d accepted=%d (%.1f%%) median_len=%s groups=%d"
          % (acc["detail_ok"], len(long_rows), 100 * acc["pass_rate"],
             supply["accepted_len"]["median"], supply["n_distinct_subjects"]))
    for k, a in head.items():
        print("%-30s n_pos=%3d neg=%3d auc=%.4f len_auc=%.4f gap=%+.4f"
              % (k, a["pos_n"], a["neg_n"], a["mean_oof_auc"],
                 a["length_only_auc_seed0"], a["auc_gap_vs_length"]))
    print("wrote %s (%.1fs)" % (os.path.abspath(args.out), res["elapsed_s"]))


if __name__ == "__main__":
    main()
