# -*- coding: utf-8 -*-
"""回检#20（P2 准备）：P2 缺口补样的「小批量试产」——先量过滤丢弃率，再算要生成多少 raw

背景（§1.17 / §1.21 / §1.25）：
  - P2 第二子项目缺口 = instructional 池 +79 条 AI / colloquial 池 +56 条 AI；
    盘上余量 0 → 只能新生成；colloquial 还必须来自 VL-30B 之外的第二生成器。
  - §1.25 已把 `D:/models/ov_qwen1.5b`（Qwen2.5-1.5B-Instruct-int4-ov）恢复并冒烟，
    但明确写了一句「不含质量过滤丢弃率，本轮未测」。
  - 且 `scripts/gen_ai_text.py` 的 `bad_en` 长度下界是 400 字，会把 colloquial 短帖
    （60-350 字）整批判坏 → 两个缺口必须各走各的 clean/filter 判据。

本脚本做的事（**不碰 genre_v8、不动池子、不重训**）：
  1. 按每个缺口自己的 prompt 与长度/格式判据，用本地 GPU 上的 Qwen2.5-1.5B 试产 N 条；
  2. 实测量出 raw → 通过率（分原因计数），据此把「净缺口 79/56」反推成「要生成多少 raw」；
  3. 通过的候选只写到**暂存目录** `D:/ai_train/data/p2_gap_candidates/<genre>.jsonl`
     （带 `top` / `is_ai=1` / `src` / `gkey` 字段，合并时可直接喂 builder），
     **不合并进 genre_v8**——合并就会改变贪心分组 → 冻结切分作废、descriptive 0.9878/1.7%
     要在新切分重测（ckpt 不重训），这一步仍等主人拍板。

输出：docs/p2_gap_pilot.json（报告）+ 暂存目录（仅通过判据的候选）。
用法：
  D:/ai_train/venv/Scripts/python.exe scripts/p2_gap_pilot.py --attempts 10 --seed 20
  --attempts 控制每个文体试产多少条 raw；--genres instructional,colloquial 可只跑一个。
"""
import argparse
import json
import os
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_gap_pilot.json")
SUPPLY = os.path.join(ROOT, "docs", "p2_pool_supply_audit.json")
V8_DIR = r"D:/ai_train/data/genre_v8"
STAGE_DIR = r"D:/ai_train/data/p2_gap_candidates"
MODEL_DIR = r"D:/models/ov_qwen1.5b"
MODEL_NAME = "Qwen2.5-1.5B-Instruct-int4-ov"
POOL_COLLOQUIAL_GENERATORS = ["Qwen3-VL-30B-A3B"]
POOL_INSTRUCTIONAL_HAS_15B_FAMILY = True

# 每个缺口自己的长度/格式判据（关键：colloquial 不能用 gen_ai_text.bad_en 的 400 字下界）
# 长度区间先按 genre_v8 池内该文体 AI 行的实际分位定（第一版拍脑袋的 150-800 / 60-350
# 在试产里 8/8 instructional 因 >800 被拒：prompt 要「150-250 words」≈ 900-1500 字，
# 判据和 prompt 自相矛盾）。现在区间来自实测分位，并写进报告里的 pool_length_stats。
RULES = {
    "instructional": {
        "min_chars": 500,
        "max_chars": 1500,
        "must_have_numbered_steps": True,
        "ascii_ratio_min": 0.90,
        "emoji_max": 0,
        "why": "对齐池内 instructional AI（min 572 / p25 1008 / med 1153 / max 2180）→ 500-1500；需有编号步骤，否则是普通说明文",
    },
    "colloquial": {
        "min_chars": 300,
        "max_chars": 1200,
        "must_have_numbered_steps": False,
        "ascii_ratio_min": 0.90,
        "emoji_max": 0,
        "why": "对齐池内 colloquial AI（min 363 / p25 766 / med 949 / max 2271）→ 300-1200；"
               "不用 gen_ai_text.bad_en 的 400 字下界（短帖会被整批判坏，§1.25 G1）；禁 emoji/标题行",
    },
}

INSTRUCTIONAL_TOPICS = [
    "descale an electric kettle", "replace a bike inner tube", "set up a home Wi-Fi router",
    "clean a front-loading washing machine", "organize a small pantry", "back up a phone to a computer",
    "brew pour-over coffee", "prepare for a job interview", "renew a passport",
    "defrost a small freezer", "sharpen kitchen knives", "remove a red wine stain from a carpet",
    "change a car tire", "set up a budget spreadsheet", "start a vegetable garden in pots",
]
INSTRUCTIONAL_PROMPT = (
    "Write clear step-by-step instructions, about 150 words, explaining how to {topic}. "
    "Number the steps. No title, no emojis."
)

COLLOQUIAL_TOPICS = [
    "your train is late again", "the coffee shop near you closed early", "a rainy Monday commute",
    "your phone battery dying by noon", "exam week stress", "the gym being packed at 7pm",
    "a noisy neighbor", "waiting in line for 40 minutes", "a bad haircut",
    "trying to cook dinner after a long day", "a lost umbrella", "the wifi going down mid-meeting",
    "a surprisingly good cheap lunch", "a delayed parcel", "a cold that will not go away",
]
COLLOQUIAL_PROMPT = (
    "Write a casual personal post about 120 words long about {topic}. "
    "Sound like an ordinary person typing quickly. No hashtags, no emojis, no title."
)

# prompt 回声：上面池子里就有这类脏行（"We are creating a concise set of step-by-step instructions..."）
META_MARKERS = [
    "write clear step-by-step", "write a short casual", "150 to 250 words", "about 150 words",
    "120 words long", "number the steps", "one to three sentences", "ordinary person typing",
    "we are creating", "approximately 150 words", "social media post", "write a step-by-step",
    "step-by-step instructions,", "no hashtags", "no emojis",
    "as an ai", "language model", "i'm sorry", "i am sorry", "i cannot", "i can't",
    "let me know how i can", "my default response", "i've misunderstood",
    "misunderstood the request", "hope this helps", "let me know if you",
]

# 标题行：池内 AI 行有 27%（instructional）/ 42%（colloquial）带「短标题行 + 空行」而人类 0%
# → 可被模型当捷径的格式痕迹。新候选一律剥掉，不给它添砖。
_TITLE_LINE = re.compile(r"^[^\n]{1,70}\n[ \t]*\n")

# emoji / 符号区（去掉 ☕️ 之外的乱码字符还能留在正文里的那类）
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D\u2190-\u21FF\u2700-\u27BF]"
)


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def clean_text(t):
    t = re.sub(r"^```.*?\n", "", t)
    t = t.replace("```", "")
    t = re.sub(r"^(Certainly|Sure|Of course|Absolutely)[!,.]\s*", "", t, flags=re.I)
    t = re.sub(r"^(Here (is|are)|Here's)[^:]{0,40}:\s*", "", t, flags=re.I)
    t = re.sub(r"^As an AI[^.]*\.\s*", "", t, flags=re.I)
    t = re.sub(r"\*\*", "", t)
    t = re.sub(r"^\s*#+\s*[^\n]{0,60}\n+", "", t)
    t = _TITLE_LINE.sub("", t)
    t = re.sub(r"#\S+", "", t)  # hashtags（含 unicode tag）
    t = _EMOJI.sub("", t)       # emoji（col 试产里"#☕️☕️" 这种垃圾就是它带进来的）
    t = t.strip().strip('"').strip()
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def reject_reason(text, genre, pool_norms, seen_norms):
    r = RULES[genre]
    if not text:
        return "empty"
    low = text.lower()
    head = low[:200]
    for m in META_MARKERS:
        if m in head:
            return "meta_echo"
    if len(text) < r["min_chars"]:
        return f"too_short(<{r['min_chars']})"
    if len(text) > r["max_chars"]:
        return f"too_long(>{r['max_chars']})"
    asc = sum(1 for c in text if ord(c) < 128)
    if asc / len(text) < r["ascii_ratio_min"]:
        return "non_ascii"
    if r.get("emoji_max", 0) == 0 and _EMOJI.search(text):
        return "emoji"
    if r.get("emoji_max", 0) == 0 and text.count("#") > 0:
        return "hashtag"
    if r["must_have_numbered_steps"]:
        # 至少有 "1." / "1)" / "Step 1" 的编号结构，或 ≥2 行以数字开头
        numbered = len(re.findall(r"(?m)^\s*(?:\d+[.)]|step\s*\d+)", text))
        if numbered < 2:
            return "no_numbered_steps"
    else:
        if "\n\n" in text and len(text.split("\n\n")[0]) < 40:
            return "title_line"  # 社交帖不该带标题行
    n = norm(text)
    if n in pool_norms:
        return "dup_pool"
    if n in seen_norms:
        return "dup_within"
    return None


def load_pool_norms():
    out = set()
    for name in ("train", "val", "test"):
        p = os.path.join(V8_DIR, name + ".jsonl")
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding="utf-8"):
            if line.strip():
                out.add(norm(json.loads(line)["text"]))
    return out


def pool_format_artifacts(genres):
    """池内「短标题行 + 空行」格式痕迹的占比（AI vs 人类）——新候选剥标题行的依据。"""
    cnt = {g: {0: [0, 0], 1: [0, 0]} for g in genres}
    for name in ("train", "val", "test"):
        p = os.path.join(V8_DIR, name + ".jsonl")
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            g = r.get("top")
            if g not in cnt:
                continue
            ai = int(r["is_ai"])
            t = r["text"]
            cnt[g][ai][1] += 1
            if "\n" in t and len(t.split("\n")[0]) < 60 and t.split("\n")[1].strip() == "":
                cnt[g][ai][0] += 1
    out = {}
    for g in genres:
        out[g] = {}
        for ai in (0, 1):
            k, n = cnt[g][ai]
            out[g]["ai" if ai else "human"] = {"sample": k, "n": n,
                                               "share": round(k / n, 4) if n else None}
    return out


def pool_length_stats(genres):
    """池内该文体 AI/人类的字符数分位——长度判据的证据来源（不拍脑袋）。"""
    lens = {g: {0: [], 1: []} for g in genres}
    for name in ("train", "val", "test"):
        p = os.path.join(V8_DIR, name + ".jsonl")
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            g = r.get("top")
            if g in lens:
                lens[g][int(r["is_ai"])].append(len(r["text"]))
    out = {}
    for g in genres:
        out[g] = {}
        for ai in (0, 1):
            L = sorted(lens[g][ai])
            if not L:
                continue
            out[g]["ai" if ai else "human"] = {
                "n": len(L), "min": L[0], "p25": L[len(L) // 4], "median": L[len(L) // 2],
                "p75": L[3 * len(L) // 4], "max": L[-1],
            }
    return out


def main():
    ap = argparse.ArgumentParser(description="P2 缺口补样小批量试产（不并入 genre_v8）")
    ap.add_argument("--attempts", type=int, default=10, help="每个文体试产的 raw 条数")
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--genres", default="instructional,colloquial")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--clean-stage", action="store_true", help="先清掉暂存目录里这两个文体旧试产行")
    args = ap.parse_args()

    genres = [g.strip() for g in args.genres.split(",") if g.strip()]
    for g in genres:
        if g not in RULES:
            raise SystemExit(f"unknown genre {g}")

    if os.path.abspath(STAGE_DIR).replace("\\", "/").lower().startswith(
            os.path.abspath(V8_DIR).replace("\\", "/").lower()):
        raise SystemExit("refusing: staging dir is inside genre_v8")

    supply = json.load(open(SUPPLY, encoding="utf-8"))
    gb = supply["gap_budget"]
    needs = {
        "instructional": int(gb["instructional_ai_test"]["need"]),
        "colloquial": int(gb["colloquial_ai_test"]["need"]),
    }

    import random
    rng = random.Random(args.seed)

    import openvino_genai as ovg
    t0 = time.time()
    pipe = ovg.LLMPipeline(MODEL_DIR, args.device)
    load_s = time.time() - t0
    cfg = pipe.get_generation_config()
    cfg.max_new_tokens = 260
    cfg.temperature = 0.9
    cfg.top_p = 0.92
    cfg.repetition_penalty = 1.12
    cfg.do_sample = True

    pool_norms = load_pool_norms()
    os.makedirs(STAGE_DIR, exist_ok=True)
    if args.clean_stage:
        for g in genres:
            fp = os.path.join(STAGE_DIR, g + ".jsonl")
            if os.path.isfile(fp):
                os.remove(fp)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "read_only_pool": True,
        "purpose": "P2 缺口（instructional +79 AI / colloquial +56 AI）补样试产：先量过滤丢弃率与单条耗时，"
                   "把净缺口反推成 raw 条数；候选只落暂存目录，不并入 genre_v8",
        "model": {
            "dir": MODEL_DIR, "name": MODEL_NAME, "device": args.device,
            "openvino_genai": getattr(ovg, "__version__", "unknown"),
            "load_s": round(load_s, 1),
        },
        "gap_source": {"path": "docs/p2_pool_supply_audit.json",
                       "need": needs},
        "rules": RULES,
        "pool_length_stats": pool_length_stats(genres),
        "pool_format_artifacts": pool_format_artifacts(genres),
        "format_artifact_note": "池内 AI 行有相当比例带「短标题行+空行」而人类 0%（见 pool_format_artifacts）"
                                "→ 新候选在 clean 阶段剥掉标题行，避免继续给模型喂格式捷径",
        "rule_calibration_note": "第一版判据（instructional 150-800 / colloquial 60-350）与 prompt 的"
                                 "「150-250 words」自相矛盾，8/8 instructional 因 >800 被拒 → "
                                 "改成按池内 AI 行实测分位定区间，且禁 emoji/hashtag/标题行。",
        "second_generator": {
            "colloquial": {
                "pool_generators": POOL_COLLOQUIAL_GENERATORS,
                "this_model": MODEL_NAME,
                "is_second_generator": MODEL_NAME not in POOL_COLLOQUIAL_GENERATORS,
                "note": "VL-30B 之外的不同模型家族 → 补进池子后 colloquial 才有跨生成器可测",
            },
            "instructional": {
                "pool_has_15b_family": POOL_INSTRUCTIONAL_HAS_15B_FAMILY,
                "this_model": MODEL_NAME,
                "is_second_generator": False,
                "note": "池内 3 个生成器已含 qwen2.5-1.5b 家族（§1.25 F）→ 只加条数，不是新生成器",
            },
        },
        "pilots": {},
        "staging": {
            "dir": STAGE_DIR,
            "merged_into_pool": False,
            "genre_v8_untouched": True,
            "frozen_split_invalidated_if_merged": True,
            "why_wait": "往池子加行会改变贪心分组 → genre_v8 冻结切分作废，"
                        "descriptive 0.9878/1.7% 要在新切分重测（ckpt 不重训）；等主人拍板再合并",
        },
        "not_done": ["未合并进 genre_v8", "未重切分", "未重训任何模型", "未动中文语料",
                     "未恢复 GGUF/llama.cpp（14B / VL-30B）"],
    }

    for genre in genres:
        topics = INSTRUCTIONAL_TOPICS if genre == "instructional" else COLLOQUIAL_TOPICS
        ptemplate = INSTRUCTIONAL_PROMPT if genre == "instructional" else COLLOQUIAL_PROMPT
        accepted, filtered, samples = [], {}, []
        seen = set()
        t_start = time.time()
        for i in range(args.attempts):
            topic = topics[i % len(topics)]
            prompt = ptemplate.format(topic=topic)
            t1 = time.time()
            try:
                raw = str(pipe.generate(prompt, cfg))
            except Exception as e:  # 单条失败不拖垮整轮
                filtered["generate_error"] = filtered.get("generate_error", 0) + 1
                continue
            gen_s = time.time() - t1
            txt = clean_text(raw)
            reason = reject_reason(txt, genre, pool_norms, seen)
            if reason:
                filtered[reason] = filtered.get(reason, 0) + 1
                continue
            seen.add(norm(txt))
            accepted.append({"text": txt, "top": genre, "is_ai": 1, "src": "p2_gap_pilot.jsonl",
                             "gkey": f"AI|p2_gap_pilot.jsonl|{MODEL_NAME}", "gen_s": round(gen_s, 1)})
            if len(samples) < 2:
                samples.append({"chars": len(txt), "text": txt[:400]})
        dt = time.time() - t_start
        n_acc = len(accepted)
        pass_rate = round(n_acc / args.attempts, 4) if args.attempts else 0.0
        chars = [len(a["text"]) for a in accepted]
        if n_acc:
            with open(os.path.join(STAGE_DIR, genre + ".jsonl"), "a", encoding="utf-8") as f:
                for a in accepted:
                    rec = {k: a[k] for k in ("text", "top", "is_ai", "src", "gkey")}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        raw_needed = int(-(-needs[genre] // max(pass_rate, 1e-9))) if pass_rate > 0 else None
        sec_per = dt / args.attempts if args.attempts else None
        report["pilots"][genre] = {
            "attempts": args.attempts,
            "accepted": n_acc,
            "pass_rate": pass_rate,
            "filtered": filtered,
            "sec_total": round(dt, 1),
            "sec_per_attempt": round(sec_per, 2) if sec_per else None,
            "chars_mean": round(sum(chars) / len(chars), 1) if chars else None,
            "chars_min": min(chars) if chars else None,
            "chars_max": max(chars) if chars else None,
            "samples": samples,
            "raw_needed_for_gap": raw_needed,
            "projected_minutes_for_gap": (round(raw_needed * sec_per / 60, 1)
                                          if raw_needed and sec_per else None),
            "staged_file": os.path.join(STAGE_DIR, genre + ".jsonl"),
        }
        print(f"[{genre}] attempts={args.attempts} accepted={n_acc} pass_rate={pass_rate} "
              f"filtered={filtered} sec/attempt={report['pilots'][genre]['sec_per_attempt']} "
              f"raw_needed={raw_needed}", flush=True)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
