# AI Text Detector & Rewriting Tool

[中文](README.md) | **English**

A **fully-local** AIGC (AI-generated content) text detector, plus a conservative rewriting tool.
Model matrix scales from phones to desktops, and the runtime needs nothing but numpy.

---

## ✨ Highlights

- **5 model tiers** (4 linear + optional CNN): 263KB (mobile) → 5.3MB (English dual-feature), auto-selected by hardware
- **Chinese detection F1 = 0.982 (v12)** (leak-free grouped split; 0.00% HC3 false-positive rate; v12 adds 340 clean out-of-topic short samples, strict 3-fold out-of-topic short recall 54.7%→72.3%, see `ckpt/detector_zh_final/report.json`)
- **Bilingual**: auto-detects language and switches models automatically
- **numpy only**: the four linear tiers (tier1 / en / tier0 / en_tier0) ship pure-numpy inference paths, no sklearn needed; tier3 (CNN) is optional and requires torch
- **100% local**: no network, no API cost, no data upload
- **Zero-hallucination rewriting**: rule-based, never alters facts or numbers (but it barely moves the AI score — see below)
- **🧪 Genre router (experimental, v0.5.x)**: pure-numpy English genre classifier, 4 classes macro F1 0.9482;
  Chinese deferred, low-confidence falls back — see [DEV_PLAN_GENRE_ROUTER.md](docs/DEV_PLAN_GENRE_ROUTER.md) (not an academic-integrity judge)

> 📖 Read **[怎么用好](docs/怎么用好.md)** first (Chinese) - it explains when the
> detector is reliable, when it silently fails, and why it returns "cannot judge"
> instead of inventing a score.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies (numpy is enough - every tier ships a pure-numpy fast path)
pip install -r requirements.txt

# 2. Detect text (auto language detection + auto tier selection)
python src/model_zoo.py "your text here"

# 3. Check recommended tier for your machine
python src/model_zoo.py --info
```

### Web Demo

Two options:

```bash
# Option 1: Gradio (full-featured, recommended)
pip install -r requirements-ui.txt
python src/app_gradio.py
# open http://127.0.0.1:7860

# Option 2: lightweight (zero extra deps)
python src/serve.py
# open http://127.0.0.1:8000
```

Windows users can double-click `启动Demo.bat`.

---

## 📊 Model Matrix

**Grouped, leak-free split** (a question's Q/A never straddles train and test):

| Tier | Model | Size | Overall F1 | Short | Long | Use Case |
|---|---|---|---|---|---|---|
| **zh_final (v12)** ⭐ | TF-IDF+LR | 2.6MB | **0.9823** | 0.9591 | 0.9906 | All machines (default) |
| **en** ⭐ | TF-IDF+LR dual (v10) | 5.3MB | **0.9899** | 0.9513 | 0.9894 | English |
| tier3 | CharTextCNN | 1.9MB | **0.9709** | — | — | Needs torch, 0.5ms |
| tier0 | Hashing+SGD | ~260KB | **0.9579** | — | — | Mobile (Chinese, v2) |
| en_tier0 | Hashing+SGD | ~260KB | **0.9616** | — | — | Mobile (English, v2) |

### 🧪 Genre router (v0.5.x, experimental)

Infrastructure to classify genre first, then pick a detection strategy. **English 4 classes only**;
Chinese is deferred.

```python
from genre_router import detect_genre
r = detect_genre("1. Preheat the oven. 2. Mix the flour. 3. Bake for 20 minutes.")
# r = {"genre": "instructional", "confidence": 0.82, "reliable": True, ...}
```

Since v0.5.1 it is wired into the main detection path but **off by default** (only 1 of the P2
per-genre specialists is eligible and none of them is wired into `detect()`; P3 needs >=2 eligible
sub-projects before routing can change a verdict, so routing never changes `ai_probability`):

```bash
# CLI
python src/model_zoo.py --genre "1. Preheat the oven. 2. Mix the flour. 3. Bake for 20 minutes."

# HTTP
curl -X POST http://127.0.0.1:8000/detect -H 'Content-Type: application/json' \
  -d '{"text":"1. Preheat the oven. 2. Mix the flour.","use_genre":true}'
```

```python
# library
from model_zoo import detect
detect(text, use_genre=True)
# adds genre / genre_confidence / router_decision
```

Non-English input returns `router_decision="not_applicable"` — the router is trained on English
text only; v0.5.0 forced Chinese into one of the 4 English classes with `reliable=True`, v0.5.1
rejects it instead.

| Metric | v7 | Note |
|---|---|---|
| Genre macro F1 | **0.9482** | colloquial / descriptive / formal / instructional |
| AI-text genre F1 | 0.9915 | |
| Human-text genre F1 | **0.8939** | was 0.802 before adding human data |
| Pure-numpy accuracy | 0.9524 | 882-sample test set; 2 rows rejected by the form guard as "transcript" (sklearn report value 0.9546; the earlier 0.9535 was pre-guard) |

- The old bottleneck was data, not the model: `colloquial` had zero human samples; adding 1800 HC3
  human Q&A answers fixed it.
- **Boundary**: this is a *genre classification* experiment, not a detection-accuracy gain.
  `confidence < 0.45` means unreliable — fall back to the general detector. No Chinese router
  (insufficient human multi-genre data).
- Full plan (gates, failed experiments, review log): [DEV_PLAN_GENRE_ROUTER.md](docs/DEV_PLAN_GENRE_ROUTER.md).
- One P2 per-genre sub-project has passed its gates (**descriptive specialist**; frozen test split
  141 rows, AI 82 / human 59; F1 **0.9878**, false positives 1.69% (1/59); **not wired into
  `detect()`** — it needs a 2nd eligible sub-project before P3 can route): numbers, sample sizes
  and limitations in [P2_DESCRIPTIVE_SPECIALIST.md](docs/P2_DESCRIPTIVE_SPECIALIST.md).

**Measured head to head** (30 real AI samples + 30 human samples, 100-500 chars):

| Tier | AI recall | Human correct | Note |
|---|---|---|---|
| tier1 | **100%** | **100%** | default, the one to use |
| tier3 | **100%** | **100%** | needs torch, 0.5ms/call |
| tier0 | **100%** | **100%** | mobile tier, retrained on new data |

**Training data**: HC3 raw QA pairs + locally generated modern AI text
(3,040 Chinese / 1,746 English, including short-text samples and deliberate
cross-model samples from a second generator).

> All four tiers are retrained on the current data with grouped, leak-free splits.

**Note**: the Chinese detector was trained on 184K HC3-Chinese samples + 1,860 modern AI texts generated by Qwen.

---

## 🎯 Expected Accuracy

| Text Length | Accuracy | Recommendation |
|---|---|---|
| 300+ chars | 98%+ | ✅ Most reliable |
| 150-300 chars | 97-98% | ✅ Reliable |
| 80-150 chars | ~95% | ✔ Fairly reliable |
| 50-80 chars | ~93% | ⚠ Moderate |
| **<50 chars** | reference only | ⚠ Not enough signal |

**Key advice: detect texts of 150+ characters for best accuracy.**
(same measured numbers as the Chinese README - the previous 99.9% row was never measured here)

---

## 🔍 Reading the Output

```json
{"language": "en", "ai_probability": 0.943, "bucket": "高", "confidence": "高(长文本~99.6%)"}
```

- `ai_probability`: AI probability from 0 to 1
- `bucket`: High (≥0.7) / Medium (0.3-0.7) / Low (<0.3)
- `confidence`: confidence hint based on text length

**Not a verdict** — this is a probability, not evidence.

---

## 🛠 Humanization

| Method | Reduction | Dependency | Notes |
|---|---|---|---|
| **humanize2.py** ⭐ | officialese 0.80 -> **0.16**<br>EN academic 0.97 -> **0.13** | None | Rule-based, zero deps, keeps structure |
| humanize_pro.py | needs a local 14B model | Qwen3-14B | Semantic rewrite, best quality |
| evasion_engine.py | 96% (in-vocab) | None | Zero hallucination, preserves facts |

```bash
# Rule-based rewrite (no model needed)
### What the rule-based humanizer can and cannot do

Measured by rewriting one passage 75 times (strength 1.0/2.0/3.0, 25 each)
and recording the detector score.

| Input | original | best | below 0.5 |
|---|---|---|---|
| Chinese officialese | 0.804 | **0.161** | **71/75** |
| English academic (slogan-dense) | 0.966 | **0.130** | **75/75** |
| Chinese explanatory (AI keyphrases) | 0.918 | 0.532 | **0/75** |

Reference: real human text scores a median of **0.053**, 75th percentile
**0.066**, max **0.196** on this detector.

> ⚠️ **The limit you need to know**: rule-based rewriting pushes the score
> below the threshold but **never down to where real human writing sits**.
> Chinese explanatory text dominated by AI keyphrases still only reaches
> 0.51 even after every phrase is swapped for plain speech - and by then the
> meaning has collapsed ("按人教的系统能够按人教"). The rule-based humanizer
> rewrites word forms; it cannot touch the syntactic and content-level
> signatures of AI output. For text that genuinely reads as human, use the
> LLM rewriter (`humanize_pro.py`), not rule substitution.

```bash
python src/humanize2.py "your text"

# Programmatic engine (zero hallucination)
python src/evasion_engine.py "your text"

# LLM rewrite (requires local llama.cpp + Qwen3-14B)
python src/humanize_pro.py "your text" --target 0.3
```

---

## 🔌 HTTP API

Three endpoints, all CORS-open, safe to call straight from a browser.

```bash
python src/serve.py     # default http://127.0.0.1:8000
```

### `POST /detect`

```bash
curl -X POST http://127.0.0.1:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"text": "the text to score"}'
```

```json
{
  "language": "en",
  "tier": "en",
  "ai_probability": 0.7405,
  "bucket": "high",
  "confidence": "medium (80-200 chars, F1~0.98)",
  "text_len": 107,
  "latency_ms": 1.2
}
```

| field | meaning |
|---|---|
| `ai_probability` | 0-1, higher = more AI-like |
| `bucket` | high (>=0.7) / medium (0.3-0.7) / low (<0.3) |
| `confidence` | reliability implied by **length**; short text is pulled toward 0.5 on purpose |
| `tier` | which model actually ran |
| `error` | present when the input cannot be judged, see below |

**Rejected inputs** (`ai_probability` is 0; read `error`):

| `error` | trigger |
|---|---|
| `no_meaningful_content` | empty, or only punctuation/whitespace (HTTP 200, flagged in `error`) |
| `empty text` | no `text` key at all (HTTP 400) |
| `not_natural_language` | JSON / HTML / code / bare numbers or formulae |
| `repetitive_content` | long spans repeated (the same sentence pasted many times) |

No score is returned for these on purpose - reporting 0.42 for a JSON
fragment looks like a finding but means nothing.

### `GET /info`

Cores, RAM, torch presence, recommended tier. First call imports psutil
(~1.4 s), cached after that.

### `GET /health`

```json
{"status": "ok", "service": "aigc-detector"}
```

Static, touches neither the model nor psutil. Use this for container
probes, load balancers and monitoring - not `/info`.

### Calling it from Python

```python
import sys; sys.path.insert(0, "src")
import model_zoo as M

M.warm_up()                       # then each detect() is ~0.02 ms
r = M.detect("the text to score")
print(r["ai_probability"], r["bucket"])

r = M.detect("text", tier="tier0")   # force a tier; default is auto
```

---

## 📁 Project Structure

```
aigc-detector/
├── README.md            Chinese docs
├── README_EN.md         English docs (this file)
├── LICENSE              Apache 2.0
├── demo.html            Web demo
├── requirements.txt
├── src/
│   ├── model_zoo.py     Detection entry (auto tier, portable)
│   ├── fast_infer.py    Pure-numpy inference (TF-IDF+LR, cold 1.7s->0.3s)
│   ├── fast_nb.py       Pure-numpy inference (Hashing+NB / linear SGD, cold 1.4s->0.15s)
│   ├── serve.py         Local HTTP API (/detect /info /health)
│   ├── lang_router.py   Language detection
│   ├── humanize_pro.py  14B humanizer (semantic rewrite)
│   ├── humanize2.py     Rule-based humanizer (zero deps)
│   ├── evasion_engine.py Programmatic humanizer (zero hallucination)
│   └── genre_router.py  Genre router (experimental, English 4-class v7)
├── scripts/             Training and export scripts (reproducible)
│   └── export_fast.py   Dump a sklearn model to fast.npz
├── tests/               pytest suite (detector core / CLI / HTTP / router / P2 cards / zh collectors - see pytest output for the count)
├── ckpt/                Model weights (~24MB, npz only, no pkl)
├── .github/workflows/   CI automation
└── docs/
    ├── 使用指南.md          Usage guide (Chinese)
    ├── MODEL_CARD.md       Metrics, limitations, use boundaries
    ├── 运行报告_2026-11-20.md  Overnight session 2026-11-20 (historical)
    └── 运行报告_2026-11-17.md  First session (historical)
```

---

## ❓ FAQ

### Port already in use / page won't open

```bash
# Windows: find who holds 8000
netstat -ano | findstr :8000
taskkill /F /PID <PID>
```
To use another port, change `PORT = 8000` at the end of `src/serve.py`.

### `ModuleNotFoundError: No module named 'torch'`

Only `tier3` (the CNN tier) needs torch. The default `tier1` / `en` do not,
and they are more accurate. Either `pip install torch`, or just use the default.

### The first detection is slow

That is Python importing sklearn (1.2 s of it on its own), not the model.

**Now optimized**: each model ships as `fast.npz` (plain arrays) and loads
without touching sklearn, cutting cold start from **1719 ms to 575 ms**.

**The repo ships npz only, not the sklearn originals.** All four tiers total
8 MB instead of 36 MB - a 78% smaller clone. If you retrain a model and
produce `.pkl` files, run `scripts/export_fast.py` to convert them; the
sklearn fallback path is still there for anyone who wants it.

Pre-warming is still worth it in your own scripts:

```python
import model_zoo as M
M.warm_up()          # afterwards each detect() takes 1-2 ms
```

To generate the fast path for a model you trained yourself:

```bash
python scripts/export_fast.py ckpt/detector_zh_final          # single TF-IDF+LR
python scripts/export_fast.py ckpt/detector_en_v5 --dual      # dual TF-IDF+LR
python scripts/export_fast.py ckpt/detector_tier0 --nb        # Hashing+NB tier
```

All four tiers are covered. Cold start 1719 ms -> 581 ms; hot path:

| Tier | before | after |
|---|---|---|
| tier1 | 1.20 ms | **0.02 ms** |
| en | 1.43 ms | **<0.01 ms** |
| tier0 | 0.71 ms | **0.11 ms** |
| en_tier0 | 0.71 ms | **0.08 ms** |

The numpy inference matches sklearn to **1e-8**, which a test enforces.

### Short text gives jumpy results

Under 40 characters there is not enough signal, so the probability is
deliberately shrunk toward 0.5 ("Medium") rather than reported with false
confidence. Use 150+ characters, or test several passages.

### Results disagree with Turnitin / GPTZero

Expected. This is an independent model evaluated by grouped-split F1 on its
own gold set - it does not attempt to reproduce any commercial detector's
percentage. "High" is not an accusation and "Low" is not a clearance.

### A Chinese document that is definitely AI-written scores Low

Two likely causes:

1. **It was written by someone who knows the detector** and avoided every AI
   language habit. Any statistical detector misses this.
2. **Unusual register** - technical notes and code comments are thin in the
   training data.

### Other languages?

Chinese and English only, auto-routed by CJK character ratio. Other languages
fall through to the Chinese model and the result is not meaningful.

### Commercial use?

Code is Apache 2.0. Training used [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3)
(CC BY-SA 4.0) - check that dataset's terms before commercial use.

---

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

CI runs on Ubuntu / Windows with Python 3.11 / 3.13 / 3.14, plus a
numpy-only job. Verified working on 3.14 as well.
CNN tests auto-skip when torch is absent.

---

## 🤝 Contributing

Issues and PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

Especially welcome:
- Training data from other model families (GPT-4 / Claude / Gemini)
- New language support
- Humanizer improvements

---


## 🔬 External Validation (held-out data)

Measured on data the model **never saw during training**:

| Test set | N | Result |
|---|---|---|
| Chinese human text | 2500 | **0.52% false positive** (13/2500) |
| Chinese GPT-3.5 | 500 | **99.6% flagged** (mean 0.967) |
| Chinese Qwen-1.5B (modern) | 80 | **100% flagged** (mean 0.969) |
| Chinese Qwen3-VL-30B (cross-model) | 23 | **95.7% flagged** (mean 0.867) |
| English human text | 2500 | **0.56% false positive** (14/2500; down from 9.1% before v8) |
| English GPT-3.5 | 294 | **100% flagged** (mean 0.986) |
| English Qwen-1.5B (modern) | 56 | **100% flagged** (mean 0.953) |

> **Footnote (re-audited 2026-12-29, `docs/ext_val_audit.json`)**: this table was measured on
> **2026-11-20** (commit `881e903`), one revision before the shipped Chinese weights
> (`zh_v12_short_aug`, commit `6efbd9a`, same day 23:05). Only one of the seven rows still has
> its raw data on disk — Chinese Qwen3-VL-30B, 23 samples (`ai_zh_vl30b.jsonl`); re-scored with
> the shipped tier1 it is **100% (23/23, mean 0.965)**, not the 95.7% / mean 0.867 in the table.
> The other six rows cannot be re-measured (raw data no longer on disk). Script:
> `scripts/ext_val_audit.py` (read-only).

Recall is not uniform across registers when measured on a larger, unfiltered
sample. Chinese AI text, 720 passages from six sources: **94.2%**. Broken down:

| Source | Recall |
|---|---|
| Modern essays | 100% (200/200) |
| Short text | 100% (134/134) |
| Mixed registers (memo/email/minutes) | 95.2% (159/167) |
| Practical guides | 91.3% (84/92) |
| Marketing copy | **81.8%** (54/66) |
| Social posts | **77.0%** (47/61) |

English AI text, 533 passages: **98.1%**. Marketing and social posts are the
weak spots - the registers AI writes most naturally.

Works across three different model families (GPT-3.5 / Qwen-1.5B / Qwen3-VL-30B),
so it learned general AI-writing features rather than one model's fingerprint.

---

## ⚠️ Known Limitations

1. **Short text is weaker**: <50 chars carries too little signal — inherent ambiguity (information-theoretic ceiling)
2. **It recognizes *model fingerprints*, not an abstract "AI feel"**: very accurate on real model output (measured: Qwen-1.5B 100%, Qwen3-VL-30B 96%, GPT-3.5 99.6%), but it misses deliberately evasive text
3. **An informed user can evade it**: knowing how the detector works, you can avoid every AI language habit (no "firstly / moreover / in conclusion", short sentences, concrete facts) and it scores low. Measured: five evasive AI-written passages all came back Low (p=0.006-0.069). This is a shared boundary of every statistical-feature detector, not a defect specific to this project.
4. **New models require retraining**: AI models keep evolving; the detector must be retrained with fresh data
5. **Not equivalent to Turnitin**: an independent metric, cannot match any commercial detector's exact percentage
6. **Symbol/whitespace-only input is rejected** with `error: no_meaningful_content` instead of a guessed probability

---

> **On English false positives.** An earlier build scored 9% of genuine human
> English text as AI. Cause: the training set was 24:1 human:AI and the AI
> half skewed toward textbook exposition, so the model learned "clear structure
> = AI" rather than "AI diction = AI". Retrained with class_weight=balanced and
> recalibrated the output scale; false positives on 497 human answers went
> 45 -> 0, while AI recall held at 99%.

## 🧪 Benchmarks

| Test | Result |
|---|---|
| Real Qwen AI texts (75) | **100% flagged High**, avg 0.985 |
| Chinese human texts (2500) | **0.52% false positive** |
| English human texts (2500) | **0.56% false positive** |
| **Blind test (180 samples, fresh seed, not used for tuning)** | **99.4%** correct (178/179), **0** human misclassified |
| Long text (>200 chars) | **F1 = 0.9899** |

**Latency** (500 calls, single thread):

| Tier | Median | p95 |
|---|---|---|
| tier1 (Chinese default) | **0.044ms** | 0.047ms |
| en (English) | **0.103ms** | 0.141ms |
| tier0 (lightweight) | **0.272ms** | 0.306ms |

tier0 is the slowest - it runs a Hashing sparse path without sparse matmul optimisation.
It exists for its 421KB footprint, not its speed.

**Concurrency and stability**:

| Test | Result |
|---|---|
| 32 threads x 50 calls x 2 texts (in-process) | **7339 req/s**, 0 errors |
| 20 concurrent HTTP clients | **436 req/s**, 0 errors, all 800 results identical |
| 2000 sequential HTTP requests | memory flat at **5.3MB** |

---

## 🤝 Technical Notes

### Why TF-IDF instead of Transformers?

Measured on CPU: roberta-base takes 33 s per training step (44 min for 80 steps) — completely impractical.
Switched to character-level TF-IDF + logistic regression: **trains in 68 s, with higher F1**.

### Why mix in Qwen-generated data?

HC3 is 2022 GPT-3.5 style — it performs poorly on modern model output (English only 0.05).
After mixing 1,860 modern Chinese + 888 modern English AI texts generated by local Qwen:
- Chinese modern-AI detection: 96.7%
- English fixed from 0.05 to **0.9905**

---

## 📜 License

**Code**: Apache 2.0 (see [LICENSE](LICENSE)).

**Model weights**: trained on [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3),
which is licensed **CC BY-SA 4.0**. Under ShareAlike the weights count as a
derivative and are therefore provided under **CC BY-SA 4.0**, not Apache 2.0.
The two do not conflict:

- Use, modify and sell the **code** freely under Apache 2.0
- Redistributing or modifying the **weights** requires preserving CC BY-SA 4.0
  and attribution

If you need the weights without ShareAlike, retrain on your own data -
`scripts/train_zh_v7.py` and `scripts/train_en_v8.py` are the full pipeline.

---

## ⚖️ Ethics & Disclaimer

This tool is for **research and educational purposes only**. It must not be used for academic misconduct.

Detection results cannot serve as sole evidence of academic dishonesty — the false-positive rate is low but non-zero.

---

*Last updated: 2026-12-22*
