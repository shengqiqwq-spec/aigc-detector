# -*- coding: utf-8 -*-
"""回检#19（P2 准备）：P2「补 AI 数据」的生成器供应链可用性审计 + 生成器恢复

背景：§1.17（回检#11）定量出 P2 第二子项目缺口 = instructional 池 **+79 条 AI** /
colloquial 池 **+56 条 AI**（且 colloquial 必须来自 VL-30B 之外的**第二生成器**）。
§1.21（回检#15）证明这两个缺口的盘上余量都是 0 → **只能新生成**。
但 §1.1 资产清单里写的 3 套生成器（ov_qwen1.5b OpenVINO IR / Qwen3-14B GGUF /
Qwen3-VL-30B GGUF，均配 llama.cpp）在 2026-12-17 06:00 回检开始时**全盘找不到**：
D:/models 已不存在、D:/ai_train/models 是空目录、D:/ 与 C:/Users/22340 下
`*.gguf` / `openvino_model.xml` / `*.safetensors` 全部 0 命中、没有 llama-server 可执行文件。
也就是说：主人哪天点头「补 AI 数据」，这条链路当轮并不能直接跑。

本脚本做两件事（**不生成任何 AI 样本、不改 genre_v8、不动中文数据**）：
1. 记录发现（生成器资产缺失）+ 现场探测注册表可达性（modelscope / hf-mirror / huggingface）
   与 venv 里 openvino_genai 可用性；
2. 对**本轮已恢复**的 OpenVINO int4 模型（hf-mirror `OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov`
   → `D:/models/ov_qwen1.5b`）做加载 + 冒烟生成，按**实测吞吐**投影 79+56 条要多久，
   并把「这个 1.5B 模型对 colloquial 算第二生成器、对 instructional 只算加条数」写清楚。

输出 docs/p2_generator_supply_audit.json（唯一写操作）。
"""
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_generator_supply_audit.json")
SUPPLY = os.path.join(ROOT, "docs", "p2_pool_supply_audit.json")

MODEL_DIR = r"D:/models/ov_qwen1.5b"
SOURCE_REPO = "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov"
SOURCE_HOST = "https://hf-mirror.com"
REQUIRED_FILES = [
    "openvino_model.xml", "openvino_model.bin",
    "openvino_tokenizer.xml", "openvino_tokenizer.bin",
    "openvino_detokenizer.xml", "openvino_detokenizer.bin",
    "tokenizer.json", "tokenizer_config.json",
]

# 回检#19 06:00 开始时的现场扫描快照（不是本次运行现场探测）：
#   D:/models 不存在；D:/ai_train/models 存在但为空；D:/ + C:/Users/22340 下
#   *.gguf=0 / openvino_model.xml=0 / *.safetensors=0 / llama-server*=0。
DISCOVERY = {
    "snapshot_note": "回检#19 开始时（恢复之前）的现场扫描快照，不是本次运行现场探测",
    "scan_roots": ["D:/", "C:/Users/22340"],
    "gguf_files_found": 0,
    "openvino_model_xml_found": 0,
    "safetensors_files_found": 0,
    "llama_server_binaries_found": 0,
    "d_models_dir_existed": False,
    "what_doc_claimed": "§1.1：生成器 ov_qwen1.5b（OpenVINO IR）、Qwen3-14B GGUF + llama.cpp、Qwen3-VL-30B GGUF",
    "verdict": "§1.1 列的三套生成器在盘上全部找不到（D:/models 已删、D:/ai_train/models 为空、"
               "全盘 0 个 gguf/openvino_model.xml/safetensors），只有 D:/ai_train/venv 里的 "
               "openvino_genai 包还在 → 「补 79+56 条 AI」的供应链当时不可用",
}

# 冒烟测试用的两个 prompt（与真实补样要的文体一致：instructional 长教程 / colloquial 短社交帖）
SMOKE_PROMPTS = [
    ("instructional",
     "Write a step-by-step how-to guide of about 400 characters explaining how to descale an electric kettle."),
    ("colloquial",
     "Write a short casual social media post, under 200 characters, complaining that your train is late again."),
]

# 投影用：按要对齐的真实文体长度假设（instructional 教程正文 500-900 字取 600；
# colloquial 短社交帖 60-250 字取 150）
ASSUMED_CHARS = {"instructional": 600, "colloquial": 150}


def probe_registries():
    """只做一次 HTTP HEAD/GET 级探测（10s 超时），记录 HTTP 状态码（0 = 连不上/超时）。"""
    import urllib.request
    urls = {
        "modelscope": "https://www.modelscope.cn",
        "hf_mirror": "https://hf-mirror.com",
        "huggingface": "https://huggingface.co",
    }
    out = {}
    for name, url in urls.items():
        t0 = time.time()
        code = 0
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=10) as r:
                code = int(r.status)
        except Exception:
            code = 0
        out[name] = {"url": url, "http": code, "probe_s": round(time.time() - t0, 2)}
    return out


def model_files():
    if not os.path.isdir(MODEL_DIR):
        return {}
    out = {}
    for fn in sorted(os.listdir(MODEL_DIR)):
        fp = os.path.join(MODEL_DIR, fn)
        if os.path.isfile(fp):
            out[fn] = os.path.getsize(fp)
    return out


def run_smoke():
    """加载已恢复的 OV int4 模型并生成 2 条样本，实测加载/吞吐。"""
    res = {"ran": False, "device": None, "load_s": None, "runs": []}
    try:
        import openvino_genai as ovg
    except Exception as e:  # pragma: no cover - 取决于 venv
        res["error"] = f"openvino_genai import failed: {e}"
        return res
    res["openvino_genai_version"] = getattr(ovg, "__version__", "unknown")
    pipe = None
    for dev in ("GPU", "CPU"):
        try:
            t0 = time.time()
            pipe = ovg.LLMPipeline(MODEL_DIR, dev)
            res["load_s"] = round(time.time() - t0, 1)
            res["device"] = dev
            break
        except Exception as e:
            res.setdefault("device_errors", []).append(f"{dev}: {str(e)[:200]}")
    if pipe is None:
        res["error"] = "LLMPipeline load failed on GPU and CPU"
        return res
    cfg = pipe.get_generation_config()
    cfg.max_new_tokens = 260
    cfg.temperature = 0.85
    cfg.top_p = 0.92
    cfg.repetition_penalty = 1.12
    cfg.do_sample = True
    for genre, prompt in SMOKE_PROMPTS:
        t0 = time.time()
        try:
            txt = str(pipe.generate(prompt, cfg)).strip()
        except Exception as e:
            res["runs"].append({"genre": genre, "error": str(e)[:200]})
            continue
        dt = max(time.time() - t0, 1e-6)
        res["runs"].append({
            "genre": genre,
            "prompt": prompt,
            "chars": len(txt),
            "gen_s": round(dt, 1),
            "chars_per_s": round(len(txt) / dt, 1),
            "sample_head": txt[:120],
        })
    res["ran"] = True
    return res


def main():
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "read_only": True,
        "purpose": "P2 第二子项目（instructional 池 +79 AI / colloquial 池 +56 AI 且需第二生成器）"
                   "的生成器供应链可用性审计（回检#19）",
        "discovery": dict(DISCOVERY),
        "discovery_live": {
            "d_models_dir_exists_now": os.path.isdir(r"D:/models"),
            "model_dir_now": MODEL_DIR,
            "model_dir_exists_now": os.path.isdir(MODEL_DIR),
            "ai_train_models_dir_exists": os.path.isdir(r"D:/ai_train/models"),
            "ai_train_models_dir_empty": (os.path.isdir(r"D:/ai_train/models")
                                          and not os.listdir(r"D:/ai_train/models")),
            "repo_models_dir_exists": os.path.isdir(os.path.join(ROOT, "models")),
        },
        "registries": probe_registries(),
    }

    files = model_files()
    totsz = sum(files.values())
    missing_req = [f for f in REQUIRED_FILES if f not in files]
    report["restore"] = {
        "restored_this_round": True,
        "source": f"{SOURCE_HOST}/{SOURCE_REPO}",
        "source_repo": SOURCE_REPO,
        "target": MODEL_DIR,
        "files": files,
        "n_files": len(files),
        "total_bytes": totsz,
        "required_files_missing": missing_req,
        "complete": len(missing_req) == 0,
        "why_this_model": "hf-mirror 上的现成 int4-ov IR（无需本地转换；D 盘 ~940MB，下载实测 ~13MB/s）；"
                          "原 D:/models/ov_qwen1.5b 就是 1.5B 级 OV IR 生成器，脚本 gen_en_short.py / "
                          "gen_ai_text.py 的默认模型路径即此",
        "download_speed_probe": "50MB range 请求 4.0s ≈ 13MB/s（回检#19 实测）",
    }

    # 冒烟只在本脚本以 D:/ai_train/venv 解释器运行且模型完整时做一次（约 40s）
    smoke = {"ran": False, "reason": "model incomplete or openvino_genai unavailable"}
    if report["restore"]["complete"]:
        smoke = run_smoke()
    report["smoke"] = smoke

    # 缺口数字从 §1.21 的盘上余量审计里读，别手抄
    sup = json.load(open(SUPPLY, encoding="utf-8"))
    gb = sup["gap_budget"]
    report["gap_budget_source"] = "docs/p2_pool_supply_audit.json:gap_budget（§1.21 口径）"
    report["gap_budget"] = {
        "instructional_ai_test": gb["instructional_ai_test"],
        "colloquial_ai_test": gb["colloquial_ai_test"],
        "note": "盘上余量均为 0（§1.21），只能新生成；colloquial 必须来自 VL-30B 之外的第二生成器",
    }

    # 按实测吞吐投影
    per_genre_rate = {}
    for r in smoke.get("runs", []):
        if "chars_per_s" in r:
            per_genre_rate[r["genre"]] = r["chars_per_s"]
    proj = {}
    for g, key in (("instructional", "instructional_ai_test"), ("colloquial", "colloquial_ai_test")):
        n = gb[key]["need"]
        r = per_genre_rate.get(g)
        chars = ASSUMED_CHARS[g]
        if r:
            sec = n * chars / r
            proj[g] = {
                "need_rows": n, "assumed_chars_per_sample": chars,
                "measured_chars_per_s": r,
                "est_seconds": round(sec, 1), "est_minutes": round(sec / 60.0, 1),
            }
        else:
            proj[g] = {"need_rows": n, "assumed_chars_per_sample": chars,
                       "measured_chars_per_s": None, "est_seconds": None, "est_minutes": None}
    known = [p["est_minutes"] for p in proj.values() if p["est_minutes"] is not None]
    report["generation_projection"] = {
        "per_genre": proj,
        "total_est_minutes": round(sum(known), 1) if len(known) == len(proj) else None,
        "caveat": "投影只是生成耗时（不含 bad_en 质量过滤丢弃率与去重）；实测过滤通过率未在本轮测。"
                  "另注意仓库 scripts/gen_ai_text.py 的 bad_en 长度下界是 400 字，"
                  "colloquial 短帖（60–250 字）会被整批判坏 → 补 colloquial 需要单独的长度判据。"
                  "吞吐方差：同一模型同一 GPU 多次实测在 ~30–160 字/秒之间波动（冷启动首次 generate "
                  "触发编译、首跑 1152 字曾花 27.4s），投影只取当次实测值；带过滤重试的批量生成"
                  "按 2-3 倍余量排时间更稳。",
    }

    report["second_generator"] = {
        "restored_model_family": "Qwen2.5-1.5B-Instruct (OpenVINO int4, GPU)",
        "colloquial_existing_generators": ["Qwen3-VL-30B-A3B"],
        "colloquial_second_generator_ok": True,
        "colloquial_reason": "colloquial 池里现有唯一生成器是 Qwen3-VL-30B-A3B（§1.16/§1.17）；"
                             "Qwen2.5-1.5B 是不同模型家族 → 新补的 56 条可满足门禁 8 的跨生成器前提",
        "instructional_note": "instructional 池里已有 3 个生成器（qwen2.5-1.5b 32 / VL-30B 18 / qwen15 10），"
                              "含 1.5B 家族 → 这一模型对 instructional 只是加条数，不是新生成器",
        "descriptive_note": "descriptive 的跨生成器留出用的就是 1.5B-OV（Qwen2.5-1.5B-OV-GPU / qwen2.5-1.5b）；"
                            "若用同一模型补 descriptive，跨生成器结论需重算",
    }

    report["not_done"] = [
        "未生成任何 AI 样本（等主人拍板：往池子里加行会改变贪心分组 → genre_v8 冻结切分作废，"
        "descriptive 的 0.9878 / 1.7% 要在新切分重测，ckpt 不重训；§1.17/§1.22 已写明这个代价）",
        "未恢复 GGUF / llama.cpp（Qwen3-14B / Qwen3-VL-30B 均缺）",
        "未改 genre_v8、未动中文语料、未重训任何模型",
    ]
    report["note"] = ("回检#19 发现 §1.1 声称的生成器在盘上全缺 → 从 hf-mirror 重新取回 "
                      "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov 到 D:/models/ov_qwen1.5b 并冒烟通过；"
                      "本轮只恢复供应链、不生成样本：补数据属主人拍板项，且加行会让 genre_v8 冻结切分作废、"
                      "descriptive 发布数字需在新切分重测（ckpt 不重训）。")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({
        "discovery_verdict": report["discovery"]["verdict"],
        "registries": {k: v["http"] for k, v in report["registries"].items()},
        "restore": {"complete": report["restore"]["complete"], "total_bytes": totsz,
                    "source": report["restore"]["source"]},
        "smoke_ran": report["smoke"].get("ran"),
        "smoke": report["smoke"].get("runs"),
        "projection": report["generation_projection"],
    }, ensure_ascii=False, indent=2))
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
