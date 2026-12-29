# P2 · descriptive 分文体专用检测器 · 指标卡

> 由 `scripts/p2_descriptive_card.py` 生成，**不要手改**。数字改了请改 JSON 再复跑 `scripts/p2_descriptive_card.py`。
> 输入：`docs/p2_clean_eval.json` · `docs/p2_claim_uncertainty.json` ·
> `docs/p2_descriptive_human_sim.json` · `docs/p2_option4_resplit_preview.json` ·
> `docs/p2_human_source_holdout.json` · `docs/p2_cross_generator_thr_preview.json` ·
> `ckpt/p2_descriptive/report.json`。
> 口径版本：2026-12-27 12:00 回检#60（同一口径也落进机读产物：`p2_clean_eval.json` 的 `cross_generator.threshold_caveat`，§1.52）＋ 2026-12-29 06:00 回检#67（加拟合侧 AI 条数 `n_keep_ai` 披露，§1.57）＋ 2026-12-29 12:00 回检#68（引用跨生成器 recall 的每一处都同写 `n_keep_ai` 与 in-sample/oof 两个数；选项④预览那格同补，§1.58）。

## 一、它是什么

| 项 | 值 |
|---|---|
| 文体 | descriptive（通俗/描述：产品介绍、影评、游记、营销文案） |
| 产物 | `ckpt/p2_descriptive/desc.npz`（602.7 KB；npz-only，**不带 .pkl**，`allow_pickle=False` 可读） |
| 模型 | char(2,5) TF-IDF(sublinear, min_df=2, max_features=150000) + LR(C=8, class_weight=balanced, liblinear) |
| 词表 | 52209 个 char n-gram |
| 阈值 | 0.49（在 train∪val 五折 CV 上选，`test_used_for_selection=false`） |
| 运行时依赖 | 纯 numpy；与 sklearn 概率最大偏差 9.7e-16（导出时硬断言 <1e-6） |
| 现状 | **未接入 `detect()`** —— P3 要求 ≥2 个 P2 子项目达标才接入 detect(use_genre=True); 当前只有本项, 故只落 ckpt 不接路由 |

训练数据只取 `genre_v8` 的 descriptive 行（分组切分，0 泄漏）：train 497 / val 71 / test 141。

## 二、数字（唯一发布口径：`genre_v8` 冻结切分的 descriptive 子集）

| 口径 | n | AI / 人类 | 阈值 | 召回 | 误报 | F1 |
|---|---|---|---|---|---|---|
| **专用（本项）** | 141 | 82 / 59 | 0.49 | 98.78% (81/82) | 1.69% (1/59) | **0.9878** |
| 通用 @ 同准则校准 | 141 | 82 / 59 | 0.87 | 91.46% | 5.08% | 0.9375 |
| 通用 @ 0.5（产品现路径） | 141 | 82 / 59 | 0.5 | 98.78% | 23.73% | 0.9153 |

- 门禁 1（专用 F1 ≥ 通用 +2 点）：ΔF1 = **+0.0503**（要求 ≥ +0.02）→ ✅ 过
- 门禁 2（人类误报不升）：ΔFPR = -3.39 个百分点（专用 1.69% vs 通用校准 5.08%）→ ✅ 过
- 样本量闸门：n_ai = 82 ≥ 30 → ✅ 可宣称；verdict = **✅通过**
- 跨生成器（留出 `Qwen2.5-1.5B-OV-GPU`）：**96.00% (75)**，valid=true；**阈值口径 = in-sample `cthr` 0.12**；**拟合侧 AI 仅 27 条**（`n_keep_ai`，见本节末「拟合侧规模」）
- ⚠️ **这一格是「阈值口径产物」，不是稳态能力**（§1.50 / `docs/p2_cross_generator_thr_preview.json`）：同 keep 拟合、同 held 75 行，只把 `cthr` 换成 5 折 oof（0.12 → 0.17）→ 召回 **82.67% (75)**（-13.33 pp）；且 in-sample 阈值 0.12 在 oof 真人上放过 **5.56%**（>5% 目标线），oof 阈值下 0.00%。把发布阈值 0.49 套上去只剩 5.33%（held 行最低分 0.0617 / 中位 0.2549；诊断、不可引用）。**引用「跨生成器 96.00%」必须同时写出 in-sample 口径与 oof 口径的两个数**；`cthr` 是否改 oof 等主人拍板；`p2_clean_eval.json` 的 recall/n/valid 未动，回检#60 只给它加了 `threshold_caveat` 注（`sections.specialist.*.cross_generator.threshold_caveat`）。

- **拟合侧规模（§1.56 / 回检#67）**：跨生成器那格是 leave-one-generator-out —— 留出 `Qwen2.5-1.5B-OV-GPU` 之后，模型只在 **27 条 AI 行** 上拟合（生成器分布 Qwen3-VL-30B-A3B 27；拟合集共 243 行，人类 216）—— **它不是在一个满规模 AI 训练集上学出来的能力**，引用 recall 必须同时写出这个 `n_keep_ai` （同见 `p2_clean_eval.json` 的 `cross_generator.n_keep_ai` 与顶层 `cross_generator_fit_side_note`）。

> 对照的通用模型也在同一 train∪val 上按同一准则定阈（`general_thr`=0.87），拿 0.5 硬阈比会白送专用模型十几个点。

## 三、统计学上能说到什么程度（引用数字前必读）

| 量 | 点估计 | Wilson 95% | bootstrap 95%（10000 次, seed 0） |
|---|---|---|---|
| 专用召回 | 98.78% (81/82) | 93.4% – 99.8% | 96.3% – 100.0% |
| 专用误报 | 1.69% (1/59) | 0.3% – 9.0% | 0.0% – 5.1% |
| 通用校准误报（对照） | 5.08% | 1.7% – 13.9% | — |
| 专用 F1 | 0.9878 | — | 96.9% – 100.0% |
| ΔF1（专用 − 通用校准） | +0.0503 | — | 0.0129 – 0.0913 |
| ΔFPR（专用 − 通用校准） | -0.0339 | — | -0.1017 – +0.0339 |

（Δ 两行是**比例差**，不是百分比；F1 那行的 bootstrap 区间是 F1 本身）

**三句必须跟着数字一起说的话：**

1. **「误报 1.69%」不是稳态值。** 1/59 的 Wilson 95% 上界是 **9.0%**，高于门禁 2 的 ≤5% 目标线；召回 98.78% 的 Wilson 下界只有 93.4%。此刻只能说「点估计 1.69%，95% 区间上界 9.0%」，**不能说「误报已证明 ≤5%」**。
2. **门禁 1 的 +2 点余量有 93.78% 的把握**（配对 bootstrap P(ΔF1 ≥ 0.02) = 0.9378，P(ΔF1 > 0) = 0.9988），门禁 2 的方向约 90.42% 把握（P(专用误报 ≤ 通用) = 0.9042）；bootstrap 不含阈值/选型的方差。
3. **要把它写成统计结论，人类样本得按预算补**：观察到 0 / 1 / 2 条误报分别需要 73 / 110 / 142 条人类样本（目标 5%），现在 59 条（1 误报，Wilson 上界 9.0%）→ 还差 ≥51 条。

**盘上那 145 条未用真人（只读推演，未改数据）：** 冻结的专用模型（thr 0.49，未重训）直接测从未进过任何切分的 145 条 SE 真人 → **0 误报**（0.00%，Wilson 上界 2.6%，中位 p 0.0640 vs 旧 59 条 0.0644）；两批池化 **204 条 / 1 误报 = 0.49%，Wilson 上界 2.7% < 5%**。
口径：这是「两批未见样本**池化**」的估计，不是单一冻结 test 集的数字；进训练或正式 test 要重切分（旧 test 574 行里 **460 行（80.14%）** 换集），四个文体数字全部重测。

**选项④（145 条入池重切）的预览**（同一 ckpt 不重训、新考卷对称重定阈）：descriptive test 182 条（91/91）、thr 0.42、召回 100.00% / 误报 0/91 / F1 1.0000、误报 Wilson 上界 4.0%、oof F1 0.9956 / 误报 0.61%（**未饱和**）、ΔF1 +0.0857、跨生成器 90.59% (85)（**阈值口径 in-sample `cthr` 0.12 → oof 0.18 是 65.88% (85)（-24.71 pp）**；**拟合侧 AI 仅 28 条**）。
**这一行是预览，不是当前发布数字**：考卷换了不能与冻结值相减当能力提升；且走④也换不到第二个达标子项目（eligible 仍只有 `descriptive`）。跨生成器那一格同样带 §1.50 阈值口径：in-sample 口径下 90.59%，换 oof 只剩 65.88%（-24.71 pp）。

**未见真人来源的误报（留出来源 LOSO，回检#27 → `docs/p2_human_source_holdout.json`）：** 把 descriptive 的真人按 SE 站点**整组留出**（3 个来源 / 275 条未见真人）重拟合，在**冻结阈值 0.49**下的误报是 **5.09%（14/275）**、最坏来源 `se:movies` **7.37%**；按同一准则在剩余行上重定阈（oof 0.45–0.52）为 4.73%；同口径「见过的来源里随机留 1/3 真人」的对照只有 1.39%。AI 侧不受影响（留出来源后冻结 test AI @ 冻结阈值召回仍 98.78%）。
→ **1.69% 是「见过的来源」（travel/movies/photo 都在 train∪val 里）的数字；换一个没见过的真人站点是 5.09%，最坏 7.37%，已越过门禁 2 的 ≤5% 目标线。** 这不是模型退化，是「人类侧多样性」缺口（formal 3.30% → 8.44%、instructional 0.0% → 0.94% 同向，colloquial 只跨 HC3 题目 id 故 0%）。引用「误报 1.7%」必须同时写明它是见过来源的口径。

## 四、它不是万能的（弱点写死）

- **它是模型指纹检测器，不是抽象「AI 味」检测器。** 换一个没训过的模型，请重新生成+重训；「人模仿 AI 腔」可能判不出。
- **register 是天花板。** 通用英文模型踩过的坑在这里照旧：专有名词密集的文体（产品参数、影评、游记、学术摘要）在别处实测只有 0.10–0.17 分——本项只覆盖`genre_v8` 里 SE 真人（movies/photo/travel 等）+ 当代生成器 descriptive 样本那一个分布。
- **短文本**是信息量上限：40 字级文本哪怕人来判也有歧义，建议 150 字以上再信分数。
- **机器翻译文本**在通用模型上测过 score 0.000，本项没有针对它做过任何验证。
- **跨生成器那格是阈值口径产物**：in-sample `cthr` 0.12 偏松 → 换 oof 0.17 是 82.67% (75)，套发布阈值 0.49 只剩 5.33%；引用 96% 必须带 in-sample 口径（§1.50），且同写拟合侧 AI 条数 27（§1.57）。
- **换一个没见过的真人来源，误报会上升**：见过来源 1.69% → 留出来源 **5.09%**（最坏 7.37%）。人类侧只有 3 个 SE 站点撑着，跨来源的误报还没压回 ≤5% 线内（`docs/p2_human_source_holdout.json`）。
- **不是 Turnitin，不能单独作为学术不诚信的判定依据**，只是统计自检的一层证据。

## 五、状态与门禁（来自 `docs/p2_clean_eval.json`）

| 项 | 值 |
|---|---|
| 可宣称子项目 | `descriptive` |
| 只记观察 | `formal`, `instructional`, `colloquial` |
| P3 前置 | P3 接入需 ≥2 个 eligible 子项目；当前 1 个 |
| 路由器（genre_en_v7，不重训） | AI 准确率 98.78% / 人类 96.83% / gap 0.0195（门禁 3 要求 ≤0.15）|
| 文体猜 AI（门禁 3 解耦口径） | 75.44% |

**所以现在能拿它干什么**：读 `ckpt/p2_descriptive/desc.npz` 自己打分（脚本见 `scripts/p3_shadow_eval.py` 的加载路径），或看 `docs/p3_shadow_eval.json` 里「按路由分流」的影子评估（F1 0.8594 → 0.8828）。**不能**做的事：指望 `detect()` 用它 —— `src/` 里出现 `p2_descriptive` / `desc.npz` 会被 `tests/test_p3_shadow.py` 判红。

## 六、复现

```bash
cd D:/aigc-detector
D:/ai_train/venv/Scripts/python.exe scripts/export_p2_descriptive.py      # ckpt + report.json（F1 0.9878 复现）
D:/ai_train/venv/Scripts/python.exe scripts/p2_clean_eval.py             # docs/p2_clean_eval.json
D:/ai_train/venv/Scripts/python.exe scripts/p2_claim_uncertainty.py      # docs/p2_claim_uncertainty.json
D:/ai_train/venv/Scripts/python.exe scripts/p2_descriptive_card.py       # 本文件（并 --check 校验一致）
D:/ai_train/venv/Scripts/python.exe -m pytest tests/test_p2_descriptive.py tests/test_p2_descriptive_card.py -q
```

相关：`docs/DEV_PLAN_GENRE_ROUTER.md`（长期计划，§1.12 / §1.20 / §1.22 / §1.23）、`docs/p2_clean_eval.json`（发布依据）、`docs/p3_shadow_eval.json`（未接入的影子评估）。

