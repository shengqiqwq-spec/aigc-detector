# 训练脚本 / Training Scripts

**所有脚本均使用相对路径**（自动定位仓库根目录下的 `data/` 和 `ckpt/`），
clone 后即可运行，无需改代码。可用环境变量覆盖：

```bash
export AIGC_DATA_DIR=/path/to/data
export AIGC_CKPT_DIR=/path/to/ckpt
```

## 文件说明

| 脚本 | 作用 | 产出 |
|---|---|---|
| `train_zh_v7.py` | 中文 v7 训练脚本（分文体前的主力流程；**线上权重不是它产的**，见下「线上权重」表） | `ckpt/detector_zh_v7/` |
| `train_zh_v8.py` | 中文 v8 实验：补 6 个文体盲区（**未上线**，见下） | `ckpt/detector_zh_v8_w*/` |
| `train_en_v7.py` | 英文 v7 训练脚本（HC3-en + 当代 AI + 分组防泄漏切分；v8 修人类误报前的版本） | `ckpt/detector_en_v7/` |
| `train_en_v8.py` | 英文 v8 训练脚本（修 v7 的 9–12% 人类误报：`class_weight=balanced` + 教科书式人类加权 + 口语化 AI 负样本；**线上权重不是它产的**） | `ckpt/detector_en_v8/` |
| `gen_ai_text.py` | 用本地 LLM 生成当代 AI 文本（中/英） | `data/ai_{zh,en}_ov.jsonl` |
| `gen_zh_short.py` | 专门生成短文本 AI 样本 | `data/ai_zh_short2.jsonl` |
| `augment_data.py` | HC3 句子级增强 | — |
| `clean_en_data.py` | 英文数据清洗 | — |
| `gen_zh_blindspots.py` | 生成 6 个盲区文体（产品介绍/影评/攻略等） | `data/ai_zh_blindspots.jsonl` |
| `clean_blindspots.py` | 严格清洗盲区数据（去元话语/标题/markdown） | `data/ai_zh_blindspots_clean.jsonl` |
| `train_tier0.py` | **中文轻量档**（4MB，手机/嵌入式） | `ckpt/detector_tier0/` |
| `train_en_tier0.py` | **英文轻量档** | `ckpt/detector_en_tier0/` |
| `train_cnn_full.py` | CharTextCNN 极速档（需 torch） | `ckpt/detector_cnn_full/` |

**线上权重（`src/model_zoo.py` 的 `pred_*` 实际读的目录，指标取自各目录的 report/metrics）**

| 档位 | 读的目录 | `model_zoo` 入口 | 指标（产物字段） |
|---|---|---|---|
| tier1（中文主力） | `ckpt/detector_zh_final/` | `pred_tier1` | `report.json` `f1`（模型 `zh_v12_short_aug`） |
| en（英文主力） | `ckpt/detector_en_v10/` | `pred_en` | `metrics.json` `ind_f1` |
| tier0（中文轻量） | `ckpt/detector_tier0/` | `pred_tier0` | `report.json` `f1` |
| en_tier0（英文轻量） | `ckpt/detector_en_tier0/` | `pred_en_tier0` | `report.json` `f1` |
| tier3（可选，需 torch） | `ckpt/detector_cnn_full/` | `pred_tier3` | `report.json` `f1` |
| 英文文体路由器 | `ckpt/genre_en_v7/` | `genre_router` | `report.json` |

> 线上权重**不是**本仓库里 `train_*_v7/v8.py` 直接产出的：中文 `zh_v12_short_aug` 与英文 v10
> 是后续训练轮次的结果，产出它们的脚本不在这个精简后的仓库里（`ckpt/*/report.json|metrics.json`
> 是唯一能对账的来源）。表里的数字一律从产物读，别手抄。


## 文体路由项目脚本（P0/P1/P2，见 `docs/DEV_PLAN_GENRE_ROUTER.md`）

| 脚本 | 作用 | 产出 / 说明 |
|---|---|---|
| `collect_human_genres.py` | 采 StackExchange 真人多文体回答（英文） | `data/genre_human/`（1971 条） |
| `collect_human_genres_zh.py` | 采中文真人（v2ex 帖子 + 回检#26 加的 `--source douban` 豆瓣短评 / `--source notice` 3 站正式通知） | v2ex → `data/genre_human_zh/`（765 条；第 1 页走 API、深页解析 `/t/<id>`，4xx 不重试）；**douban/notice → 暂存 `data/zh_gap_candidates/`（默认 --out；`assert_not_protected` 拒写 genre_v9_zh 等冻结目录）**，gkey 分别是 `douban:<movie_id>` / `<site>:<doc_id>`；回检#28：`--pages` 对 notice 也生效（jwc 114 页/moe 12 页栏目分页）+ 新 `--per-movie-cap`（豆瓣分组摊开）+ `abs_url` 改 urljoin |
| `zh_gap_collector_report.py` | 回检#26 建 / #28 改：读暂存目录计数 → 补齐回执（只读，只写自己 JSON） | `docs/zh_gap_collector.json`（`runs` 7 轮账目、缺口 **150/150 与 163/150 已填满**（filled=true, remaining=0）、7 个已修缺陷、`staged_only=true` 未并入；32 条守卫 `tests/test_zh_gap_collector.py`） |
| `balance_genre_dataset.py` | 按类配平人类/AI，解"文体猜 AI"混淆 | `data/genre_bal/{zh,en}/` |
| `build_genre_v7.py` | 旧切分（**有泄漏**，留作反面教材） | `data/genre_v7/` |
| `build_genre_v8_split.py` | 修泄漏：内容寻址分组键、按 `(top,is_ai,norm)` 去重 | `data/genre_v8/`（英文，0 泄漏） |
| `build_genre_v9_zh.py` | 中文合并配平 + 分组切分（剔除 academic） | `data/genre_v9_zh/`（1551 行，0 泄漏） |
| `train_genre_zh_v1.py` | 中文文体路由器（char TF-IDF + LR）；`--exclude colloquial` 出 3 类实验版 | `ckpt/genre_zh{,_3class}/`（**均未接入 detect()**，原因见 plan §1.10） |
| `p2_baseline.py` / `p2_threshold_calib.py` / `p2_genre_specialist.py` / `p2_clean_eval.py` | P2 基线、阈值校准、专用检测器、干净集评估 | `docs/p2_*.json` |
| `export_p2_descriptive.py` | 导出 descriptive 专用检测器为纯 numpy 产物（无 pkl） | `ckpt/p2_descriptive/desc.npz`（F1 0.9878 / 误报 1.7%） |
| `p2_formal_sweep.py` | formal 子项目超参扫描（9 配置，CV 全饱和 → 无选择信号） | `docs/p2_formal_sweep.json`（结论：Δ+0.0192 不过门禁） |
| `p2_threshold_budget.py` | 阈值准则对照：`max F1 s.t. oof FPR≤3%`，通用/专用同规则 | `docs/p2_threshold_budget.json` |
| `audit_ai_provenance.py` | 只读审计：哪些 AI 行的生成器是占位符 `?`（跨生成器结论无效） | `docs/ai_provenance_audit.json`（2026-12-15 修复后应报 0 未知） |
| `fix_ai_provenance.py` | 落地 provenance 修复：备份 → 把 AI 行 gkey 生成器位 `?` 换成源文件 `src` → 断言切分逐行不变；`--check` 只读校验 | `docs/ai_provenance_fix.json`（267 行；正式留出 qwen2.5-1.5b 100%(42)，**拟合侧 AI 36 条** `n_keep_ai`，in-sample 阈值口径） |
| `p2_provenance_preview.py` | 只读预演：把 `?` 换回真名后按 builder 规则**在内存**重算切分，并量修正后的跨生成器召回 | `docs/p2_provenance_preview.json`（结论：修 gkey **不**改切分；formal 100%(42) 变有效，拟合侧 AI 36 条，in-sample 阈值口径） |
| `p2_second_specialist_preflight.py` | 只读预检：instructional/colloquial 的 CV 是否饱和、test 排序间距、按当前 test 占比还差多少 AI 行、生成器够不够 | `docs/p2_second_specialist_preflight.json`（需池内补 AI +79 / +56 条；colloquial 全池单一生成器） |
| `p2_claim_uncertainty.py` | 只读：唯一已发布结论（descriptive）的 Wilson 区间与配对 bootstrap 不确定度，并反推「误报≤5%」所需人类样本量 | `docs/p2_claim_uncertainty.json`（误报 1/59 的 Wilson 上界 9.0% > 5%；需 73/110/142 条人类） |
| `p2_pool_supply_audit.py` | 只读：按 v7 规则在内存重建候选池并与 genre_v8 对账 —— 缺口能不能用盘上存量补（不新采集） | `docs/p2_pool_supply_audit.json`（descriptive 人类余量 145 条 = 补 29 test 行；instructional/colloquial AI 余量 0；formal 人类余量 0） |
| `p2_descriptive_human_sim.py` | 只读推演：把 §1.21 的 145 条未用 descriptive 真人真加进池 + 重切分，测 descriptive 专用检测器；另做「冻结模型直接测这 145 条」的分解实验 | `docs/p2_descriptive_human_sim.json`（新切分 182 行 F1 1.0000/0 误报；分解实验 204 条 1 误报 → Wilson 上界 2.72%<5%；代价=旧 test 80.1% 换集） |
| `p2_option4_resplit_preview.py` | 只读：§1.22 选项④（145 条 descriptive 真人入池+重切分）的全量账单 —— 四文体专用 vs 通用 + 路由器不重训 + CV 饱和闸门 | `docs/p2_option4_resplit_preview.json`（eligible 仍 ['descriptive']；formal 点估计门过但 CV 饱和→⚠️观察；路由器 gap 0.030；测试 292） |
| `p2_descriptive_card.py` | 只读五份机读产物（4 JSON + ckpt report）生成 **descriptive 子项目独立指标卡**；纯函数、`--check` 只校验不写 | `docs/P2_DESCRIPTIVE_SPECIALIST.md`（唯一发布口径的数字+样本量+Wilson 区间+弱点+复现命令；17 条守卫 `tests/test_p2_descriptive_card.py`） |
| `p2_generator_supply_audit.py` | 回检#19：审计 P2「补 AI 数据」的**生成器供应链**（三套生成器盘上全缺）+ 恢复 1.5B OV int4 + 冒烟测吞吐；不生成样本、不改 genre_v8 | `docs/p2_generator_supply_audit.json`（D:/models/ov_qwen1.5b 893MB 恢复、GPU 加载 8–9s、79+56 条投影 ~6–25 分钟、colloquial 有真第二生成器；9 条守卫） |
| `p2_gap_pilot.py` | 回检#20：P2 缺口补样**试产** —— 用恢复的 1.5B OV 按两档各自 length/format 判据各生成 N 条，量过滤丢弃率与单条耗时，反推净缺口 79/56 需要的 raw 条数；候选只写暂存 `D:/ai_train/data/p2_gap_candidates/`，不并入 genre_v8 | `docs/p2_gap_pilot.json`（instructional 通过 62.5%→raw 127≈54min；colloquial 75%→raw 75≈11min；refusal/emoji/标题行三类垃圾判据；池内 AI 标题行痕迹 26.7%/42.2% 人类 0%；11 条守卫）。**回检#21 补**：主题池 15→60（否则 8.5 次/主题 = 词袋捷径）、`cfg.rng_seed`（openvino_genai 字段名，不设则跨进程输出逐字相同）、跨 run `seen` 去重、`--out` 指定报告；扩池实跑 `docs/p2_gap_fill_colloquial{,_b,_c}.json`，colloquial 暂存 66 条 ≥ 缺口 56（未合并）；18 条守卫 |
| `p2_colloquial_merge_preview.py` | 回检#22：只读把 §1.27 暂存的 66 条 colloquial AI（Qwen2.5-1.5B 第二生成器）**并入池 + 重切分**，全量预览 —— 跨生成器迁移（冻结模型→暂存 66 条；**迁移口径、非 leave-one-generator-out**，无 `n_keep_ai`）/ 路由器 / 四文体 + CV 饱和闸门 + 分数间距 | `docs/p2_colloquial_merge_preview.json`（跨生成器 **80.3%(53/66)** 不是满分；池 2933→2052/294/587 泄漏 0；colloquial test AI **25<30** 且 CV 饱和 → 仍 ⚠️观察；descriptive 仍 ✅ 136 条；eligible 仍 ['descriptive']；11 条守卫 `tests/test_p2_colloquial_merge_preview.py`） |
| `p2_threshold_gap_probe.py` | 回检#23：只读探针 —— (A) 「CV 饱和 = 分折泄漏」？（人类来源整组留出） (B) 规则 2 argmax-F1 在 oof 完全可分时的 tie-break 落点 + 规则 3 候选（oof 间隙中点）的 test 账单 | `docs/p2_threshold_gap_probe.json`（formal/colloquial 饱和存活→非泄漏；instructional grouped 0.9892 是例外；规则 2 阈值贴 oof 间隙左缘、留白 0.0034；规则 3 formal 0.308→F1 1.0/0 误报/Δ+0.0467 过门禁1/2，但 §1.14 未改 → **仍不得 claim**，eligible 仍 ['descriptive']；14 条守卫 `tests/test_p2_threshold_gap_probe.py`） |
| `p2_rule3_resplit_robustness.py` | 回检#24：只读 —— 7 个重切分种子（23 冻结 + 6 复核）下重算四文体 oof/规则2/规则3/test/通用对照，验「formal 差 0.0008 判死」是否单切分噪声 | `docs/p2_rule3_resplit_robustness.json`（formal 规则2 只有种子23 失败、规则3 7/7 F1 1.0；CV 7/7 饱和→eligible 仍 ['descriptive']；descriptive 种子101 门禁2 失败=通用 0 误报的脆性；16 条守卫） |
| `zh_gap_source_audit.py` | 回检#25：只读 + 小样本连通性探测（**不采集语料**）—— 中文两个缺口的盘上存量 + 豆瓣短评接口产出率 + formal 第二源候选站能否拿 HTML 全文 | `docs/zh_gap_source_audit.json`（盘上短社交评论 0 / formal 单源 v2ex:jobs；豆瓣需 Referer、44/60 过稿 73%、150 条≈11 请求但需 ≥11 部影片；formal 3/4 站可取全文；10 条守卫 `tests/test_zh_gap_source_audit.py`） |
| `push_via_api.py` | 本机没有 github.com 直连时的推送（blob→tree→commit→PATCH ref） | 回读校验 blob sha |
| `p2_human_source_holdout.py` | 回检#27：只读人类侧「留出来源」审计（LOSO）—— 按 gkey 真人来源整组留出（formal 3 / instructional 4 / descriptive 3 个 SE 站；colloquial 100 个 HC3 题目 id → 5 折），在三个阈值口径（frozen / oof / cross_generator 的 in_sample）下量未见来源误报，并用「见过来源随机留 1/3 真人」做对照 | `docs/p2_human_source_holdout.json`（**descriptive 1.69% → 5.09%（14/275，最坏 movies 7.37%）越过 ≤5% 线**；formal 3.30%→8.44%（politics 15.33%）；instructional 0.94%；colloquial 0%（同平台）；对照 0.42/1.39/0.35/0.24% → 是来源泛化不是样本量；AI 召回不受影响；in_sample 阈值口径偏松；15 条守卫 `tests/test_p2_human_source_holdout.py`） |
| `zh_rebuild_preview.py` | 回检#55：只读「中文切分重建预演」—— 复刻 builder 三臂（A0 现规则 / A1 去重键改「前 160 字」 / A2 再并入暂存 313）× 同一超参网格重训路由器 × 4 个切分种子 | `docs/zh_rebuild_preview.json`（A0 逐行复现冻结切分与指标；A1 近重复 11→0；门禁 3 仍不过（最高人类 F1 0.7966）；并入效应在切分噪声内；14 条守卫 `tests/test_zh_rebuild_preview.py`） |

## 审计 / 导出 / 探针脚本（回检轮次新增）

上面两张表是 P0/P1 时期的脚本；回检（cron 定期回检）之后新增的审计、导出与探针都列在这里。
**审计脚本一律只读**（唯一写操作是它自己的 `docs/*.json`，`--check` 只校验不写盘）。

| 脚本 | 作用 | 产出 / 说明 |
|---|---|---|
| `gate_board.py` | 回检#81：§7 八道硬门禁的机读状态板（聚合 `p2_clean_eval` / `gate6_openness` / provenance / 阈值预演 / §7 基线链 + §9 最近一次实测条数） | `docs/gate_board.json` |
| `leaky_era_surface_audit.py` | 回检#82：泄漏年代（`genre_v7`）产物的口径 —— 三个 v7 JSON / §5 SOP 基线表 / 两个生成脚本里，除 `p2_genre_specialist.json` 外都没带泄漏警示 | `docs/leaky_era_surface_audit.json` + `docs/leaky_era_surface_audit_found.json`（修复前快照） |
| `scripts_readme_audit.py` | 回检#80：本文件（`scripts/README.md`）对账 —— 索引覆盖率 / 产出目录 vs 脚本 `OUT` / 「训练配置」表 vs ckpt 产物 / `.pkl` 指示 vs npz 快路径 / 路径引用 | `docs/scripts_readme_audit.json` + `docs/scripts_readme_audit_found.json`（修复前快照） |
| `dev_plan_refs_audit.py` | 回检#75：长期计划文档 `docs/DEV_PLAN_GENRE_ROUTER.md` 的反引号路径引用对账 | `docs/dev_plan_refs_audit.json` |
| `ability_boundary_audit.py` | 回检#70：`docs/能力边界说明.md` 对账 | `docs/ability_boundary_audit.json` |
| `history_docs_audit.py` | 回检#71：5 份历史叙述（`docs/运行报告_*.md` / `docs/训练日志_*.md`）归档说明与数字对账 | `docs/history_docs_audit.json` |
| `ext_val_audit.py` | 回检#69：README「外部验证」表的落盘复测（当前发布权重重打分） | `docs/ext_val_audit.json` |
| `p4_docs_audit.py` | 回检#38：`README.md` / `README_EN.md` / `docs/MODEL_CARD.md` 一致性审计（F1/体积/目录树/依赖/测试计数） | `docs/p4_docs_audit.json` |
| `p4_walkthrough_verify.py` | 回检#39：5 份入门文档里的命令逐条实测（`--help` 不把参数当文本、路径存在） | `docs/p4_walkthrough_verify.json` |
| `contributing_security_audit.py` | 回检#76：`CONTRIBUTING.md` / `SECURITY.md` 对账（依赖声明、CI 矩阵、SECURITY 的风险条目） | `docs/contributing_security_audit.json` |
| `github_templates_audit.py` | 回检#77：`.github/` 三份贡献者模板对账（lint 命令与 `ci.yml` 逐字一致、Python 版本） | `docs/github_templates_audit.json` |
| `changelog_audit.py` | 回检#79：`CHANGELOG.md` 对账（版本序、未发布数字、测试条数单调、路径引用） | `docs/changelog_audit.json` |
| `cross_generator_json_disclosure_audit.py` | 回检#72：跨生成器披露规则（`n_keep_ai` / 阈值口径）在**机读产物**里的落地 | `docs/cross_generator_json_disclosure_audit.json` |
| `zh_ai_provenance_audit.py` | 回检#57：中文 AI 行的生成器来源审计（门禁 8 的债有多大） | `docs/zh_ai_provenance_audit.json` |
| `export_fast.py` | 把 sklearn TF-IDF + LR（或 Hashing+NB）导出成纯 numpy 的 npz；线上快路径读的就是它 | `fast.npz` / `fast_nb.npz`（`--dual` 双特征、`--nb` Hashing+NB） |
| `build_gate6_negatives.py` | 构建门禁 6（文类外拒识）的合规负样本集 550 条 | 门禁 6 负样本（非目标语言/代码/表格/JSON/对白/碎片） |
| `gate6_openness_eval.py` | 门禁 6 实测：路由器面对不归它管的输入会不会硬给标签 | `docs/gate6_openness.json`（上形态守卫后 13/550=2.36%） |
| `build_genre_dataset.py` | P0 v3：合并 StackExchange 真人语料并重跑门禁 3（文体猜 AI） | `data/genre_human/` 合并结果 |
| `p0_zh_genre_probe.py` | 中文真人语料抽样目检（P0 中文补采配套） | —（只打印样本） |
| `relabel_genre_zh_v10.py` | 中文重标 + 重建切分（v2/v3 两版重标实验，结论：标签轴混淆，非数据量问题） | `data/genre_v10_zh_v2/` / `genre_v10_zh_v3/` |
| `binary_filehold.py` | 实验：把某个当代 AI 文件整份留出，看文件级留出准确率（⚠️ 唯一硬编码 `D:\ai_train\data` 绝对路径的脚本） | —（打印四个文件的话题外准确率） |
| `p2_cross_generator_thr_preview.py` | 回检#58：门禁 8 的阈值口径预演（`cthr` 打 in-sample vs oof） | `docs/p2_cross_generator_thr_preview.json` |
| `p3_shadow_eval.py` | 回检（P3）：只读影子评估 —— 路由到 descriptive 专用检测器端到端会不会更好 | `docs/p3_shadow_eval.json` |
| `zh_option_a_preview.py` | 中文 A/B/C 决策预演：用暂存的 150 条豆瓣短评 + 163 条通知去问冻结的中文模型 | `docs/zh_option_a_preview.json` |
| `zh_provenance_fix_projection.py` | 中文门禁 8 的债「修 ①」能买到什么 —— 只读投影（不生成、不改数据） | `docs/zh_provenance_fix_projection.json` |
| `zh_human_source_holdout_preview.py` | 中文人类侧「留出来源」预演（LOSO） | `docs/zh_human_source_holdout_preview.json` |
| `zh_long_colloquial_probe.py` | 中文「长口语」正样本缺口探测（豆瓣长评能不能当口语轴的长正样本） | `docs/zh_long_colloquial_probe.json` |
| `zh_multi_written_neg_probe.py` | 多来源「同题材长书面负类」供给 + 口语/书面轴多来源对照 | `docs/zh_multi_written_neg_probe.json` |
| `zh_register_source_holdout_probe.py` | 口语/书面轴的「留出来源」迁移矩阵 + 同来源语域对供给探测 | `docs/zh_register_source_holdout_probe.json` |
| `zh_topic_written_neg_probe.py` | 题材匹配的「长书面」负类：供给审计 + 口语/书面二分类头对照 | `docs/zh_topic_written_neg_probe.json` |
| `zh_topic_written_neg_supply.py` | 题材匹配长书面负类：扩源到 ≥30 条（豆瓣 Top250 影片宇宙） | `docs/zh_topic_written_neg_supply.json` |
| `zh_wiki_layout_norm_probe.py` | 题材匹配长书面负类的「维基排版归一」重测 | `docs/zh_wiki_layout_norm_probe.json` |
| `zh_wiki_talk_pair_probe.py` | 同来源语域对（维基条目 vs 同片讨论页）扩到 n≥30 + 长度匹配对照 | `docs/zh_wiki_talk_pair_probe.json` |

## 复现完整流程

### 1. 准备基础数据

下载 HC3 中文数据集并放到 `data/hc3_all.jsonl`：

```bash
mkdir -p data
curl -L -o data/hc3_all.jsonl \
  https://hf-mirror.com/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/all.jsonl
```

英文对应 `HC3`（非 `HC3-Chinese`），存为 `data/hc3_en_real.jsonl`。

格式为每行一个 JSON：

```json
{"question": "...", "human_answers": ["..."], "chatgpt_answers": ["..."], "source": "..."}
```

### 2. 生成当代 AI 文本（关键步骤）

公共语料是 2022 年 GPT-3.5 时代的。**不补当代数据，模型对新模型完全失效**
（实测：只用 HC3 训练时，对现代模型输出的召回接近 0）。

```bash
# 需要 OpenVINO + 一个本地 LLM（示例用 Qwen2.5-1.5B int4）
pip install openvino-genai
python scripts/gen_ai_text.py zh 400    # 中文 400 条
python scripts/gen_ai_text.py en 300    # 英文 300 条
python scripts/gen_zh_short.py 500      # 短文本 500 条
```

### 3. 训练

```bash
python scripts/train_zh_v7.py     # 中文主力档
python scripts/train_en_v7.py     # 英文
python scripts/train_tier0.py     # 中文轻量档
python scripts/train_en_tier0.py  # 英文轻量档
```

脚本会打印每档 C 值的测试集/独立集 F1，并把最优模型存到 `ckpt/`。

## 训练配置（当前线上版本）

| 项目 | 中文 | 英文 |
|---|---|---|
| 基础语料 | HC3-Chinese 12,853 QA | HC3-English 21,432 QA |
| 当代 AI 补充 | 3,217 条（⚠️ 三份文档不一致，见 plan §1.44 `not_checked`） | 1,695 条 |
| 特征 | char(1,5) TF-IDF，`n_features` 300,000 | char_wb + word 双特征 TF-IDF，`n_features` 491,315 |
| 模型 | LogisticRegression C=12 | LogisticRegression C=30 |
| 切分 | **按原问题分组**（防泄漏） | 同左 |
| 独立集 F1 | **0.9823** | **0.9899** |
| 轻量档 tier0 F1 | 0.9579 (Hashing+SGD(log_loss), ~260KB) | 0.9616 (Hashing+SGD(log_loss), ~260KB) |

> 上面这六行数字/名称全部取自产物，别手抄：
> 中文 `ckpt/detector_zh_final/report.json`（`f1` / `features` / `C`）、
> 英文 `ckpt/detector_en_v10/metrics.json`（`ind_f1` / `n_features` / `C`）、
> 轻量档 `ckpt/detector_tier0/report.json` 与 `ckpt/detector_en_tier0/report.json`。
> `scripts/scripts_readme_audit.py --check` 会逐项核这张表，改了数字没改文档会红。

⚠️ **模型文件格式**：训练脚本输出 `.joblib`，线上 `model_zoo` 的**快路径读的是
`fast.npz` / `fast_nb.npz`（纯 numpy，不 import sklearn）**，没有 npz 才回退读 `.joblib`。
仓库只发 npz（`git ls-files` 里 0 个 `.pkl` / `.joblib`），自训模型要用 npz 才跟线上同一条路：

```bash
python scripts/export_fast.py ckpt/<你的模型目录>            # 单特征 TF-IDF + LR → fast.npz
python scripts/export_fast.py ckpt/<你的模型目录> --dual     # 英文双特征（v1 + v2）
python scripts/export_fast.py ckpt/<你的模型目录> --nb       # Hashing + NB → fast_nb.npz
```

## 两个必须遵守的坑

### 1. 必须按原问题分组切分

HC3 每个问题都同时有人类答案和 AI 答案。用普通 `train_test_split`
会把同一问题的两边分到训练集和测试集，**模型学到的是话题而不是文风**。
症状：随机切分 F1 = 0.99，分组切分后塌到 0.50（等于瞎猜）。

### 2. 必须保留旧时代 AI 样本

只喂当代模型生成的数据，模型会变成"某个小模型的指纹检测器"。
实测：只用 Qwen-1.5B 数据训练后，对 HC3 的 GPT-3.5 文本召回只有 **2.8%**。
把 HC3 自带的 `chatgpt_answers` 一并作为 AI 正样本后，回到 **99.6%**。

正确做法：**AI 正类 = 语料自带的旧时代 AI + 若干不同当代模型的输出**。

## 环境

```
scikit-learn>=1.3
scipy>=1.10
numpy>=1.24
joblib>=1.3
```

生成数据另需 `openvino-genai`（或 llama.cpp + GGUF 模型）。

## 为什么 `train_zh_v8.py` 没有上线

它试图修 6 个文体盲区（产品介绍 / 学习方法 / 求职信 / 学术摘要 / 影评 / 旅游攻略），
实测这 6 类 AI 文本的检测概率只有 0.10–0.17。

生成 173 条专项样本、清洗、按 3/10/30/100 倍加权重训，结果是：

| 盲区权重 | 盲区识别 | 独立 F1 |
|---|---|---|
| 3 | 0/6 | 0.9742 |
| 10 | 1/6 | 0.9725 |
| 30 | 1/6 | 0.9743 |
| 100 | 2/6 | 0.9695 |

最好也只到 2/6，而 F1 从 v7 的 0.9814 掉到 0.9743。**净负收益，所以不部署。**

根因不是数据量：这类文本每句都由具体名词构成（型号、地名、片名、方法名），
TF-IDF 判的是词频统计，不认识的词等于不存在。换模型架构才能解决。
脚本保留下来，是为了别人换架构时可以复用这批数据和评估方法。
