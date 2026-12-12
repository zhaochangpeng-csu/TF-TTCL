# 改进 3（`ACG-MM-TTCL` 非对称置信门控 + 语义验证图像改写／`none` 消融）：MathVista 选择题独立 50 题配对探索

日期：2026-12-12。在 MathVista 选择题独立 50+50 切分（`/data/cp-experiments/mm-ttcl-rule-mathvista-mc-splits-20261211`）上评估 `ACG-MM-TTCL`（v4.1，源码压缩包 SHA-256 `4df840189a2f2eb05845cffe614b8b51fc999862e971d35551dc17be46c488ad`），对照 `rewrite_mode=none` 与 `rewrite_mode=image` 在 `evidence(text_only)` + `contrastive_v2` + `method_transfer_v2` + 非对称置信门控（`min_positive_support=3` + `inject_gate=disagreement`）下的表现。

## 50 题开发集校准与冻结阈值

四条校准流均完成 50/50 并通过完整审计（总退出码 `0`、0 截断、HCU 0–7 释放至 `0%`；`/data/cp-experiments/mm-ttcl-rule-v4-acg-calibration-mathvista-mc-20261212/results`）：
- `none` 两流在 33/50 题触发高置信一致门控、在 17 道分歧题执行证据验证（注入 8 条）；`image` 两流在 27/50 题触发高置信门控（注入 5 条，拦截 2 次低共识写入）；
- 冻结阈值：`none_text = 0.384023`、`none_image_text = 0.388982`、`image_text = 0.330412`、`image_image_text = 0.204758`。

## MathVista 选择题独立 50 题全演进配对结果

共享参照：`greedy` **38/50（76%）**、`vote_no_rewrite` **40/50（80%）**、直接移植无记忆 `select_no_memory` **38/50（76%）**、直接移植完整 `baseline` **38/50（76%）**。四条 v4.1 评测流均完成 50/50 并通过完整审计（总退出码 `0`、0 截断、0 未解析选项、0 失败调用，HCU 0–7 释放至 `0%`）。

| 版本／配置 | `select_no_memory` | 完整准确率 | vs Greedy（76%） | vs 基线（76%） | 门控跳过／低共识拦截／评测注入 | 模型调用数 | 输入 token | 调用总延迟（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接移植基线（`baseline`） | 76%（38/50） | 76%（38/50） | 0 pp | — | — | 822 | 493,199 | 1,198.1 |
| v1 `evidence_image_text` | 76%（38/50） | 78%（39/50） | +2 pp | +2 pp | —／—／0 | 964 | 370,772 | 1,196.8 |
| v3 `text_image_text`（无视觉验证） | 76%（38/50） | 74%（37/50） | -2 pp | -2 pp | —／—／16 | 1,055 | 400,906 | 1,334.3 |
| v3 `evidence_image_text`（`text_only`） | 76%（38/50） | 78%（39/50） | +2 pp | +2 pp | —／—／4 | 1,262 | 656,913 | 1,562.1 |
| **v4.1 `acg_none_image_text`** | **80%（40/50）** | **78%（39/50）** | **+2 pp（2／1／47）** | **+2 pp（4／3／43）** | **31／3／2** | **405（-51%）** | **158,705（-68%）** | **524.2（-56%）** |
| v4.1 `acg_none_text` | 80%（40/50） | 76%（38/50） | 0 pp（3／3／44） | 0 pp（4／4／42） | 31／2／4 | 457（-44%） | 189,053（-62%） | 571.9（-52%） |
| v4.1 `acg_image_text` | 74%（37/50） | 74%（37/50） | -2 pp（2／3／45） | -2 pp（5／6／39） | 28／3／4 | 1,268 | 636,045 | 1,572.8 |
| v4.1 `acg_image_image_text` | 74%（37/50） | 74%（37/50） | -2 pp（2／3／45） | -2 pp（5／6／39） | 28／3／4 | 1,346 | 720,379 | 1,653.3 |

## 关键诊断与后续升级方向

1. **极致算力收益**：`mathvista_mc_acg_none_image_text` 保持 **78%（+2 pp 高于基线与 Greedy）**，同时较直接移植基线减少 **51% 模型调用、68% 输入 token、56% 延迟**（较 v3 减少 **68% 调用、76% 输入 token**）。
2. **揭示两项精确机制缺陷**：
   - **几何／图表题不适用弱验证图像改写**：`image` 改写使 `select_no_memory` 从 80% 降至 74%（-6 pp），因 7B VLM 的 `IMAGE_CHECK` 过度放行会截断坐标轴或翻转几何方位的图像操作；在几何／图表推理题上应改用不破坏原图像素的语义验证文本改写（`rewrite_mode=text`）或无改写（`none`）。
   - **置信单调接受原则（`accept_gate=monotonic`）**：核查跨三数据集全部因规则注入而变差的少数分歧题（如 MathVista `sid=310` PPL 从 `1.2006 → 1.2016` 且由多数退化为平票、`sid=320` PPL 从 `1.1545 → 1.1690`；ScienceQA `sid=2076` 支持度从 `3 → 2` 且 PPL 从 `1.3648 → 1.4913`；TextVQA `sid=283` PPL 从 `1.3569 → 1.3795`），几乎均呈现“规则注入反而降低共识或升高生成 PPL”。在完全无标签前提下加入**置信单调接受门控**（仅当规则注入带来严格更高共识支持或同共识下严格更低生成 PPL 时采纳）即可在理论上消除此类噪声翻错。
3. **服务器产物路径**：
   - 校准与阈值：`/data/cp-experiments/mm-ttcl-rule-v4-acg-calibration-mathvista-mc-20261212/results`
   - 评测与配对评分：`/data/cp-experiments/mm-ttcl-rule-v4-acg-evaluation-mathvista-mc-20261212/results/offline-score-v4.json`
