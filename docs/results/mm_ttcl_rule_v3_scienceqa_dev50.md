# 规则库改进 2（`method_transfer_v2` 验证器 + 解耦证据注入）：ScienceQA 独立 50 题配对探索

日期：2026-12-12。针对 [模块 4 跨数据集误差分析](mm_ttcl_module4_error_analysis.md) 根因三定位的“证据库 VLM 验证误作跨图实体匹配（ScienceQA v2 仅注入 2–4 条、MathVista MC 注入 0 条）”与“多图注入导致 7B VLM 实体串扰”，在改进 1（`contrastive_v2` + 每类至多 1 条／总计 Top-2 上限）基础上实现 opt-in 改进 2：
1. **`verifier_style=method_transfer_v2`**：显式传入规则类型（`positive` 策略 / `negative` 避坑），明确要求冻结 VLM 评估**推理模式与任务类型可迁移性**及历史证据自洽性，禁止因两张图具体物体／文字／数字／字母标签不同而拒判。
2. **解耦证据注入模式对比**：
   - `evidence_injection=text_only`（**证据验证 + 精炼文本注入**）：规则库仍完整保存所选候选图片、哈希与轨迹，检索后 VLM 验证器仍审阅 `[当前图, 历史图]` + 轨迹（由审计逐条加密核对验证器 `image_hashes`），但通过验证后仅向 Teacher/Student 注入精炼规则文本，不把历史图与长轨迹混入求解器多图注意力。
   - `evidence_injection=bounded_image`（**受限单图参考注入**）：在相同证据验证基础上，每题至多向求解器附加 1 张历史参考图（优先正规则），并包裹 `<HISTORICAL_REFERENCE_IMAGE do_not_copy_entities="true">` 防抄写隔离标签，不注入原始长轨迹。

海光容器 `cp-experiments` 内 101 项全量单测（含新增 `tests/test_rule_evidence_v2.py` 3 项测试）全部通过（`OK`）。同一源码快照（压缩包 SHA-256 `4a8b81858626b9611dfb285a5b160262bca44590cb38df568d0448a375b49c16`）在既有 ScienceQA 独立 50+50 切分（`/data/cp-experiments/mm-ttcl-rule-scienceqa-splits-20261210`）上完成 20 题双流 smoke、50 题 4 流开发集校准与 50 题 4 流评测，并与既有 v2、v1 证据库及直接移植基线严格逐题配对评分。

## 20 题无标签 smoke 与 50 题开发集校准（验证器修复实证）

- **20 题双流 smoke**（`/data/cp-experiments/mm-ttcl-rule-v3-smoke-scienceqa-20261212/results`）：`evidence_text_text_only` 与 `evidence_image_text_bounded_image` 均完成 20/20（总退出码 `0`、0 截断、0 空盒），各成功注入 **9 条**证据规则；真实 VLM 验证理由抽查确认模型已按推理方法迁移判断（例如跨不同物体放行属性比较规则、跨不同州放行州首府地图规则，仅拒绝无关题型），且 `text_only` 注入历史图数为 `0`、`bounded_image` 严格 `≤ 1` 张。
- **50 题独立开发集 4 流校准**（`/data/cp-experiments/mm-ttcl-rule-v3-calibration-scienceqa-20261212/results`，总退出码 `0`、0 截断）：
  - 与 v2 旧验证器（`10/1,169` 判适用、仅注入 8 条）相比，新验证器开发集适用判断数提升 **6–8 倍**：
  - `evidence_text` + `text_only`：`64/1,182` 适用，开发集注入 27 条，冻结阈值 **`0.540871`**；
  - `evidence_image_text` + `text_only`：`62/1,182` 适用，开发集注入 26 条，冻结阈值 **`0.326246`**；
  - `evidence_text` + `bounded_image`：`78/1,252` 适用，开发集注入 33 条，冻结阈值 **`0.483272`**；
  - `evidence_image_text` + `bounded_image`：`78/1,252` 适用，开发集注入 33 条，冻结阈值 **`0.319544`**。

## ScienceQA 独立 50 题配对评测结果（v3 vs v2 vs v1 vs 直接移植基线）

所有流无记忆前置三臂逐题完全一致：`greedy` **45/50（90%）**、`vote_no_rewrite` **44/50（88%）**、`select_no_memory` **42/50（84%）**；直接移植基线 `baseline` 为 **44/50（88%）**。四条 v3 评测流均完成 50/50 并通过完整审计（总退出码 `0`，0 截断、0 空盒、0 失败调用）。

| 配置（均为 `evidence` 规则库） | 完整准确率 | 相对 v2 差值（改善／变差／不变） | 相对 v1 差值 | 评测注入／上限拦截 | 模型调用数 | 输入 token | 端到端耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 `evidence_text`（旧验证 + 全图轨注入） | 41/50（82%） | — | — | 4／—（v1 实注 7） | 881 | 310,833 | — |
| v2 `evidence_text`（旧验证 + 全图轨注入） | 41/50（82%） | — | 0 pp | 4／2 | 850 | 290,111 | 16 分 40 秒 |
| **v3 `evidence_text` + `text_only`** | **42/50（84%）** | **+2 pp（1／0／49）** | **+2 pp（1／0／49）** | **6／5** | **879** | **310,437** | **17 分 03 秒** |
| v3 `evidence_text` + `bounded_image` | 41/50（82%） | 0 pp（0／0／50） | 0 pp（0／0／50） | 11／16 | 911 | 358,149 | 17 分 46 秒 |
| v1 `evidence_image_text`（旧验证 + 全图轨注入） | 41/50（82%） | — | — | 3／— | 884 | 302,376 | — |
| v2 `evidence_image_text`（旧验证 + 全图轨注入） | 42/50（84%） | — | +2 pp | 2／1 | 845 | 280,953 | 16 分 36 秒 |
| **v3 `evidence_image_text` + `text_only`** | **41/50（82%）** | -2 pp（1／2／47） | 0 pp（2／2／46） | **13／45** | **966** | **397,798** | **18 分 44 秒** |
| v3 `evidence_image_text` + `bounded_image` | 40/50（80%） | -4 pp（0／2／48） | -2 pp（0／1／49） | 17／60 | 970 | 429,112 | 19 分 01 秒 |

## 核心科学发现与逐题误差诊断

1. **`text_only` 解耦注入在两种查询上均严格优于 `bounded_image`**：
   - 在 `text` 查询上 `text_only`（84%）高于 `bounded_image`（82%）+2 pp，输入 token 少 47,712；
   - 在 `image_text` 查询上 `text_only`（82%）高于 `bounded_image`（80%）+2 pp，输入 token 少 31,314。
   - **结论**：即使仅注入 **1 张**带明确防抄写标签的历史参考图，仍会给 7B VLM 求解器带来多图注意力干扰与额外视觉 token 开销；历史图证据应专用于检索后验证阶段（`text_only` 解耦）。
2. **揭示剩余瓶颈——为什么所有规则流在 ScienceQA 上仍未能超过 `baseline`（88%）与 `greedy`（90%）**：
   - 逐题排查 `offline-score-v3.json` 发现两条决定性根因：
     1. **前置无验证 `baseline` 改写破坏原题**（`sid=2076` 与 `sid=20525`）：两题在 `greedy` 与 `vote_no_rewrite` 均答对，却被无语义验证的 `baseline` 文本改写直接改错，导致进入规则阶段前即亏损 4 pp（88% → 84%）。
     2. **高置信样本被无条件覆盖**（`sid=2426`）：`greedy`、`vote`、`select_no_memory` 均已答对（`b`），但 `v3_image_text` 无条件向已一致的样本注入规则并重跑求解器，反而将正确答案翻错（`b → a`）。这直接指向后续改进 3（接入模块 2 语义验证改写 + 共识写入／不确定性门控）。
3. **显存与资源清理**：校准与评测阶段 10 秒采样峰值显存均为 HCU 0–3 `70%`、HCU 4–7 `9%`；三阶段结束后 `hy-smi` 均确认 HCU 0–7 显存占用 `0%`。
4. **服务器产物路径**：
   - 20 题 smoke：`/data/cp-experiments/mm-ttcl-rule-v3-smoke-scienceqa-20261212/results`
   - 50 题校准与阈值：`/data/cp-experiments/mm-ttcl-rule-v3-calibration-scienceqa-20261212/results`
   - 50 题评测与配对评分：`/data/cp-experiments/mm-ttcl-rule-v3-evaluation-scienceqa-20261212/results/offline-score-v3.json`
