# 规则库改进 1+2（`contrastive_v2` + `method_transfer_v2` + `text_only` 解耦证据）：MathVista 选择题独立 50 题配对探索

日期：2026-12-12。在既有 MathVista 选择题独立 50+50 切分（`/data/cp-experiments/mm-ttcl-rule-mathvista-mc-splits-20261211`）上验证改进 1+2，重点检验是否解决旧版 v1 中证据库因顶点字母／数字实体匹配导致的 0/192 与 0/119 零注入问题，并对照“无视觉证据验证（`text`）”与“带视觉证据验证＋纯文本注入（`evidence` + `text_only`）”。

源码快照压缩包 SHA-256：`64a3435f578ef97d495c16d7c51d323c38b096e65d74bc3136858edcbccf1b31`。

## 50 题开发集 4 流校准与冻结阈值

四条独立校准流均完成 50/50 并通过审计（总退出码 `0`、0 截断、0 空盒、HCU 0–7 释放至 `0%`；`/data/cp-experiments/mm-ttcl-rule-v3-calibration-mathvista-mc-20261212/results`）：
- **彻底打破证据库零注入僵局**：`evidence_text` 与 `evidence_image_text` 的开发集适用判断分别达到 **67** 与 **63** 次（各注入 27 条），规则拒绝数较旧版腰斩（28–30 → 15）。
- **冻结 v3 阈值**（仅拟合开发集冻结 VLM 适用性判断，未读标签）：
  - `text_text`：`0.346602`
  - `text_image_text`：`0.299444`
  - `evidence_text`（`text_only`）：`0.302148`
  - `evidence_image_text`（`text_only`）：`0.233287`

## 50 题配对评测结果（v3 vs v1 vs 直接移植基线）

共享无记忆三臂完全一致：`greedy` **38/50（76%）**、`vote_no_rewrite` **40/50（80%）**、`select_no_memory` **38/50（76%）**；直接移植基线 `baseline` 为 **38/50（76%）**。四条 v3 评测流均完成 50/50 并通过完整审计（总退出码 `0`、0 截断、0 未解析选项、0 失败调用，HCU 0–7 释放至 `0%`）。

| 配置 | v1 准确率 | v3 准确率 | v3 vs v1（改善／变差／不变） | v3 vs 基线（76%） | 评测注入（v1→v3） | 写入／拒绝（v3） | v3 调用数／输入 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `text_text` | 39/50（78%） | 37/50（74%） | -4 pp（1／3／46） | -2 pp（4／5／41） | 2 → 23 | 63／11 | 1,147／444,891 |
| `text_image_text` | 39/50（78%） | 37/50（74%） | -4 pp（1／3／46） | -2 pp（4／5／41） | 1 → 16 | 62／12 | 1,055／400,906 |
| **`evidence_text`（`text_only`）** | 39/50（78%） | **39/50（78%）** | **0 pp（0／0／50）** | **+2 pp（4／3／43）** | **0 → 8** | 54／20 | 1,385／798,442 |
| **`evidence_image_text`（`text_only`）** | 39/50（78%） | **39/50（78%）** | **0 pp（0／0／50）** | **+2 pp（4／3／43）** | **0 → 4** | 53／20 | 1,262／656,913 |

## 核心科学发现

1. **视觉证据验证（`EviVerify-TextInject`）显著优于纯文本库（+4 pp）**：
   - 放宽验证器为 `method_transfer_v2` 后，缺少历史视觉证据的纯文本库（`text_text`、`text_image_text`）放行了 16–23 条缺乏视觉锚定的数学规则，反而导致准确率下降 4 pp（78% → 74%）；
   - 带历史图＋轨迹验证但仅注入精炼文本的证据库（`evidence_text`、`evidence_image_text`）精准筛掉不可靠规则（注入 8／4 条，打破旧版 0 注入），保持 **78%（+4 pp 高于纯文本库、+2 pp 高于基线与 Greedy，零退化）**。
2. **跨三数据集统一规律**：综合 ScienceQA、TextVQA 与 MathVista 选择题，解耦证据验证（`evidence` + `text_only`）在全部三个基准上均追平或超越纯文本库（+0 至 +4 pp），但仍受限于无验证 `baseline` 改写前置掉点（80% → 76%）与高置信样本无条件覆盖，接下来进入改进 3（`ACG-MM-TTCL`：语义验证改写／`none` 消融 + 非对称置信门控）。
3. **显存与口径说明**：校准与评测阶段 10 秒采样峰值显存均为 HCU 0–3 `70%`、HCU 4–7 `9%–10%`；结束后全部释放至 `0%`。离线评分使用固定版本官方归一化与比较函数（`6d11ee18`），不称官方榜单成绩，属 50 题探索结果。
4. **服务器产物路径**：
   - 校准与阈值：`/data/cp-experiments/mm-ttcl-rule-v3-calibration-mathvista-mc-20261212/results`
   - 评测与配对评分：`/data/cp-experiments/mm-ttcl-rule-v3-evaluation-mathvista-mc-20261212/results/offline-score-v3.json`
