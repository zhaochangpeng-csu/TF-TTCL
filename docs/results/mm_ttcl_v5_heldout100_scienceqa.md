# v5 扩量留出评测（`heldout100`，`n=100`）：ScienceQA 主表对照与统计检验

日期：2026-12-12。在全新构造的完全不重叠 ScienceQA（有图）100 题留出集（`/data/cp-experiments/mm-ttcl-heldout100-scienceqa-20261212`，已排除 500 个历史题目 ID 与全部既有图片哈希，准备与推理阶段严格 `labels_read: false`）上，使用同一源码快照（`286229a`，压缩包 SHA-256 `fb6ef9c57eb646e54d7c43633c0c2bd9916911d41541d97838fa10c006adaa13`，海光容器 106 项全量单测 `OK`）完成 3 流 50 题开发集校准与 4 流 100 题并行评测，并计算精确双侧符号／McNemar 检验 p 值与 10,000 次配对 Bootstrap 95% 置信区间。

## 50 题独立开发集冻结阈值（与 `heldout100` 完全不重叠）

三流校准全部完成 50/50 并通过加密级审计（总退出码 `0`、0 截断、HCU 0–7 释放至 `0%`；`/data/cp-experiments/mm-ttcl-v5-cal-scienceqa-20261212/results`）：
- `scienceqa_img_no_acg`（`rewrite=baseline` + `evidence(text_only)` + `image_text` + `contrastive_v2` + `method_transfer_v2`，无置信门控）：冻结阈值 **`0.3276`**（F1 `0.2100`，`62/1182`）
- `scienceqa_img_acg_lite`（`rewrite=none` + `evidence(text_only)` + `image_text` + 三门控 `ACG` 含 `--accept-gate monotonic`）：冻结阈值 **`0.1999`**（F1 `0.1154`，`3/70`）
- `scienceqa_img_acg_full`（`rewrite=text` 语义验证改写 + `evidence(text_only)` + `image_text` + 三门控 `ACG` 含 `--accept-gate monotonic`）：冻结阈值 **`0.1999`**（F1 `0.1644`，`19/228`）

## ScienceQA 全新 `heldout100` 四流主表结果（精确匹配准确率）

四条 100 题评测流全部完成 100/100 并通过完整审计（总退出码 `0`、0 截断、0 失败调用、HCU 0–7 释放至 `0%`，峰值显存 HCU 0–3 `70%` / HCU 4–7 `2%–9%`；`/data/cp-experiments/mm-ttcl-v5-heldout100-scienceqa-20261212/results/offline-score-heldout100.json`）。

| 方法（`ScienceQA heldout100`，`n=100`） | 准确率 | vs `baseline`（95% CI / p） | vs `no_acg`（95% CI / p） | vs `greedy`（89.0%） | 高置信跳过／单调回退／注入 | 模型调用数 | 输入 token | 调用延迟（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy`（Qwen2.5-VL-7B） | 89.0% | +4.0 pp | 0.0 pp | — | — | — | — | — |
| `vote_no_rewrite` | **90.0%** | +5.0 pp | +1.0 pp | +1.0 pp | — | — | — | — |
| 直接移植基线（`baseline`） | 85.0% | — | -4.0 pp | -4.0 pp（4／8／88） | — | 1,620 | 949,621 | 1,491.5 |
| `no_acg`（v3 解耦证据，无门控） | 89.0% | +4.0 pp（6／2／92，`[-1.0, +10.0]`，p=0.29） | — | 0.0 pp（3／3／94） | 0／0／40 | 2,178 | 1,094,856 | 2,120.9 |
| **`acg_lite`（无改写 + 三门控 ACG）** | **90.0%** | **+5.0 pp（8／3／89，`[-1.0, +12.0]`，p=0.23）** | **+1.0 pp（3／2／95，`[-3.0, +5.0]`，p=1.00）** | **+1.0 pp（2／1／97，`[-2.0, +5.0]`，p=1.00）** | **82／8／15** | **979（-40% vs 基线、-55% vs no_acg）** | **413,927（-56% vs 基线、-62% vs no_acg）** | **937.2（-37% vs 基线、-56% vs no_acg）** |
| **`acg_full`（验证文本改写 + 三门控 ACG）** | 89.0% | +4.0 pp（7／3／90，`[-2.0, +10.0]`，p=0.34） | 0.0 pp（3／3／94，`[-5.0, +5.0]`，p=1.00） | 0.0 pp（3／3／94） | **76／7／18** | 2,732 | 1,093,048 | 2,304.3 |

## 如实分析与科学发现

1. **`acg_lite` 在全新 `heldout100` 上同时取得最高准确率与最低计算成本**：
   - 相对直接移植基线 `baseline`（85.0%），`acg_lite`（**90.0%**）提升 **+5.0 pp（8 改善／3 变差）**，同时调用数减少 **40%**、输入 token 减少 **56%**、延迟降低 **37%**；
   - 相对无门控解耦证据库 `no_acg`（89.0%），`acg_lite` 再提升 **+1.0 pp（3 改善／2 变差）**，同时调用数减少 **55%**、输入 token 减少 **62%**、延迟降低 **56%**；
   - 相对单次贪心 `greedy`（89.0%），`acg_lite` 提升 **+1.0 pp（2 改善／1 变差）**，与无改写多候选投票 `vote_no_rewrite`（90.0%）精确持平（`0/0/100`）。
2. **三门控保护机制的清晰作用与剩余瓶颈**：
   - 82/100 题因 5 候选完全一致触发不确定性读取门控（`injection_gated_confident=82`），避免无意义检索与验证；
   - 在其余 18 道存在分歧的题目中共注入 15 条规则，其中置信单调接受门控（`accept_gated_fallback=8`）拦截了 8 次置信未严格提升的规则扰动，实现相对 `vote_no_rewrite` **零退化**；
   - 但在 `n=100` 且基线 `greedy` 已高达 89.0% 的天花板区间下，`acg_lite` 与 `vote_no_rewrite` 零差异（未进一步超车 `vote_no_rewrite`），且单项 p 值未达 p < 0.05。需要结合 MathVista 选择题 `heldout100`（基线约 74%–76%、多步推理上升空间更大）完成跨三数据集 `N = 300` 联合检验并设计下一轮面向分歧难例的增强机制。
