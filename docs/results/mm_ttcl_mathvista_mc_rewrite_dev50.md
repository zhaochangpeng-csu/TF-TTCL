# MathVista 选择题：Tutor 三模式改写 50 题配对探索

日期：2026-12-11。在海光容器 `cp-experiments` 内，对 [MathVista 选择题 50 题直接移植探索](mm_ttcl_mathvista_mc_dev50.md) 的同一批 50 道 2–5 选项题（`/data/cp-experiments/mm-ttcl-mathvista-mc-dev50-20261210/input`，`inference_sha256` 为 `90e9eb6446117bea9245df042f4f7b8080928ef586c15f4d982c4a52f7576c2c`）开展模块 2（Tutor 仅文本、仅图片、图文改写与冻结 VLM 语义验证／逐部分回退）配对探索。

三条改写流各自维护独立在线规则库，不能合并称作同一条在线流；固定冻结 Qwen2.5-VL-7B（BF16、32768 上下文、候选上限 1024 token 且要求正常 `stop`）与 `Qwen3-Embedding`（CUDA、BF16）。此前先在互不重叠的 20 道 MathVista 选择题（`/data/cp-experiments/mm-ttcl-mathvista-mc-smoke-20261210/input`）上完成三流无标签 smoke（总退出码 `0`、0 候选截断、92 项服务器单测通过），再以相同核心推理源码（`code_sha256` 为 `ee0515049981b6a196551acdc5a61b2f6585478c9b434df6d4ccba832fe51329`）开展 50 题探索。

`testmini` 答案列曾在更早一次开放题离线评分中整体载入内存，因此本批 50 题不能称作从未接触的正式留出集；本次仅覆盖 2–5 选项题且未使用官方 GPT 答案抽取器，所有指标均属小样本探索，不能作为官方榜单成绩或方法显著收益结论。

## 流完成状态与 `text` 流 `seed=0` 中止及 `seed=1` 独立重跑说明

- **`mathvista_mc_text`（`seed=0`，初次运行）**：在第 4 题（`sample_index=3`，`sample_id=35`，已提交 3/50）的规则注入 Teacher 贪心调用（`temperature=0.0`）中，模型在检索到前 3 题规则（3 正 1 负）后陷入逐字死循环（将同一段重算段落连续复读 9 遍），达到 `1024` token 上限（`finish_reason='length'`）。程序按完整生成纪律立即中止该流（`exit-code=1`），保留完整原始日志与失败清单，并自动释放 HCU 0 和 HCU 3 显存至 `0%`。**该 `seed=0` 失败流不参与评分。**
- **`mathvista_mc_text`（`seed=1`，独立目录重跑）**：按用户选择的方案 B，未改动任何核心推理代码或解码参数，仅在独立新目录 `/data/cp-experiments/mm-ttcl-mathvista-mc-rewrite-text-seed1-20261211` 将 `seed` 设为 `1` 重跑 50 题（源码快照压缩包 SHA-256 `3c4357d75d65055ed815ffcfc2645f44164c6122d35ed4b93a7f0027c187c293`，核心推理 `code_sha256` 与 `image`/`both` 完全一致）。该流完成 50/50（`exit-code=0`）、0 候选截断、0 调用失败，通过闭题聚类、真实 PPL、在线顺序及改写来源审计。由于 `seed=1` 与其余三流的 `seed=0` 不同，属于**非同种子对照**，报告中明确标出。
- **`mathvista_mc_image`（`seed=0`）**：完成 50/50，`exit-code=0`，通过同口径完整审计，0 候选截断、0 失败调用。
- **`mathvista_mc_both`（`seed=0`）**：完成 50/50，`exit-code=0`，通过同口径完整审计，0 候选截断、0 失败调用。

## 配对本地适配准确率

离线评分在各完成流通过无标签审计及输入／配置配对校验后执行（对 `text (seed=1)` 显式启用 `--allow-seed-mismatch` 并在结果 JSON 中记录各流 `seed`），使用 `pyarrow` 按本批 50 个 `pid` 过滤读取标签，沿用固定版本 [MathVista 官方源码](https://github.com/lupantech/MathVista/blob/6d11ee18e98ee92e83763df7d6b1aad2e54c4de7/evaluation/calculate_score.py) 选项规范化与精确比较（不使用模糊匹配）。

| 改写模式 | 种子 | Greedy | 原题投票（无改写） | 改写、无规则记忆 | 完整流程（含在线规则） | 完整流程相对基线（改善／变差／不变） | 完整流程相对流内 Greedy（改善／变差／不变） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接移植基线（`baseline`） | `0` | 36/50（72%） | 38/50（76%） | 37/50（74%） | 40/50（80%） | — | +8 pp（7／3／40） |
| 仅文本改写（`text`，中止记录） | `0` | 未评分（第 4 题达 1024 上限中止） | — | — | — | — | — |
| 仅文本改写（`text`，独立重跑） | `1` | 36/50（72%） | 36/50（72%） | 38/50（76%） | 37/50（74%） | -6 pp（0／3／47） | +2 pp（4／3／43） |
| 仅图片改写（`image`） | `0` | 36/50（72%） | 38/50（76%） | 39/50（78%） | 42/50（84%） | +4 pp（5／3／42） | +12 pp（8／2／40） |
| 图文改写（`both`） | `0` | 36/50（72%） | 38/50（76%） | 38/50（76%） | 38/50（76%） | -4 pp（2／4／44） | +4 pp（5／3／42） |

- `baseline`、`text (seed=1)`、`image`、`both` 四流在 `greedy`（36/50，2/50 未解析）上 50/50 逐题完全一致；三个 `seed=0` 流在 `vote_no_rewrite`（38/50，0/50 未解析）上 50/50 逐题一致。
- 在 `text (seed=1)` 中，即使不含任何改写与规则的 `vote_no_rewrite` 也为 36/50（相对 `seed=0` 的 38/50 差 -4 pp，2 改好／4 变差；未解析选项分别为 `vote_no_rewrite` 1/50、`select_no_memory` 1/50、完整流程 0/50），直观反映出 `n=50` 下 Student 采样本身就有约 ±4 pp 波动。
- `image`（+2 题，5 改好／3 变差，精确 McNemar 双侧 `p=0.727`）、`both`（-2 题，2 改好／4 变差，`p=0.688`）和 `text (seed=1)`（-3 题，0 改好／3 变差，且不同种子）在 50 题探索子集上均不足以支持稳定提升或显著性结论。

## 改写验证、回退与受限图像操作统计

每流共 200 次 Tutor 改写（50 题 × 4 Student）。验证分母仅计实际进入冻结 VLM 语义检查的尝试，操作非法或未改写等提前失败的尝试不计入验证分母。冻结 VLM 判断不保证语义真正不变，且逐部分回退后的图文重组未作单独联合验证。

| 流 | 总改写／总尝试 | 改写回退（占比） | 回退原因细分 | 实际改变文本／图片 | 文本验证通过（尝试） | 图片验证通过（尝试） | 生效图像操作次数 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `text (seed=1)` | 200／283 | 68/200（34.0%） | `text_failed`: 68 | 132／0 | 221/283（`False`: 62） | 不适用 | 不适用 |
| `image (seed=0)` | 200／329 | 103/200（51.5%） | `uncertain_or_invalid_revert_both`: 84，`image_failed`: 19 | 0／97 | 不适用 | 141/146（`False`: 5） | `scale` 51、`translate` 35、`contrast` 13、`crop` 9、`rotate` 3、`horizontal_flip` 2 |
| `both (seed=0)` | 200／326 | 92/200（46.0%） | `uncertain_or_invalid_revert_both`: 51，`text_failed`: 26，`both_failed`: 8，`image_failed`: 7 | 115／134 | 159/202（`False`: 43） | 202/202（`False`: 0） | `scale` 69、`translate` 55、`crop` 20、`contrast` 17、`rotate` 6 |

- `image` 模式大量回退（84/200）源于 Tutor 在仅图片模式下误修改原题文本或生成超范围参数（如旋转超 ±20°），触发严格拦截；`both` 模式中冻结 VLM 对图片验证全部判为 `True`（202/202），再次说明模型验证存在明显宽松偏差，不能当作语义不变证明。

## 调用成本、规则写入与硬件资源

| 流 | 实际调用（失败） | 输入／输出 token | 模型调用延迟合计 | 写入规则（正／负） | 端到端墙钟耗时 | 10 秒采样显存峰值（VLM／Embed） | 结束后 HCU 显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline`（`seed=0`，历史同输入） | 826（0） | 497,644／76,310 | 1,149.4 秒 | 50／27 | 22 分 44 秒 | 未采样 | HCU 0,1 均为 0% |
| `text`（`seed=0`，第 4 题中止） | 未审计 | — | — | 未计 | 5 分 49 秒 | HCU 0: 70%／HCU 3: 2% | HCU 0,3 均为 0% |
| `text`（`seed=1`，独立重跑） | 1,336（0） | 667,863／99,720 | 1,523.1 秒 | 49／22 | 29 分 07 秒 | HCU 0: 70%／HCU 1: 2% | HCU 0,1 均为 0% |
| `image`（`seed=0`） | 1,243（0） | 768,274／105,817 | 1,658.0 秒 | 50／19 | 31 分 20 秒 | HCU 1: 70%／HCU 4: 2% | HCU 1,4 均为 0% |
| `both`（`seed=0`） | 1,503（0） | 878,559／117,936 | 1,889.4 秒 | 50／24 | 35 分 16 秒 | HCU 2: 70%／HCU 5: 2% | HCU 2,5 均为 0% |

- 20 题无标签 smoke 结果保留在 `/data/cp-experiments/mm-ttcl-mathvista-mc-rewrite-smoke-20261211/results`（三流均 20/20、`exit-code=0`、0 截断、回退数分别为 `text` 25/80、`image` 27/80、`both` 36/80，HCU 0–7 清理后均为 0%）。
- 50 题 `image`、`both` 及 `text (seed=0)` 原始日志与离线评分保留在 `/data/cp-experiments/mm-ttcl-mathvista-mc-rewrite-dev50-20261211/results/offline-score-image-both.json`；50 题 `text (seed=1)` 原始预测、审计与离线评分保留在 `/data/cp-experiments/mm-ttcl-mathvista-mc-rewrite-text-seed1-20261211/results/offline-score-text-seed1.json`。全部任务结束后 `hy-smi` 确认 HCU 0–7 显存占用均为 `0%`。
