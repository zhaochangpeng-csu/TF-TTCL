# SP-DocVQA 跨文档三臂配对开发流实验报告（MM-TTCL-DGA v3）

日期：2026-12-26 · 模型：`Qwen/Qwen2.5-VL-7B-Instruct`（冻结，BF16，vLLM 0.21.0）· 嵌入器：`Qwen3-VL-Embedding-2B` · 状态：**已完成 20 题无标签流程检查与 100 题开发流，触发停止条件，未扩量至留出集**。

---

## 一、核心结果总表（第一张表）

官方指标：SP-DocVQA 连续 **ANLS**（0–100 标度，Levenshtein 相似度阈值 `0.5`）。三臂严格共享首轮 5 个候选（`labels_read=false`），主对比为 **`C − B`（历史经验复核 − 同预算无记忆当前题复核）**。

| 实验臂 / 对比 | 官方 ANLS (0–100) | 全流差值 `C − B` (95% CI) | 胜 / 负 (W / L) | 注入率（全流 / 分歧） | 回退至 B 率（分歧） | 独立部署调用数（次 / 题） | 独立 Prompt Tokens | 独立 Completion Tokens | 独立总耗时 (s) | 峰值显存（VLM / Embedder） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A · Adaptive SC@10**（无记忆投票） | **95.986** | — | — | — | — | 650（6.50） | 1,577,350 | 22,037 | 783.87 | 47.04 GiB (74%) / — |
| **B · 同预算无记忆复核**（当前图 2-pass + 冻结清单） | **96.438** | ref | ref | 0.0% / 0.0% | — | 710（7.10） | 1,752,487 | 27,782 | 924.02 | 47.04 GiB (74%) / — |
| **C · MM-TTCL-DGA (v3)**（分歧定向跨文档经验迁移） | **95.313** | **−1.125 pp** `[-3.250, 0.000]` | **0 / 2** | **11.0%** (11/100) / **36.67%** (11/30) | **63.33%** (19/30) | 915（9.15） | 2,162,385 | 40,532 | 1,176.82 | 47.04 GiB (74%) / 5.34 GiB (8%) |
| *次对比：`C − A`* | — | **−0.673 pp** `[-1.359, -0.143]` | **0 / 5** | — | — | +40.8% 调用 | +37.1% | +83.9% | +50.1% | 额外 +5.34 GiB 嵌入显存 |
| *次对比：`B − A`* | — | **+0.452 pp** `[-1.016, +2.795]` | **1 / 4** | — | — | +9.2% 调用 | +11.1% | +26.1% | +17.9% | 无额外嵌入显存 |
| *三臂合并共享实际开销（单遍并行评估）* | — | — | — | — | — | 1,142（总计） | 2,732,101 | 49,409 | 1,411.39（累计 API）；677.50（墙钟） | HCU 0: 47.04 GiB (74%)；HCU 1: 5.34 GiB (8%) |

> **关键结论**：在全新、严格跨文档隔离（100 份独立 UCSF 文档、零标签读取、零截断、855 个候选 100% 真实逐 token PPL）的真实文档流上，即使将历史规则使用条件精准收窄至“必须在当前图上定位具体字段并区分首轮领先候选”并在无通过规则时无损回退至臂 B，**MM-TTCL-DGA (`C`) 仍以 −1.125 pp（95% CI `[-3.250, 0.000]`，0 胜 2 负）落后于同预算无记忆当前题复核 (`B`)，同时多消耗 +28.9% 独立调用（9.15 vs. 7.10 次/题）、+23.4% 输入 token、+45.9% 输出 token 与 +5.34 GiB 嵌入显存**。

---

## 二、分块（按无标签 `question_types` 组织）ANLS 汇总

`dev100` 按无标签 `question_types` 优先级构造为 4 个连续重复操作块（每块 25 份独立文档，共 100 份文档）：

| 块（25 题 / 块） | A · Adaptive SC@10 | B · 同预算无记忆复核 | C · MM-TTCL-DGA (v3) | `C − B` (pp) |
|---|---:|---:|---:|---:|
| `form` (0–24) | 93.97 | 92.60 | 92.60 | 0.00 |
| `table/list` (25–49) | 94.67 | 94.10 | 93.60 | −0.50 |
| `layout` (50–74) | 99.64 | 99.39 | 99.39 | 0.00 |
| `free_text` (75–99) | 95.67 | 99.67 | 95.67 | −4.00 |
| **全流合计 (100 题)** | **95.99** | **96.44** | **95.31** | **−1.13** |

---

## 三、审计完整性与隔离核查

- **数据来源与去重**：从 ModelScope `lmms-lab/DocVQA` 验证集（5,349 行 / 938 份独立 UCSF 文档）仅基于无标签元数据构建；每份 `ucsf_document_id` 至多保留 1 题；所有图像均按原始字节与 PNG 转换后双重 SHA-256 去重，并与历史 `DocVQA-2026` 目录完全隔离（零重合）；额外保留 799 份未触碰文档作为留出池（本轮未运行）。
- **20 题无标签流程检查（`smoke20`）**：20 份独立文档（4 块 × 5 题），`audit_passed=true`，175 候选 100% 真实 PPL，0 截断，首轮 13 一致 / 7 分歧，注入 1 次（14.29% 分歧），回退 6 次，写入 17 条自共识规则；**全程未打开 `smoke20_gold.jsonl`**。
- **100 题开发流（`dev100`）独立审计门禁**：先于打开 `gold_offline/dev100_gold.jsonl` 执行，全部通过：
  - `n_items = 100`，`labels_read = false` 逐行核验通过；
  - `855` 个候选调用 100% `finish_reason == "stop"`（`0` 截断），逐 token logprob 实数且非正，重算 PPL 与日志误差 `< 1e-3`；
  - 首轮 70/100 一致（三臂完全一致退出）、30/100 分歧；
  - 臂 C 共写入 88 条 `model_self_consensus` 规则，11 次注入全部严格满足 `source_sample_index < t`、`source_doc_id != doc_id`、`source_image_hash != image_sha256`；19 次无通过规则的分歧题 100% 精确回退至臂 B（`C == B`）。
- **显存释放核查**：实验结束即终止 vLLM 进程组，`hy-smi --showmemuse` 确认 `HCU[0, 1, 2, 3, 5, 6, 7]` 显存均已归零（`0%`）。

---

## 四、所有发生得分变化的逐题记录（`C != B`，共 2 题）与全部 11 次注入分析

### 1. 得分发生变化的两题（0 胜 2 负）

| 题序 | `sample_id` / `doc_id` | 块 | 问题 | 参考答案 | 臂 A (ANLS) | 臂 B (ANLS) | 臂 C (ANLS) | `C − B` | 注入规则及来源 | 失效机理 |
|---:|---|---|---|---|---|---|---|---|---|---|
| 47 | `spdocvqa_50467` / `fgfl0228` | `table/list` | What is the figure number? | `["2", "Figure 2"]` | `2` (1.000) | `2` (1.000) | `Figure2` (0.875) | **−0.125** | `dga_3` (`kggn0020`, cos `0.3463`): *"Locate the 'Item #' field..."* | 验证器误将不相关的 `Item #` 规则通过并在 `visible_evidence` 中写出无空格的 `"Figure2"`，扰动求解器输出格式，损失 0.125 ANLS。 |
| 98 | `spdocvqa_59846` / `mzfm0227` | `free_text` | How many sections are there in the questionnaire? | `["three", "three sections"]` | `3` (0.000) | `three` (1.000) | `3` (0.000) | **−1.000** | `dga_41` (`jpgn0226`, cos `0.3267`): *"Align the 'Item' column with the 'Section'..."* | 臂 B 纯靠当前图审计直接定位原文 `"three sections"` 并给出原文词 `"three"`（ANLS 1.0）；臂 C 注入了一条无关表格列对齐规则，将答案扰动回阿拉伯数字 `"3"`（ANLS 0.0）。 |

### 2. 其余 9 次注入（`C == B`，均无得分提升）

- **8 题已达高上限或已被 B 解决（ANLS 均为 1.000）**：`idx=32` (`J. J. Phair`)、`idx=57` (`INTER-OFFICE CORRESPONDENCE`)、`idx=61` (`Western Union Mailgram`)、`idx=68` (`postalcard`)、`idx=72` (`William J. Darby, M.D., Ph.D.`)、`idx=76` (`RTD study`) 均为 `A=B=C=1.000`。其中多例仍暴露**跨图验证器假阳性（橡皮图章）**：例如 `idx=61` 问 Mailgram 服务名，验证器竟放行了信封邮票原产国规则 `dga_52` 并在 `visible_evidence` 中把历史图的 `"Guatemala"` 写成了当前图证据；`idx=57` 问信件类型却放行收件人规则；`idx=72` 问基金会主席却放行目录州名规则。
- **3 题基线未满分但历史规则仍无助益（`C == B`，差值 0.000）**：
  - `idx=14`（`spdocvqa_42225`，`form`）：手写体人名 OCR 细节（金标 `Darla Conrad`，A=`Dana Conrad` 0.833，B=C=`Davia Conrad` 0.833）；
  - `idx=24`（`spdocvqa_56457`，`form`）：字段切分粒度（金标 `research`，A=B=C=`Research Assistant Research` 0.000）；
  - `idx=30`（`spdocvqa_61765`，`table/list`）：货币符号格式（金标 `$1,532`，A=B=C=`1532` 0.667）。

---

## 五、停止条件判定（为何不扩量至留出集）

依据任务书第三节第 4 条的预设停止条件，本实验在完成 `dev100` 后**正式停止扩量，不启动 799 份留出文档评测**，原因如下：
1. **无正向跨文档净收益**：主对比 `C − B = −1.125 pp`（0 胜 2 负，CI `[-3.250, 0.000]`），次对比 `C − A = −0.673 pp`（0 胜 5 负，CI `[-1.359, -0.143]`）；
2. **基线天花板高且单图复核已足够**：冻结 `Qwen2.5-VL-7B` 单靠当前图即可达到 `95.99`（SC@10）/ `96.44`（MemFree Audit）ANLS，跨文档历史文本规则既无法解决残余的手写体像素辨认与标注粒度问题，反而在 2 题上引入表面格式扰动；
3. **验证器仍存在显著假阳性且额外算力高昂**：即便采用严格的 JSON schema 强制要求定位当前图字段与证据，7B 冻结验证器仍放行无关历史规则（甚至偶发跨图内容串扰），同时付出 +28.9% 额外 API 调用与 +5.34 GiB 嵌入显存。

---

## 六、冻结配置、数据校验与复现命令

- **代码与测试**：`core/multimodal/dga_runner.py`、`scripts/prepare_sp_docvqa_stream.py`、`scripts/run_sp_docvqa_dga.py`、`scripts/score_sp_docvqa_dga.py`、`tests/test_dga_runner.py`（全套 14 项单元测试通过）。
- **冻结超参数**：`version=mm_ttcl_dga_v3`，`seed=0`，`max_tokens=1024`，`min_cosine=0.25`，`top_k=3`，`max_verified_rules=1`，`vllm --dtype bfloat16 --max-model-len 16384 --limit-mm-per-prompt '{"image": 2}' --mm-processor-kwargs '{"max_pixels": 2007040}'`，`VLLM_USE_FLASHINFER_SAMPLER=0`。
- **与旧 DocVQA-2026 基线区别**：旧脚本按完整输出字符串聚类；本实验为三臂统一冻结了确定性短答案抽取器 `extract_docvqa_short_answer` 与归一化聚类 `normalize_docvqa_cluster_key`，同时保留完整推理轨迹与官方连续 ANLS 离线评分器，评测前后未更改解析规则。
- **海光容器归档路径（`cp-experiments`）**：
  - 数据集：`/data/cp-experiments/mm-ttcl-sp-docvqa-20261226/data/`
    - `smoke20_inference.jsonl` SHA-256：`ddb8de13d183299823b756135ad6a58778a7584a94dffd07ed59aadeb6705a5a`
    - `dev100_inference.jsonl` SHA-256：`4ef846f70131f32afe44379e23ded37b853fe52351e4dee5d47c9ed993bae23e`
    - `gold_offline/dev100_gold.jsonl` SHA-256：`e3315ab6691d90a1279b134dbc604dfced06ffd4ec520bacfe4b4e01a9f4d5ea`
  - 运行产物：`/data/cp-experiments/mm-ttcl-sp-docvqa-20261226/runs/dev100_q25_7b/`（含 `predictions.jsonl`、`memory.jsonl`、`manifest.json`、`dev100_score_report.json`）。
- **复现命令（海光容器内）**：
```bash
# 1. 准备全新无标签跨文档数据流（隔离旧 docvqa2026）
python3 scripts/prepare_sp_docvqa_stream.py \
  --raw-dir /data/cp-experiments/mm-ttcl-sp-docvqa-20261226/source_raw \
  --out-dir /data/cp-experiments/mm-ttcl-sp-docvqa-20261226/data \
  --exclude-dir /data/cp-experiments/mm-ttcl-docvqa2026-singlepage-smoke-20261210 \
  --exclude-dir /data/cp-experiments/mm-ttcl-docvqa2026-multipage-smoke-20261210

# 2. 在空闲 HCU 0 启动冻结 Qwen2.5-VL-7B vLLM
HIP_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 \
  vllm serve /data/cp-experiments/tf-ttcl-hygon-20261124/modelscope_test \
  --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port 8026 \
  --trust-remote-code --dtype bfloat16 --max-model-len 16384 \
  --gpu-memory-utilization 0.75 --limit-mm-per-prompt '{"image": 2}' \
  --mm-processor-kwargs '{"max_pixels": 2007040}'

# 3. 在空闲 HCU 1 执行无标签三臂配对开发流（labels_read=false）
HIP_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTHONPATH="/data/cp-experiments/mm-ttcl-assets-20261210/Qwen3-VL-Embedding-repo:/data/cp-experiments/mm-ttcl-assets-20261210/qwen-vl-utils-client:$PWD" \
  python3 scripts/run_sp_docvqa_dga.py \
  --data-dir /data/cp-experiments/mm-ttcl-sp-docvqa-20261226/data \
  --inference-file dev100_inference.jsonl \
  --output-dir /data/cp-experiments/mm-ttcl-sp-docvqa-20261226/runs/dev100_q25_7b \
  --url http://127.0.0.1:8026/v1 --vlm-name Qwen/Qwen2.5-VL-7B-Instruct \
  --rule-model /data/cp-experiments/mm-ttcl-assets-20261210/Qwen3-VL-Embedding-2B \
  --official-code /data/cp-experiments/mm-ttcl-assets-20261210/Qwen3-VL-Embedding-repo \
  --seed 0 --max-tokens 1024 --min-cosine 0.25 --top-k 3 --hcu-index 0 --emb-hcu-index 1

# 4. 独立离线审计与官方连续 ANLS 评分
python3 scripts/score_sp_docvqa_dga.py \
  --run-dir /data/cp-experiments/mm-ttcl-sp-docvqa-20261226/runs/dev100_q25_7b \
  --inference /data/cp-experiments/mm-ttcl-sp-docvqa-20261226/data/dev100_inference.jsonl \
  --gold /data/cp-experiments/mm-ttcl-sp-docvqa-20261226/data/gold_offline/dev100_gold.jsonl \
  --output /data/cp-experiments/mm-ttcl-sp-docvqa-20261226/runs/dev100_q25_7b/dev100_score_report.json
```
