# MM-TTCL 新 Session 交接说明

整理日期：2026-12-12（北京时间）  
用途：新 session 开始后先读本文件，再核对实时状态。详细协议、逐题记录和审计以链接报告为准。

## 1. 当前工作状态

- MM-TTCL 独立工作区：/Users/zhaochangpeng/TTT/TF-TTCL-MM-TTCL，分支 MM-TTCL。
- 基线为纯文本复现 main 的 4e9465b8c058d11b4dacdabe3227996bd8a35387。最新提交已推送至 `zcp/MM-TTCL`（详见 `git log -n 5`）。
- 上次检查时该工作区未跟踪文件为 `.DS_Store`、`docs/.DS_Store`、`docs/MM-TTCL_计划.md`；保留，不要加入提交。
- 原研究工作区 /Users/zhaochangpeng/TTT/TF-TTCL 位于 research/evimem-ttcl、ab7aa1f，有两份已修改脚本和两份未跟踪网络说明 docx。严禁覆盖、清理、提交或格式化这些内容。
- **最新阶段成果（2026-12-12）**：
  - 完成 **改进 2（`method_transfer_v2` 验证器 + `evidence(text_only)` 解耦验证注入）** 在 ScienceQA、TextVQA、MathVista 选择题全部三组 50+50 独立切分上的配对验证（ScienceQA `text_only` 双查询均优于 `bounded_image` 且省 3.1 万–4.8 万 token；TextVQA `evidence_text` 从 66.2% 提升 **+6.0 pp** 至 72.2%、规则拒绝降至 1–7 条；MathVista 选择题打破 0 注入并较纯文本库高 **+4 pp**）。
  - 完成 **改进 3（`ACG-MM-TTCL`：非对称置信门控 + 语义验证改写／`none` 消融）** 在三组 50+50 独立切分上的完整配对验证：
    - **ScienceQA**：四流全部跃升至 **88.0%（44/50，较 v1 +6 至 +10 pp、较 v3 +4 至 +6 pp）**，`acg_none_text` 较基线节省 **38% 调用与输入 token**；
    - **TextVQA**：完整版 `acg_text_image_text` 达到 **86.2%（相对基线 68.2% +18.0 pp [9/0/41]、相对 Greedy 78.2% +8.0 pp [4/0/46]、相对 Vote 82.2% +4.0 pp [2/0/48]，零退化且输入 token 低于基线、较 v3 降 56%）**；轻量 `acg_none` 达 **82.2%** 且省 **61% 输入 token**；
    - **MathVista 选择题**：`acg_none_image_text` 达 **78.0%（+2 pp vs 基线与 Greedy）** 且节省 **51% 调用、68% 输入 token、56% 延迟**。
  - 针对变差题共性补充无超参 **置信单调接受门控（`--accept-gate monotonic`）**，并在海光生成三套全新完全独立无标签 **`heldout100` 留出集（ScienceQA/TextVQA/MathVista MC 各 100 题，共 300 题）**；TextVQA v5 校准已全部通过并冻结三阈值，**TextVQA `heldout100` 四流主表评测**（`/data/cp-experiments/mm-ttcl-v5-heldout100-textvqa-20261212`）已在容器内以 `nohup` 启动（完成后自动清理 vLLM 并释放全部 8 张 HCU）。当前因本机至 `10.211.1.28:22` 网络／VPN 超时暂停远端查看，网络恢复后即可立即评分并推进 MathVista MC 与 ScienceQA `heldout100`。
- docs/mm_ttcl_progress.md 是按时间追加的日志。顶部“进行中”等早期状态已过时；以最末尾日期记录、对应 docs/results 报告和 Git 提交为准。
- 进度说明用中文。每个可审阅里程碑提交后只推 zcp：git push -u zcp MM-TTCL。不要推 origin，不要强推。

## 2. 立即待办与当前断点

DocVQA 多页离线评分按 ID 过滤修复已在海光完成服务器复核与重评分（2026-12-11）：

- 本地已将 `f41d2b08e008b842451061bd7c3115ae06dd6ae3` 快照同步至海光新目录 `/data/cp-experiments/mm-ttcl-docvqa2026-multipage-rescore-20261211`（不修改原始结果目录）。
- 容器 `cp-experiments` 内定向单测 6 项全部通过（`OK`）；80 行 `targets.jsonl` 正则预检 0 行未匹配（全部匹配尾部 `"id"`）；重评分输出 `results/offline-score-filtered.json`（退出码 `0`），逐题比较 `results/rescore-compare.json` 显示 `identical: true`（`diff_count: 0`、`sample_diff_count: 0`）。
- 边界说明：新评分器仅对本批 20 个 ID 解析完整 JSON，其余 60 行仅以正则提取 `"id"`，但文件字节仍读入做 SHA-256 校验与逐行扫描；加上此前单页及初版评分曾整体读入 80 条目标文件，因此该 20 题批仍只作探索参考，不称官方成绩。

建议新 session 按以下次序继续：

1. 检查 MM-TTCL 分支、提交和 status；确认原研究工作区的 dirty 状态仍完好。
2. 检查 Hygon VPN/路由、SSH、容器、现存任务、空闲 HCU；不要结束他人进程。
3. 按原计划选择下一个模块和小规模实验（例如：多页 DocVQA 图片改写与语义验证、规则库扩展至 MathVista、或 DocVQA 长回答转短答案适配核查等），继续坚持“单模块改动→检查→对照实验→记录”。
4. 每次里程碑更新中文进度记录，审查 diff、提交并推送到 zcp。

## 3. 原始方法与实验纪律

### 原始 TF-TTCL 对照协议

- 多模态直接移植的 Teacher 使用原图、原题；Tutor 先只改写文本；四个 Student 分别回答一个改写问题。保留原文 Teacher、Tutor、Student、候选选择、PPL 和规则总结/在线规则机制。
- 闭题沿用原文答案聚类、平票和 PPL 选择。候选 PPL 必须用真实生成 token logprob 计算：exp(-mean(logprob))。logprob 缺失或不完整、候选未正常结束时，对应实验臂停止并记录原因，不可用其他分数冒充 PPL。
- 闭题最终答案使用 \boxed{}；离线评分时再按 benchmark 格式提取。
- 开放题提示词和输出按源代码原方案：保留模型完整自然语言回答，离线评分阶段再抽取 benchmark 短答案。core/main.py 检查记录显示仅闭题 math 分支追加 boxed 格式。不要把迁移版本额外要求的 open 输出格式误称为原文协议。
- 开放题划分比较原文前/后各 50% 与原始余弦相似度 >= 0.5。Teacher 始终为正例；按 Teacher/Student 完整回答的余弦相似度划分；各非空组分别选最低 PPL 候选，没有负例时只总结正规则。0.5 是相似度阈值，不是正确概率。
- 严格单遍在线：当前题只能读取过去的规则；当前输出确定后才写入新规则。并行的独立流各有自己的规则库，不能称作同一条在线流。
- 规则文本是一段“适用任务类型/条件＋规则”；正负规则分别存储。比较纯文本规则库与“规则文本＋该规则代表候选实际使用图片和推理轨迹”的证据库，规则条目不存问题。图像和轨迹只在检索后供冻结 VLM 检查，不参与规则向量匹配。统一使用 Qwen3-VL-Embedding-2B 空间，比较文本查询和图文查询；正负规则分别 Top-30。相似度阈值在独立开发集拟合冻结 VLM 的规则适用判断并于评测前冻结，不能解释为正确概率。
- VLM 验证只是模型判断，不证明语义或规则适用性绝对正确。文本/图像逐部分回退按计划执行；回退后重组的图文若未重新验证，日志必须注明。
- 推理阶段不读标签；所有预测完成且审计通过后再离线评分。按 benchmark 评分要求提取答案并记录抽取失败。本地评测与官方评测未经核实一致时不能宣称官方成绩。
- 旧多模态实验是实现参考和对照，不计为新方法贡献。已查看/反复开发的数据得分只可作探索；新方法主张需要冻结协议、干净独立数据、充分样本和适当统计检验。
- 不训练或微调。Teacher、Tutor、Student、验证与规则总结默认共用冻结 Qwen2.5-VL-7B。

## 4. 模块与实现概览

MM-TTCL 代码含直接移植运行器、闭题选择、答案抽取、真实 PPL、标签隔离、在线规则事务、图片操作白名单、文本/图片/图文改写验证与逐部分回退、固定阈值划分、文本/证据规则库、检索及审计/离线评分脚本。

主要实现：
- core/multimodal/tf_ttcl_direct_runner.py、tf_ttcl_direct_selection.py
- core/multimodal/rewrite.py、image_ops.py、rule_memory.py、rule_runner.py
- 运行、数据准备、审计、评分脚本在 scripts/；单元测试在 tests/

图片改写仅允许受限工具操作：裁剪、旋转、等比例缩放、平移、水平翻转、对比度增强。Tutor 不执行任意代码。文本、图片和图文三种模式分别运行；语义检查失败后重试一次，仍失败按错误来源逐部分回退。日志记录操作及参数、图片哈希、两次验证和回退原因。输入未改变不算改写成功。

规则库模块已完成 ScienceQA 和 TextVQA 独立校准及 50 题探索评测，但有负向或混合结果，不能包装成已证实的新贡献。规则复述/单题化检查包含确定性检查和 VLM 判断，二者都无法保证完全检出。候选达到生成上限、未正常结束或上下文截断时必须停止对应流。DocVQA 多页直接输入支持完整保留页序；多页图片改写和语义验证尚未实现。

## 5. 已做实验与得分摘要

以下结果均来自反复查看/开发的数据，属于探索结果，不是论文最终结论。完整细节在对应报告中。

| 数据/模块 | 完成情况及摘要 | 限制 |
| --- | --- | --- |
| ScienceQA/TextVQA 直接移植 open prompt v3，400题/数据集 | ScienceQA 四臂 91%、92%、92%、88%；TextVQA 本地 MMF 四臂 78.75%、79.10%、77.00%、73.90%。完整方法分别是 88%、73.90%。 | TextVQA 与 EvalAI 一致性未验证；ScienceQA 两个提示版本分数逐题一致，非独立复现。见 docs/results/mm_ttcl_direct_prompt_v2_v3.md |
| Tutor 改写与语义验证，100题 | 应用户要求将原计划400题改为100题后停止。ScienceQA 完整方法：仅文本92%、仅图像94%、图文94%、直接移植91%。TextVQA：73.8%、69.9%、72.8%、直接移植69.1%。 | 六条流审计完成；有回退与截断限制；TextVQA 本地软分与 EvalAI 未核对。见 docs/results/mm_ttcl_rewrite_dev100.md |
| TextVQA 开放题划分，50题 | Top-50% 完整方法65.4%，固定 cosine>=0.5 为64.2%。 | 阈值流50题中40题无负例；本地 MMF 与 EvalAI 未核对。见 docs/results/mm_ttcl_open_partition_dev50.md |
| 规则库 ScienceQA 独立50题 | Greedy90%、直接移植完整88%；纯文本/证据规则与查询四配置78/80/82/82%；去阈值82%，去 VLM 验证84%。 | 一道空 boxed 由独立复审明确计错；50题训练子集，仅探索。见 docs/results/mm_ttcl_rule_scienceqa_dev50.md |
| 规则库 TextVQA 独立50题 | Greedy78.2%、无改写投票82.2%、无记忆候选80.2%、直接移植完整68.2%；四规则配置78.2/76.2/66.2/74.2%；去阈值76.2%，去验证72.2%。 | 本地 MMF 与 EvalAI 未核对；完整方法没有超过无记忆候选。见 docs/results/mm_ttcl_rule_textvqa_dev50.md |
| MathVista 开放题划分50题 | 完整流程 Top-half 25/50，cosine>=0.5 为28/50；Greedy 两流均29/50。 | 只覆盖整数开放题；答案抽取未解析分别9和7题；此前曾整体载入目标答案列，非未接触留出集。见 docs/results/mm_ttcl_mathvista_partition50.md |
| MathVista 选择题50题 | Greedy36/50，无改写选择38/50，无记忆候选37/50，完整直接移植40/50。 | 仅2–5选项；本地适配评分和已查看的 testmini，属于探索。见 docs/results/mm_ttcl_mathvista_mc_dev50.md |
| MathVista 选择题 Tutor 改写50题 | 20题三流 smoke 全通过；50题配对：`text (seed=1)` 37/50、`image` 42/50、`both` 38/50（对比直接移植 40/50，Greedy 均 36/50）；`text (seed=0)` 第 4 题贪心复读达 1024 上限中止未评分。 | 仅2–5选项且已接触 testmini；`text` 为 `seed=1` 非同种子重跑（`vote_no_rewrite` 为 36/50 vs `seed=0` 38/50）；回退率 34.0%／51.5%／46.0%；样本量小不显著，仅供探索。见 docs/results/mm_ttcl_mathvista_mc_rewrite_dev50.md |
| 规则库 MathVista 选择题独立50题 | 20题 smoke、50题校准冻结四阈值、7流50题评测均 0 截断通过；Greedy 38/50、原题投票 40/50、直接移植 38/50；四规则配置与去验证均为 39/50，去阈值 38/50。 | 评测期注入极稀疏（`evidence` 两流 0 注入，`text` 两流仅 2/1 条注入）；仅2–5选项且已接触 testmini，小样本不显著，仅供探索。见 docs/results/mm_ttcl_rule_mathvista_mc_dev50.md |
| 规则库改进 1（`contrastive_v2` + Top-2）ScienceQA 独立50题 | 20题 smoke、50题校准与4流评测全 0 截断通过；四规则配置由 v1 的 78/80/82/82% 提升至 82/84/82/84%（5改好/0变差），调用与 token 降 10–15%。 | 仍低于同批直接移植 88% 与 Greedy 90%；未改动无验证改写与证据库验证提示；50题训练子集探索。见 docs/results/mm_ttcl_rule_v2_scienceqa_dev50.md |
| 规则库改进 2（`method_transfer_v2` + `text_only` 解耦证据）三数据集独立50题 | ScienceQA `text_only` 84%/82% 严格优于 `bounded_image` 82%/80%（少 3.1 万–4.8 万 token）；TextVQA `evidence_text` 66.2%→72.2%（+6.0 pp）、`evidence_image_text` 74.2%→76.2%（+2.0 pp）、规则拒绝降至 1–7 条；MathVista MC 打破 0 注入（0/0→8/4）且 `evidence(text_only)` 78% 高于纯文本库 74%（+4 pp）。 | 前置无验证 `baseline` 改写掉点与高置信题覆盖仍未消除；50题探索结果。见 `docs/results/mm_ttcl_rule_v3_{scienceqa,textvqa,mathvista_mc}_dev50.md` |
| 改进 3（`ACG-MM-TTCL` 非对称置信门控 + 语义验证改写／`none`）三数据集独立50题 | ScienceQA 四流全达 88%（+4 至 +10 pp vs v1–v3，省 38% 调用与 token）；TextVQA 完整版 `acg_text_image_text` 达 **86.2%**（+18.0 pp vs 基线、+8.0 pp vs Greedy、+4.0 pp vs Vote，0 退化且 token 低于基线）；MathVista MC `acg_none_image_text` 达 **78%**（+2 pp vs 基线与 Greedy，省 51% 调用、68% 输入 token）。 | 50题探索集尚需扩量统计检验；已构建三数据集全新 `heldout100` 留出集并补充无超参 `--accept-gate monotonic` 启动扩量验证。见 `docs/results/mm_ttcl_rule_v4_acg_{scienceqa,textvqa,mathvista_mc}_dev50.md` |
| DocVQA 单页20题 | smoke与两种划分配对完成；完整流程 Top-half 1/20、cosine 2/20；Greedy 两流均0/20。 | 已查看验证集；长回答转短答案适配和官方评分一致性未经核实。见 docs/results/mm_ttcl_docvqa_partition20.md |
| DocVQA 多页20题 | 完整保留3–44页；两流审计通过，Greedy均0/20，完整方法均1/20；按 ID 过滤重评分海光复核一致。 | 两流共0截断，但答案抽取/格式适配严重限制解释；此前及初版曾读入全80答案文件（重评分仍读取字节校验哈希），非未接触留出集。见 docs/results/mm_ttcl_docvqa_multipage_partition20.md |

另有 MathVista 开放题 smoke/20题、选择题 smoke、ScienceQA/TextVQA 规则 smoke 等。完整索引在 docs/results/。运行通过 smoke 不等于准确率有效或正式结果。

## 6. 服务器、模型与运行配置

服务器状态会变化。任何运行前检查 SSH、容器、已有任务/服务、磁盘、模型/数据和空闲 HCU。用户此前允许用海光空闲的 HCU 0–7，但必须实时检查；绝不结束他人进程。

| 项目 | 海光（当前主要） | NVIDIA（历史备用） |
| --- | --- | --- |
| 登录 | ssh root@10.211.1.28 | ssh wjp-group（别名：lthpc@100.79.192.23:22） |
| 环境 | Docker 容器 cp-experiments | conda activate ttt；旧长任务使用 tmux attach -t ttt_ex |
| 项目目录 | /data/cp-experiments/tf-ttcl-hygon-20261124（容器内路径需检查） | ~/private/code/zcp/TTT/TF-TTCL |
| VLM | 项目目录下 modelscope_test，Qwen2.5-VL-7B，校验清单 weight_hash_verified.json | 历史路径需重新核对 |
| 规则向量模型 | /data/cp-experiments/mm-ttcl-assets-20261210/Qwen3-VL-Embedding-2B；官方代码及依赖在同级 assets 子目录 | 历史路径需重新核对 |
| 历史软件栈 | DTK 2604、PyTorch 2.10、vLLM 0.21、Transformers 5.5；用 HIP_VISIBLE_DEVICES 选 HCU | 运行前检查实际 CUDA 环境 |

常见配置：Qwen2.5-VL-7B、BF16、vLLM GPU memory utilization 0.75；普通流程上下文常用32768，多页 DocVQA 需要65536；完整候选任务上限1024 token，并要求正常 stop。准确参数以本次 launcher 和 manifest 为准。Embedding 是 Qwen3-VL-Embedding-2B；它完成了真实文本/图文接口和2048维单位向量数值预检，但这不代表检索语义有效。

若模型或数据缺失，用户允许从 ModelScope 下载。先核对磁盘、版本、文件校验和；大文件不要写入 Git 仓库。

服务器凭据不得写入本文件、计划、脚本、日志或 Git。此前用户曾在对话提供登录凭据；新 session 不应复制或复述。优先使用现有安全认证。若不能认证，再通过安全交互处理。若 SSH 不通，先检查 VPN/路由，避免反复试连或绕过审批。

海光常见检查（先登录并进容器）：
~~~bash
ssh root@10.211.1.28
docker exec -it cp-experiments bash
pwd
hy-smi -d 0 --showmemuse
ps -eo pid,etime,cmd | grep -E 'vllm|run_mm_direct|run_rule_memory' | grep -v grep
~~~

只可使用确认空闲的卡。多流并行时每条流须有独立规则库并明确设备映射。

## 7. 如何查看实验进度

详细命令在 docs/海光实验进度查看.md。一般：
~~~bash
ssh root@10.211.1.28
docker exec -it cp-experiments bash
EXP=/data/cp-experiments/mm-ttcl-某次任务/results
wc -l "$EXP/某流/run/predictions.jsonl" 2>/dev/null
cat "$EXP/某流/exit-code" 2>/dev/null
tail -n 20 "$EXP/launcher.log"
tail -f "$EXP/某流/worker.log"  # Ctrl+C只退出日志查看，不会停止任务
~~~

结果路径按运行单独创建。先检查每流/总 exit-code、审计文件、服务清理与显存状态，再评分。没有 exit-code 时结合进程、worker.log 和 vllm.log 判断，不要只凭预测行数认定完成或卡死。

## 8. 新 session 可直接使用的交接指令

请先阅读 MM-TTCL 工作区的 docs/MM-TTCL_新Session交接.md、docs/mm_ttcl_progress.md 最末段、docs/海光实验进度查看.md 和相关 docs/results 报告。仓库路径为 /Users/zhaochangpeng/TTT/TF-TTCL-MM-TTCL，只在 MM-TTCL 分支工作。任何服务器操作前实时检查 Hygon VPN/SSH、cp-experiments 容器、已有任务和空闲 HCU；绝不结束他人进程。DocVQA 多页 scorer 服务器复核与按 ID 重评分已完成，按第 2 节继续选择下一个逐模块计划与小规模实验。保持单遍在线、推理标签隔离、完整真实 logprob/PPL 和失败停止规则。核查逐题答案抽取与官方评分兼容性；探索数据只能报告为探索结果，不宣称新方法收益。保留原结果和全部日志，进度用中文。每次里程碑审查 diff、提交后仅推 zcp，不推 origin、不 force push。不要改动研究工作区的未提交脚本和 docx，不要在任何持久文件中写登录凭据。若目前网络不通，先处理 VPN/路由，并继续可独立的本地审查。

## 9. 文档索引

- 项目进度：docs/mm_ttcl_progress.md
- 海光查看进度：docs/海光实验进度查看.md
- DocVQA 多页最新报告：docs/results/mm_ttcl_docvqa_multipage_partition20.md
- MathVista 开放题划分：docs/results/mm_ttcl_mathvista_partition50.md
- MathVista 选择题：docs/results/mm_ttcl_mathvista_mc_dev50.md
- MathVista 选择题 Tutor 改写：docs/results/mm_ttcl_mathvista_mc_rewrite_dev50.md
- MathVista 选择题规则库：docs/results/mm_ttcl_rule_mathvista_mc_dev50.md
- 模块 4 跨数据集误差分析：docs/results/mm_ttcl_module4_error_analysis.md
- ScienceQA 规则库改进 1（`contrastive_v2`）：docs/results/mm_ttcl_rule_v2_scienceqa_dev50.md
- ScienceQA 规则库：docs/results/mm_ttcl_rule_scienceqa_dev50.md
- TextVQA 规则库：docs/results/mm_ttcl_rule_textvqa_dev50.md
- Tutor改写100题：docs/results/mm_ttcl_rewrite_dev100.md
- 提示版本对照：docs/results/mm_ttcl_direct_prompt_v2_v3.md

本说明不记录服务器密码。

