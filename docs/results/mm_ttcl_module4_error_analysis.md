# 模块 4 跨数据集误差分析与改进设计（ScienceQA / TextVQA / MathVista 选择题）

日期：2026-12-11。基于海光已完成并审计通过的三组模块 4 独立 50 题评测结果（ScienceQA、TextVQA、MathVista 选择题）的真实预测、规则库与 VLM 验证日志进行定量与逐题诊断，未修改任何历史结果文件。

## 1. 跨数据集三臂退化总览

在进入规则注入前，三组实验呈现出完全一致的模式：**无记忆改写选择（`select_no_memory`）已低于原题投票（`vote_no_rewrite`）2–4 个百分点；而在注入规则后，多数规则配置仍低于 `vote_no_rewrite` 或 `select_no_memory`。**

| 数据集（50 题探索集） | Greedy | 原题投票（`vote_no_rewrite`） | 改写无记忆（`select_no_memory`） | 直接移植完整（`baseline`） | 仅规则＋文本／图文 | 规则与证据＋文本／图文 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScienceQA | 90.0% | 88.0% | **84.0%（-4 pp）** | 88.0% | 78.0%／80.0% | 82.0%／82.0% |
| TextVQA（本地 MMF） | 78.2% | 82.2% | **80.2%（-2 pp）** | 68.2% | 78.2%／76.2% | 66.2%／74.2% |
| MathVista 选择题 | 76.0% | 80.0% | **76.0%（-4 pp）** | 76.0% | 78.0%／78.0% | 78.0%／78.0% |

## 2. 五大共性根因（附真实日志证据）

### 根因一：模块 4 中沿用无语义验证的 `baseline` 文本改写，在规则注入前已破坏题目语义
- 模块 4 实验为隔离变量使用了 `rewrite_mode="baseline"`（未接语义验证与回退）。真实错题抽查显示，无验证 Tutor 会直接翻转比较方向或破坏题干结构：
  - **MathVista MC `sid=254`**：原题为 `"Is the number of big objects ... less than ..."`，Tutor 改写为 `"Does the count of big objects ... exceed ..."`（将“小于”改反为“超过”），导致 `vote_no_rewrite` 答对（`a`）而 `select_no_memory` 答错（`b`）。
  - **ScienceQA `sid=21058`**：原题为双空题 `"thermal energy was transferred from () to ()"`，Tutor 改写为单问 `"What body received thermal energy..."`，导致选项对应关系错位。

### 根因二：负规则总结提示存在实现缺陷——未做正负对比，导致负规则被写成“正向规则”
- 核查 [rule_runner.py](../../core/multimodal/rule_runner.py) 的 `_new_rules` 与 `RULE_SYSTEM`：
  - 原文 TF-TTCL 负规则提取同时提供正例与负例回答，要求总结“负例犯了什么错误、应避免什么”。
  - 当前模块 4 的 `_new_rules` 仅传入单条负例候选内容，并沿用 `"Summarize one general reasoning rule from the supplied candidate reasoning"` 提示，未给出正例对比、也未要求提炼“避坑条件”。
- **真实日志证据**：
  - ScienceQA `[negative idx=2]` 被写成：`适用条件：When opposite poles of two magnets face each other.；规则：The magnets will attract each other.`（把正确物理规律存进了负规则表）。
  - ScienceQA `[negative idx=4]` 被写成：`适用条件：Identifying a Southern colony...；规则：A Southern colony can be identified by darker shading...`（仍是正向指令）。
  - MathVista MC `[negative idx=2]` 被写成逻辑自相矛盾句：`the set with fewer items cannot be less than the set with more items.`
  - 注入时 `_rule_context` 仅以 `[negative negative_2]` 拼接，未按“避免此错误”语义隔离，反而干扰 7B VLM 推理。

### 根因三：证据库（`evidence`）在“验证阶段过严”与“注入阶段实体串扰”两端同时失灵
- **验证阶段过严（导致 0 注入或极少注入）**：
  - 当 `VERIFIER_SYSTEM` 同时收到当前图（Image 1）与历史证据图＋候选轨迹（Image 2）时，冻结的 Qwen2.5-VL-7B 将“规则是否适用”误解为“两张图的实体／文字／几何标签是否相同”：
    - TextVQA `sid=90`（判 `False`）：`"The current image shows a fighter jet with the number '202' on its nose, which does not match the historical evidence of the number '82'."`
    - TextVQA `sid=1485`（判 `False`）：`"The text on the billboard in Image 1 reads 'JOEL-FU', which does not match the name 'JOE & THE JUICE'."`
    - MathVista MC `sid=315`（判 `False`）：`"The historical rule provided is about calculating the area of triangle ADC, but the current question asks for the area of triangle ABC."`（仅因顶点字母由 `ADC` 变为 `ABC` 即拒判！）
  - 结果：MathVista MC 评测期证据库两流注入均为 **0/50**（`0/192` 与 `0/119`）；ScienceQA 证据库仅注入 **7 条** 与 **3 条**。
- **注入阶段多图实体串扰（导致 TextVQA `evidence_text` 从 80.2% 暴跌至 66.2%）**：
  - 当历史图片与长轨迹确实被注入时（如 TextVQA `evidence_text` 注入 34 次），7B VLM 在 `[current_image, hist_img_1..k]` 多图输入下出现明显实体／OCR 串扰或幻觉：
    - `sid=635`（`what aeroplane is that?`）：`nomem='Boeing 747'` → `full='Airbus A340-300'`；
    - `sid=157`（`what is the name of that plane?`）：`nomem='ROYAL AIR FORCE'` → `full='Aircraft: Airbus A380'`；
    - `sid=1081`（`what is the word on the backpack?`）：`nomem='I Hate'` → `full='Dakine'`。

### 根因四：规则库伪标签噪声、过具体／过空泛规则与注入数量无上限
- **伪标签噪声**：MathVista MC 统计显示，写入的正规则中有 **23.3%–24.0%**（`7/30` 与 `12/50`）来自实际答错的题；且在候选分歧较大的样本（如 2-2 平票）仍无条件写规则。
- **规则抽象层级两极分化**：
  - 过具体：如 `Calculating the area of triangle ADC`（硬编码单题顶点名 `ADC`）、`The highlighted area is located in the bottom right of the map`（硬编码单题方位）；
  - 过空泛：如 TextVQA 的 `适用条件：a billboard is shown；规则：the billboard displays a message`，以及 ScienceQA 的多条泛泛地图规则。
- **单题注入无上限**：ScienceQA `text_image_text` 在 `sid=7889` 和 `sid=19907` 分别向单题一次注入 **5 条** 和 **6 条** 相似泛泛规则（其中含硬编码方位与畸形负规则），直接将 `nomem` 原本答对的题翻错（`sid=1467`、`sid=19907`）。

### 根因五：规则存储过滤（`CONTENT_SYSTEM`）误拒偏高
- 规则拒绝率在三数据集达 20%–40%（MathVista MC 拒绝 28–30 条／约 40%，TextVQA 拒绝 25–37 条），其中绝大多数（`26–33` 条）来自 `CONTENT_SYSTEM` 判 `contains_question=true`。在几何与 OCR 题中，模型容易把正常提及几何对象或视觉特征的规则或候选轨迹误判为“复述原题”。

## 3. 建议的逐模块改进方向（严格遵循单模块改动→检查→对照）

为面向顶会主会标准并避免多因素混杂，建议按收益确定性与最小改动原则分步推进：

1. **改进 1（最优先、根治明显实现缺陷）：修复负规则对比总结 + 抽象去实体化 + 单题 Top-M 注入上限**
   - 负规则总结同时提供正例与负例回答，明确要求输出“适用条件＋需要避免的错误推理模式”，并在 `_rule_context` 中以明确的 `[AVOID THIS MISTAKE]` 区块呈现；
   - 正／负规则总结要求去除单题顶点字母（如 `ADC`）、具体数值与单题方位词，强制提炼可迁移的通用方法；
   - 限制每题最多注入 `Top-M`（如 `M=2`，每类至多 1 条）高分规则，防止 5–6 条冗余规则淹没 7B VLM；
   - 仅在候选一致性达到明确多数（如闭题 `>= 3/5` 一致或开放题正组置信度明确）时写入规则，降低 23%+ 伪标签污染。
2. **改进 2（针对证据库核心假设）：解耦证据库的“方法适用性验证”与“多图注入格式”**
   - 修改 `VERIFIER_SYSTEM` 提示，明确区分“方法／推理模式可迁移”与“两图实体／数字／字母相同”，禁止因具体 OCR 词或顶点字母不同而拒判；
   - 对证据库注入：验证阶段可看历史图＋轨迹判断规则可靠性，但推理注入阶段先比较（a）仅注入验证通过的精炼规则文本（不把历史图混入当前 VLM 多图注意力，消除 TextVQA `-14 pp` 实体串扰）vs（b）结构化标注 `<HISTORICAL_EXAMPLE_DO_NOT_COPY_ENTITIES>` 并限制至多 1 张历史图。
3. **改进 3（消除改写前置退化）：在模块 4 中接入模块 2 的语义验证改写（或先对比原题投票 + 规则记忆）**
   - 用已验证的 `rewrite_mode=text`／`image`（带语义检验与回退）替代无验证 `baseline` 改写，避免像 `less than -> exceed` 这类改写错误在规则生效前就先丢 2–4 pp。
