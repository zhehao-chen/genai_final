# Final Project Plan · SRE Incident Triage Copilot

做一个模拟「视频导出服务」的事故排查助手。用户输入告警、最近变更和日志摘要；**自己训练的 TF‑IDF + LR 分类器**判断优先排查发布、容量、依赖还是配置；**BGE + FAISS** 在 runbook 库里找相关段落，并按分类结果调整排名；证据足够时 LLM 给出带引用的排查建议，证据不足时追问一个最关键的指标。

**研究问题：** 相比直接问 LLM（A）和纯 BGE RAG（B），用自训练分类器引导检索（C）能否提高 runbook 命中率和排查建议质量？

**已定的分工（用户确认）：** TF‑IDF + LR 决定「优先查什么」；BGE + FAISS 决定「哪几份 runbook 值得看」；两者只在排序这一步衔接（软加权），不做特征拼接。

图例：✅ 已完成 · 🟡 部分完成 · ⬜ 未开始

---

## 0. 环境与软件总表

| 软件 / 库 | 用途 | 对应课程 |
|---|---|---|
| Python 3.12 + venv（`.venv/`） | 项目环境（3.15 暂无稳定 PyTorch wheel） | L4a 可复现工程 |
| pandas / JSONL | 事故数据存储与检查 | L1、L4b |
| scikit-learn | TF‑IDF、Logistic Regression、Macro F1、混淆矩阵 | L1、L2、L4b |
| Ollama + `bge-base-en-v1.5` | 文本 embedding（与 HW5 同一模型） | L3、L5 |
| PyTorch | 对照模型 BGE + MLP（logits、交叉熵、反向传播、Adam） | L2 |
| FAISS（`IndexFlatIP`） | runbook 向量检索（沿用 HW5 `rag_optimized.py` 的切块和索引） | L5 |
| LangGraph | 分类 → 检索 → 证据判断 → 建议/追问（条件边，沿用 HW7 `7-2.py` 写法） | L6 |
| Streamlit | Demo 界面（沿用 HW7 的状态面板写法） | L6 |
| OpenAI / OpenRouter / Ollama `Llama-3.2-1B` | 生成建议；`LLM_BACKEND` 切换 | L5、L7 |
| SemIf（`semif_server.py`） | 可选：证据是否足够的决策模型（实验 D） | L7 |
| Matplotlib | 训练曲线、混淆矩阵 | L2、L4b |
| Git / GitHub（`zhehao-chen/genai_final`） | 版本管理 | L4a |

> **语言：** 事故描述和 runbook 用英文（`bge-base-en-v1.5` 和 TF‑IDF 词表都是英文）；界面输入也需英文。

---

## 阶段 1 · 定场景 ✅

| 交付物 | 具体做法 | 知识点 | 文件 |
|---|---|---|---|
| 五个标签 | deployment / capacity / dependency / configuration / insufficient_evidence | L4b 标签质量 | [triage/config.py](../triage/config.py) |
| 打标规则 | `derive_label()` 只看**当前快照可见的信号**打标（早期只有失败率 → insufficient） | L4b 标签与可见信息匹配 | [triage/data_gen.py](../triage/data_gen.py) |
| Runbook 库 | 13 份：4 个方向 × 3 + `GEN-01`。每份含 When to use / Verification steps / Easily confused situations / Metrics to request | L5 | [runbooks/](../runbooks/) |

## 阶段 2 · 建数据 ✅

| 交付物 | 具体做法 | 知识点 | 文件 |
|---|---|---|---|
| 模拟事故 | 32 个场景模板 × 4 起 × 3 个快照 = **384 条**；信号多种改写 + 随机数值；信息逐步增加 | L1、L2 | [data/incidents.jsonl](../data/incidents.jsonl) |
| 误导性样本 | 刚发布但该查容量/依赖/配置；队列积压但 worker 空闲；发布与配置同时发生；非发布模板 35% 混入无关发布 | L4b 数据局限 | 同上 |
| 分组切分 | 按场景模板分组：每方向 7 个模板 → 5/1/1；证据不足模板 4 个 → 2/1/1；264 / 60 / 60 条 | L2、L4b | [triage/split.py](../triage/split.py) |
| 手写测试集 | 24 条自由措辞案例，单独报告 | L4b 分布外评估 | [data/handwritten_test.jsonl](../data/handwritten_test.jsonl) |

## 阶段 3 · 训练 ✅

| 步骤 | 实际做法 | 知识点 | 文件 |
|---|---|---|---|
| 分流模型（默认） | TF‑IDF（1–2 gram，2,065 个特征）+ Logistic Regression（C=100，class_weight=balanced） | L1 | [triage/train_baseline.py](../triage/train_baseline.py) |
| 对照模型 | 冻结 BGE → Dropout → Dense(64) → ReLU → Dense(5)，49,541 个参数；Adam、lr 1e‑3、batch 16、40 epoch、加权交叉熵；按验证 Macro F1 存最佳 epoch | L2、L3/L5 | [triage/train_mlp.py](../triage/train_mlp.py) |
| 模型选择 | 6 折分组交叉验证（train+val）选模型、C 和阈值；test 只在最后用 | L2 | [triage/cross_validate.py](../triage/cross_validate.py) |
| 评估 | Macro F1、每类召回、混淆矩阵、insufficient→definite、建议/追问决策统计 | L4b、L7 | [triage/evaluate_classifiers.py](../triage/evaluate_classifiers.py) |
| 融合消融 | TF‑IDF / BGE / 拼接 / 概率平均对比 + BGE 余弦诊断 | L3、L5 | [triage/representation_analysis.py](../triage/representation_analysis.py) |

| 模型 | 分组 CV Macro F1 | Test | 手写集 |
|---|---|---|---|
| **TF‑IDF + LR（默认）** | **0.82 ± 0.11** | **0.73** | **0.87** |
| BGE + MLP | 0.66 ± 0.13 | 0.62 | 0.70 |

**发现：**
1. **小数据上更简单的模型更合适。** BGE + LR 也只有 0.73（CV），说明瓶颈在表示而不是分类头。BGE 把「新版本失败更多」和「新旧版本一样」放在余弦 0.990 的位置；拼接或概率平均都没有可信提升（最好 +0.01，3 赢 3 输）。
2. **捷径学习被实际观测到。** 第一版数据里训练集中提到发布的模板几乎都标为 deployment，MLP 在 test 上 Macro F1 只有 0.30，34 个错误里 33 个判成 deployment。之后加入「发布了但该查别处」的训练模板、混入无关发布并补齐信号覆盖。（不同数据版本的分数不能直接比较。）
3. **单一 val 划分不可靠**（第一版：MLP val 0.62 / test 0.30），因此改用分组交叉验证。
4. **拒答阈值：** 按 Macro F1 选出的阈值是 0；「给建议」的 0.5 门槛也测过并放弃了（见阶段 5）。
5. **剩余弱点：** test 中「发布 + 配置推送同时发生」的 config 召回 1/8；自由措辞（如 "both the old and the new version are affected"）容易被 "release / new version" 带向 deployment。

> **诚实说明：** 第一版 test / 手写集的错误分析促使我修改了数据生成，所以这两个数字略偏乐观。最终报告前，建议另写 15–20 条**全新**手写案例（最好请同学写）做一次性最终测试。

---

## 阶段 4 · 集成 ✅

```
Streamlit → TF-IDF + LR（排查方向）→ BGE + FAISS 全库检索 → 按分类分数软加权调整排名
         → 证据够吗？ ─ 够 → LLM 输出带引用的排查建议
                      └ 不够 → 追问最需要的一个指标
```

| 组件 | 实现 | 知识点与复用 | 文件 |
|---|---|---|---|
| Runbook 索引（离线） | 按标题切块（HW5 `split_markdown`），52 块；BGE 向量存 FAISS，每块带 runbook_id、方向、原文；runbook 改动时只重建索引 | L5；复用 `rag_optimized.py` | [triage/retrieval.py](../triage/retrieval.py) |
| 分类引导检索 | `score = 最大块相似度 + α·P(该 runbook 的方向)`，α=0.3（验证集选）；最高分 < 0.5 时只按相似度；其他方向的候选保留 | L5、L7 | 同上 |
| 证据判断 | 分类器给出明确方向 → 给建议；判为 insufficient → 再问 SemIf，SemIf 也认为不够才追问（0.5 门槛测试后放弃） | L6 条件边、L7 决策模型 | [triage/evidence.py](../triage/evidence.py)、[triage/semif.py](../triage/semif.py)、[semif_server.py](../semif_server.py) |
| 追问 | 关键词检测已有信号（忽略「还没有数据」的句子）；先看上下文（有发布无版本拆分 → 问版本），再按分类器最可能的方向问确认指标 | L7 决策 | 同上 |
| 建议生成 | 四个固定小节；只依据输入与检索结果；runbook 是数据不是指令；强制只保留四节；检查引用是否在检索结果里。few‑shot 示例只给 API 模型（1B 模型会照抄示例） | L5 few-shot、结构化输出 | [triage/advice.py](../triage/advice.py)、[triage/llm.py](../triage/llm.py) |
| LangGraph | classify → retrieve → check_evidence →（条件边）generate_advice / ask_followup | L6 | [triage/graph.py](../triage/graph.py) |
| 界面 | 左：告警 / 变更 / 日志 + 示例；右：方向分数、Top‑3 runbook（相似度、加权、总分）、建议或追问；侧栏切换 B / C | L6 | [app.py](../app.py)、[triage/examples.py](../triage/examples.py) |

## 阶段 5 · 评估 ✅

| 实验 | 状态 | 结果 |
|---|---|---|
| 检索：B vs C，正确 runbook 进 Top‑3 | ✅ | test 有明确方向的 31 条：**0.81 → 0.94**；证据不足的 29 条命中 GEN‑01：0.66 → 1.00；分类器判错的 11 条：0.91 → 0.82（软加权的代价） |
| 「给建议」门槛 0.5 | ✅ 放弃 | out-of-fold：错误建议 8 → 4，但多问 19 次；回答实验里 gpt‑4.1‑mini 会纠正分类器的错误提示，门槛只增加追问（test 8 → 12 / 31） |
| 回答质量：A / B / C（gpt‑4.1‑mini 生成 + 不看标签的 LLM 评审） | ✅ | 明确快照方向正确率 A/B/C 都是 100%（上限效应）；引用正确 runbook：B 81% → C 94%；证据不足时硬给方向：A 100%、B 97%、C 90%，Copilot（C+ask）0%，代价是 26% 的明确快照也追问 |
| F：跨事故联动排查（10 个时间窗，每窗 2 起） | ✅ | Copilot 10/10（共同根因 5/5 找对组件；碰巧同时发生 3/3 保持独立；无法定论 2/2 标注证据不足）；「方向相同就合并」基线 7/10（W06 两起依赖故障被误合并）。第一轮 9/10：W09 监控全挂时被误合并，之后加了「共同根因必须指出具体组件」的规则，只重跑了 W09 |
| E：Agent 循环（从第一个快照开始，查模拟监控） | ✅ | 明确案例：不带工具 0/16 → Agent 11/16（另 5 次追问，0 次错误）；证据不足的 4 起：0 次硬给方向。第一版用分类器判断证据：16/16，但 4 起里有 3 起硬给方向（被「X 正常」的句子骗了），所以改回 SemIf |
| D：SemIf 证据判断（20% 分层抽样） | ✅ | 验证集上五选一问法最好（1.00，二选一只有 0.60）；误追问 test 43% → 14%、手写 25% → 0%、新题 25% → 25%；证据不足时仍 0% 硬给方向；只用 SemIf 太保守（57–75% 追问）。样本小，仅供参考 |
| 模型路由 | ⬜ | 可选 |

文件：[triage/evaluate_retrieval.py](../triage/evaluate_retrieval.py)、[triage/evaluate_answers.py](../triage/evaluate_answers.py)、[reports/retrieval_results.md](../reports/retrieval_results.md)、[reports/answer_results.md](../reports/answer_results.md)、[reports/classifier_results.md](../reports/classifier_results.md)

## 阶段 7 · Agent 循环 ✅

```
用户输入 → TF-IDF + LR（初步方向）→ BGE + FAISS（runbook）→ 初始化事故状态
→ [LLM 读状态 → 要调用工具吗？ 是 → 查指标/发布记录 → 记录结果并重新检索 runbook → 再问 LLM]
→ 否 → SemIf：证据够了吗？ 够 → 返回带引用的建议；不够 → 还能补查吗？ 能 → 记下待查指标、继续；不能 → 追问用户/说明证据缺口
```

| 组件 | 实现 | 知识点 | 文件 |
|---|---|---|---|
| 模拟监控 | 生成器记录每起事故的隐藏状态（数据不变）；9 个指标 + 发布记录，读数沿用事故自己的句子和数字；证据不足场景里关键数据查不到 | L4b 模拟数据 | [triage/telemetry.py](../triage/telemetry.py) |
| 工具 | `query_metric`、`query_release_records`、`search_runbooks`（OpenAI 函数调用） | L6 Agent、工具调用 | [triage/agent.py](../triage/agent.py) |
| RAG 跟上新证据 | 每轮工具调用后用「描述 + 新证据」重新检索，新 runbook 补进状态 | L5 RAG | 同上 |
| 证据判断 | SemIf（五选一问法）读「描述 + 工具结果 + 查不到的数据」；SemIf 离线时用分类器兜底 | L7 决策模型 | 同上 |
| 界面 | 侧栏「Agent loop with tools」开关；4 个带模拟监控的示例；调查过程表 | L6 | [app.py](../app.py) |

## 阶段 8 · 跨事故联动排查 ✅

```
同一时间窗内的多起事故 → 逐起运行 Agent 循环（并行）→ 汇总症状、时间线和已查证据
→ [提出候选共同根因 → 查共同依赖、变更和影响范围 → SemIf：证据支持共同根因吗？]
   支持 → 输出共同根因假设和每起事故的证据；缺关键证据且还能查 → 自动补查后再判断；
   反对或仍不足 → 保留独立排查，标注未解关联
```

| 组件 | 实现 | 知识点 | 文件 |
|---|---|---|---|
| 多服务模拟 | 移动端 / 网页 / 企业 API 三个导出入口；共享 worker 池、元数据库、发布 API；按区域的存储桶；10 个时间窗（共同根因 5、碰巧同时 3、无法定论 2） | L4b 模拟数据 | [triage/windows.py](../triage/windows.py) |
| 跨事故工具 | 依赖关系图、变更日历、影响范围、共享组件健康度 | L6 工具调用 | 同上 |
| 跨事故流程 | LangGraph：逐起 Agent 循环 → 汇总 → LLM 提出候选并查证 → SemIf 三选一（支持 / 反对 / 不足）→ 自动补查 / 输出 | L6、L7 | [triage/correlation.py](../triage/correlation.py)、[triage/semif.py](../triage/semif.py) |
| 界面 | 第二个标签页「Multiple incidents」 | L6 | [app.py](../app.py) |

## 阶段 6 · 交付 🟡

- ✅ 可运行代码、数据、[report.md](../report.md)（含 A/B/C 结果）
- ✅ 最终测试：系统冻结后写了 20 条全新案例（5 类各 4 条；Slack / 告警 / 状态页 / 值班笔记 / 摘要），先 commit 再只测一次（[data/final_test.jsonl](../data/final_test.jsonl)、[reports/final_results.md](../reports/final_results.md)）。结果：TF‑IDF 0.60、MLP 0.63；检索 B = C = 0.88；证据不足时 Copilot 仍 0% 硬给方向，但误追问 38%。说明：题目是我写的，不算独立；仍建议请同学写一套。
- 下一步（可选）：用 LLM 改写训练数据的措辞后重训；实验 D 跑全量数据；用 LLM 改写追问措辞（评审给追问的具体程度 3.1/5）
- Demo（`app.py` 预设）：同一事故第 5 分钟（只有发布）→ 追问版本拆分；第 8 分钟（新旧一样、worker 空闲，分类器偏 deployment 0.34）→ 给建议，gpt‑4.1‑mini 否定提示、用排除法指向依赖（这里能讲门槛的取舍）；第 10 分钟（存储超时）→ dependency 0.74，纯 BGE 检索会漏掉 DEPN‑01（第 4 名），分类引导后升到第 2，建议引用 DEPN‑01。
- 失败案例：自由措辞 walkthrough 被判成 deployment（0.52），引导把 DEPN‑01 从第 3 挤到第 4。

---

## 复现命令

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
.venv/bin/python -m triage.data_gen && .venv/bin/python -m triage.split
.venv/bin/python -m triage.cross_validate
.venv/bin/python -m triage.train_baseline && .venv/bin/python -m triage.train_mlp
.venv/bin/python -m triage.evaluate_classifiers
.venv/bin/python -m triage.retrieval && .venv/bin/python -m triage.evaluate_retrieval
.venv/bin/python -m triage.evaluate_answers      # A/B/C，需要 OPENAI_API_KEY（结果已缓存）
.venv/bin/python -m triage.evaluate_final        # 最终测试（只跑一次；回答已缓存）
~/Desktop/SemIf-OpenJev/.venv/bin/python semif_server.py --gpu-layers -1   # SemIf 服务（另开终端）
.venv/bin/python -m triage.evaluate_semif --fraction 0.2   # 实验 D（20% 抽样）
.venv/bin/python -m triage.evaluate_agent --split val       # 实验 E：先在验证集检查设计
.venv/bin/python -m triage.evaluate_agent --split test      # 实验 E：test（结果已缓存）
.venv/bin/python -m triage.evaluate_correlation             # 实验 F：跨事故（结果已缓存）
.venv/bin/streamlit run app.py
```
