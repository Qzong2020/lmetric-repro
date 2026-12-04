# 多 Agent 路由实验：本地数据与公开数据核对

核对日期：2026-10-31（北京时间）。本次仅检查本地资料和公开来源，没有启动推理、下载安装基准或下载大体积语料。此前合成数据的 80%/110% 方案尚未执行。

## 本地已具备

- data/paper_cpu/qwen_traceA_blksz_16.jsonl：43058 条请求，约两小时，聊天类生产匿名轨迹。
- data/paper_cpu/qwen_traceB_blksz_16.jsonl：172800 条请求，约两小时，API/任务自动化类生产匿名轨迹，适合作为与 LMetric 论文相关的路由基线工作负载。
- 字段含 chat_id、parent_chat_id、timestamp、input_length、output_length、type、turn、hash_ids。没有原始语义文本或明确的多父依赖汇合图。hash 重建保留前缀关系，不恢复原始任务内容。不能把 API/Agent 来源自动称为完整多 Agent 协作轨迹。
- 本地 request-sim 支持 Bailian/hash 重建与对话父子结构；当前四卡脚本并未因此自动拥有多 Agent DAG 回放能力。
- 网络同源仓库还列出 Coder/Thinking 两种轨迹，本地当前没有这两份完整数据。

来源：https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon
本地清单：results/paper_cpu/trace_inventory.json

## 公开的多 Agent/Agent 资源

### Weka / SemiAnalysis cc-traces-weka-062126：优先考虑的真实轨迹

- 数据卡列出 393 个会话、1697 个子 Agent 组、98827 次模型请求。
- 包含主 Agent 与嵌套子 Agent 请求、时间、输入/输出长度及 KV 块哈希；AIPerf 文档描述了分支、并行与 SPAWN/JOIN 回放，包含部分从哈希前缀及时间推断的连接规则，不能把所有边都当成原生显式依赖。
- 公共回放提示由 hash_ids 确定性重建；这是生产轨迹驱动的重构工作负载，不是原始代码文本或 Agent 解题质量测试。
- 可以映射到一个本地模型，但需要核对原始多模型角色合并的影响。数据卡显示约 1.85 GB。
- 需先核对完整会话在本地 tokenizer 下的最大上下文、64-token 源块到 128-token 后端块的前缀身份、哈希的会话内命名空间、父子释放约束以及工具等待。当前 8192 上下文不能直接保证容纳；不应直接截断长上下文后冒称完整回放。

来源：
https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126
https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/replay-weka-agentic-coding-traces
https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/inference-x-agent-x-mvp-benchmark

### MAESTRO：多框架 Agent 工作流与执行观测数据

- 提供多 Agent 示例和公开执行/资源轨迹；示例包括规划执行、Magentic-One、ToT 等。
- Hugging Face traces 子集约 117k span 行，字段包括 agent_name、parent_span_id、start_time/end_time、attributes 等；这不是 117k 个完整任务。
- 已核实有角色/调用结构，但没有完成全量请求文本完整性和可回放性核验，不能承诺数据拿来即可用于 KV 路由。可作为真实流程来源，再针对选定示例收集完整请求。

来源：
https://github.com/sands-lab/maestro
https://huggingface.co/datasets/kaust-generative-ai/maestro-mas-benchmark

### MAServeBench：专门面向多 Agent Serving 的基准框架

- 论文 2026-10-29 提交；公开仓库提供 Spawn、Fork–Join、Refinement Loop、Debate，支持录制并冻结真实执行请求和依赖后回放。
- README 说明有 GPU/Ascend 路径和 OpenAI-compatible 接口，需实际核验与当前 Router/引擎组合的兼容性。
- 这是可生成/冻结工作负载的框架；仓库明确区分合成示例与真实设备测量，没有打包私有论文完整结果。不能当作现成生产数据集，也不能把 mock 示例当硬件结果。

来源：
https://github.com/ShengxuanQiu/MAServeBench
https://arxiv.org/abs/2610.40293

## 对当前实验的建议

四策略真实路由对照优先以本地 Trace B 建立论文相关基线；多 Agent 主实验优先核验 Weka 含子 Agent 的真实轨迹。若需要任务语义与真实工具执行，再选 MAESTRO 的具体工作流，或用 MAServeBench 采集固定工作负载。合成六角色场景保留为解释机制的对照，不作为唯一结果。

切换工作负载后，原 0.9667 工作流/秒分母不能直接沿用。须先针对冻结的新数据、统一模型/并发/缓存配置建立共同容量参考，再定义该数据下的 80%/110%；四策略使用相同的绝对根任务到达计划。数据选择应在查看四策略结果之前冻结，不依据哪份数据让某策略胜出而调整。
