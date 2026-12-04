# Agent 请求的在线可调度规律审计

- **最直接的在线信号是当前前缀和逐卡驻留。** Weka 同模型推断同链的当前输入覆盖中位 99.3%，Qwen A 的实测父子对为 73.0%。Weka 7B 切卡汇合中 49/49 个原卡连续前缀在发送前已降至零，切卡差额中位为 0 token。长逻辑前缀需要驻留证据。 [data/weka/traces.jsonl](data/weka/traces.jsonl) · [data/paper_cpu/qwen_traceA_blksz_16.jsonl](data/paper_cpu/qwen_traceA_blksz_16.jsonl) · [results/research_brief_20261125/01_join_events.csv](results/research_brief_20261125/01_join_events.csv)
- **短输出规则适合做高精确率的软信号，覆盖有限。** Weka 留出会话上，≤64 token 的精确率/召回率为 60.4%/14.6%，全判短的精确率为 4.2%。六节点角色长度由预算固定。 [data/weka/traces.jsonl](data/weka/traces.jsonl) · [results/multi_agent_queue_20261029T092040Z/method.json](results/multi_agent_queue_20261029T092040Z/method.json)
- **等待明显分层，TTL 预测增益较小。** Weka 原始同链残余和显式分支汇合等待的中位数分别为 3.73 s 和 230.34 s。10 s 内长前缀重访的留出精确率/召回率为 72.2%/97.2%，全判快的精确率为 68.5%。 [data/weka/traces.jsonl](data/weka/traces.jsonl)
- **按工作流看突发。** Weka 原始会话内归一化到达间隔 CV 为 13.50，Qwen A 为 1.06，CPU no_share 指数到达对照为 0.99。 Weka 显式扇出中 11/321 组在 100 ms 内启动。 [data/weka/traces.jsonl](data/weka/traces.jsonl) · [data/paper_cpu/qwen_traceA_blksz_16.jsonl](data/paper_cpu/qwen_traceA_blksz_16.jsonl) · [results/cpu/full/traces](results/cpu/full/traces)

## 数据盘点

| 本地数据 | 覆盖与用途 | 出处 |
| --- | --- | --- |
| Weka 原始 Agent | 393 个会话，98,827 个模型调用，175 个会话有显式子 Agent，1,697 个顶层子 Agent 标记。有模型、时间、长度、匿名块哈希和部分分支标记。 | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| Weka 7B 和 14B DAG 回放 | 冻结源会话索引 13（从 0 起），119 个不同请求位置 × 8 实例。纳入 8 组 7B 和 5 组完成的 14B。早期 Weka/Trace B 目录、抽样复查和时间序列均为同源，另有中断采集。 | [results/weka_sampled_20261109/weka_validation.json](results/weka_sampled_20261109/weka_validation.json) · [results/qwen25_14b_weka_swe_20261123/comparison_4rps.md](results/qwen25_14b_weka_swe_20261123/comparison_4rps.md) · [results/weka_trace_b_compare_20261030T170218Z/weka_validation.json](results/weka_trace_b_compare_20261030T170218Z/weka_validation.json) · [results/qwen25_14b_cpu_20261123/interrupted_capture/summary.json](results/qwen25_14b_cpu_20261123/interrupted_capture/summary.json) |
| 六节点合成 DAG | 11 组、4,224 实测请求。每组复用 64 个根任务。扩展的 80%/110% 方案只冻结了输入。 | [results/multi_agent_queue_20261029T092040Z/groups.csv](results/multi_agent_queue_20261029T092040Z/groups.csv) · [results/multi_agent_queue_20261029T092040Z/root_tasks.json](results/multi_agent_queue_20261029T092040Z/root_tasks.json) · [results/multi_agent_80_110_plan_20261030T164728Z/plan_zh.md](results/multi_agent_80_110_plan_20261030T164728Z/plan_zh.md) |
| Qwen 生产匿名轨迹 | Qwen A（交互） 43,058、Qwen B（API） 172,800、Qwen Coder 43,011、Qwen Thinking 10,812。A 是普通交互的近似对照，B 提供无记录父边的 API 到达对照。Coder、Thinking 是额外的应用类型切面，Agent 身份及多父 DAG 缺失。 | [data/paper_cpu/qwen_traceA_blksz_16.jsonl](data/paper_cpu/qwen_traceA_blksz_16.jsonl) · [data/paper_cpu/qwen_traceB_blksz_16.jsonl](data/paper_cpu/qwen_traceB_blksz_16.jsonl) · [results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl) · [results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl) |
| Mooncake ToolAgent | 23,608 条工具型工作负载入口记录，有时间、输入/输出长度和 512-token 块哈希。会话、父边、工具事件、完成时钟和语义文本缺失。 | [results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl](results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl) · [results/full_performance_20261028T140241Z/kimi_inventory.json](results/full_performance_20261028T140241Z/kimi_inventory.json) |
| CPU 普通、共享和热点对照 | 36 份冻结输入，10,800 条。no_share、shared、mixed 用独立指数间隔，hotspot_burst 分段调速。 | [results/cpu/full/traces](results/cpu/full/traces) · [scripts/cpu_benchmark.py](scripts/cpu_benchmark.py) |
| Go M0 合成工作负载 | 按内容去重 99 份。包括短长混合、缓存命中/未命中、工具暂停后集中恢复。另有 160 条确定性负载的硬件观测及压力扫参。 | [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results) · [go/slo-aware-agent-serving/results/m0-concurrent-serving-20260817/summary.json](go/slo-aware-agent-serving/results/m0-concurrent-serving-20260817/summary.json) · [go/slo-aware-agent-serving/docs/M0_TRACE_GENERATOR.md](go/slo-aware-agent-serving/docs/M0_TRACE_GENERATOR.md) |
| 双卡普通诊断流 | 3 种前缀配方，共 24 个输入位置。7B 审计 200 条（含预热），固定输出 8 token。相同到达计划也用于 0.6B 核验。 | [results/dual_npu_20261025_hyjc_9nd/benchmark_baseline_attempt1/trace_definition.json](results/dual_npu_20261025_hyjc_9nd/benchmark_baseline_attempt1/trace_definition.json) · [results/dual_npu_20261025_hyjc_9nd/benchmark_request_audit.json](results/dual_npu_20261025_hyjc_9nd/benchmark_request_audit.json) · [docs/dual_npu_preliminary_benchmark.md](docs/dual_npu_preliminary_benchmark.md) |
| SWE-bench Verified | 任务 Parquet、本地 mock 轨迹和验证准备可用。记录显示完成真实评测 0 项。 | [data/swebench_cpu/verified-test.parquet](data/swebench_cpu/verified-test.parquet) · [results/swebench_cpu_20261122/completion.json](results/swebench_cpu_20261122/completion.json) · [results/qwen25_14b_cpu_20261123/evaluation/summary.json](results/qwen25_14b_cpu_20261123/evaluation/summary.json) |

Trace A/B 的 CPU、四卡和截断回放沿用原始语料。另有固定长上下文、单请求缓存、路由器热点等诊断，不计入独立 Agent 轨迹。[results/full_performance_20261028T140241Z/intended_config.json](results/full_performance_20261028T140241Z/intended_config.json) · [results/ptoken_audit_20261027/REPORT.md](results/ptoken_audit_20261027/REPORT.md) · [results/lmetric_hotspot_20261121/changing_workload_audit.json](results/lmetric_hotspot_20261121/changing_workload_audit.json) 本地资料列出了 MAESTRO、MAServeBench 等候选，本次只发现其说明。[docs/public_agent_workload_options_20261031.md](docs/public_agent_workload_options_20261031.md)

## 1. 输出长度与在线预测

区间占比依次为 0、1–16、17–64、65–256、257–1,024、>1,024 token。 六节点、M0 短长混合和 CPU mixed 的离散峰由负载配方产生。 生产轨迹同时列出区间和精确长度尖峰，峰数未经显著性检验。

| 语料 | N | P10/50/90/99 | ≤16 | ≤64 | 区间占比 | 前三精确长度及占比 | 出处 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Weka 原始 | 98,827 | 107/444/2,659/9,311 | 1.3% | 3.4% | 0.0%/1.3%/2.1%/29.5%/40.4%/26.8% | 75 (0.6%)、73 (0.6%)、104 (0.3%) | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| Qwen A（交互） | 43,058 | 81/376/808/1,641 | 1.2% | 7.5% | 0.0%/1.2%/6.3%/23.8%/63.6%/5.1% | 50 (0.3%)、51 (0.2%)、370 (0.2%) | [data/paper_cpu/qwen_traceA_blksz_16.jsonl](data/paper_cpu/qwen_traceA_blksz_16.jsonl) |
| Qwen B（API） | 172,800 | 3/39/180/1,006 | 30.5% | 60.3% | 0.0%/30.5%/29.8%/32.9%/5.8%/1.0% | 1 (5.9%)、5 (5.1%)、8 (4.3%) | [data/paper_cpu/qwen_traceB_blksz_16.jsonl](data/paper_cpu/qwen_traceB_blksz_16.jsonl) |
| Qwen Coder | 43,011 | 53/469/1,789/5,842 | 2.8% | 13.2% | 0.0%/2.8%/10.4%/21.5%/41.3%/24.0% | 1 (0.8%)、5 (0.5%)、33 (0.3%) | [results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl) |
| Qwen Thinking | 10,812 | 433/1,666/9,157/34,687 | 1.8% | 2.4% | 0.0%/1.8%/0.6%/3.6%/20.4%/73.6% | 5 (1.4%)、4 (0.4%)、1480 (0.1%) | [results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl) |
| Mooncake ToolAgent | 23,608 | 3/30/507/898 | 27.3% | 57.5% | 0.0%/27.3%/30.2%/9.4%/32.5%/0.6% | 3 (23.8%)、18 (2.3%)、20 (2.2%) | [results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl](results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl) |
| 六节点 DAG（固定预算） | 384 | 64/112/128/128 | 0.0% | 33.3% | 0.0%/0.0%/33.3%/66.7%/0.0%/0.0% | 128 (50.0%)、64 (33.3%)、96 (16.7%) | [results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl](results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl) |
| Weka 回放单源去重 | 119 | 113/204/413/3,791 | 0.8% | 0.8% | 0.0%/0.8%/0.0%/73.9%/21.8%/3.4% | 204 (2.5%)、197 (2.5%)、141 (2.5%) | [results/weka_sampled_20261109/weka_validation.json](results/weka_sampled_20261109/weka_validation.json) |
| CPU hotspot_burst | 2,700 | 32/32/32/32 | 0.0% | 100.0% | 0.0%/0.0%/100.0%/0.0%/0.0%/0.0% | 32 (100.0%) | [results/cpu/full/traces](results/cpu/full/traces) |
| CPU mixed | 2,700 | 16/32/64/64 | 34.6% | 100.0% | 0.0%/34.6%/65.4%/0.0%/0.0%/0.0% | 16 (34.6%)、64 (33.8%)、32 (31.7%) | [results/cpu/full/traces](results/cpu/full/traces) |
| CPU no_share | 2,700 | 32/32/32/32 | 0.0% | 100.0% | 0.0%/0.0%/100.0%/0.0%/0.0%/0.0% | 32 (100.0%) | [results/cpu/full/traces](results/cpu/full/traces) |
| CPU shared | 2,700 | 32/32/32/32 | 0.0% | 100.0% | 0.0%/0.0%/100.0%/0.0%/0.0%/0.0% | 32 (100.0%) | [results/cpu/full/traces](results/cpu/full/traces) |
| M0 cache-hit-miss | 744 | 128/128/128/128 | 0.0% | 0.0% | 0.0%/0.0%/0.0%/100.0%/0.0%/0.0% | 128 (100.0%) | [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results) |
| M0 short-long-balanced | 744 | 64/288/512/512 | 0.0% | 50.0% | 0.0%/0.0%/50.0%/0.0%/50.0%/0.0% | 512 (50.0%)、64 (50.0%) | [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results) |
| M0 tool-pause-resume-burst | 744 | 128/128/128/128 | 0.0% | 0.0% | 0.0%/0.0%/0.0%/100.0%/0.0%/0.0% | 128 (100.0%) | [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results) |

关联表给 Spearman ρ（可用对数）。输出、当前请求耗时、实际引擎命中和事后拓扑均排除在模型输入之外。 Qwen 完成时钟缺失，历史输出从特征中剔除。Weka 的历史输出严格先于当前到达完成。 Weka、Qwen 和 ToolAgent 的模板原文缺失。 六节点显式角色在请求模板/编排元数据中已知，Weka 的显式作用域需由编排侧透传给路由器。

| 语料 | ρ（N） | 出处 |
| --- | --- | --- |
| Weka 原始 | 输入长度 0.20 (98,827)、轮次 0.09 (98,827)、前缀未覆盖 0.30 (96,737)、净输入增量 0.22 (96,737)、上一已完成输出 0.31 (96,066)、显式子 Agent -0.22 (98,827) | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| Qwen A（交互） | 输入长度 0.36 (43,058)、轮次 0.22 (43,058)、前缀未覆盖 0.73 (19,957)、净输入增量 0.73 (19,957) | [data/paper_cpu/qwen_traceA_blksz_16.jsonl](data/paper_cpu/qwen_traceA_blksz_16.jsonl) |
| Qwen B（API） | 输入长度 0.50 (172,800)、轮次 — (172,800) | [data/paper_cpu/qwen_traceB_blksz_16.jsonl](data/paper_cpu/qwen_traceB_blksz_16.jsonl) |
| Qwen Coder | 输入长度 -0.17 (43,011)、轮次 0.12 (43,011)、前缀未覆盖 0.62 (16,605)、净输入增量 0.62 (16,605) | [results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl) |
| Qwen Thinking | 输入长度 -0.43 (10,812)、轮次 -0.30 (10,812)、前缀未覆盖 0.33 (1,200)、净输入增量 0.33 (1,200) | [results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl) |
| Mooncake ToolAgent | 输入长度 0.06 (23,608) | [results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl](results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl) |
| 六节点 DAG（固定预算） | 输入长度 -0.18 (384)、DAG 深度 -0.20 (384)、汇合节点 -0.56 (384)、前缀未覆盖 -0.89 (320)、净输入增量 -0.89 (320)、上一已完成输出 — (320) | [results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl](results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl) |

单层阈值规则在训练集最大化 F1，缺失值单独分支。 Weka 按源会话分组（282/111 个训练/测试会话），冻结的回放源会话始终留出。Qwen 按会话根分组，B 每行独立。ToolAgent 按时间切分，时间戳相同的记录在同侧。 六节点按 Workflow 启动顺序留出末 19 个。CPU mixed 留出种子 43。 全判短基线的精确率等于测试正例比例，召回率在有正例时为 100%。 单一训练标签、零分母和缺失字段以 — 表示。

| 语料 | 短阈值 | 训练/测试请求 | 测试正例 | 所选规则 | 精确率/召回率 | 真阳/判阳 | 仅输入长度 P/R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Weka 原始 | 16 | 78,807/20,020 | 1.6% | 轮次>1,556.88 | — / 0.0% | 0/0 | 7.4% / 4.8% |
| Weka 原始 | 64 | 78,807/20,020 | 4.2% | 输入长度≤2,368 | 60.4% / 14.6% | 122/202 | 60.4% / 14.6% |
| Qwen A（交互） | 16 | 30,302/12,756 | 1.4% | 净输入增量≤41 | 45.2% / 10.9% | 19/42 | 2.9% / 42.9% |
| Qwen A（交互） | 64 | 30,302/12,756 | 7.8% | 请求类型=image>0 | 44.6% / 20.2% | 201/451 | 16.9% / 64.6% |
| Qwen B（API） | 16 | 121,019/51,781 | 30.4% | 输入长度≤340 | 57.4% / 66.2% | 10,422/18,144 | 57.4% / 66.2% |
| Qwen B（API） | 64 | 121,019/51,781 | 60.1% | 输入长度≤1,084 | 78.2% / 84.6% | 26,331/33,653 | 78.2% / 84.6% |
| Qwen Coder | 16 | 30,201/12,810 | 2.9% | 输入长度≤108 | 15.2% / 27.1% | 102/673 | 15.2% / 27.1% |
| Qwen Coder | 64 | 30,201/12,810 | 13.3% | 输入长度>10,493 | 29.5% / 54.0% | 918/3,109 | 29.5% / 54.0% |
| Qwen Thinking | 16 | 7,722/3,090 | 1.7% | 输入长度>10,654.85 | 10.6% / 90.7% | 49/463 | 10.6% / 90.7% |
| Qwen Thinking | 64 | 7,722/3,090 | 2.0% | 输入长度>10,654.85 | 10.6% / 79.0% | 49/463 | 10.6% / 79.0% |
| Mooncake ToolAgent | 16 | 16,514/7,094 | 28.0% | 输入长度>5,621 | 39.4% / 90.7% | 1,804/4,578 | 39.4% / 90.7% |
| Mooncake ToolAgent | 64 | 16,514/7,094 | 56.5% | 输入长度≤8,974.8 | 67.6% / 96.9% | 3,880/5,738 | 67.6% / 96.9% |
| 六节点 DAG（固定预算） | 16 | 270/114 | 0.0% | 训练标签单一 | — | — | — |
| 六节点 DAG（固定预算） | 64 | 270/114 | 33.3% | 净输入增量>476（缺失判正） | 100.0% / 100.0% | 38/38 | 100.0% / 50.0% |
| CPU mixed | 16 | 1,800/900 | 33.0% | 输入长度≤2,048 | 33.0% / 100.0% | 297/900 | 33.0% / 100.0% |
| CPU mixed | 64 | 1,800/900 | 100.0% | 训练标签单一 | — | — | — |

## 2. 前缀复用与增量

覆盖率为相同前导完整块 token / 当前输入。未覆盖量为当前输入减完整块前缀，净增量为当前输入减上一输入。 Weka 两种口径分别使用同一显式作用域内严格早于当前的前次到达，以及事后推断的同链邻边。 Weka 与合成 DAG 的可保留量按 128-token 后端块下取整，Qwen 用 16-token 源块。 潜在损失是假设旧卡全保留且新卡无对应前缀时的损失，逐请求保留至少一 token 首次计算。 六节点对子使用直接父节点，汇合使用休眠主流的 planner。ToolAgent 和 Qwen B 缺少可用轮次父边。

| 相邻口径 | N | 覆盖 % P10/50/90 | 未覆盖 P50/90 | 未覆盖 CV | 净增 P50/90 | 缩短 | 净增≥1,024 | 潜在损失 P10/50/90/99 | 出处 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weka 同显式作用域相邻到达（同模型） | 93,430 | 62.6/99.2/99.9 | 1,664/7,488 | 5.22 | 1,408/6,336 | 5.9% | 58.7% | 24,448/146,304/556,160/864,640 | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| Weka 推断同链邻边（同模型） | 88,697 | 94.5/99.3/99.9 | 1,536/5,376 | 4.14 | 1,536/5,184 | 2.1% | 62.2% | 45,568/158,080/567,424/867,845 | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| Qwen A（交互） | 19,957 | 21.7/73.0/93.6 | 453/1,012 | 0.90 | 445/1,003 | 0.0% | 9.6% | 80/1,168/6,544/14,631 | [data/paper_cpu/qwen_traceA_blksz_16.jsonl](data/paper_cpu/qwen_traceA_blksz_16.jsonl) |
| Qwen B（API） | — | — | — | — | — | — | — | — | [data/paper_cpu/qwen_traceB_blksz_16.jsonl](data/paper_cpu/qwen_traceB_blksz_16.jsonl) |
| Qwen Coder | 16,605 | 26.5/77.5/96.4 | 806/2,574 | 1.11 | 798/2,569 | 0.0% | 38.3% | 368/3,488/11,024/13,632 | [results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl) |
| Qwen Thinking | 1,200 | 13.5/83.4/98.0 | 860/5,506 | 1.42 | 846/5,497 | 0.0% | 44.4% | 320/5,032/16,965/28,744 | [results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl) |
| 六节点 DAG（固定预算） | 320 | 57.4/89.5/89.7 | 95/600 | 0.82 | 70/575 | 0.0% | 0.0% | 768/768/768/768 | [results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl](results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl) |
| CPU no_share 相邻独立请求 | 2,691 | 0.0/0.0/0.0 | 512/512 | 0.00 | 0/0 | 0.0% | 0.0% | 0/0/0/0 | [results/cpu/full/traces](results/cpu/full/traces) |

- **上下文增长。** Weka 推断同链的净增 P50/P90 为 1,536/5,184 token，收缩占 2.1%，净增 ≥1,024 占 62.2%。Qwen A 分别为 445/1,003 token、0.0% 和 9.6%。在这些采样中，用固定的每轮增量会漏掉较大跳变。 [data/weka/traces.jsonl](data/weka/traces.jsonl) · [data/paper_cpu/qwen_traceA_blksz_16.jsonl](data/paper_cpu/qwen_traceA_blksz_16.jsonl)
- **跨分支。** Weka 显式扇出首调用的 8,382/8,441 个同模型兄弟对中，共享 ≥1,024 token 占 99.8%，共享长度 P50/P90 为 30,048/40,640。 六节点 80% 最短队列的 832 个 worker 对共享长度 P50/P90 为 881/1,282，≥1,024 占 30.8%。 [data/weka/traces.jsonl](data/weka/traces.jsonl) · [results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl](results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl)
- **物理驻留。** 原卡连续块按发送时点，实际命中来自执行卡。差额为 max(原卡连续 token − 执行卡实际命中, 0)。Weka 7B 为锚定主流的 64 个汇合，发送端点所在引擎步内的状态稳定。
实际路由两组有选择偏差。净收益需考虑目标卡驻留和排队。 [results/research_brief_20261125/01_join_events.csv](results/research_brief_20261125/01_join_events.csv) · [results/research_brief_20261125/analyze.py](results/research_brief_20261125/analyze.py)

| 汇合样本 | 实际路由 | N | 发送时原卡连续 P10/50/90 | 实际命中 P10/50/90 | 切卡差额 P10/50/90 | 原卡连续较休眠前缩短 | 原卡连续/逻辑共享 P50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 六节点 DAG | 切卡 | 327 | 768/768/768 | 768/768/768 | 0/0/0 | 0.0% | 100.0% |
| 六节点 DAG | 同卡 | 377 | 768/768/768 | 768/768/768 | — | 0.0% | 100.0% |
| Weka 7B | 切卡 | 49 | 0/0/0 | 0/0/0 | 0/0/0 | 100.0% | 0.0% |
| Weka 7B | 同卡 | 15 | 0/0/56,218 | 0/0/56,218 | — | 86.7% | 0.0% |

Weka 14B 的锚定主流汇合另有切卡 22 个，实际命中 P50/P90 0/0, 同卡 18 个，实际命中 P50/P90 0/0 token。原卡同时驻留字段缺失，因此这里仅提供执行卡实测命中。 [results/research_brief_20261125/01_weka_14b_additional_joins.csv](results/research_brief_20261125/01_weka_14b_additional_joins.csv)

## 3. 轮间休眠、工具与排队

原始 Weka 同链残余为下一次到达减前次 API 完成。剔除时序反转或同刻 0 条，API 完成缺失或重叠 0 条。原始外部工具的开始/结束事件缺失，残余包含工具、编排等可能来源。显式汇合按前置外层调用、最后一个子 Agent 标记结束、其后开始的第一个外层调用配对。剔除标记时长缺失 0 组，缺少后续外层调用 8 组。能配对后续外层调用但前置完成无法对齐 0 组只计拓扑候选。 Weka 回放关闭原始工具等待。M0 pause/resume 为预设工具等待。

| 等待定义 | N | P50/90/99 (s) | ≤10 s | ≥60 s | 出处 |
| --- | --- | --- | --- | --- | --- |
| Weka 原始同链前次完成→下一次到达 | 88,697 | 3.733/67.634/1,735.985 | 76.6% | 10.5% | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| Weka 原始主流完成→最后子 Agent 结束 | 630 | 230.345/1,361.212/13,465.998 | 1.9% | 87.5% | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| Weka 原始所有锚点结束→外层恢复 | 630 | 2.583/242.986/13,114.308 | 74.3% | 16.5% | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| 六节点全部实测组 planner→最后 worker 完成 | 1,408 | 13.587/17.599/24.785 | 39.5% | 0.0% | [results/multi_agent_queue_20261029T092040Z](results/multi_agent_queue_20261029T092040Z) |
| M0 计划工具 pause→resume | 255 | 1.500/1.500/1.500 | 100.0% | 0.0% | [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results) |

回放表用 P50/P90 秒。局部汇合等待从同链前驱完成计至所有父依赖完成。 7B 的发送→首次工作含接入等额外耗时，纯路由和纯后端排队字段缺失。 14B 路由等待为网关入队→派发，后端等待为后端接纳→首次 Prefill 调度。 7B 首次工作来自 [results/research_brief_20261125/03_replay_requests.csv](results/research_brief_20261125/03_replay_requests.csv)，出入时间与依赖结果逐条核验。

| 回放组 | 同链残余 | 汇合依赖 | 末依赖→发送 | 就绪→发送 | 发送→首次工作 | 路由等待 | 纯后端等待 | 出处 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| join-shortest-weight-q 80% | 0.011/0.030 | 11.595/14.910 | 0.011/0.033 | 0.004/0.007 | — | — | — | [results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl](results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl) |
| 7B join-shortest-weight-q 4 RPS | 0.042/0.086 | 3,210.546/3,292.305 | 0.038/0.075 | 0.000/0.000 | 6.950/25.270 | — | — | [results/weka_sampled_20261109/weka_policy_0_join-shortest-weight-q_load_100/load_100_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_0_join-shortest-weight-q_load_100/load_100_dependency_outcomes.jsonl) |
| 7B join-shortest-weight-q 6 RPS | 0.044/0.085 | 3,283.144/3,388.525 | 0.057/0.103 | 0.000/0.000 | 8.823/25.922 | — | — | [results/weka_sampled_20261109/weka_policy_0_join-shortest-weight-q_load_150/load_150_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_0_join-shortest-weight-q_load_150/load_150_dependency_outcomes.jsonl) |
| 7B lmetric-q 4 RPS | 0.046/0.084 | 4,717.478/4,950.894 | 0.069/0.090 | 0.000/0.000 | 4.605/13.997 | — | — | [results/weka_sampled_20261109/weka_policy_1_lmetric-q_load_100/load_100_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_1_lmetric-q_load_100/load_100_dependency_outcomes.jsonl) |
| 7B lmetric-q 6 RPS | 0.041/0.079 | 4,543.964/4,959.672 | 0.050/0.078 | 0.000/0.000 | 5.784/15.146 | — | — | [results/weka_sampled_20261109/weka_policy_1_lmetric-q_load_150/load_150_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_1_lmetric-q_load_150/load_150_dependency_outcomes.jsonl) |
| 7B preble-q 4 RPS | 0.041/0.081 | 5,045.509/5,463.184 | 0.043/0.095 | 0.000/0.000 | 2.626/26.593 | — | — | [results/weka_sampled_20261109/weka_policy_2_preble-q_load_100/load_100_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_2_preble-q_load_100/load_100_dependency_outcomes.jsonl) |
| 7B preble-q 6 RPS | 0.042/0.081 | 4,505.281/4,683.802 | 0.067/0.090 | 0.000/0.000 | 4.279/28.881 | — | — | [results/weka_sampled_20261109/weka_policy_2_preble-q_load_150/load_150_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_2_preble-q_load_150/load_150_dependency_outcomes.jsonl) |
| 7B dynamo-q 4 RPS | 0.041/0.081 | 3,819.596/4,047.589 | 0.052/0.104 | 0.000/0.000 | 7.828/14.916 | — | — | [results/weka_sampled_20261109/weka_policy_3_dynamo-q_load_100/load_100_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_3_dynamo-q_load_100/load_100_dependency_outcomes.jsonl) |
| 7B dynamo-q 6 RPS | 0.044/0.078 | 3,746.480/4,130.191 | 0.041/0.045 | 0.000/0.000 | 9.081/15.948 | — | — | [results/weka_sampled_20261109/weka_policy_3_dynamo-q_load_150/load_150_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_3_dynamo-q_load_150/load_150_dependency_outcomes.jsonl) |
| 14B dynamo-q 4 RPS | 0.024/0.028 | 12,836.589/13,961.858 | 0.019/0.019 | 0.024/0.030 | — | 0.006/0.017 | 163.618/276.847 | [results/qwen25_14b_weka_swe_20261123/weka_4rps_dynamo-q_attempt_01/joined.jsonl](results/qwen25_14b_weka_swe_20261123/weka_4rps_dynamo-q_attempt_01/joined.jsonl) |
| 14B join-shortest-weight-q 4 RPS | 0.024/0.028 | 13,452.370/13,906.454 | 0.019/0.202 | 0.024/0.029 | — | 0.005/0.017 | 184.674/297.521 | [results/qwen25_14b_weka_swe_20261123/weka_4rps_join-shortest-weight-q_attempt_01/joined.jsonl](results/qwen25_14b_weka_swe_20261123/weka_4rps_join-shortest-weight-q_attempt_01/joined.jsonl) |
| 14B lmetric-hotspot-q 4 RPS | 0.026/0.072 | 12,795.321/15,307.880 | 0.019/0.020 | 0.026/0.075 | — | 0.005/0.017 | 174.093/337.991 | [results/qwen25_14b_weka_swe_20261123/weka_4rps_lmetric-hotspot-q_attempt_01/joined.jsonl](results/qwen25_14b_weka_swe_20261123/weka_4rps_lmetric-hotspot-q_attempt_01/joined.jsonl) |
| 14B most-hit-q 4 RPS | 0.026/0.104 | 54,719.516/57,318.891 | 0.022/0.051 | 0.026/0.103 | — | 0.005/0.007 | 897.173/1,408.282 | [results/qwen25_14b_weka_swe_20261123/weka_4rps_most-hit-q_attempt_02/joined.jsonl](results/qwen25_14b_weka_swe_20261123/weka_4rps_most-hit-q_attempt_02/joined.jsonl) |
| 14B preble-q 4 RPS | 0.025/0.059 | 25,499.767/26,481.105 | 0.018/0.019 | 0.025/0.062 | — | 0.005/0.017 | 284.436/460.664 | [results/qwen25_14b_weka_swe_20261123/weka_4rps_preble-q_attempt_01/joined.jsonl](results/qwen25_14b_weka_swe_20261123/weka_4rps_preble-q_attempt_01/joined.jsonl) |

**TTL 留出验证。** 标签是完成后 10 s 内同一显式作用域、同模型、共享至少 1,024 token 前缀的调用再次到达。只在会话最后一次到达覆盖完整观察窗时打标签。完成时间缺失 0 次，会话尾部右删失 564 次。 模型在当前调用到达时取特征，释放时可沿用该规则。前缀重访是逻辑需求，物理驻留另见 §2。

| 训练/测试 | 测试快重访率 / 全判快 P | 规则 | 精确率 | 召回率 | 真阳/判阳 | 出处 |
| --- | --- | --- | --- | --- | --- | --- |
| 78,392/19,871 | 68.5% | 输入长度>30,912 | 72.2% | 97.2% | 13,234/18,335 | [data/weka/traces.jsonl](data/weka/traces.jsonl) |

## 4. 拓扑与突发到达

原始 Weka 时间为会话内时钟，其他生产轨迹为文件内时钟。间隔保留零值，分位数按秒计。CV 按各段均值归一化后汇总，避免混合不同负载档或相对时钟。100 ms 峰值为单段滑窗最大到达数。理想齐次泊松的间隔 CV 为 1，独立性和因果需另看依赖图。

| 数据 | 段数 | 间隔数 | P10/50/90/99 (s) | CV | ≤100 ms | 100 ms 峰值 P50/最大 | 出处 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Weka 原始 | 393 | 98,434 | 0.924/9.165/69.219/1,411.408 | 13.50 | 1.9% | 2 / 7 | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| Qwen A（交互） | 1 | 43,057 | 0.017/0.113/0.387/0.815 | 1.06 | 46.1% | 9 / 9 | [data/paper_cpu/qwen_traceA_blksz_16.jsonl](data/paper_cpu/qwen_traceA_blksz_16.jsonl) |
| Qwen B（API） | 1 | 172,799 | 0.004/0.028/0.097/0.203 | 1.04 | 90.7% | 14 / 14 | [data/paper_cpu/qwen_traceB_blksz_16.jsonl](data/paper_cpu/qwen_traceB_blksz_16.jsonl) |
| Qwen Coder | 1 | 43,010 | 0.017/0.115/0.387/0.778 | 1.01 | 45.5% | 7 / 7 | [results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_coder_blksz_16.jsonl) |
| Qwen Thinking | 1 | 10,811 | 0.032/0.369/1.667/4.013 | 1.31 | 22.1% | 24 / 24 | [results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl](results/full_performance_20261028T140241Z/data/qwen_thinking_blksz_16.jsonl) |
| Mooncake ToolAgent | 1 | 23,607 | 0.000/0.000/0.000/3.001 | 4.36 | 95.0% | 47 / 47 | [results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl](results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl) |
| CPU hotspot_burst | 9 | 2,691 | 0.000/0.005/0.032/0.095 | 1.16 | 99.1% | 28 / 52 | [results/cpu/full/traces](results/cpu/full/traces) |
| CPU mixed | 9 | 2,691 | 0.001/0.006/0.034/0.091 | 0.97 | 99.2% | 21 / 55 | [results/cpu/full/traces](results/cpu/full/traces) |
| CPU no_share | 9 | 2,691 | 0.001/0.005/0.034/0.089 | 0.99 | 99.3% | 22 / 55 | [results/cpu/full/traces](results/cpu/full/traces) |
| CPU shared | 9 | 2,691 | 0.001/0.006/0.033/0.085 | 0.94 | 99.6% | 21 / 48 | [results/cpu/full/traces](results/cpu/full/traces) |
| 六节点实际发送 | 11 | 4,213 | 0.004/0.112/0.894/1.902 | 1.37 | 48.8% | 6 / 9 | [results/multi_agent_queue_20261029T092040Z](results/multi_agent_queue_20261029T092040Z) |
| Weka 7B 实际发送 | 8 | 7,608 | 0.278/3.019/13.369/36.700 | 1.66 | 5.8% | 4 / 5 | [results/weka_sampled_20261109](results/weka_sampled_20261109) |
| Weka 14B 实际发送 | 5 | 4,755 | 2.305/18.167/67.976/205.924 | 1.03 | 2.9% | 4 / 4 | [results/qwen25_14b_weka_swe_20261123](results/qwen25_14b_weka_swe_20261123) |
| M0 cache-hit-miss | 33 | 711 | 0.025/0.025/0.834/1.000 | 0.64 | 67.9% | 2 / 5 | [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results) |
| M0 short-long-balanced | 33 | 711 | 0.025/0.025/0.834/1.000 | 0.64 | 67.9% | 2 / 5 | [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results) |
| M0 tool-pause-resume-burst | 33 | 711 | 0.025/0.025/0.834/1.000 | 0.64 | 67.9% | 2 / 5 | [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results) |

结构关键路径取每图最长依赖链的节点数。回放另从最后完成节点沿每层最后完成的父依赖回溯，得到实测瓶颈链。这两种节点数分别求和后除以总节点数。 Weka 推断图只用于描述。回放近同时释放按同一父节点全部直接子节点的 ready_ns 跨度 ≤100 ms，需等待其他父节点的子任务也纳入。

| 拓扑 | 图/节点 | 扇出节点 | 扇入节点 | 扇出宽度 P50/90/最大 | 扇入宽度 P50/90/最大 | 100 ms 近同时释放 | 结构关键路径占比 | 实测瓶颈链占比 | 出处 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weka 原始推断 DAG | 393/98,827 | 1,086 | 846 | 3/24/246 | 3/27/283 | — | 53.9% | — | [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| 六节点 80% 最短队列 | 64/384 | 256 | 128 | 2/5/5 | 4/5/5 | 0/256 | 66.7% | 66.7% | [results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl](results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl) |
| Weka 7B LMetric 4 RPS | 8/952 | 8 | 8 | 5/5/5 | 5/5/5 | 0/8 | 59.7% | 56.4% | [results/weka_sampled_20261109/weka_policy_1_lmetric-q_load_100/load_100_dependency_outcomes.jsonl](results/weka_sampled_20261109/weka_policy_1_lmetric-q_load_100/load_100_dependency_outcomes.jsonl) |

显式标记核对发现 321 个扇出组，其中 11 组在 100 ms 内启动。宽度 P50/P90/最大为 3/6/80。共有 630 个具备后续外层调用的显式汇合候选，其中 315 个涉及多个子 Agent 标记。 M0 的 255 次恢复由计划驱动，同时间戳恢复批大小 P50/最大为 8/8。 [data/weka/traces.jsonl](data/weka/traces.jsonl) · [go/slo-aware-agent-serving/results](go/slo-aware-agent-serving/results)

## 5. 调度落地与泛化

| 证据 | 上线可用信号和动作 | 依据与所缺验证 |
| --- | --- | --- |
| 强 · 前缀亲和 | 对到达 prompt 查询各卡的连续驻留，结合预期排队，决定是否保持原卡。父子关系用于缩小候选卡范围。 | Weka 7B 切卡样本中 49/49 个原卡连续前缀已降至零。需要多源实验中同步逐卡快照、队列和同负载干预验证净收益。 [results/research_brief_20261125/01_join_events.csv](results/research_brief_20261125/01_join_events.csv) |
| 有条件 · 短流保护和微等待 | 将长度预测用于软优先级。仅在活跃 Decode 的实时进度和剩余上限可知时，验证延迟大 Prefill 的微等待。 | Weka ≤64 的 P/R 为 60.4%/14.6%。固定回放强化角色信号。需允许自然停止的多源在线 A/B，以及长度边际和负载匹配的无依赖对照。 [data/weka/traces.jsonl](data/weka/traces.jsonl) · [results/multi_agent_queue_20261029T092040Z/method.json](results/multi_agent_queue_20261029T092040Z/method.json) |
| 有条件 · TTL 分级 | 使用编排器当前发出的工具等待、分支启动、汇合就绪事件，验证分层保留。 | 同链和汇合的原始等待中位 3.73/230.34 s，10 s 重访 P/R 为 72.2%/97.2%。需真实工具跨度、取消和逐卡驱逐/返访数据。 [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| 强 · 已知扇出 | 看到真实的 fork 释放时再预留服务余量，兄弟请求共享前缀时复用已存在的卡上状态。 | 六节点每图扇出 3，Weka 原始 321 个显式组有时序证据。需跨 Agent 框架同配方回放以量化预留容量的收益。 [results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl](results/multi_agent_queue_20261029T092040Z/policy_0_join-shortest-weight-q/load_80_reconciled.jsonl) · [data/weka/traces.jsonl](data/weka/traces.jsonl) |
| 泛化风险 · 固定模板与模拟 | Weka 八个命名空间隔离缓存，源会话与节点位置相同。六节点和 M0 的固定参数适合机制回归。 | 需要其他实际执行的 Agent DAG、明确标记为非 Agent 的生产请求，以及按模型、载荷和长度匹配的对照。 现有 Qwen A/B/Coder/Thinking 与 ToolAgent 提供不同入口分布。 [results/weka_sampled_20261109/weka_validation.json](results/weka_sampled_20261109/weka_validation.json) · [results/multi_agent_queue_20261029T092040Z/method.json](results/multi_agent_queue_20261029T092040Z/method.json) · [results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl](results/full_performance_20261028T140241Z/data/toolagent_trace.jsonl) |

复算命令为 python audit_agent_regularity.py。依赖 NumPy 和 Weka 解析器所用的 tokenizers。
