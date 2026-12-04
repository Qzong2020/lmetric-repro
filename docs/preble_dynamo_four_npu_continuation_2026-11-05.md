# 四卡实验续跑记录

2026-11-05（北京时间）。用户确认四卡环境可用并要求继续完成实验。

后续调度更新：用户要求四卡任务优先，已于北京时间 09:40:48 交接到 v8，将耗时完整审计统一后移。v7 四个专项完整关闭并保留，共 632 条请求；v8 直接从三轮 Weka 接续。详细状态与验收边界见 [四卡优先安排](four_npu_hardware_first_2026-11-05.md)。下文保留 v7 原启动记录。

当前更新：v8 在零请求启动检查发现首次空状态边界遗漏；修正后已于北京时间 09:45:40 从 v9 接续，仍保留四个完整专项与原固定参数，当前入口和状态见四卡优先安排。

## v6 保留现场

v6 前四个专项通过并关闭，分别保存 Dynamo v1.1.0 180 条、Preble legacy 180 条、Preble candidate 180 条和 Dynamo weight2 92 条请求。Legacy Weka 已完成 952 条正式回放及 8 条 warmup，零请求失败，8 个工作流、190447 个 step 账本及请求对账通过，于 11 月 4 日 18:58 关闭。

Dynamo Weka 仅完成 8 条 warmup，最后心跳为 11 月 4 日 19:00:09；Candidate Weka 尚未启动。11 月 5 日检查时原 driver 和后台观察任务均已不存在，当前容器主进程始于约 08:24。没有完整关闭审计、completion.json 或最终分析，status.json 中 RUNNING 为遗留状态。无法仅由现有证据确认原进程何时以及为何终止。

Legacy Weka 的最终 ≥4000-token 输出采样共 16 条：14 条反馈延迟 7–63 ms，另两条为 18.345 / 22.450 秒；Router SSE 消费积压尚未修复。504 条时的旧快照和最终 960 条快照均保留。

## v7 新批次

- [协议](../results/policy_four_npu_20261105_v110_v7/protocol.json)
- [实时状态](../results/policy_four_npu_20261105_v110_v7/status.json)
- [后台进程身份](../results/policy_four_npu_20261105_v110_v7/job.json)
- [运行日志](../results/policy_four_npu_20261105_v110_v7/driver.log)
- [整条流程状态](../results/policy_four_npu_20261105_v110_v7/workflow_status.json)
- [只读观察状态](../results/policy_four_npu_20261105_v110_v7/observer_status.json)
- [本次分配包装器](../results/continue_four_npu_20261105.py)

北京时间 09:04:53 启动，driver PID 73761，start ticks 379722641。独立进程会话可继续跨聊天连接运行，但不能跨容器销毁存活。

物理卡改为本次实际分配的 0/1/2/7，均为 910B2 64 GiB，映射逻辑卡 0/1/2/3。模型文件全量 SHA256 校验通过。保留 v6 的原冻结源码和配置，沿用原 Release 二进制、策略参数、完整输出、名义负载、父子依赖和审计语义；新分配包装器和硬件映射额外冻结入 v7 协议。七组全部独立冷启动重跑，不合并旧批次请求。

顺序为 Dynamo v1.1.0 专项、Preble legacy 专项、Preble candidate 专项、Dynamo weight2 参数管线、Legacy Weka、Dynamo Weka、Candidate Weka。前三套完整 Weka 各 952 条、8 个工作流。候选保持候选身份，weight2 仅验证参数管线。

七组关闭后自动运行独立完整事件流、输出/prefill、评分和原始日志解压哈希复核；通过后生成 completion.json，再执行两套 Preble 精确历史审计、analyze.py 固定参数分析和三套 Weka 全部 ≥4000-token 输出反馈分布，最终以 workflow_status.json 的 COMPLETE 确认附加分析完成。

独立报告收尾进程已启动，身份见 reporter_job.json，脚本及 SHA256 同时留证。流程到达正常或失败终态后，自动生成 docs/preble_dynamo_four_npu_result_2026-11-05.md 和本批次 report_status.json；失败不会写成整轮通过。只读过期监视已用隔离的跨 zstd 帧日志验证匹配与证据保存，未向活动实验注入数据。

只读观察器增量扫描各 Weka Router 已提交的标准 zstd 帧，匹配官方 Expiring stale request 原始行并另存 dynamo_stale_request_evidence.jsonl。不修改 300 秒过期语义，不干预活动请求。扫描可能受捕获缓冲延迟，状态保留已扫描原始字节数和读取错误，不能把未扫描部分视为无告警。

本轮仍是四卡功能验证与真实负载性能数据采集；不计为正式 16 组矩阵，不在数据上重拟合，不据此直接选择性能赢家。最终结论须同时报告真实 Weka 长输出反馈异常和关闭审计结果。

## 已核验进展

北京时间 09:15:29，v7 第一组 Dynamo v1.1.0 专项全部通过并关闭，保存 180 条请求。每卡 1024-token 长输出的 backend completed → client end 为 43.45–158.64 ms；终止空闲后端 0 后的 6 条请求全部落到健康副本 1/2/3。第二组 Preble legacy 已自动开始冷启动。driver、只读观察器和中文报告收尾进程身份复核均通过，磁盘剩余约 58.97 GiB。整轮仍在进行，不能提前报告 completion。
