# Preble / Dynamo 四卡验证

日期：2026-11-04（北京时间）。2026-11-05 更新：v6 中断，前五组已关闭，第六组仅 warmup；现从新目录 v7 冷启动七组，见 [续跑记录](preble_dynamo_four_npu_continuation_2026-11-05.md)。整轮未完成验收。

用户随后要求优先完成四卡工作；现按 [v8 四卡优先安排](four_npu_hardware_first_2026-11-05.md) 交接，完整离线审计后移，已关闭专项完整保留，不提前声明验收通过。

本轮优先验证四卡 Preble / Dynamo，不增加原正式性能矩阵完成数，不据此选性能赢家。

## 环境与范围

物理卡 0、2、4、6（910B2，64 GiB），逻辑卡 0…3，运行前均空闲。本地 Qwen2.5-7B，四个 TP=1 副本；同步 eager，131072 上下文，YaRN×4，每卡 max_num_seqs=4、max_num_batched_tokens=2048、4096×128-token KV 块。

引擎环境沿用原有 Ascend 实现；Dynamo 已改为固定 v1.1.0 官方 selector 与活动序列跟踪，Router SSE 断线处理正在补齐验证。策略和参数测试的最新记录见版本对齐文档。

| 配置 | 专项验证 | 完整 Weka 功能回放 |
| --- | --- | --- |
| Preble legacy A800 | 全部 | 952 请求、8 个完整工作流 |
| Dynamo v1.1.0 aggregated weight=1 | 全部 | 同上 |
| Preble 单卡候选 | 全部，保留候选身份 | 同上 |
| Dynamo weight=2 | 参数、边界、缓存、并发、故障隔离 | 不执行，仅验证参数管线 |

专项覆盖块边界、单 token 输出、约 48%/50%/75% 与近全前缀命中、每卡独有缓存、缓存与负载竞争、32 请求并发原生等待、每卡 65K/130K 冷热缓存、每卡真实驱逐、终止本轮一个空闲后端后的健康副本服务。

请求全部经过生产 Router，不重试 POST。逐请求核验评分、实际输出、命中与 prefill；逐步重放 KV journal、独立物理块池及占用，检查最终账本。关闭后再次审计，并用 zstd CLI 复核无损原始字节哈希。Weka 固定名义 4 requests/s，保持真实依赖和完整输出；不当作已校准共同 R 的正式性能结果。

## 保留尝试

v1 的旧 Preble 完成 170 条请求和逐请求对账，但批次间审计使驱逐序列延长至 231.92 秒，超过历史窗口不减断言所需的 180 秒，按协议停止，未标为通过。修正仅调整验收器：先连续执行驱逐请求并完整观测，随后统一对账；策略、历史窗口、引擎观测均未修改。v2 从新目录和冷状态重新运行。

v2 的旧 Preble 完成 170 条专项请求，驱逐序列 171.65 秒；独立重建 272 个历史计数全部相符，各卡实际驱逐 257 个块。进入 Weka 后发现旧 debug Router 存在约 601–616 秒的后端完成至客户端结束延迟，主动停止，状态 INTERRUPTED，保留 46 条成功 Weka 请求及取消记录；没有报告 Weka 完整通过。

随后改用经过测试的 Release 构建，并新增每卡 1024 token 长输出反馈门禁。用户进一步要求 Dynamo 对齐 v1.1.0，已确认只对齐当前 Router 内实现，详见 [版本对齐记录](dynamo_v1_1_0_alignment_2026-11-04.md)。新版本将从新的冻结目录重新进行四卡验收。

## 产物

- [当前 v1.1.0 四卡协议](../results/policy_four_npu_20261104_v110_v6/protocol.json)
- [当前 v1.1.0 四卡状态](../results/policy_four_npu_20261104_v110_v6/status.json)
- [版本对齐详情](dynamo_v1_1_0_alignment_2026-11-04.md)
- [v2 冻结协议](../results/policy_four_npu_20261104_validation_v2/protocol.json)
- [v2 状态](../results/policy_four_npu_20261104_validation_v2/status.json)
- [v2 日志](../results/policy_four_npu_20261104_validation_v2/driver.log)
- [v1 保留失败](../results/policy_four_npu_20261104_validation_v1/failure.json)
- [验收器](../scripts/policy_four_npu/run.py)
- [固定参数误差分析](../scripts/policy_four_npu/analyze.py)

全部会话关闭、独立审计通过并生成 completion.json 后才能报告完整通过。候选不自动转为正式配置。计时为主机服务代理；观测开销配对、独立性能重复和完整官方系统对齐尚不在已完成结论中。


v4 完成 180 条 Dynamo 请求，但验收器误判主动退出进程而失败；v5 完成 174 条后，在空闲后端退出测试中发现 SSE 自动重连掩盖错误，保持 FAILED。具体原因和修复见版本对齐记录。两次尝试均不算完整验收，下一轮先单独验证断线隔离。


2026-11-04 北京时间 15:29，独立故障诊断 v2 完整通过：14 条真实请求，后端 0 禁用后 6 条请求仅落到 1/2/3，四卡执行流、共享序列、KV 物理池和原始日志关闭审计均通过。EOF、TCP RST、空闲连接以及终止通知边界的回归通过。证据：[故障诊断 completion](../results/policy_four_npu_fault_20261104_v110_v2/completion.json)。原诊断 v1 的 FAILED 状态保留，补充重审记录另存，不改写历史。

完整验证现从 v6 新目录冷启动；仍以其七会话全部结束后的 completion.json 判断整轮是否完成。


v6 的 Dynamo 专项已完成 180 条请求，0 条请求失败，故障隔离及三卡后续执行流复核通过；四卡分别真实驱逐 257 块，1024-token 输出反馈为 47.97–183.69 ms。会话已关闭，Preble legacy 专项开始；整轮关闭后独立重审仍在全部会话结束后执行，不能据此宣称七会话已完成。


北京时间 16:02，Dynamo v1.1.0、Preble legacy、Preble 固定候选三个完整专项均通过并关闭，各 180 条、合计 540 条请求，0 条失败。Preble 两套配置的精确历史审计各验证 272 个候选计数，驱逐序列分别为 82.67 / 83.52 秒。随后执行 Dynamo weight2 参数管线和三轮完整 Weka；整轮关闭后独立审计仍待执行。


北京时间 16:04，Dynamo weight2 参数管线专项通过，92 条请求无失败。至此四个专项共 632 条请求全部通过，各会话已关闭。完整 Weka 回放按 Preble legacy → Dynamo v1.1.0 → Preble 固定候选执行，每轮独立冷启动；固定名义 4 requests/s，根工作流启动间隔 29.75 秒，子请求继续受真实父请求完成约束。

真实 Weka 回放暴露了专项低负载门禁未覆盖的长输出反馈离群：快照中 16 条 ≥4000 token 输出有 2 条 backend HTTP completed → client end 达 18.345 / 22.450 秒，其余 14 条为 7–63 ms。原始日志追查表明引擎最终 step 早于 backend HTTP completed 16–29 ms，而 Router 的 `SSE_EVENT` / `REQUEST_FINISH` 晚 18–22 秒，客户端仅在 Router finish 后 5–105 ms 结束；延迟位于 Router 的 SSE 事件消费积压，不是 NPU 生成本身。该问题尚未修复，不能宣称长输出反馈延迟已全部消除。证据与时间戳见 [根因证据](../results/policy_four_npu_20261104_v110_v6/weka_legacy_long_feedback_root_cause.json) 和 [版本对齐记录](dynamo_v1_1_0_alignment_2026-11-04.md)。
