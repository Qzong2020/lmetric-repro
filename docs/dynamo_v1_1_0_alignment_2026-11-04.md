# Dynamo v1.1.0 路由对齐与四卡验证

状态：实现、官方 313 项测试、适配策略 38 项 Release 回归、六组权重共 12000 状态、Python 17 项审计测试均通过；四卡四个专项均通过，合计 632 条请求无失败；三轮完整 Weka 与关闭后独立审计运行中，整轮尚未完成。用户确认范围为当前 Router 内的路由实现对齐，沿用 Ascend 四卡环境。

固定官方标签 `v1.1.0`，提交 `0dd5374474c497f3dacc4fabdbac5c6f275e5acb`。下载标签 API 返回与源码归档，归档 SHA256 为 `916a74309f5b5b9c91f69b5f1feb8b3fbf5daaca0c9c87a1b219eb219f9cdcec`。

## 实现范围

直接嵌入官方 `dynamo-kv-router` 和 `dynamo-tokens` v1.1.0 Rust 源码，使用 `DefaultWorkerSelector` 与 `ActiveSequencesMultiWorker`；Rust 源文件逐个哈希确认与标签一致。仅调整 Cargo workspace 归属和移除未启用的官方分布式 runtime 依赖，保留 Apache-2.0 许可证与文件版权信息。

本地保留 Ascend 的生产 Router HTTP/SSE、真实 KV journal 和缓存前缀观测。使用 aggregated 路由：temperature=0、track_prefill_tokens=true、assume_kv_reuse=true、track_output_blocks=false、prefill_load_model=none、replica_sync=false；不声称部署官方完整服务栈。多模态、LoRA、DP、分布式队列和非默认可选功能不在本轮范围。

| 旧本地 decode 移植 | 本次 v1.1.0 aggregated 实现 |
| --- | --- |
| 只计算新请求 prefill | 官方跟踪未产生首 token 的请求 prefill，加新请求未命中部分 |
| 所有逻辑 input+generated tokens 除块大小 | 官方活跃请求完整 prompt 块去重，输出块按官方默认不跟踪 |
| 新块取 ceil(input/block)-cache_hits | 官方完整 prompt 块序列相对活跃共享序列求新增块；缓存前缀命中用于 prefill |
| 分数乘 1000 后转整数 | 官方 f64 比较，保留小于 0.001 的差异 |
| 同分由本地通用选取器处理 | 官方优先缓存树较小者，同大小再随机 |
| schema=1，无上游身份 | schema=2，严格校验版本/提交号，旧配置不能冒充新版本 |

原历史结果及其旧二进制保留原身份，不回写、不混入新版本结论。

## 验收

1. 官方 v1.1.0 crate 自带测试。
2. 实际适配策略对独立集合/整数状态机：block_size 16/128，2000 个随机状态，覆盖共享前缀、块边界、不同缓存/可用性、首 token prefill 完成、乱序结束和清空；另测 weight=0/0.25/0.5/2/4。
3. Python 独立审计重放全部 admission / 首 token / free；独立 SHA256 原始 token 前缀与上游序列哈希建立双射，重建每次路由的未完成 prefill、活跃共享块、f64 分数和缓存树并列选择。负例检查计数错误、错误选择、哈希冲突、事件缺口和错误版本。
4. 四卡冷/热缓存、块边界、部分命中、缓存与负载竞争、32 请求原生排队、65K/130K 上下文、每卡驱逐、1024 token 长输出反馈和空闲后端故障隔离。
5. 新会话完整 Weka 952 请求、8 个工作流回放；固定原输入和完整输出预算。关闭后重新对账，并独立解压核验原始日志哈希。

前一轮 debug Router 的长输出存在后端已完成而客户端迟迟未结束现象。新轮使用经过回归的 Release 二进制，先以每卡 57024 输入 / 1024 输出检查反馈：后端完成到客户端结束须不超过 10 秒，再进入 Weka；三个完整专项的实测反馈延迟为 42.66–183.69 ms，均通过门禁；完整 Weka 仍需单独完成。

## 证据

- [官方标签](https://github.com/ai-dynamo/dynamo/releases/tag/v1.1.0)
- [固定 selector](https://github.com/ai-dynamo/dynamo/blob/0dd5374474c497f3dacc4fabdbac5c6f275e5acb/lib/kv-router/src/scheduling/selector.rs)
- [固定序列跟踪](https://github.com/ai-dynamo/dynamo/blob/0dd5374474c497f3dacc4fabdbac5c6f275e5acb/lib/kv-router/src/sequences/multi_worker.rs)
- [嵌入源码身份清单](../blitz-router/vendor/dynamo-v1.1.0/UPSTREAM.json)
- [本地适配](../blitz-router/router/src/scheduler/policies/dynamo/upstream_adapter.rs)
- [独立审计](../scripts/policy_cpu/dynamo_v1_1_audit.py)
- [新版参数](../configs/policy_ports/dynamo_v1_1_0.json)

完整通过以新四卡目录的 `completion.json` 为准；目前不能报告完成。

## 当前四卡运行

2026-11-05 更新：v6 已停止，Legacy Weka 全部完成，但 Dynamo Weka 仅完成 warmup，未生成整轮 completion.json。用户要求继续实验后，已在物理卡 0/1/2/7 的新分配上从 v7 独立冷启动全部七组；原源码、策略和二进制保持冻结。详见 [续跑记录](preble_dynamo_four_npu_continuation_2026-11-05.md)。

最终启动前更正 CLI 输出中的旧 block_load_semantics 标签为 unique_active_complete_prompt_blocks，并重新构建验证。v3 准备目录未启动，保留 superseded 原因。

- [最终 Release 身份](../results/policy_four_npu_release_20261104_v110_v3/release_manifest.json)
- [四卡冻结协议](../results/policy_four_npu_20261104_v110_v6/protocol.json)
- [实时状态](../results/policy_four_npu_20261104_v110_v6/status.json)
- [运行日志](../results/policy_four_npu_20261104_v110_v6/driver.log)
- [官方测试记录](../results/dynamo_v1_1_0_upstream/upstream_test_manifest.json)
- [CPU 配置与其他策略回归](../results/policy_cpu_v110_sse_20261104/cpu_checks_complete.json)

运行顺序：Dynamo v1.1.0 专项、Preble legacy 专项、Preble 单卡候选专项、Dynamo weight2 参数管线、三个独立冷启动会话的完整 Weka 回放。任一未解决门禁失败即停止并保留现场。全部会话关闭并独立审计通过后才生成 completion.json。

## v4 保留记录

v4 的 Dynamo 完成全部 180 条请求，HTTP 请求失败为 0。四卡 65K/130K 冷热缓存、各卡驱逐 257 块、共享状态与长输出门禁均通过，长输出后端完成至客户端结束延迟 43.85–51.85 ms。故障隔离后的 6 条请求也均成功，但通用存活检测把主动终止的后端 0 误当异常，导致会话按协议 FAILED，未报告完整通过。

修复仅涉及验收器：在确认 WORK_LOOP_STOPPED 且拥有的后端 PID 已退出后，将该 PID 标为预期停止；其余进程仍严格检测。3 项回归验证预期停止可继续等待、其他进程退出仍失败、运行中的进程不能被标为已停止。已通过的全量账本在没有新执行步骤时复用，避免重复审计。v5 重新冷启动全部会话；v4 原始记录不改写。


## v5 断线问题与修复

v5 在四卡完成 174 条专项请求、完整账本和长输出门禁后，终止后端 0 的验证失败。关闭后的原始日志确认：TCP 连接出错后，eventsource-client 自动重连并反复收到 Connection refused，未把原始错误传给 completion loop，导致旧 KV 状态没有及时禁用。因此 v5 保持 FAILED；这不是完整四卡通过。

修复关闭 SSE 自动重连和初始连接重试，让连接错误传至原有 invalidate_kv 路径；禁用后端时新增明确日志 BACKEND_ROUTING_DISABLED。验收器等待此实际状态变化，因为空闲 work loop 可能仍在等待队列，WORK_LOOP_STOPPED 不保证立即产生。真实 loopback HTTP 回归覆盖不带应用错误帧的 EOF 和 TCP RST，并验证健康空闲连接不会被误判。下一轮先执行独立四卡故障诊断，再从新目录执行全部冻结会话。


2026-11-04 北京时间 15:29，独立故障诊断 v2 完整通过：14 条真实请求，后端 0 禁用后 6 条请求仅落到 1/2/3，四卡执行流、共享序列、KV 物理池和原始日志关闭审计均通过。EOF、TCP RST、空闲连接以及终止通知边界的回归通过。证据：[故障诊断 completion](../results/policy_four_npu_fault_20261104_v110_v2/completion.json)。原诊断 v1 的 FAILED 状态保留，补充重审记录另存，不改写历史。

完整验证现从 v6 新目录冷启动；仍以其七会话全部结束后的 completion.json 判断整轮是否完成。


SSE 修复后的四策略 CPU 回归再次通过：[13 项配置/构建/行为检查](../results/policy_cpu_v110_sse_20261104/cpu_checks_complete.json)。Release 单元测试为 Preble 52、Dynamo 38、仅负载 33、LMetric 58 通过；LMetric 另有 3 项依赖外部服务器的既有忽略测试。7 项生命周期/终止通知验收器回归与 17 项 Python 状态审计回归通过。官方未改动源码的 313 项自测结果仍有效。


## 真实 Weka 长输出反馈离群（未修复）

完整 Weka 回放的只读快照采样了 16 条已完成的 ≥4000 token 输出：14 条 backend HTTP completed → client end 为 7–63 ms，但 request 70（engine 1）为 22.450 s、request 71（engine 2）为 18.345 s。不能宣称所有长输出反馈延迟均已消除。证据：[快照](../results/policy_four_npu_20261104_v110_v6/weka_legacy_long_feedback_snapshot.json)、[只读快照脚本](../results/policy_four_npu_20261104_v110_v6/weka_legacy_long_feedback_snapshot_script.py)。

对两条离群值追查原始日志后，延迟链已定位到 Router 消费引擎 SSE 事件的环节，而不是引擎生成或客户端尾部读取：

| 请求 | 引擎最终 step 结束 | backend HTTP completed | Router `SSE_EVENT` / `REQUEST_FINISH` | client end |
| --- | --- | --- | --- | --- |
| 70 | 08:22:19.132（step 12229） | 08:22:19.813（step 结束后 29.1 ms） | 08:22:42.257 / .258 | 08:22:42.263（finish + 5 ms） |
| 71 | 08:22:13.751（step 12344） | 08:22:14.086（step 结束后 15.7 ms） | 08:22:32.602 / .648 | 08:22:32.754（finish + 105 ms） |

引擎侧最终 `is_finished` SSE 事件已产生，HTTP 非流式响应也在其后 16–29 ms 完成；Router 直到 18–22 秒后才处理该 step 并记录 `REQUEST_FINISH`，客户端在此之后 5–105 ms 结束。因此尾延迟是 Router 在高并发真实 Weka 回放下 SSE 事件消费/处理积压，而非 NPU 生成时间或后端反馈丢失。具体内部原因（共享 `schedule_context` 锁竞争还是单事件处理成本）尚未由插桩证明；本轮冻结代码和配置未改动。

[根因证据 JSON](../results/policy_four_npu_20261104_v110_v6/weka_legacy_long_feedback_root_cause.json) 保留了各时间戳与来源标记。该问题不影响本轮 token/账本/哈希审计语义，但影响反馈时效，需在完整验证关闭后另行修复并重新验证，不能以低负载 1024-token 门禁替代真实 Weka 结论。Dynamo 300 秒 ActiveSequences 过期语义仍是待观察风险。
