# 四卡任务优先与离线审计交接

当前批次为 **v9**：`results/policy_four_npu_20261105_v110_v9`，北京时间 09:45:40 启动，driver PID 159775、start ticks 379967250。v8 在零请求启动检查中发现首次空状态边界遗漏，已取消并完整保留；该问题不涉及策略或已完成的 632 条专项请求。

2026-11-05（北京时间）。用户要求优先完成必须使用四卡的工作，将 CPU 审计后移。

## 调度变更

v7 的已完成专项按完整会话保留；等待当前 Preble candidate 专项通过并关闭后，交接到新冻结目录 `results/policy_four_npu_20261105_v110_v8`。不修改活动进程中的策略、二进制、参数或测量发送代码，不复用任何被中断会话的部分请求。交接时如果下一组刚开始，会正常停止旧任务拥有的进程，新批次从该组冷启动。

新协议保留七组的完整目标。先复用本次相同硬件分配上完整通过、关闭且封存的专项，再连续执行剩余专项及 Legacy / Dynamo v1.1.0 / Candidate 三轮 Weka。每个 Weka 仍是独立冷启动、952 条请求、8 个工作流、原完整输出预算与同一根启动计划；不重新拟合参数，不扩大为正式性能矩阵。

每轮 Weka 结束时，仅执行以下在线检查：

1. 请求全部成功、ID 唯一、客户端输出 token 数与完整预算一致、父子完成顺序正确。
2. 每卡最后 SSE 的 epoch / step 与 Router 实际应用状态匹配，Router 的 bs、waiting、prefill、all_tokens、active/exception entries 及占用请求表全部清零；检测引擎、Router 和日志捕获进程健康。
3. 停止本任务拥有的服务并封存全部无损日志及捕获哈希清单，随即冷启动下一组。

状态区分：`CAPTURED_PENDING_AUDIT` 表示数据采集完成、完整审计待做。不会在此时生成 Weka 通过标记，也不会将该会话 passed 设为 true。完整历史事件检查、逐请求生成 token / 命中 / prefill / 评分重建、原生队列与性能汇总、关闭后独立重放和解压 SHA256 复核均后移，最终审计强度不减少。

全部四卡任务关闭后，记录 `hardware_tasks_complete.json` 和 `npu_hardware_tasks_finished.txt`；确认四卡均无本任务推理进程后，进入 CPU 离线阶段。该标记仅表示四卡任务结束，不等于整轮验收通过。其后不再启动 NPU 服务，可以在保留工作目录的 CPU 环境继续复核。

去掉的是每轮推理后约一小时的串行全量审计等待；真实 DAG 依赖、缓存亲和和尾部请求仍可能导致个别卡利用率低，不能保证每张卡持续计算。

## 复现与状态

- [当前启动边界修正版](../results/prioritize_four_npu_v9_20261105.py)
- [四卡优先主体运行器](../results/prioritize_four_npu_20261105.py)
- [当前冻结协议](../results/policy_four_npu_20261105_v110_v9/protocol.json)
- [交接状态](../results/policy_four_npu_20261105_v110_v8/handoff_status.json)
- [v7 背景](preble_dynamo_four_npu_continuation_2026-11-05.md)

启动后在 v9 的 `status.json`、`workflow_status.json`、`driver.log` 跟踪硬件阶段与离线阶段。`inherited_sessions.json` 为复用的完整关闭会话记录来源目录、run.json 哈希、归档清单哈希及请求数；复制元数据，硬链接不可变的捕获内容，历史记录不改写。

完整推理数据封存后，如需在同一持久化目录的 CPU 环境恢复离线阶段：

```bash
.venv/bin/python results/prioritize_four_npu_v9_20261105.py offline \
  --out results/policy_four_npu_20261105_v110_v9
```

该入口不发送模型 POST，也不执行 npu-smi 或启动引擎。必须已有 `hardware_tasks_complete.json`。正常情况下 driver 会自动接续离线阶段，无需人工启动第二份并行审计。若离线阶段被中断，需先核对并保留半成品，再恢复审计；不要并行启动第二份审计或直接覆盖不完整产物。

## 变更验证

7 项 CPU 回归通过，覆盖待审计状态不会提前通过、缺 token、重复 ID、缺请求、错误 DAG 顺序、末尾 SSE/epoch 与空账本一致性，以及离线 drain 不调用 HTTP。

另用已关闭的四卡故障诊断 14 条真实请求、74 个 step 的隔离副本运行原 `audit_replay`：完整账本、输出/命中/prefill、Dynamo 评分、HTTP 唯一接纳、依赖与性能汇总全部通过。禁止 HTTP POST 的检查未触发，证明原审计可在引擎关闭后执行。历史目录未写入测试产物。

## 已执行交接

北京时间 09:36:50，v7 Preble candidate 专项全部通过并关闭。首次 SIGTERM 把旧 driver 状态改为 CANCELLING，但下一组 weight2 仍继续执行；因此等待该短专项也完整通过、关闭后再接管，未丢弃其请求。检查点控制器按 PID/start ticks 核验旧 driver，并仅清理它已开始的新 Weka 空会话进程。旧 driver 最终因该被有意停止的后端健康检查而退出；这是调度交接，不能归因为策略门禁失败。原终态及独立 intentional_handoff_after_weight2.json 证据均保留。

北京时间 09:40:48，v8 已启动：driver PID 149596，start ticks 379938067。四个已关闭专项共 632 条请求完整保留，哈希与来源见 inherited_sessions.json；第一轮 Legacy Weka 已开始冷启动。剩余硬件任务仅三轮 Weka，共 2856 条正式请求及 24 条 warmup。

- [当前实时状态](../results/policy_four_npu_20261105_v110_v9/status.json)
- [当前整条流程状态](../results/policy_four_npu_20261105_v110_v9/workflow_status.json)
- [完整会话来源](../results/policy_four_npu_20261105_v110_v9/inherited_sessions.json)
- [检查点交接证据](../results/policy_four_npu_20261105_v110_v7/intentional_handoff_after_weight2.json)

v8 问题只发生于第一个 reset 之前：尚无任何推理请求、SSE 或 Router 状态，轻量 drain 却要求四卡已有最新事件，因此无法进入原始显式 reset。v9 仅允许这个全新空会话进入 reset，随后仍检查每卡 reset 事件、空缓存和独立物理池。4 项启动类回归验证无请求/无事件/无状态的唯一例外，以及已有请求、状态或事件时严格路径不变；原 7 项回归与 14 条已关闭真实请求的离线审计验证仍有效。

北京时间 09:47:21，v9 四卡初始 reset、空缓存及独立池检查通过；09:47:22 完成 8 条 warmup、每卡各 2 条；09:47:42 已进入 Legacy Weka 的 952 条正式回放。日志捕获与只读观察器正常。四卡优先调度已实际生效，完整 CPU 审计仍待全部三轮采集封存后执行。
