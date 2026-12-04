# Weka 四卡新批次与 Dynamo 修复并行记录

最新安排：已按用户要求改用[共享600秒预算的抽样审计](weka_sampled_audit_2026-11-09.md)，当前批次为 `results/weka_sampled_20261109`。先前完整审计与等待控制器均已停止，已封存基线完整保留。下文为历史记录。

后续调度更新：用户已取消多轮R搜索，保留当前仅负载完整会话，改为R=4、1.5R=6的统一参考负载。自动交接已设置，当前有效安排见[单参考方案](weka_single_reference_2026-11-09.md)。下文保留原启动协议背景。

2026-11-09（北京时间）。用户要求同时修复 Dynamo、在四卡执行 Weka 实验。Dynamo CPU 修复和发布已完成；新的四卡 Weka 已实际运行，当前为仅负载校准阶段，正式矩阵仍为 0/8。

## 已启动任务

- 结果目录：`results/weka_formal_20261109`。
- 北京时间 20:56:03 启动独立进程 driver，PID 93909，start ticks 562522331。
- 当前物理卡 3/4/5/6，均为 Ascend 910B2 64 GiB，逻辑映射 0/1/2/3。启动前四卡无推理进程；实际运行对象逐卡核验。
- 本地 Qwen2.5-7B-Instruct 的全部 14 个模型/配置/tokenizer 文件已重新验证 SHA256。
- 四卡启动、初始空缓存、独立物理池、8 条预热均通过；北京时间 20:57:46 开始第一轮 Weka `cal_0`，名义 4 请求/秒。
- 每轮保留 952 条请求、8 个完整工作流、原完整输出预算与父子依赖。DAG 决定子请求实际释放时刻，名义速率不等于真实发送速率。

## 运行顺序

1. 仅负载策略以 4 起步，按原先固定规则倍增或减半找到原生 waiting 的负/正端点，再做两次二分；每个校准点均完整回放、关闭、审计后才能用于 R。
2. 校准后再次核验并冻结已修复 Dynamo Release 版本。Preble 固定 `legacy-a800`；候选配置没有根据此次结果重新选择。
3. 四策略（仅负载、LMetric、Preble、Dynamo）在共同 R 和 1.5R 各独立冷启动回放一次，共 8 组。正式组先连续采集并封存，全部推理关闭后做完整 CPU 审计。
4. 只有每组原始输出、评分、命中/prefill、KV/独立物理池、原生队列、唯一接纳、依赖、关闭后重放和解压哈希全部通过，才生成最终完成标记。采集完成始终显示待审计。

本次是包含全量观测开销的新版本 Weka 比较。共享 SSE/KV journal 的性能路径尚未优化，不能据本次运行声称反馈积压已解决。Dynamo 官方 300 秒过期语义保留；本轮修复的是过期记录、独立审计及迟到首 token 回调。

用户要求并行推进，因此 Dynamo 开发/编译与首轮校准部分重叠。该条件写入协议，另保存 host CPU/内存/进程和 NPU 采样。校准 R 是这一运行条件下有限轨迹的排队观察值，不声称硬件最大稳定吞吐；正式组开始前修复构建已结束。

## 修复和验证

- Dynamo：42 项 Release Rust 测试、23 项 Python 审计测试、6 个权重各 2000 次独立 oracle 均通过。
- 最终审计器对历史 Weka 的 960 次评分/接纳/释放、3840 个编号状态事件、6 次实际过期及全部输入前缀身份重放通过。这个结果不替代旧批次未完成的完整 SSE/KV 验收。
- 新基线 Release 回归：仅负载 33 通过，LMetric 58 通过（3 项既有忽略），Preble 52 通过；三种二进制均重新构建并冻结。
- 新运行器 7 项回归通过，覆盖末尾状态、输出完整性、请求唯一性、依赖顺序和禁止提前计入完成组。
- 修复发布 130 个冻结文件、基线 74 个公共源码/依赖已独立复核，公共源无差异。旧实验结果未改写。

## 状态与入口

- [实时状态](../results/weka_formal_20261109/status.json)
- [运行日志](../results/weka_formal_20261109/driver.log)
- [独立只读观察状态](../results/weka_formal_20261109/monitor_status.json)
- [冻结协议](../results/weka_formal_20261109/protocol.json)
- [基线 Release 清单](../results/weka_formal_20261109/baseline_release_manifest.json)
- [Dynamo 修复报告](dynamo_expiry_repair_2026-11-09.md)
- [Dynamo Release 清单](../results/dynamo_expiry_repair_20261109/release_manifest.json)
- [运行器](../scripts/weka_four_npu/run.py)

任务采用独立进程组、15 秒心跳和独立只读监视器，聊天结束后仍可继续。进程无法跨容器销毁存活；查看进度时同时核验 PID/start ticks 和心跳，不把遗留 RUNNING 当作存活证据。失败停止并保留现场，不在同一目录直接重新发送部分请求。

当前批次已经 launch，不要再启动第二份相同任务。未来新批次需使用新输出目录及重新冻结的 Release 清单：

```bash
.venv/bin/python scripts/weka_four_npu/run.py prepare --out results/<new_run>
.venv/bin/python scripts/weka_four_npu/run.py launch --out results/<new_run> \
  --dynamo-release results/dynamo_expiry_repair_20261109
```

prepare 要求新目录内已有通过回归的基线 Release 构建、二进制与源码清单，不能把旧调试二进制放入冒充。所有旧 Trace B/Weka 进度继续保留原版本身份。
