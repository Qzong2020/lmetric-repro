# 四卡六节点 Goodput 无卡准备验收

2026-12-01 UTC。CPU 阶段使用本地 tokenizer、真实 Blitz Rust 二进制和四个环回 HTTP Mock。Ascend 引擎、14B 权重加载和旧 CPU 仿真均保持停用。本次真机矩阵以 LMetric 为唯一对照，分别评估 M1-Cancel、M2 和两者组合。

## 本地复现证据

| 项目 | 核对结果 |
| --- | --- |
| 四卡 910B2 流水线 | [Trace B 四卡配置](four_npu_trace_b.md)、[Trace B 真机结果](four_npu_trace_b_results.md)、[四卡重置与会话验收](four_npu_hardware_first_2026-11-05.md)、[四卡历史执行脚本](../scripts/four_npu/experiment.py)。 |
| 历史六节点归档 | [method.json](../results/multi_agent_queue_20261029T092040Z/method.json)、[launch.py](../results/multi_agent_queue_20261029T092040Z/delivery_source/launch.py)、[run.py](../results/multi_agent_queue_20261029T092040Z/delivery_source/run.py) 和 [intended_config.json](../results/multi_agent_queue_20261029T092040Z/intended_config.json) 一致指向 **Qwen2.5-7B-Instruct**。复用 64 个 [root_tasks.json](../results/multi_agent_queue_20261029T092040Z/root_tasks.json)，以及规划、三个并行执行、汇总、评审的因果依赖和 64/128/128/128/96/64 token 预算。 |
| 到达率 | [旧容量](../results/multi_agent_queue_20261029T092040Z/capacity.json) 为 58 个任务 / 60 秒，即 0.9667 tasks/s。0.7733 / 0.8700 / 0.9667 / 1.0633 tasks/s 属于 7B。14B 脚本先测共同的 LMetric 完成吞吐参考，再计算 80% / 90% / 100% / 110%。 |
| 14B 权重 | `/models/Qwen2.5-14B-Instruct`，BF16，8 个 safetensors 分片，归档 revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`。[模型完整性证据](../results/qwen25_14b_verified_20261121/model_integrity.json) · [历史 14B 四卡驱动](../scripts/weka_four_npu/run_14b.py) · [14B profile](../results/qwen25_14b_weka_swe_20261123/frozen_profile.json) |
| CANN 与设备 | `source /usr/local/Ascend/cann/set_env.sh`，本地指向 CANN 9.1.0，并设置 `ASCEND_HOME_PATH`、`ASCEND_TOOLKIT_HOME`、库和 Python 搜索路径。由 `.venv/bin/python` 加载仓库内打过 KV journal 补丁的 vLLM，本地包元数据为 vLLM-Ascend 0.23.0、torch-npu 2.10.0.post4。每个进程分别设置 `ASCEND_RT_VISIBLE_DEVICES=0/1/2/3` 的一个逻辑值，脚本按本次分配用 `npu-smi` 对账 EngineCore PID 和物理卡。 |
| 本轮启动参数 | 4 个独立 Replica，TP=PP=DP=1，BF16、同步 eager、prefix cache、chunked prefill。模型上下文 8192、每卡最多 8 序列、2048 批次 token 沿用六节点参数。显存比例 0.92、1056 KV blocks 取自历史 14B profile，block/hash 均为 128。引擎端口 18781–18784，网关 18790，并发 256，端点均绑定环回。该 14B 短上下文与并发组合由冒烟核对实际生效值。 |
| Prefix Cache reset | 开启 `VLLM_SERVER_DEV_MODE=1` 后调用 `POST /reset_prefix_cache`。HTTP 200 可能伴随内部 reset 失败，驱动同时验收原生 reset 成功、空映射，以及 Rust 应用同一步 journal 后的零请求账本和空缓存。首次 reset 发出初始 journal。每组间复用副本并重置，切换编译策略时启动新会话。[本地 reset 路由](../engines/vllm/vllm/entrypoints/serve/dev/cache/api_router.py) |
| 取消与 KV 驱逐 | 本地 vLLM 的 completions 路由使用 `with_cancellation`，`AsyncLLM.generate` 在断开时调用内部 abort。旧 LMetric journal 的 abort 需要重启会话。新独立启动器把原生 scheduler 停止转成 Stop ACK，另提供实验专用 `POST /lmetric-goodput/abort/{id}`。冒烟默认只走 TCP 断连，单独测定引擎是否提前停止。KV journal 发布实际 insert/remove/reset，内部 `evict_blocks` 可更改缓存映射，现有 HTTP 服务未提供每请求驱逐提示接口。[KV journal 验收](kv_event_journal_validation.md) · [原生取消源](../engines/vllm/vllm/v1/engine/async_llm.py) |

## 实现与校准

- M1 以客户端发出 POST 后 250 ms 的首 token 截止和首 token 后 `(output_budget - 1) × 80 ms` 的末 token 截止触发 DOOMED。Cancel 立即关闭已发的同任务 SSE，并拦截后续节点。日志区分拦截、主动关闭、HTTP 错误、引擎错误、协议错误和传输错误。25 秒用于联合达标统计。
- Milestone A 的 7B 线性步时以 ms 为单位。decode 系数为 `[59.6995, 0, 0.22943]`，prefill 为 `[57.2853, 0.62390, 2.71795, 0, 0.024387]`。输入项在源码中分别按解码数、上下文 / 1024，以及未命中 token / 128、prefill 数、decode 数、上下文 / 1024 缩放。[mock_profile.json](../go/slo-aware-agent-serving/results/task-goodput-milestone-a/mock_profile.json) · [步时特征](../go/slo-aware-agent-serving/src/slo_aware_agent_serving/task_goodput/mock_backend.py)
- M2 继承 B.5 的 `1.08 × 估计 + 12 ms` 守门，并以实际 KV journal 的前缀命中和路由器排队、在飞、待 prefill 状态估计延迟。首选最深命中副本在 250 ms 内时 Pack，否则选预算内最快副本，所有卡超预算时最小化排队和未命中 prefill 之和。14B 使用实测 TTFT 的约束线性拟合，安全边际至少 12 ms。样本矩阵秩不足时，用实际步时缩放 Milestone A 系数并作为弱先验。系数通过 `LMETRIC_M2_COST` 或驱动的 `--cost-config` 指定。B.5 六节点复合项使用 Demote，因此报表将 Cancel + M2 历史格留空。[B.5 原始参数与结果](../go/slo-aware-agent-serving/results/task-goodput-milestone-b5/six_node.json)

## 文件与构建

| 文件 | 用途 |
| --- | --- |
| [run_six_node_4npu_goodput.py](../scripts/run_six_node_4npu_goodput.py) | 六节点 DAG、开放环到达、M1 状态机和请求及任务 JSONL。 |
| [lmetric_m2.rs](../blitz-router/router/src/scheduler/policies/lmetric_m2.rs) | 独立 M2 策略、结构化决策日志、四个路由单测。 |
| [mock_4npu_sse_backend.py](../scripts/mock_4npu_sse_backend.py) | 4 个 CPU 副本的 HTTP、逐 token SSE 和 KV journal，支持热点延迟和连接断开观测。 |
| [summarize_4npu_goodput.py](../scripts/summarize_4npu_goodput.py) | 主指标、接线指标和 B.5 对账，输出 Markdown 与机器可读 JSON。 |
| [launch_six_node_4npu_engine.py](../scripts/launch_six_node_4npu_engine.py) | Ascend 运行参数、原生停算和 reset 取证。 |
| [run_four_npu_goodput.py](../scripts/run_four_npu_goodput.py)、[run_four_npu_goodput.sh](../scripts/run_four_npu_goodput.sh) | 构建、CPU Mock、Ascend 冒烟、容量和时延标定、四档矩阵与进程回收。 |
| [vllm_http.rs](../blitz-router/router/src/engine/vllm_http.rs)、[policy_runner.rs](../blitz-router/router/src/scheduler/policies/policy_runner.rs)、[dsl_runtime.rs](../blitz-router/router/src/scheduler/policies/dsl_runtime.rs) | 实验开关控制的 TCP 断连传播、关闭竞态处理、M2 提交时重核 guard 输入。 |
| [client.rs](../blitz-router/router/src/engine/client.rs)、[kv_journal.rs](../blitz-router/router/src/engine/kv_journal.rs)、[main.rs](../blitz-router/router/src/main.rs)、[policies/mod.rs](../blitz-router/router/src/scheduler/policies/mod.rs)、[state.rs](../blitz-router/router/src/scheduler/state.rs)、[kvcache.rs](../blitz-router/router/src/scheduler/kvcache.rs)、[block_hash.rs](../blitz-router/radixtree/src/block_hash.rs) | 两个特性构建中的作用域、条件编译及显式原始指针引用，消除继承的编译警告。 |

`lmetric` 用现有 `lmetric-q` 编译特性，基准评分、基准源码和旧六节点脚本的 SHA-256 核验一致。新实验入口显式启用断连处理。Rust 1.88 离线模式下，两种特性的 `cargo build --release` 和 `cargo test` 均通过，编译器警告和错误均为 0。LMetric 58 通过、3 条既有外部依赖测试跳过，M2 36 通过，含 Pack、热卡 Split、KV Fallback 和 Cold 测试。额外的 radixtree 单测 17 条通过。[编译和测试日志](../results/four_npu_cpu_20261201/verification/release-and-tests.log) · [radixtree 测试日志](../results/four_npu_cpu_20261201/verification/radixtree-tests.log) · [基线源文件指纹](../results/four_npu_cpu_20261201/verification/baseline_source_sha256.txt)

## CPU HTTP SSE 验收

| 组合 | 处理任务 | 六节点完成 | 25s 联合达标 | 非预期错误 | TTFT 违约 | M1 拦截 / 取消 | Mock TCP 断连 / Stop ACK | Pack / Split / Fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LMetric | 16 | 16 | 8 | 0 | 18 | 0 / 0 | 0 / 0 | — |
| LMetric + M1-Cancel | 16 | 0 | 0 | 0 | 16 | 32 / 48 | 48 / 48 | — |
| LMetric + M2 | 16 | 16 | 13 | 0 | 3 | 0 / 0 | 0 / 0 | 85 / 10 / 0 |
| LMetric + M1-Cancel + M2 | 16 | 14 | 14 | 0 | 2 | 4 / 6 | 6 / 6 | 80 / 11 / 0 |

四组全部到达终态，计 64 个任务。热点对照中 TTFT 违约从 18/96 降到 3/96。M2 有 10 次将有前缀命中的忙 Replica 0 分到空闲副本，组合组有 10 次。两组共 54 个在飞取消逐一匹配 Mock TCP 断连和 Rust Stop ACK。热点注入下单独 M1 组的 16 个任务以预期取消终止。进程退出后五个监听端口均可重新绑定。

[完整指标和 B.5 对账](../results/four_npu_cpu_20261201/accepted/four_npu_report.md) · [机器可读指标](../results/four_npu_cpu_20261201/accepted/four_npu_report_metrics.json) · [端口回收证据](../results/four_npu_cpu_20261201/accepted/mock_cleanup.json)

独立 HTTP SSE 探针验证 2-token 请求的 80 ms 平均 TPOT 截止，记录超时继续、超时 Cancel、HTTP 503 和 SSE 引擎错误四种行为。[探针日志](../results/four_npu_cpu_20261201/verification/client_slo_and_errors.log)

## 评审后执行

以下两段使用已经编译的二进制。仅查看启动配置可执行 `scripts/run_four_npu_goodput.sh plan`。

```bash
# ① 14B 冒烟。100% 档四种组合，各 16 个任务
scripts/run_four_npu_goodput.sh smoke --out results/four_npu_14b_smoke
.venv/bin/python -m json.tool results/four_npu_14b_smoke/native_disconnect.json
```

冒烟并行拉起四张卡，核对有效 profile 后预热和清缓存。断连探针拿到首 token 就关闭 SSE，校验同一请求在预算 128 token 耗尽前被原生 scheduler 移除，并检查 Rust Stop ACK。容量标定默认持续发起 60 秒，取中间 30 秒完成数，要求四卡各有至少一半原生 step 观察到 waiting，样本不足时以 48 个活跃任务重试。文件 `arrivals.json` 和 `m2_cost.json` 固化容量和时延系数。

```bash
# ② 全量矩阵。4 档 × 4 组，每组 64 个任务
scripts/run_four_npu_goodput.sh matrix --out results/four_npu_14b_matrix \
  --reuse-smoke results/four_npu_14b_smoke
```

每组都等待请求终态与清空账本，再验收 4 个 prefix cache reset。矩阵汇总写入结果根目录下的 `four_npu_report.md`。`startup.json` 记录实际启动与预热耗时。首次真机冒烟待验证四卡从冷启动到首批流量的耗时、14B 短上下文的实际显存和吞吐，以及 TCP 断连到原生停算的延迟。KV reset 行为已有历史真机证据，本次硬件会话由冒烟逐卡确认。
