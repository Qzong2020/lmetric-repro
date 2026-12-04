# SWE-bench 无卡准备

试验数据来自固定版本的 SWE-bench Verified test 集。先选定 astropy、matplotlib、scikit-learn 和 sympy，再按固定 SHA256 排序从每个仓库选 5 题。任务清单包含题目、基线提交和镜像引用。Agent 使用固定的 mini-swe-agent v2.4.6 源码及其文本动作模板。

- [官方来源和 SHA256](../../data/swebench_cpu/sources.json)
- [20 题清单](../../results/swebench_cpu_20261122/pilot_tasks.json)
- [当前容器环境检查](../../results/swebench_cpu_20261122/environment.json)

客户端使用 14B 的本地 Jinja 模板渲染完整对话，然后以一条消息发给 `chat-template-mode=none` 的 Router。确认 Rust Router 读取的提示词与客户端 token 数一致。请求沿用后端启动时的采样参数。工具命令、结果、时钟、模型调用和各次 HTTP 尝试保存在同一个事件文件，另导出原始请求、调用依赖、父请求结束后的间隔和观测输出长度。模拟产物带有 `provenance=mock` 标记。

在仓库根目录重跑无卡联调时，为目录参数选择新的输出路径。

```bash
export PYTHONPATH="data/swebench_cpu/python_deps:data/swebench_cpu/mini-swe-agent-a83fcae82d2a08f0ee0c688f9d137b3566c097f8/src"
export MSWEA_GLOBAL_CONFIG_DIR="$PWD/data/swebench_cpu/agent_config"
export MSWEA_SILENT_STARTUP=1
.venv/bin/python scripts/swebench_cpu/smoke.py \
    --pilot results/swebench_cpu_20261122/pilot_tasks.json --out results/new_agent_smoke
.venv/bin/python scripts/swebench_cpu/router_smoke.py \
    --replay results/new_agent_smoke/completion/replay.json \
    --router results/lmetric_hotspot_20261121/bin/lmetric-hotspot-q --out results/new_router_smoke
```

`prepare.py --out <已创建的空目录>` 可重建任务清单和两份 Weka 核验报告。读取 Parquet 需 PyArrow 22.0.0。上面的 `python_deps` 包含本机 ARM64 二进制包。换到 x86 主机时按平台安装依赖并在 `PYTHONPATH` 加入同一 Agent 归档解包后的 `src`。

有可用 Docker 环境和模型端点时，`run_task.py` 以单任务方式接入试验清单。参数说明见 `--help`。任务镜像需要能在执行机上启动，执行机需要读取同一份 tokenizer；模型端的 Router 使用 `chat-template-mode=none`。Runner 默认每题最多 40 次模型调用、每次最多 2048 输出 tokens，单次模型请求超时为 180 秒。官方补丁评分是额外的评测步骤。当前环境的 Docker 实跑和官方评测均待验证。

截至 2026-11-22，固定的 Weka 952 条请求中，928 条的输入加输出超过 32,768 tokens。最长的一条为 118,677 tokens，14B BF16 的单副本理论 KV 约需 21.75 GiB，另有 27.51 GiB 权重及运行开销。旧配置的 4096 块会占约 96 GiB KV。前缀重复来自轨迹本身，真实命中还取决于路由、缓存容量及驱逐。

历史时延分解覆盖 8 组、共 64 个工作流实例。按请求依赖从最后完成的请求逐步回溯至最后完成的父请求。4 请求/秒档，关键链上仅负载和基础 LMetric 的 TTFT 分别为 22.00 和 46.18 分钟，首末 token 间隔分别为 43.93 和 38.40 分钟。TTFT 包含排队、预填充和反馈传输。正式组原生队列均只有抽样证据，旧运行曾单独观察到 Router 消费结束 SSE 事件的积压，无法把它换算成此批 TTFT 的贡献。

- [14B 上下文与前缀报告](../../results/swebench_cpu_20261122/weka_14b_context.json)
- [历史时延复核](../../results/swebench_cpu_20261122/weka_timing_audit.json)
- [Agent 模拟验证](../../results/swebench_cpu_20261122/agent_smoke/summary.json)
- [实际 Router 与 CPU 后端联调](../../results/swebench_cpu_20261122/router_smoke_verified/summary.json)
