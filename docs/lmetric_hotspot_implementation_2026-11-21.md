# LMetric 两阶段热点检测与本地 14B 模型核验

2026-11-21，北京时间。实现策略名为 `lmetric-hotspot-q`。它参照本地
arXiv:2603.15202v3 §5.2 两阶段检测条件；窗口、类别深度、高命中筛选和恢复
规则为显式版本化的本地约定。作者公开实现尚未定位到该检测器，不声称与未公开
实现逐行相同。基础 `lmetric-q` 保留作消融，历史实验和冻结配置未改写。

## 判定和恢复

1. 在 `PolicyRunner` 处理每个 `Append` 时计一次到达，统计窗口内全部请求 A，
   包括短请求、无缓存命中和等待接纳的请求。调度重试不重复增加计数。
2. 类别键由块大小、前缀块数及该深度的累计前缀哈希组成。单个 Router 只服务
   一个模型/tokenizer，身份由该进程的启动模型清单限定。只匹配部分通用前缀
   不算拥有整个类别前缀。默认类别深度 1024 tokens，必须与缓存块边界对齐。
3. 在当前可路由副本 N 中确定拥有类别完整前缀的集合 M。当 `0 < |M| < N` 且
   `A_c * N > A * |M|` 时第一阶段告警；相等不告警。
4. 告警后的后续同类请求，分别比较两组最低乘法评分。
   `S=(max(queued_prefill,0)+max(input-hit,0))*(bs+1)`。
   连续 `2*|M|` 次满足 `min(S_M) <= min(S_other)`，才将本次请求从 M 分流到
   另一组的最低评分副本。其他类别的请求不打断该类确认序列。
5. 告警首次建立或副本集合/后端进程代际变化时，本次只建立告警，连续计数从 0
   开始。评分已主动分散负载则清零确认计数；告警解除也清零。
6. 分流仅作用于本次请求，成功接纳后确认计数归零，后续请求重新判断。
   全部可用副本都命中、全部不命中或未达到高命中筛选条件时，使用基础乘法评分。
   没有可路由副本时继续使用原有等待/重试机制，不向失效副本发送。
7. 检测决策先预览，只有 `apply_default_after` 成功才提交确认状态。
   缓存覆盖在各次快照间变化时会在下一次检测重判；各副本快照不是全局原子快照，
   未新增跨副本锁，也没有将预测命中表述为后端实际命中。

## 默认参数和边界

配置：[configs/lmetric_hotspot.json](../configs/lmetric_hotspot.json)。

| 参数 | 默认值 | 身份 |
| --- | ---: | --- |
| window_seconds | 60 | 本地滑动窗口；区间 `(now-W, now]` |
| prefix_tokens | 1024 | 本地固定分类深度 |
| min_hit_ratio | 0.5 | 当前请求在可路由副本中的最高预测命中率达到该值才监控 |
| max_window_requests | 100000 | 内存上限 |

参数修改须换 `profile_id`，启动时打印完整 `POLICY_PARAMETERS`。高命中筛选
不改变 A、A_c 的统计口径；本版完整维护窗口计数，用命中率门槛限制确认路径，
没有实现作者未说明细节的 top-K 采样。固定深度也不等于监控所有嵌套前缀；正式
实验应事先冻结深度，并另做深度敏感性分析。

窗口超过内存上限时，停止热点干预、回退基础评分，直至所有提前丢弃的到达
自然过期；不会用截断后的有偏样本宣称完整检测。类别失去窗口内全部请求后
删除其计数及确认状态。引擎重启使用进程 epoch 身份重置，普通缓存树 mutation
不会使确认状态每步清零。

## 使用

从 `blitz-router` 构建：

```bash
cargo +1.88.0 build --offline --locked --release -p router --bin router \
  --no-default-features \
  --features vllm-backend,radixtree-blockhash,default-hash-algo,determinent-schedule,lmetric-hotspot-q
```

沿用已有后端连接配置，路由器增加：

```text
--lmetric-hotspot-config /root/lmetric-repro/configs/lmetric_hotspot.json
--kvcache-block-size 128
```

`--check-policy-config` 可在连接服务前验证并打印参数（仍需提供 CLI 要求的
`--client-config` 和 `--model-name`）。对照组编译 `lmetric-q`。不要将旧实验中
只验算基础公式的策略审计器直接作为热点版验收器；正式实验应使用新的策略名、
清单和下述检测审计。启动时需令 `scheduling=info` 或更详细，保留到达和决策日志。

## 验证与日志

`LMETRIC_ARRIVAL` 记录全部到达及分类；`LMETRIC_HOTSPOT` 记录窗口计数、
候选评分输入、缓存拥有集合、两阶段状态、分流原因和最终选卡。独立 Python
审计器重新计算分数与状态转移，不调用 Rust 检测实现：

```bash
.venv/bin/python scripts/analysis/audit_lmetric_hotspot.py <router.log> --out <new-audit.json>
```

审计范围是记录的流量、缓存快照和策略状态，不能替代后端实际命中、完整 KV
账本或日志完备性验收。支持纯文本与 tracing JSON 格式。CPU 回归覆盖连续阈值、
覆盖边界、窗口过期、内存限制、动态缓存集合、进程代际、失败副本、重复接纳尝试、
真实策略账本以及生产队列入口。日志取证在串行测试进程执行，避免 tracing 的
并行测试 callsite 缓存干扰。

结果目录：[results/lmetric_hotspot_20261121](../results/lmetric_hotspot_20261121/)。
另有 2000 请求变化场景，覆盖流量突发、过期、缓存变化和容量保护，供独立审计。
本次没有启动 NPU 性能矩阵，尚无热点版时延收益结论。

最终验证：热点版 Router 库 80 项通过，3 项既有外部依赖测试忽略；其中热点专项
18 项通过。基础版 Router 58 项通过、3 项既有忽略，缓存树 17 项通过。独立审计器
6 项测试通过，能拒绝错误分数、错误连续计数、提前/错误分流及缺失/重复到达。
2000 请求日志重放通过，核对 1105 次告警和 231 次分流；另核对真实策略四次接纳、
一次分流。Release 参数校验通过，并拒绝未对齐前缀和未知字段。

已封存的可用二进制：
[bin/lmetric-hotspot-q](../results/lmetric_hotspot_20261121/bin/lmetric-hotspot-q)。
构建使用现有 Rust 1.88.0（锁定依赖中的 proptest 1.12 需要该版本），没有改变仓库
toolchain 文件或升级依赖。启动此二进制即可使用热点策略，基础版二进制不会自动切换。

## 14B 模型

已找到 `/models/Qwen2.5-14B-Instruct`，无需重复下载。
对官方 `Qwen/Qwen2.5-14B-Instruct` 固定 revision
`cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`，核对 8 个分片的全部字节 SHA256，
并核对 config、index、tokenizer 等 7 个必要文件的官方 blob 身份。
579 个张量均为 BF16，张量数据 29,540,067,328 字节；分片布局、索引、数据偏移、
关键架构形状和 tokenizer 往返通过。

核验脚本：[scripts/verify_qwen25_14b.py](../scripts/verify_qwen25_14b.py)。
完整身份报告：[model_integrity.json](../results/qwen25_14b_verified_20261121/model_integrity.json)。
没有修改共享模型目录，也没有加载模型或分配 NPU 显存。该模型原始配置为 32768
上下文；以后沿用长 Weka 时还需配置 YaRN 并重新评估 KV 内存、并发和最长请求，
不能直接沿用 7B 的 4096 块配置。
