# Preble / Dynamo：CPU 阶段实施与验证报告

日期：2026-11-03（北京时间）  
状态：本轮 CPU 开发与验证已完成；Ascend 代价校准、NPU 实测与多副本性能验收待硬件。

## 1. 本轮完成内容

1. 保存修改前 14 份源码/依赖文件、各自 SHA256、原有工作区 diff 和 commit，保留用户既有修改。没有提交或重置仓库。
2. 新增版本化 JSON 配置、严格校验和启动参数输出：
   - Preble：legacy prefill 模型选择、prefill 缩放、解码秒/token、固定预期输出长度。
   - Dynamo：评分 overlap weight。
   - 默认参数与旧版一致；参数修改须使用新 profile ID；拒绝未知字段、缺失字段、不支持的 schema、非法数值及读取失败，禁止静默回退。
   - `--check-policy-config` 在读取 tokenizer 或连接后端之前检查并输出参数。
3. 修复 Preble 聚合边界：不可路由副本的缓存不得决定可路由副本使用缓存分支还是成本分支。
4. 澄清 Dynamo 的 `decode_blocks` 实际是所有在途请求的逻辑上下文 token 除以块大小的代理，包含 queued/prefill。保留当前声明的公式，权重进入冻结观测快照，未新增共置评分公式。
5. 新增独立 Python 评分审计、真实 Rust 策略 CPU 差分检查、配置检查驱动及未执行的 Ascend 校准采样模板。

## 2. Preble 缺陷的证据与边界

最小反例：副本 0 不可路由但残留完整命中；可路由副本 1/2 均无命中。副本 1 历史请求少但预估工作量大，副本 2 历史请求多但工作量小。

原逻辑计算全局最大命中时包含副本 0，因而使 1/2 进入缓存分支，并按历史请求数偏向副本 1。修复后仅可路由副本参与聚合，进入成本分支，选择副本 2。

该反例通过直接注入异常状态构造。生产 `invalidate_kv` 通常还会清除路由树，因此本修复是额外的防御性保证；没有证据表明已完成的历史实验触发过此问题，不能据此宣称旧实验性能结果错误。

确定性回归：`unavailable_cached_replica_does_not_change_preble_branch`。随机差分首次失败的日志保留在结果目录 `preble_cpu_validation.log`，最终通过记录位于 `checks_final/preble-q_tests.log`。

## 3. 评分输入语义审计

| 字段/函数 | 代码中的实际含义 | 解释限制 |
| --- | --- | --- |
| `bs` | Router 已接纳且尚未退出账本的请求数 | 包含尚未开始的请求，不等于引擎原生 running |
| `waiting_reqs` | Router 接纳后尚未收到完成 prefill 阶段输出的请求数 | 不等于引擎原生 waiting，分块 prefill 中也可能仍计入 |
| `prefill_tokens` / `queued_tokens` | 按预测命中接纳、由实际工作与命中修正扣减的剩余未命中 prefill 工作 | 是逻辑工作账本，不是精确原生等待队列长度 |
| `all_tokens` | 在途请求的完整逻辑输入加已累计生成 token | 包含排队和 prefill；共享前缀按请求重复计数；完成/取消后释放 |
| `hit_blocks` | 该请求在副本路由缓存树中的完整前缀块数 | 只覆盖完整块；来自路由快照，不是对未来实际命中的保证 |
| `new_tokens` | 输入长度减已命中完整块的 token 数，饱和减法 | 逻辑新增 prefill 工作 |
| `new_blocks` | 输入块数向上取整后减命中块数 | 块边界与浮点 prefill 块工作量不同 |
| `decode_blocks` | `floor(all_tokens / block_size)` | 旧版逻辑上下文代理，非唯一物理 KV 占用、非 decode-only |
| `preble_load` | 历史窗口中的请求项数 | 不是当前在途数量 |
| `preble_cost` | 历史窗口中各接纳请求的 prefill+预计 decode 代价之和 | 目前仍为 legacy 代理模型，不是当前卡上的实测剩余执行时间 |

Dynamo 的字段代理和共置部署角色差异已经明确，但“是否应换公式”仍需固定上游版本与部署对照、独立开发集及真实 NPU 测量。未把语义差异直接认定为算法错误。

## 4. 验证结果

| 编译特性 | Rust 通过 | 既有忽略项 |
| --- | ---: | ---: |
| `preble-q` | 50 | 0 |
| `dynamo-q` | 36 | 0 |
| `join-shortest-weight-q` | 31 | 0 |
| `lmetric-q` | 56 | 3 |

- 以上测试均使用锁定依赖、离线编译。LMetric 的 3 项为测试自身声明的忽略项，未通过取消 ignore 启动硬件或数据相关测试。
- 实际 Preble DSL 策略通过 2,000 组状态；Dynamo 在权重 0.25、0.5、1、2、4 下各通过 2,000 组状态，共 12,000 次状态/权重组合，无差分不一致。
- 覆盖 16/128-token 块、部分块和长上下文、失效副本、全部失效、Preble 分支与历史成本、默认接纳后的四字段账本增量。CPU 状态是构造数据，不是在线服务或性能证据。
- 命令行对两种目标策略各验证默认/显式 legacy/自定义三类有效配置，并拒绝六类无效或缺失文件情形；只检查配置，不读取模型或启动后端。
- Python 独立评分的 5 项测试通过，包含错误选择、缺失证据、重复候选、块边界、权重改变和阈值等负例。
- 既有 Trace B 完整正式快照：Preble 1,024 条、Dynamo 1,024 条，独立重算后无选择不一致。导入器核验已知旧版二进制 SHA256；未知或带新参数记录的运行会拒绝按旧默认值解释。
- Preble 历史回放复核的是记录下来的成本、负载、分支与选择，不是完整重建原历史成本窗口；不能作为代价模型准确性的证明。

## 5. 额外发现与保留记录

额外尝试的 `dynamo-po-q` 预填充公式变体能够编译，但其两个 KV 协议测试失败：当前后端能力白名单未包含该 feature。本任务前后 `vllm_http.rs` 字节一致，失败对应既有未支持路径。

本轮原定目标为已有正式矩阵中的 `dynamo-q`，没有扩大能力白名单或将该变体标为已完成。该变体的两个失败完整保留于 `checks_v2/dynamo-po-q_tests.log`。最终四策略通过范围见 `checks_final/`。

开发中 DSL 不允许任意权重 getter 调用的编译失败也已修正：将冻结权重纳入 `Observation`，保持评分体使用快照字段的方式。早期失败日志保留，最终验证使用修正后的源码。

## 6. 使用方法

从项目根目录运行。每次选择新的输出目录，避免覆盖检查证据。

```bash
python3 scripts/policy_cpu/run_checks.py --out results/policy_cpu_checks_<new_id>
python3 -m unittest discover -s scripts/policy_cpu -p 'test_*.py' -v
python3 scripts/policy_cpu/replay_audit.py \
  --source results/weka_trace_b_compare_20261030T170218Z \
  --out results/policy_cpu_replay_<new_id>
python3 scripts/policy_cpu/prepare_calibration.py \
  --out results/policy_calibration_plan_<new_id>
```

本轮构建的两个检查二进制位于结果目录 `checks_final/router-preble-q`、`checks_final/router-dynamo-q`。例如：

```bash
results/preble_dynamo_cpu_repair_20261103T061147Z/checks_final/router-preble-q \
  --model-name cpu-config-check --client-config /unused \
  --preble-cost-config configs/policy_ports/preble_legacy_a800.json \
  --check-policy-config
```

配置文件：

- [Preble legacy 配置](../configs/policy_ports/preble_legacy_a800.json)
- [Dynamo legacy 配置](../configs/policy_ports/dynamo_legacy_weight1.json)

当前支持的 prefill 模型仍是 legacy A800/V100/A6000。缩放参数只改变旧模型的比例，不能修正其形状；本轮没有虚构 Ascend 系数，也没有把旧模型换个名字当作 Ascend 实测 profile。今后是否需要新查表/分段模型，应由真实采样和留出误差决定。

## 7. 待硬件与后续接入事项

1. 校准模板有 84 个稀疏条件、各 3 次，共 252 条待执行试验记录，已标记 `not_run`，实测列均为空。development/holdout 按上下文长度分组；正式采样前还需冻结输入内容与请求分组，避免模板泄漏。
2. 先完成可靠任务托管、阶段计时定义和观测开销验证。若只能获得客户端 TTFT，不得当作纯 prefill 时间拟合。
3. 单卡实际测量后拟合/验证 prefill 代价与 decode 估计，必要时新增有严格适用范围和硬件/模型身份绑定的实测 profile。
4. 对旧版 Dynamo 做独立开发集权重选择；若修改公式，另建共置变体及说明。CPU 随机状态不用于选择性能最优权重。
5. 接入新版本正式实验时，更新运行清单与版本化审计以读取冻结参数。现有 `scripts/multi_agent_queue/run.py::policy_audit` 仍按旧权重/阈值审计，不能直接用于自定义配置。独立历史回放工具也明确仅支持已知 legacy 运行。
6. 新增配置类型包含 schema/profile 身份，但未实现实测 profile 的模型/设备兼容校验；在目前仅提供 legacy 代理配置的情况下，启动记录明确标为未经过 Ascend 校准。启用实测 profile 前必须补齐绑定与验证。
7. 最后补两副本路由和四卡目标环境验证、完整 Weka 952 请求审计，再冻结正式比较。旧源码快照、旧二进制、原 Trace B 结果和 Weka 失败目录全部保留。

## 8. 本轮产物

结果目录：[preble_dynamo_cpu_repair_20261103T061147Z](../results/preble_dynamo_cpu_repair_20261103T061147Z)

- `source_before/`、`source_before_sha256.json`、`existing_changes_before.diff`：修改前证据。
- `cpu_repair_only.diff`：相对本轮开始快照的补丁，不混入之前的工作区修改。
- `source_after/`、`source_after_sha256.json`：交付源码与脚本快照。
- `checks_final/checks.json`、`cpu_checks_complete.json`：最终 CPU 验证记录。
- `replay_v2/historical_decision_audit.json`、`historical_input_sha256.json`：历史决策审计与输入哈希。
- `calibration_pending/`：未执行的采样计划和 CSV 模板。

[完整修复方案](preble_dynamo_ascend_repair_plan_2026-11-03.md)中，S1 的 CPU 配置化和本轮 S3 字段审计已推进；S0 的完整上游版本对齐、S2 的实测模型、S4 的真实硬件验收和 S5 的新正式矩阵仍未完成。
