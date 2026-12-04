# 四卡真实 Trace B 对照结果

2026-10-27，北京时间。正式矩阵执行约12:09–13:35。**已完成本地 Qwen2.5-7B-Instruct 的四卡对照：36组、2304条正式请求，全部成功，实际token、缓存、工作量和账本核验通过。** 基础LMetric避免了本地纯缓存策略的集中排队，但相对Round Robin和仅负载策略，本窗口没有显示稳定的整体性能优势。

模型下载已按用户更正停止。所有正式推理均使用现有 `/models/Qwen2.5-7B-Instruct`，没有使用未完成的Qwen2权重片段，也没有将本次数据标作Qwen2-7B结果。完整方法、修改、官方接口审计、统计定义及与Figure22(b)的差异见[方法说明](four_npu_trace_b.md)。

## 完成范围和证据

正式结果根：[`local_qwen25_four_npu_fixedkv_20261027_3xj4449b`](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/)。

- 四张910B2，每卡独立模型实例，TP=PP=DP=1；block/hash=128、每卡16并发、8192上下文、2048-token调度预算、同步eager。根据实际显存评估，将原本略有差异的4114/4115块统一固定为4096块、28 GiB KV，四卡运行对象逐一核实。
- 复用Trace B文件顺序前64条，保留秒级到达时间、输入/输出长度和匿名输入前缀关系。每轮54391输入tokens、6745输出tokens，4条请求的输出长度为1；不裁剪请求。Python tokenizer、Router所用Rust tokenizer及16→128完整块转换均通过检查。
- 4策略×3到达速率×3独立会话重复，共36组。每个策略/重复重新启动四实例，统一16请求预热，每组测量前四卡排空、清缓存并等待Rust确认；三档到达速率约2.022/6.320/12.640 req/s。
- 正式输入总量1958076 tokens、输出242820 tokens；另192条会话预热请求不计入结果。TPOT对2160条输出长度大于1的请求有定义，144条单token输出保留为空。
- [独立审计](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/independent_audit.json)直接从原始客户端时钟和后端实际token/hit/work重算结果，使用NumPy线性分位数核对全部36组；核验48个独立engine epoch、生成长度、命中与prefill闭合，以及各组四副本最终账本归零。
- 2304/2304请求HTTP成功、流完整、无超时；失败率0%。该口径针对正式请求，不把前期调试失败或主动关闭时的日志警告算作请求失败。结束后四卡均恢复无推理进程、Health=OK。

## 高档结果

表内时延、吞吐为三次独立重复的均值±样本标准差；命中率来自实际首次PREFILL命中tokens除以输入tokens。

| 策略 | TTFT ms | TPOT ms | 输出token/s | 实际KV命中率 |
| --- | ---: | ---: | ---: | ---: |
| Round Robin | 122.38 ± 1.73 | 62.37 ± 0.43 | 99.25 ± 1.43 | 28.24% |
| 仅负载 | 120.34 ± 3.01 | 62.12 ± 0.50 | 98.89 ± 5.31 | 28.24% |
| 仅缓存亲和 | 5109.87 ± 22.85 | 65.49 ± 0.56 | 93.08 ± 1.02 | 33.65% |
| 基础LMetric | 122.48 ± 2.51 | 62.63 ± 0.70 | 97.23 ± 2.21 | 29.73% |

全部12种策略/负载组合的TTFT、TPOT、端到端P50/P95/P99、吞吐、命中和失败率见[完整表](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/report_final/comparison_table.md)；36次逐轮数据见[CSV](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/report_final/runs.csv)，含三次重复原值的[JSON](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/report_final/comparison.json)保留了波动信息。

## 如何解释

**纯缓存的高命中没有转化为低时延。** 作者本地 `most-hit-q` 在并列时取最后一个候选；本轮每次64条请求全部集中到第4副本，其余实例保持空闲。中档原生waiting峰值为23，高档为39，三次重复一致；相应平均TTFT约3.15秒和5.11秒。这个结论针对该确定性并列实现，不能推广为所有缓存感知路由或论文完整llm-d基线的表现。

**基础LMetric增加少量命中，但没有稳定胜过负载均衡。** 高档实际命中比仅负载高约1.49个百分点，实际prefill工作量约少2.1%；TTFT却是122.48 vs 120.34 ms，输出吞吐97.23 vs 98.89 token/s。Round Robin和LMetric的TTFT几乎相同。三次小样本、有限窗口下不做显著性或普遍收益声明。

**最高到达率并未使三种均衡策略进入持续排队区间。** 高档Round Robin、仅负载、LMetric的原生waiting峰值均为0，running峰值分别12、12、13，低于每卡16并发上限。故“高档”仅表示本次最高到达速率，不能称为这些策略的饱和测试。吞吐窗口包含最长1161-token输出的排空时间，也不是模型服务的饱和容量。

**缓存压力也有限。** 正式会话及共同预热未出现cache_remove驱逐，组末单卡缓存映射最多303个，远低于4096块。不能据此判断长轨迹、缓存淘汰或历史热点迁移时的路由收益。allocator的free队列包含无活动引用但仍缓存的块，不将“非free块数”误当成缓存映射数。

**保留离群与到达误差。** 纯缓存低档三轮TTFT均值分别446.5/130.0/131.9 ms，首轮明显偏高；现有证据不足以唯一归因为JIT或主机调度，未删除该轮。最大到达迟到42.46 ms，发生在第二次Round Robin高档；全部逐请求计划与实际时间保留。细小策略差异不宜作因果解释。

## 图表与统计阅读

![真实轨迹时延CDF](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/report_final/latency_cdf.png)

[CDF PDF](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/report_final/latency_cdf.pdf)。TTFT横轴使用对数刻度，端到端横轴为秒；不与原图线性坐标直接叠加。

![吞吐、实际命中和失败率](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/report_final/throughput_cache_failures.png)

[吞吐/命中PDF](../results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/report_final/throughput_cache_failures.pdf)。误差棒为三次独立重复的样本标准差，不是置信区间。

TTFT从发送到首个真实生成token事件，排除role/finish；TPOT以真实输出token数减1为分母，单token请求不定义TPOT。各项时延按请求等权统计，实际命中率按输入token加权。**表中的P50/P95/P99先逐轮计算，再对三轮取均值；CDF则池化请求。** 每个策略/负载的TTFT和端到端CDF有192条请求，TPOT有180条，池化CDF分位数不必等于表中“分位数均值”。

## 与论文及待验证项

本次是4×64 GiB Ascend910B2、本地Qwen2.5-7B、16核等效CPU/128 GiB主存容器下的有界迁移实验。Figure22(b)使用Qwen2-7B和论文H20环境，生产基线还包含Bailian、Dynamo及完整llm-d等；本次四策略只是所请求的对照子集。仅负载使用此前修正的 `3*waiting+bs`，不是作者HEAD的原式；Router的waiting也不是原生引擎waiting。**LMetric主路径未接入论文两阶段热点保护。**

仍未验证：完整Trace B长窗口、均衡策略真正饱和区间、持续缓存驱逐、观测开销启停对照、图/异步正式配置，以及抢占/恢复/取消和在途故障恢复。论文各图的确切实验提交、容量与超参数也尚未完全锁定。不将本次数据或以前合成CPU实验称为Figure22(b)性能复现。

## 执行与复核

```bash
cd /root/lmetric-repro
run_root=$(cat configs/four_npu/current_run.txt)
# 已完成阶段和报告会复用，既不重复推理，也不覆盖原结果。
.venv/bin/python scripts/four_npu/pipeline.py "$run_root"
# 独立审计已在该根运行并独占创建independent_audit.json，不覆盖重跑。
# .venv/bin/python scripts/four_npu/audit_results.py <新的完整结果根>
# 如需重新绘图，指定新的输出目录以保留原报告。
# .venv/bin/python scripts/four_npu/report.py "$run_root" --output-dir <新的图表目录>
```

配置：[experiment.json](../configs/four_npu/experiment.json)。每个会话 `run.json` 保存完整部署命令、模型路径、PID、实际并发和缓存配置，`requests.jsonl`保存客户端原始chunk/时间，`reconciled.jsonl`保存真实token/命中/工作量和评分；`*_verified.json`与完整引擎/Router日志保存逐步对账证据。首个单卡诊断会话的少量顶层配置字段继承旧默认值，实际命令、`config`、`actual_profile`与`actual_runtime`均为4096块正式候选；正式12会话已统一修正顶层字段，独立审计以实际运行对象为准。
