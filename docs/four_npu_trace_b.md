# 四卡本地 Qwen2.5-7B 与真实 Trace B

本轮遵照用户更正，**只使用 `/models/Qwen2.5-7B-Instruct`，禁止下载模型**。Qwen2-7B 权重不齐全；已有 Qwen2 tokenizer 不等于完整权重。最初误启动的下载已停止，记录在 `results/qwen2_four_npu_20261027_wweu3yah/DOWNLOADS_STOPPED.json`；残留片段不参与加载或实验。正式固定容量实验根为 `results/local_qwen25_four_npu_fixedkv_20261027_3xj4449b/`，前期验证和失败现场在 `results/local_qwen25_four_npu_20261027_voineipw/`，所有历史结果保留。

以下定义测量方法；各阶段是否实际通过，以该根目录中的 `*_gate.json` 为准。脚本存在、配置意图、CPU 合同测试均不等于四卡推理或性能结果。

## 环境与正式候选配置

- 物理 NPU 1/2/3/4，对应逻辑 0/1/2/3；各为 910B2、65536 MiB HBM。四卡 FP16/BF16 matmul 和 FP16 SDPA 已真实执行通过。每个实例仅通过 `ASCEND_RT_VISIBLE_DEVICES` 使用一张卡，TP=PP=DP=1。
- vLLM 0.23.0、Ascend 0.23.0、torch 2.10.0+cpu、torch-npu 2.10.0.post4；驱动 26.0.rc1。采用既有隔离 vLLM 适配，不重装推理依赖。`+cpu` 是版本元数据，不代表 torch-npu 不可执行。
- 容器 CPU 配额为 16 核等效，主存限额 128 GiB；不能沿用旧报告的 8 核/64 GiB 环境描述。图表依赖隔离在 `/tmp/lmetric_plot_packages`，不加入推理进程的 PYTHONPATH，推理 numpy 保持 1.26.4。
- 同步 eager、prefix caching、chunked prefill、block/hash=128，`max_num_seqs=16`、`max_model_len=8192`、`max_num_batched_tokens=2048`、显存利用率 0.70。自动评估约 28.13 GiB KV，卡间出现4114/4115 blocks的小差异，容量一致性门禁在发压前拒绝该轮。正式依据最小实测余量统一固定4096 blocks、28 GiB KV、名义524288 tokens（其中1个null块不可用于数据），不是旧8-block人工小池。四卡实际对象、配置和设备PID逐一核验，不用意图配置填运行结果。
- 四策略均为同一工作树的 release 构建，相同 feature 集合，仅策略 feature 不同；保留完整 journal 与调试观测，性能包含其开销。

## 真实轨迹与官方接口

复用完整 `data/paper_cpu/qwen_traceB_blksz_16.jsonl`，SHA256 为 `68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59`，以及既有作者 `BailianDataset::inflate` 产生的前 2000 条 token 归档。没有重新下载轨迹或重新随机生成内容。

用实际本地 Qwen2.5 tokenizer 重新检查 2000 条 decode→encode 完全相同、长度相同、匿名前缀与 token 前缀一致；16-token 重复完整前缀检查 56408 次，128-token 检查 6443 次。Qwen2 tokenizer 的旧验证不代替这次检查。完整块按 8 个原始 16-token 块组合成 128-token 块，重新用 token 前缀计算身份；尾部不足 128 的部分不计入缓存块。引擎还须重算最后一个 prompt token，实际命中严格小于输入长度。

另外通过 `request-sim/examples/four_npu_tokenizer_check.rs`，以 Router 锁定的 Rust tokenizers 对实际冻结的64条文本重新编码，与 Python token IDs 逐条完整比较；结果在 `rust_tokenizer_gate.json`。该检查不重新随机重建文本，不是仅比较长度。

首个测量窗口固定为文件顺序前 64 条，原始跨度 2.492 秒，最大输入加输出为 5413 tokens。没有筛除、截断长请求或缩短输出。16 条小轨迹中包含输出长度为 1 的请求和长输出。保留原始秒级时间戳，按照 `(timestamp-first_timestamp)/factor` 缩放到达间隔；不使用旧归档被截断到毫秒的时间戳发压。每个策略/重复的内容、长度、时间计划与窗口完全一致。

这仍是匿名真实轨迹的连续窗口，重建文本不含原始语义。它保留公开 hash 所定义的输入前缀关系，不重建原始对话回答或模型能力。64 条结果不可外推完整 172800 条 Trace B。

官方 [Trace Replayer](https://github.com/blitz-serving/trace-replayer) 已归档固定提交 `84c9193ac67ebbf0e08db161bc9b048d597c2f80` 的 README、API、requester 与 dataset 源码。README 的一处 `/v1/chat/completion` 为笔误；实际示例使用 `/v1/chat/completions`。请求设 `min_tokens=max_tokens=output_length`；本地 Router 也向后端 `/v1/completions` 发送 token IDs 和相同的 min/max 长度，模板关闭，避免再次套用模板。当前前端 temperature 没有透传到后端，所有策略使用相同后端默认采样行为，不声称验证了任意采样参数透传。

官方旧统计器以解析响应之后为计时起点、按 delta 计数且 TPOT 除以 output_length，不能直接用作本次端到端 TTFT/TPOT。复用其数据与请求接口，使用已验证的 Router SSE 链路和客户端单调时间记录测量。

## 路由、事件与最小修改

| 策略 | 本次定义 |
| --- | --- |
| Round Robin | 作者 `round-robin-q`，按递增计数轮转 |
| 仅负载 | `join-shortest-weight-q`：`3*waiting+bs`，即在 `bs=waiting+running` 抽象下的 `4Q+R` |
| 仅缓存亲和 | 作者 `most-hit-q`：最大化完整前缀命中块数；并列取最后一个候选，无负载保护 |
| LMetric | 作者 `lmetric-q`：`(max(0,pending_prefill)+input_tokens-predicted_hit_tokens)*(bs+1)` |

`waiting` 在 Router 接纳时加一，在首个真实 PREFILL 输出时减少，并不是 vLLM 原生 waiting 队列；`bs` 是 Router 已接纳未完成请求。两者口径保留，另记录原生队列观察，避免混称。`prefill_tokens` 是未命中 prompt 的实际调度工作量，长 prefill 无 token 输出的步骤也要记账。

仅负载策略使用工作区此前已经修正并做公式差分测试的 `3*waiting+bs`，作者 HEAD 原式为 `4*waiting+bs`；本轮没有再次改评分公式。由于“尚未首token”的口径包含正在执行的prefill，不能把本轮事件口径下的 `4Q+R` 与原生调度器 waiting/running 完全等同，也不能将本地版本称为未经修改的作者原版。

LMetric 主路径**未接入 §5.2 两阶段热点保护**。`bounded-most-hit-q` 的保护不属于本次 LMetric，不将它冒称已接入。

必要修改包括：允许既有 journal 合同用于另外两种策略；将 eager 单卡配置边界从 1 并发扩至最多 16；增加观测包装器导出每次完成快照中的逐请求 prefill 工作量和实际配置。评分公式、原生缓存插入/驱逐、TP 和调度选择没有改动。仍然拒绝抢占/恢复、外部 KV、speculation、多组和非 eager；遇到不支持的事件终止该组，不编造空事件继续实验。

第一次四卡小轨迹实际推理和物理状态核验通过，但流式文本验证失败：第0请求102个真实token，逐token解码将“起”错误拼接为多个替换字符。现改用本地 tokenizers 的标准增量解码算法，在已知真实完成标志的转发层保存每请求解码状态；仍为每个真实token发送一个事件，不足以组成UTF-8的片段暂发空文本，最后不完整字节并入最后真实token。补充了UTF-8跨token、最后token截断和独立请求状态回归。旧二进制、失败日志及旧单卡门禁保留；修复后必须重新跑门禁，四种策略统一重建，不能沿用失败轮次作正式结论。

第一次64条预跑又暴露旧 `tagged()` 的日志解析瓶颈：每个事件截取日志剩余全文，日志增长后产生二次方复制。已改用JSON解码器的起始索引，保留ANSI/交错日志/末尾未写完记录的语义，并加回归；同一2357事件真实日志的索引解析实测约0.21秒。中断发生在低档请求完成后的统计日志解析处，四路账本正常；该预跑单独保留并以新会话重跑，不计入正式三重复矩阵。

每条请求核验实际后端、真实生成 token 数、终止次数、真实命中及 `prompt_work=input_length-actual_hits`；逐步核验 SSE 序号、mutation 顺序、Rust 物理表/占用表和真实 BlockPool 快照。允许预测命中与执行命中不同，预测值单列，绝不用于实际命中率。

## 公平测量与统计

先单卡冷/热两请求，再四卡前 16 条真实轨迹，再 64 条负载预跑，最后四策略×三到达速率×三独立会话重复，共 36 组、2304 条正式测量。每重复按固定随机种子排列策略顺序，每会话各负载依次从低到高。

候选缩放系数为 0.08/0.25/0.5，对应此窗口约 2.02/6.32/12.64 req/s 的到达跨度速率。这些是三个有序到达速率；是否形成排队/饱和需看预跑的原生 waiting/running、TTFT 和吞吐，不能仅凭“高”标签宣称满载。

每会话统一使用同源前 16 条轨迹预热。每组测量前排空并对四实例 reset，再等待 Rust 确认空缓存，不能把排空当清缓存。预热不计入正式统计；缓存之后由策略形成。所有请求使用独立线程按计划开放环发出，记录实际发出时间和迟到量，不因先前请求完成而推迟下一条。

- TTFT：HTTP 发送开始到首个经真实 token 数核验的生成 delta 到达；排除 role、HTTP 头和 finish。真实 token 解码为空时仍为 token 事件，不当作角色事件删除。
- TPOT：`(last_token_received-first_token_received)/(actual_output_tokens-1)`，输出 1 token 时为空，不置零；实际 token 数来自后端 SSE，不用任意 chunk 数替代。
- TTFT/TPOT和端到端均先按请求计算，再对各请求等权汇总；TPOT均值不是按输出长度加权的所有间隔均值。
- 端到端：HTTP 发送到 DONE；逐组报告 P50/P95/P99，按 `(N-1)*q` 线性插值。跨三次重复显示均值和样本标准差，图中的请求池化 CDF 另行标明。
- 吞吐：从计划首请求时间到最后 DONE 的完成请求/s、生成 token/s，包含到达间隔和排空，不等于饱和容量。
- 实际 KV 命中率：`sum(first_PREFILL.actual_hit_tokens)/sum(prompt_tokens)`，为 prompt token 加权的真实前缀复用率，不是显存占用率、块预测率或命中请求比例。
- 失败率：失败/计划请求总数；失败或不完整流不加入有效延迟样本。若验证/请求失败，保留现场并停止扩大。不能只给成功样本而隐去失败。

64 个请求下 P99 主要反映极少数尾部请求，三重复仅用于描述统计，不声明显著性。端到端时延包含回环网络、Rust Router、Python 服务、详细 journal 与观测开销，不是设备 kernel 时长。

## 与 Figure 22(b) 的差异

| 维度 | 论文 | 本次 |
| --- | --- | --- |
| 模型 | Qwen2-7B | 用户要求复用本地 Qwen2.5-7B-Instruct，完整区分 |
| 硬件 | 通常 16×NVIDIA H20，每卡96 GB | 4×Ascend 910B2，每卡64 GiB，TP=1 |
| Router 主机 | 160 Xeon cores、1 TB DRAM | aarch64、16核等效CPU/128 GiB容器配额 |
| 引擎 | 作者 vLLM-v1 与实验补丁 | 固定 vLLM/Ascend0.23.0，eager同步观测适配 |
| 基线 | 调参的 Bailian、vLLM、Dynamo、llm-d 等生产策略 | Round Robin、仅负载、仅缓存、基础 LMetric 四种消融 |
| 轨迹 | Agent(Qwen)，完整实验窗口/参数尚未确定 | Trace B 文件顺序前64条，无长度裁剪，单独缩放到达 |
| 缓存/并发 | 各图精确配置与热点保护版本尚未确认 | 128-token块、16并发、8192上下文、实测后统一4096块/28 GiB KV |
| 统计 | 论文CDF | 客户端真实token时间戳，三独立会话重复，明确每项口径 |

本次是本地模型和 NPU 硬件迁移下的有界路由对照，不是 Figure 22(b) 的同硬件同模型复现。不能把仅缓存策略替代论文预测式 llm-d，也不能用本次百分比核对原图收益。

## 可执行命令

```bash
cd /root/lmetric-repro
run_root=$(cat configs/four_npu/current_run.txt)
# 所有步骤只读本地模型；新模型核验和Trace准备只在新的结果根运行。
.venv/bin/python scripts/four_npu/verify_local_model.py "$run_root"
# prepare_trace.py 使用独占创建，拒绝覆盖已生成的窗口。
# .venv/bin/python scripts/four_npu/prepare_trace.py "$run_root"
.venv/bin/python scripts/four_npu/pipeline.py "$run_root"
# 完整矩阵通过后生成PNG/PDF、请求CDF、36组CSV和汇总JSON。
# .venv/bin/python scripts/four_npu/report.py "$run_root"
# 若未来/tmp绘图环境已清理，只为绘图恢复依赖，不改变推理环境：
# .venv/bin/python -m pip install --target /tmp/lmetric_plot_packages -r configs/four_npu/plot_requirements.txt
```

配置：`configs/four_npu/experiment.json`；每次启动的完整命令、模型、PID 和运行时对象保存在会话 `run.json`；原始请求/token时钟、逐请求对账、逐组统计及完整引擎/Router日志保存在独立会话目录。遇到失败用新 attempt 名称，不能覆盖旧目录或伪造 gate。
