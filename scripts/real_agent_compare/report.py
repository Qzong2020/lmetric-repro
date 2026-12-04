"""Summarize recorded inference cells; never infer missing measurements."""
import datetime,json,sys
from pathlib import Path
POLICIES=['join-shortest-weight-q','lmetric-q','preble-q','dynamo-q']
NAMES=dict(zip(POLICIES,['仅负载／最短队列','LMetric','Preble 本地移植','Dynamo 分数本地移植']))
def main(out,require_complete=False):
    groups=[json.loads(x) for x in (out/'groups.jsonl').open()] if (out/'groups.jsonl').exists() else []
    seen=set();onsets={}
    for dataset in ['trace_b','weka']:
        p=out/f'{dataset}_onset.json'
        if p.exists():onsets[dataset]=json.loads(p.read_text())
    for g in groups:
        onset=onsets[g['dataset']]['onset_rps'];ratio=g['nominal_rps']/onset
        assert ratio in (1.,1.5)
        key=(g['dataset'],g['policy'],ratio);assert key not in seen;seen.add(key)
        assert g['formal'] and g['failures']==0 and g['ledger_verified'] and g['dependencies_verified']
        assert g['policy_audit']['score_decisions_verified']
    complete=len(seen)==16 and all((out/f'{d}_complete.json').exists() for d in ['trace_b','weka'])
    if require_complete:assert complete,(len(seen),sorted(seen))
    lines=['# Weka 与 Trace B 四策略实测','',f'正式组数：{len(groups)}/16。每个组合一次，未重复估计置信区间。','',
        '每份数据单独以仅负载策略确定有限回放下观察到的原生排队起点区间，四策略共用区间的正等待端点，再测试其 1.5 倍。100%/150% 均相对于这个观察速率，不是硬件利用率或经过证明的饱和容量。',
        '','Trace B 为源数据开头连续 512 条请求，保留时间形状、长度和匿名前缀关系；不是显式多 Agent DAG。Weka 为首个可完整容纳、输入输出为正且有至少三路同时活动显式子 Agent 的会话，八个独立实例；保留全部节点与输出长度、上下文链和显式父子 SPAWN/JOIN。按均匀工作流根到达加压，名义请求速率为根启动速率乘以每工作流请求数；实际父请求完成后释放依赖请求，禁用记录中的工具等待。此样本不代表 393 会话全库。',
        '','全部输入为匿名哈希重建，统一映射至本地 Qwen2.5-7B-Instruct，输出内容不参与任务质量评分。四策略为仓库本地实现：LMetric 无两阶段热点保护，Preble 使用默认 A800 代价模型，Dynamo 为分数移植，不能标为官方 v1.1.0 完整系统。','']
    for d,o in onsets.items():
        lines.append(f'- {d}：无队列端点 {o["highest_tested_no_queue_rps"]:g}，观察到队列端点 {o["onset_rps"]:g}，正式名义速率 {o["onset_rps"]:g} / {1.5*o["onset_rps"]:g} 请求/秒。')
    lines+=['','速率是计划到达速率。Weka 的实际请求释放还受因果依赖约束；实际发送跨度另存于逐组摘要。','',
        '| 数据 | 策略 | 相对档位 | 名义请求/秒 | 原生排队 | 等待峰值 | 最长正等待秒 | TTFT p95 毫秒 | 请求延迟 p95 毫秒 | 实际前缀命中率 | 输出 token/秒 |',
        '|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for dataset in ['trace_b','weka']:
        for policy in POLICIES:
            for g in sorted((g for g in groups if g['dataset']==dataset and g['policy']==policy),key=lambda x:x['nominal_rps']):
                q=g['queues'];pct=round(g['nominal_rps']/onsets[dataset]['onset_rps']*100)
                lines.append(f'| {dataset} | {NAMES[policy]} | {pct}% | {g["nominal_rps"]:g} | {"是" if q["first_queue"] else "否"} | {q["peak_aggregate_waiting"]} | {q["longest_snapshot_held_positive_seconds"]:.3f} | {g["metrics"]["ttft_ms"]["p95"]:.2f} | {g["metrics"]["latency_ms"]["p95"]:.2f} | {g["hit_rate"]:.2%} | {g["output_tps"]:.2f} |')
    lines+=['','原生排队判据：任一卡任一已完成调度步的 scheduler.waiting > 0；持续排队另以合并后逐步快照正等待至少 10 秒判定。快照间状态保持只是观测估计。单次重复下，正式基准组不一定复现校准时的短暂队列，表中如实保留。',
        '','每组核验请求输出长度、实际命中与预填充、路由评分、逐步 KV 日志与独立物理块池、最终无残留账本、原生队列与独立调度步；原始日志和逐请求数据在各组目录。Weka 日志实时无损压缩，live_log_archives.json 记录原始字节与压缩文件哈希；archive_manifest.json 记录关闭后压缩的其余数据。Trace B的标准gzip与Weka的标准zstd均可独立解压；旁侧.idx只用于随机读取加速。',
        '','逐组完整指标：groups.jsonl；校准结果：calibration_groups.jsonl；两份数据校验与覆盖：trace_b_validation.json、weka_validation.json、weka_inventory.json。']
    if (out/'weka_paper_comparison/report_zh.md').exists():
        lines+=['','详细论文口径与全部样本： [Weka中文报告](weka_paper_comparison/report_zh.md)、[Weka完整指标CSV](weka_paper_comparison/comparison.csv)、[逐请求CSV](weka_paper_comparison/per_request.csv)、[逐工作流CSV](weka_paper_comparison/workflows.csv)、[TTFT/TPOT CDF PDF](weka_paper_comparison/ttft_tpot_cdf.pdf)。',
            '', '[Trace B既有中文报告](trace_b_paper_comparison/report_zh.md)；[恢复核查与失败证据说明](recovery_findings_zh.md)。']
    (out/'report_zh.md').write_text('\n'.join(lines)+'\n')
    result=dict(passed=complete,formal_groups=len(groups),requests=sum(g['requests'] for g in groups),
        output_tokens=sum(g['output_tokens'] for g in groups),onsets=onsets,
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (out/'aggregate.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    if require_complete:(out/'completion.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),'--complete' in sys.argv)
