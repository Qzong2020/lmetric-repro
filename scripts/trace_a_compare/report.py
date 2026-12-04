"""Export every planned cell, per-request data, paired differences and empirical CDFs."""
import csv
import datetime
import json
from pathlib import Path
import sys

METRICS=['ttft_ms','tpot_ms','latency_ms']
def read_json(p):return json.loads(p.read_text())
def csvwrite(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def num(x,d=2):return '—' if x is None else f'{x:.{d}f}'

def main(out):
    plan=read_json(out/'frozen_plan.json');tables=[];requests=[];cdfs=[];groups={}
    for g in plan['groups']:
        session=out/g['name'];p=session/'measurement_summary.json';status='not_run'
        row=dict(index=g['index'],window=g['window'],load_fraction=g['load_fraction'],policy=g['policy'],
            offered_rps=g['offered_rps'],planned_requests=plan['requests_per_window'],status=status)
        if p.exists():
            s=read_json(p);row.update(status='passed',completed_requests=s['requests'],failure_rate=s['failure_rate'],timeout_rate=s['timeout_rate'],
                request_throughput_rps=s['request_throughput_rps'],output_token_throughput_tps=s['output_token_throughput_tps'],
                actual_hit_rate=s['actual_kv_hit_rate'],actual_hit_tokens=s['actual_hit_tokens'],prefill_work=s['prefill_work'],
                input_tokens=s['input_tokens'],actual_output_tokens=s['actual_output_tokens'],expected_output_tokens=s['expected_output_tokens'],
                drain_seconds=s['drain_seconds'],elapsed_seconds=s['elapsed_seconds'],verification_seconds=s['ledger_verification_seconds'],
                arrival_lateness_mean_ms=s['metrics']['arrival_lateness_ms']['mean'],arrival_lateness_p95_ms=s['metrics']['arrival_lateness_ms']['p95'],
                arrival_lateness_p99_ms=s['metrics']['arrival_lateness_ms']['p99'],final_ledger_closed=s['final_ledger_closed'],plan_sha256=s['plan_sha256'],
                cache_evictions=sum(s['cache_evictions'].values()))
            for key in METRICS:
                for stat,value in s['metrics'][key].items():row[f'{key}_{stat}']=value
            for engine,q in s['engine_queues'].items():
                for stat in ['peak_running','peak_waiting','waiting_p95']:row[f'engine_{engine}_{stat}']=q[stat]
                for stat,value in s['engine_loads'][engine].items():row[f'engine_{engine}_{stat}']=value
            groups[(g['window'],g['load_fraction'],g['policy'])]=s
        elif (session/'measurement_outcome.json').exists():
            row.update(read_json(session/'measurement_outcome.json'));row['status']='failed'
        if (session/'run.json').exists():
            r=read_json(session/'run.json');row['session_failure']=r.get('failure');row['startup_seconds']=r.get('startup_seconds')
            if r.get('finished'):row['session_wall_seconds']=(datetime.datetime.fromisoformat(r['finished'])-datetime.datetime.fromisoformat(r['started'])).total_seconds()
        if (session/'warmup_summary.json').exists():row['warmup_seconds']=read_json(session/'warmup_summary.json')['elapsed_seconds']
        tables.append(row)
        rp=session/'measurement_reconciled.jsonl'
        if rp.exists():rr=[json.loads(l) for l in rp.open()]
        else:
            rp=session/'requests.jsonl';rr=[r for r in map(json.loads,rp.open()) if r['label'].startswith('measurement_')] if rp.exists() else []
        late=[(r['sent_ns']-r['planned_ns'])/1e6 for r in rr if r.get('planned_ns') is not None]
        if late:
            row['arrival_lateness_max_ms']=max(late)
            for limit in [1,10,100]:row[f'arrival_lateness_gt_{limit}ms_requests']=sum(x>limit for x in late)
        if len(rr)>1:
            actual_span=(max(r['sent_ns'] for r in rr)-min(r['sent_ns'] for r in rr))/1e9
            row['actual_arrival_span_seconds']=actual_span
            row['actual_offered_rps']=len(rr)/actual_span
            row['actual_drain_seconds']=(max(r['end_ns'] for r in rr)-max(r['sent_ns'] for r in rr))/1e9
        for r in rr:
            item=dict(window=g['window'],load_fraction=g['load_fraction'],policy=g['policy'],label=r['label'],source_index=r['source_index'],
                planned_ns=r.get('planned_ns'),sent_ns=r['sent_ns'],end_ns=r['end_ns'],http_status=r.get('status'),error=r.get('error'),
                input_tokens=len(r['input_tokens']),expected_output_tokens=r['request']['max_tokens'],actual_output_tokens=len(r['generated_ids']) if 'generated_ids' in r else None,
                request_id=r.get('request_id'),engine=r.get('engine'),actual_hits=r.get('actual_hits'),predicted_hits=r.get('predicted_hits'),
                prefill_work=r.get('prefill_work'),arrival_lateness_ms=r.get('arrival_lateness_ms'))
            item.update({m:r.get(m) for m in METRICS});requests.append(item)
        for m in METRICS:
            vals=sorted(r[m] for r in rr if r.get(m) is not None and 'error' not in r)
            for i,v in enumerate(vals):cdfs.append(dict(window=g['window'],load_fraction=g['load_fraction'],policy=g['policy'],metric=m,value_ms=v,cdf=(i+1)/len(vals),n=len(vals)))
    csvwrite(out/'groups_12.csv',tables);csvwrite(out/'per_request.csv',requests);csvwrite(out/'cdf.csv',cdfs)
    paired_requests={}
    for r in requests:paired_requests.setdefault((r['window'],r['load_fraction'],r['source_index']),{})[r['policy']]=r
    request_differences=[]
    for (window,fraction,index),policies in sorted(paired_requests.items()):
        if len(policies)!=2:continue
        a,b=policies['lmetric-q'],policies['join-shortest-weight-q']
        row=dict(window=window,load_fraction=fraction,source_index=index,lmetric_error=a['error'],load_only_error=b['error'],
            input_tokens=a['input_tokens'],output_tokens=a['expected_output_tokens'])
        for metric in METRICS+['actual_hits','prefill_work','arrival_lateness_ms']:
            av,bv=a.get(metric),b.get(metric)
            row[metric+'_lmetric_minus_load']=av-bv if av is not None and bv is not None else None
        request_differences.append(row)
    csvwrite(out/'paired_request_differences.csv',request_differences)
    pairs=[]
    for window in range(3):
        for load in [.5,.8]:
            a=groups.get((window,load,'lmetric-q'));b=groups.get((window,load,'join-shortest-weight-q'))
            r=dict(window=window,load_fraction=load,complete=bool(a and b))
            if a and b:
                assert a['plan_sha256']==b['plan_sha256'],('unequal plan',window,load)
                for m in METRICS:
                    for stat in ['mean','p50','p95','p99']:
                        av,bv=a['metrics'][m][stat],b['metrics'][m][stat]
                        r[f'{m}_{stat}_lmetric_minus_load']=av-bv
                        r[f'{m}_{stat}_change_pct']=100*(av/bv-1) if bv else None
                for k in ['request_throughput_rps','output_token_throughput_tps','actual_kv_hit_rate','prefill_work','drain_seconds']:
                    r[k+'_lmetric_minus_load']=a[k]-b[k]
                r.update(lmetric_n=a['requests'],load_only_n=b['requests'])
            pairs.append(r)
    csvwrite(out/'paired_differences.csv',pairs)
    import os
    os.environ['MPLCONFIGDIR']=str(out/'mplconfig')
    sys.path.insert(0,'/tmp/trace_a_plot_packages')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(6,3,figsize=(15,22),squeeze=False)
    for w in range(3):
        for li,load in enumerate([.5,.8]):
            for mi,m in enumerate(METRICS):
                ax=axes[w*2+li,mi]
                for policy,color in [('lmetric-q','#067a85'),('join-shortest-weight-q','#d06326')]:
                    vals=[r for r in cdfs if r['window']==w and r['load_fraction']==load and r['metric']==m and r['policy']==policy]
                    if vals:ax.step([r['value_ms']/1000 for r in vals],[r['cdf'] for r in vals],where='post',label=f'{policy} (n={len(vals)})',color=color)
                ax.set_title(f'Window {w+1} | {int(load*100)}% | {m.removesuffix("_ms").upper()}')
                ax.set_xlabel('Seconds');ax.set_ylabel('Empirical CDF');ax.set_ylim(0,1.01);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Trace A: one run per policy/window/load; independent cold start; no repeats',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.985]);fig.savefig(out/'cdf.png',dpi=150);fig.savefig(out/'cdf.pdf');plt.close(fig)
    sessions=[]
    for p in out.glob('*/run.json'):
        r=read_json(p)
        if r.get('finished'):
            sec=(datetime.datetime.fromisoformat(r['finished'])-datetime.datetime.fromisoformat(r['started'])).total_seconds()
            sessions.append(dict(session=p.parent.name,seconds=sec,passed=r.get('passed'),measured=p.parent.name.startswith('measured_')))
    progress=[json.loads(l) for l in (out/'progress.jsonl').open()]
    elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(progress[0].get('time',progress[0].get('time_utc')))).total_seconds()
    timing=dict(elapsed_wall_seconds=elapsed,model_sessions_wall_seconds=sum(s['seconds'] for s in sessions),
        elapsed_wall_definition='result-directory creation to report generation; final completion time is recorded in progress.jsonl',
        four_npu_reserved_hours_upper_bound=sum(s['seconds'] for s in sessions)*4/3600,
        definition='each model session from construction through owned process cleanup; multiplied by four, includes startup/verification, upper bound on engine-process hours',sessions=sessions)
    (out/'timing.json').write_text(json.dumps(timing,indent=2))
    observed=[r['latency_ms_mean_change_pct'] for r in pairs if r['complete']]
    finding='LMetric端到端均值随窗口/负载有升有降，未观察到稳定收益。' if len(observed)==6 and min(observed)<0<max(observed) else ''
    lines=['# Trace A 四副本性能对比','',
        f'本轮完成 {sum(r["status"]=="passed" for r in tables)}/12 组，共{len(requests)}条正式请求。{finding}每组仅一次，无重复轮次；不绘制重复试验误差棒，不声明统计显著。',
        f'仅使用本地 Qwen2.5-7B-Instruct、物理NPU 0/1/4/6，四个单卡副本，TP=PP=DP=1。统一 max_num_seqs={load_json(out/"intended_config.json")["max_num_seqs"]}，4096个128-token块，131072上下文、YaRN×4、同步eager，完整观测开启。',
        f'离线profiling实测平台最大请求率C={plan["reference_capacity_rps"]:.6f} req/s。仅负载策略在相同四副本/后端配置下，以三个固定起点各128条、共384条完整请求持续积压发压；检查64/128（必要时192）客户端在途上限下的引擎饱和与吞吐平台区，取实测最大完成请求吞吐。所有策略的平均到达率统一为0.5C和0.8C，按作者N/(末到达−首到达)口径缩放原始时间戳；百分比不是设备利用率。',
        f'每窗口{plan["requests_per_window"]}个连续请求；低档到达跨度{plan["low_arrival_seconds"]:.1f}秒，高档{plan["high_arrival_seconds"]:.1f}秒。起点按完整轨迹时间跨度10%、50%、90%固定，窗口不重叠，输入输出不裁剪。',
        '匿名文本由作者TokenSampler一次性重建，保留长度、顺序、原始秒级时间间隔波动和匿名前缀关系；8个16-token完整块组合为128-token引擎块，Python与Router锁定的Rust tokenizer逐token一致。','',
        '| 窗口 | 负载 | 策略 | N | TTFT均值/P50/P95 (ms) | TPOT均值/P50/P95 (ms) | 端到端均值/P50/P95 (ms) | 请求/s | 输出token/s | 实际命中率 | 失败/超时 |',
        '|---|---|---|---:|---|---|---|---:|---:|---:|---|']
    for r in tables:
        if r['status']!='passed':lines.append(f'| {r["window"]+1} | {r["load_fraction"]:.0%} | {r["policy"]} | — | {r["status"]} | — | — | — | — | — | — |');continue
        triples=['/'.join(num(r.get(f'{m}_{s}')) for s in ['mean','p50','p95']) for m in METRICS]
        lines.append(f'| {r["window"]+1} | {r["load_fraction"]:.0%} | {r["policy"]} | {r["completed_requests"]} | '+ ' | '.join(triples)+f' | {num(r["request_throughput_rps"],3)} | {num(r["output_token_throughput_tps"])} | {r["actual_hit_rate"]:.2%} | {r["failure_rate"]:.1%}/{r["timeout_rate"]:.1%} |')
    lines+=['','成对差异如下，百分比=(LMetric该组统计量/仅负载该组统计量−1)×100%，负值表示LMetric时延较低；仅是各窗口单次观测。逐请求配对差值另存paired_request_differences.csv。','',
        '| 窗口 | 负载 | TTFT均值变化 | TPOT均值变化 | 端到端均值变化 | 实际命中率差（百分点） |',
        '|---|---|---:|---:|---:|---:|']
    for r in pairs:
        if r['complete']:lines.append(f'| {r["window"]+1} | {r["load_fraction"]:.0%} | {num(r["ttft_ms_mean_change_pct"])}% | {num(r["tpot_ms_mean_change_pct"])}% | {num(r["latency_ms_mean_change_pct"])}% | {num(r["actual_kv_hit_rate_lmetric_minus_load"]*100)} |')
    diffs=[r['latency_ms_mean_change_pct'] for r in pairs if r['complete']]
    if diffs:
        if min(diffs)<0<max(diffs):lines+=['','不同窗口或负载的端到端均值结论不一致，不能声称稳定收益。']
        elif all(d<0 for d in diffs):lines+=['','已完成成对单次观测中LMetric端到端均值均较低；本实验没有独立重复，不能据此声明统计显著或外推全轨迹。']
        else:lines+=['','未观察到LMetric稳定的端到端时延收益。']
    calibration=read_json(out/'offline_capacity_gate.json')
    lines+=['','离线容量校准与范围说明：','']
    for g in calibration['profiles']:
        s=g['summary'];lines.append(f'- 客户端在途上限{g["client_concurrency"]}：384条请求全部就绪、无到达速率限制；全批完成耗时{s["elapsed_seconds"]:.1f}秒，完成请求吞吐{s["request_throughput_rps"]:.6f} req/s，引擎饱和检查{"通过" if g["saturated"] else "未通过"}。容量统计包括批次起步与长尾，完整逐请求与每副本中间60%运行/等待样本比例见offline_capacity_gate.json。')
    v=calibration['validation'];lines+=['',f'共同容量的80%开放环验证：{v["requests"]}条，失败率{v["failure_rate"]:.1%}，排空{v["drain_seconds"]:.1f}秒；实际发压迟到P95={v["metrics"]["arrival_lateness_ms"]["p95"]:.3f} ms，输出与账本核对通过。稳定判据按原生等待队列的水平/增长、错误与迟到判断；长尾排空单列。',
        '早期0.8/0.4 req/s尝试保留为诊断：0.8档因当时排空判据被排除但原生等待为0，不能代表最大容量；0.4档的“稳定参考速率”也未用于正式缩放。用户更正后改用上述离线饱和profiling，正式12组开始前才冻结窗口与容量。',
        '论文§4.1说明默认平均到达率设为离线profiling所得测试床最大速率的一半，该段未公布profiling具体参数。本轮以上测法为公开的本地实现选择，C是此工作负载/并发/观测配置下的实测最大值，不声称理论上限。[论文§4.1](https://arxiv.org/html/2603.15202v3#S4.SS1)。',
        '基础LMetric保留当前评分公式，未接入§5.2热点保护；仅负载策略为当前已修正的3×waiting+bs。Router waiting指接纳后尚未首个PREFILL输出的请求，原生等待队列单独记录。',
        '并发按预先固定候选集最长60767 tokens做零缓存抵扣的全长KV预留：每序列475块，8序列3800块，小于扣除null块后的4095块；8并发已在离线满载中验证。最终152条窗口最长30464 tokens，仍保持校准时的8并发；未搜索所有并发参数或宣称全局最优，C针对这一冻结配置。',
        f'覆盖范围仅为冻结的3个连续窗口，共{3*plan["requests_per_window"]}条不同源请求（每条在2策略×2负载共4个组合中回放）；完整Trace A含43058条。本文窗口1/2/3对应CSV的window=0/1/2，source_index从0计数。本地模型和Ascend硬件迁移下的对照不能直接外推论文Figure 22或全轨迹。']
    if (out/'execution_coverage.json').exists():
        coverage=read_json(out/'execution_coverage.json');counts=coverage['request_counts']
        lines+=['',f'全轮模型请求{coverage["total_model_requests"]}条：正式{counts["formal"]}、独立预热{counts["warmup"]}、诊断/校准{counts["diagnostic_and_calibration"]}，后三者分开记录；正式输出共{coverage["actual_output_tokens"]["formal"]} tokens。实际执行的不同Trace A源请求{coverage["unique_executed_trace_a_requests"]}条，占完整轨迹{coverage["source_fraction"]:.2%}。详见execution_coverage.json。']
    complete=[r for r in tables if r['status']=='passed']
    if complete:
        lines+=['',f'正式组原生等待队列峰值为{max(r[f"engine_{i}_peak_waiting"] for r in complete for i in range(4))}，缓存驱逐合计{sum(r["cache_evictions"] for r in complete)}次；各组实际发送迟到P95最大{max(r["arrival_lateness_p95_ms"] for r in complete):.3f} ms，单请求最大迟到{max(r["arrival_lateness_max_ms"] for r in complete):.3f} ms。原始迟到均保留。']
    lines+=['',f'报告生成时墙钟快照约{elapsed/3600:.2f}小时；模型会话墙钟合计{timing["model_sessions_wall_seconds"]/3600:.2f}小时；四卡预留时间上界{timing["four_npu_reserved_hours_upper_bound"]:.2f} NPU·小时（含启动、预热、核验、排空和清理）。详细拆分见 timing.json；包括产物校验的全流程结束时间见progress.jsonl末条记录。',
        '吞吐以计划首请求至最后DONE计算，包含到达间隔与排空。TTFT从客户端发送计时点至首个真实生成token，TPOT=(末token时间−首token时间)/(实际输出数−1)，单token输出为空。端到端至DONE。失败请求保留且计入分母，不进入有效时延CDF。',
        '时延先逐请求计算后等权汇总；分位数采用(N−1)q线性插值。实际缓存命中率为总命中prompt tokens/总输入tokens。原生队列按调度步骤采样，非时间加权；逐副本输入、输出、prefill、命中与队列峰值见groups_12.csv。',
        '实际发送迟到逐请求记录，groups_12.csv同时给出均值、P95、P99、最大值和超过1/10/100毫秒的请求数，以及实际到达率、最后实际发送至最后DONE的排空时间。drain_seconds以最后计划到达为起点，actual_drain_seconds以最后实际发送为起点；请求时延均从实际发送计时点计算。',
        'P99及其样本数保存在 groups_12.csv 中，仅作探索性尾部描述。CDF为每组逐请求等权经验分布；不同窗口不合并成重复试验。',
        '每组独立启动、统一短请求预热，随后核验排空并reset四卡缓存，从冷缓存回放；预热单独记录。测量含相同详细journal/SSE/池快照/Router调试观测成本，不代表关闭观测的生产性能。',
        '逐请求原始请求、SSE token时间戳、真实输出IDs、路由候选、引擎事件、独立BlockPool快照和最终账本均在各会话目录。核对输出数、实际命中、prefill工作量及账本闭合；预测命中未代替实际命中。',
        '原始失败与诊断、校准另存，不算正式组。保留全部历史，仅清理本轮拥有的进程。',
        f'复核命令（不覆盖审计产物）：`.venv/bin/python scripts/trace_a_compare/audit.py {out.relative_to(Path("/root/lmetric-repro"))} --check`。独立审计从原始客户端SSE时间戳重新计算指标，核对成对计划、输入/输出长度、冷缓存、后端命令及最终账本。','',
        '文件：groups_12.csv（12组完整表）、paired_differences.csv（分窗口成对差异）、paired_request_differences.csv（逐请求配对）、per_request.csv（逐请求含失败字段）、cdf.csv/cdf.png/cdf.pdf、frozen_plan.json、formal_config.json、offline_capacity_method.json、offline_capacity_gate.json、independent_result_audit.json、execution_coverage.json、progress.jsonl。早期stability_criteria.json和calibration_gate.json仅属诊断，不定义正式容量。']
    (out/'report_zh.md').write_text('\n\n'.join(lines[:6])+'\n'+'\n'.join(lines[6:])+'\n')
    print(json.dumps(dict(groups=sum(r['status']=='passed' for r in tables),requests=len(requests),timing=timing),ensure_ascii=False))

def load_json(p):return read_json(p)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
