"""Export reviewed queue-onset tables after all four policy scans finish."""
import collections,csv,hashlib,json,sys
from pathlib import Path
LABELS={'join-shortest-weight-q':'仅负载','lmetric-q':'LMetric','preble-q':'Preble（仓库移植版）','dynamo-q':'Dynamo（仓库移植版）'}
def read(p):return json.loads(p.read_text())
def main(out):
    completion=read(out/'completion.json');audit=read(out/'independent_audit.json')
    assert completion['passed'] and audit['passed']
    groups=[json.loads(l) for l in (out/'groups.jsonl').open()];assert len(groups)==completion['groups']==audit['groups']
    capacity=read(out/'capacity.json');records=[];paired={}
    for g in groups:
        e=g['extra'];q=g['queues'];records.append(dict(policy=LABELS[g['policy']],policy_feature=g['policy'],load_percent=round(e['load_fraction']*100),
            workflow_starts_per_second=e['workflow_start_rps'],nominal_llm_rps=e['nominal_llm_rps'],actual_llm_send_span_rps=g['actual_llm_send_span_rps'],
            workflows=g['workflows'],requests=g['requests'],first_queue=q['first_queue'],sustained_queue=q['sustained_queue'],
            aggregate_waiting_peak=q['peak_aggregate_waiting'],longest_positive_seconds=q['longest_snapshot_held_positive_seconds'],
            arrival_window_longest_positive_seconds=g['queues_during_root_arrivals']['longest_snapshot_held_positive_seconds'],
            ttft_p95_ms=g['metrics']['ttft_ms']['p95'],workflow_latency_p95_ms=g['workflow_latency_p95_ms'],
            input_tokens=g['actual_input_tokens'],output_tokens=g['actual_output_tokens'],actual_hit_tokens=g['actual_hit_tokens'],failures=g['failures']))
    with (out/'groups.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    thresholds=[]
    for feature,label in LABELS.items():
        gs=sorted([g for g in groups if g['policy']==feature],key=lambda g:g['extra']['load_fraction']);assert gs
        entry=dict(policy=label,policy_feature=feature,tested_percent=[round(g['extra']['load_fraction']*100) for g in gs])
        for key in ['first_queue','sustained_queue']:
            first=next((g for g in gs if g['queues'][key]),None)
            if first:
                pct=round(first['extra']['load_fraction']*100)
                prev=max([round(g['extra']['load_fraction']*100) for g in gs if g['extra']['load_fraction']<first['extra']['load_fraction'] and not g['queues'][key]],default=None)
                entry[key]=dict(first_observed_percent=pct,previous_negative_percent=prev,workflow_start_rps=first['extra']['workflow_start_rps'],
                    nominal_llm_rps=first['extra']['nominal_llm_rps'],label=first['label'],longest_positive_seconds=first['queues']['longest_snapshot_held_positive_seconds'])
            else:entry[key]=None
        thresholds.append(entry)
    with (out/'thresholds_reviewed.json').open('x') as f:json.dump(thresholds,f,ensure_ascii=False,indent=2)
    for feature in LABELS:
        if feature=='join-shortest-weight-q':continue
        other=next(p for p in out.glob('policy_*') if p.name.endswith(feature))
        baseline=next(p for p in out.glob('policy_*') if p.name.endswith('join-shortest-weight-q'))
        comparison={}
        for current in other.glob('load_*_agent_nodes.jsonl'):
            reference=baseline/current.name
            if not reference.exists():continue
            a={(r['workflow_id'],r['node']):r['prompt_sha256'] for r in map(json.loads,reference.open())}
            b={(r['workflow_id'],r['node']):r['prompt_sha256'] for r in map(json.loads,current.open())}
            assert set(a)==set(b);same=sum(a[k]==b[k] for k in a)
            comparison[current.name]=dict(compared=len(a),same_prompts=same,different_prompts=len(a)-same)
        paired[feature]=comparison
    with (out/'paired_prompt_comparison.json').open('x') as f:json.dump(paired,f,indent=2)
    def show(t,key):
        v=t[key]
        if not v:return '最高已测档仍未观察到'
        return ('≤' if v['previous_negative_percent'] is None else '')+str(v['first_observed_percent'])+'%'
    lines=['# 多 Agent 四策略排队起点：预实验结果','',
        f"已完成 {len(groups)} 组、{completion['workflows']} 个工作流、{completion['requests']} 次正式模型请求；请求失败为 0，独立审计通过。容量标定与预热另计。",'',
        '工作流：规划 Agent → 三个执行 Agent 并行 → 汇总 Agent → 评审 Agent。每个子请求携带前序真实输出，每个工作流固定六次模型请求、608 个输出 token。',
        '',f"共同容量参考 C = {capacity['reference_workflows_per_second']:.6f} 个工作流/秒，名义模型请求率为 {capacity['reference_llm_rps_nominal']:.3f} req/s。分母由仅负载策略持续积压标定的第 30–90 秒完成速率确定，四卡均确认正等待；不是已证明的硬件最大容量。",'',
        '| 策略 | 已测负载 | 首次观察到排队 | 首次观察到持续排队 |','|---|---|---|---|']
    for t in thresholds:lines.append('|'+t['policy']+'|'+', '.join(str(v)+'%' for v in t['tested_percent'])+'|'+show(t,'first_queue')+'|'+show(t,'sustained_queue')+'|')
    lines+=['','首次排队指任一卡任一真实完成调度步的原生 waiting > 0；持续排队指合并逐步快照保持正等待至少 10 秒。快照间状态保持为估计，另保留根任务到达窗口内队列统计。两者均不同于 Router 的 waiting 账本。',
        '','按 50%、80%、110%……逐档扫描；每档 64 个工作流、384 次模型请求。每个策略观察到持续排队后停止继续加压。表中百分比是单次窗口下首次观察到的档位，粗扫描将首次观察位置报告为前一未排队档到该档之间，仍需更细档位和独立重复才能估计稳定阈值；若 50% 即出现，则本轮只知道在 50% 已发生。',
        '','这轮为合成因果工作流、本地模型和 NPU 配置下的初步测试，不是完整公开多 Agent 基准或任务质量测试。共同根任务和启动计划相同；真实生成反馈使部分下游 prompt 不同，差异记录在 paired_prompt_comparison.json，所有实际 token 数保留。',
        '','Preble、Dynamo 均为仓库路由移植版。Preble 采用默认 A800 代价模型，未针对 NPU 调参；Dynamo 为 dynamo-q 解码节点评分移植版，**不是官方 Dynamo v1.1.0 完整系统**。LMetric 未新增论文两阶段热点保护。实现与修复详见 implementation_notes_zh.md 和 compatibility_fix.diff。',
        '','数据：groups.csv 为全部逐档结果；thresholds_reviewed.json 为起点区间和对应实际任务启动速率；independent_audit.json 为独立审计；各策略目录保留原始 Agent 请求、父子依赖、实际生成、逐步队列、NPU 采样及物理账本。所有本轮模型进程已关闭，见 npu_final.txt。']
    (out/'report_zh.md').write_text('\n'.join(lines)+'\n')
    import subprocess
    r=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=15)
    (out/'npu_final.txt').write_text(r.stdout+r.stderr)
    assert r.stdout.count('No running processes found')==4,'foreign or unclosed NPU process; inspect state'
    (out/'final_delivery.json').write_text(json.dumps(dict(passed=True,groups=len(groups),formal_requests=completion['requests'],independent_audit_passed=True,owned_inference_processes_closed=True),indent=2))
    print(json.dumps(thresholds,ensure_ascii=False))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
