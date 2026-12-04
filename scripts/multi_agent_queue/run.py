"""Causal six-agent workflow queue-onset pilot; real local NPU inference only."""
import collections,concurrent.futures as futures,datetime,hashlib,json,math,os,shutil,subprocess,sys,threading,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/trace_a_compare'))
import run as trace
base=trace.base
POLICIES=['join-shortest-weight-q','lmetric-q','preble-q','dynamo-q']
NODES=['planner','worker_0','worker_1','worker_2','summarizer','reviewer']
OUTPUTS=dict(planner=64,worker_0=128,worker_1=128,worker_2=128,summarizer=96,reviewer=64)
TASKS=64
FRACTIONS=[round(.5+.3*i,2) for i in range(10)]


def write(p,v):
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def digest(value):return hashlib.sha256(value).hexdigest()
def progress(out,stage,**kw):
    value=dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,**kw)
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
    print(json.dumps(value,ensure_ascii=False),flush=True)
def repeated(text,count):
    ids=base.TOKENIZER.encode(text*max(100,count),add_special_tokens=False).ids[:count]
    value=base.TOKENIZER.decode(ids,skip_special_tokens=False)
    assert base.TOKENIZER.encode(value,add_special_tokens=False).ids==ids
    return value

def setup(out):
    cfg=json.loads((ROOT/'configs/four_npu/experiment.json').read_text())
    cfg.update(physical_devices=[0,3,4,6],max_num_seqs=8,max_model_len=8192,
        engine_base_port=18781,router_port=18790,request_timeout_seconds=300,
        policies=POLICIES,measured_requests=None,repeats=1,
        scope='synthetic causal multi-agent queue-onset pilot; local policy ports',
        load_semantics='workflow starts/s divided by common calibrated load-only workflow capacity',
        model=str(Path('/models/Qwen2.5-7B-Instruct')))
    base.CONFIG.update(cfg);base._dual.PHYS_DEVICES=cfg['physical_devices']
    os.environ['LMETRIC_PHYSICAL_DEVICES']=','.join(map(str,cfg['physical_devices']))
    write(out/'intended_config.json',cfg)
    method=dict(workflow='planner -> three parallel workers -> summarizer -> reviewer',requests_per_workflow=6,
        semantics='distinct role-labelled agents; children include actual streamed parent text; fixed DAG and output lengths; semantic quality not scored',
        outputs=OUTPUTS,shared_context='256-token common prefix + 512-token family prefix, four task families; task-specific suffix shared by agents of one workflow',
        measured_workflows_per_tier=TASKS,load_fractions=FRACTIONS,
        calibration=dict(policy=POLICIES[0],active_workflows=24,arrival_mode='completion-refilled closed loop',
            refill_seconds=120,measurement_seconds=[30,90],saturation_min_positive_waiting_step_fraction=.5,
            retry_active_workflows_if_no_queue=48),
        pilot_criteria=dict(first_queue='at least one completed native scheduler step has waiting > 0 on any replica',
            sustained_queue='aggregate post-step queue snapshots stay positive for >=10 seconds',
            caveat='snapshot-held intervals are estimates between post-step observations, not hardware utilization or exact enqueue residence time',
            queue_count_is_not_router_waiting=True),
        stop_rule='per policy, stop ascending tiers after both first and sustained queues are observed; otherwise scan through 320%; failures stop that policy and remain visible',
        capacity_caveat='one workload/configuration-specific steady-window reference, not a proven platform maximum; held constant for all policies',
        safety=dict(max_workflows_per_tier=64,max_llm_inflight_per_tier=192,router_limit=256,request_timeout_seconds=300),
        policy_versions=dict(lmetric='local base LMetric without two-stage hotspot protection',
            load_only='local corrected 3*router_waiting+bs',
            preble='local preble-q/AIBrix-derived port, A800 cost model, 180s window, threshold 0.5; NPU model not tuned',
            dynamo='local dynamo-q decode-node score port with weight 1; NOT official Dynamo v1.1.0 full-stack KV router'),
        sampling='engine generation override temperature=0, fixed min=max output tokens; no second chat template',
        fairness='same root tasks, output budgets and workflow start plan; dependent prompts can differ with actual generation and scheduling',
        native_observation='AGENT_QUEUE after every real EngineCore step with host monotonic timestamp; independent VALIDATION_STEP and journal/pool checks',
        no_model_download=True)
    write(out/'method.json',method)
    write(out/'model_files.json',[dict(name=p.name,bytes=p.stat().st_size) for p in Path(cfg['model']).iterdir() if p.is_file()])
    write(out/'tokenizer.json',dict(sha256=digest(Path(cfg['model'],'tokenizer.json').read_bytes())))
    global COMMON,FAMILIES
    COMMON=repeated('You are one role in a cooperative analysis workflow. Use the supplied evidence and previous agents reports. Keep the answer clear and relevant. ',256)
    topics=['A regional railway service must improve reliability while limiting costs. Evaluate timetables, passenger demand, and maintenance. ',
        'A coastal city must plan water conservation and flood resilience. Evaluate drainage, storage, households, and seasonal weather. ',
        'A university library must improve access to digital resources. Evaluate search quality, staffing, training, and accessibility. ',
        'A hospital operations team must reduce appointment delays. Evaluate scheduling, travel access, staffing, and follow-up processes. ']
    FAMILIES=[repeated(t,512) for t in topics]
    write(out/'root_tasks.json',[dict(workflow_id=i,family=i%4,text=root_text(i)) for i in range(TASKS)])
    src=out/'source';src.mkdir()
    for p in list((ROOT/'scripts/multi_agent_queue').glob('*.py'))+[ROOT/'scripts/four_npu/experiment.py',ROOT/'scripts/trace_a_compare/run.py',ROOT/'scripts/dual_npu/experiment.py',ROOT/'scripts/kv_journal/launch_gateway.py']:
        shutil.copy2(p,src/str(p.relative_to(ROOT)).replace('/','__'))
    for p in [ROOT/'blitz-router/router/src/engine/colocation.rs',ROOT/'blitz-router/router/src/engine/vllm_http.rs',ROOT/'blitz-router/router/src/scheduler/policies/preble/block_hash.rs',ROOT/'blitz-router/router/src/scheduler/policies/dsl_runtime.rs',ROOT/'blitz-router/router/src/scheduler/policies/dynamo.rs']:
        shutil.copy2(p,src/str(p.relative_to(ROOT)).replace('/','__'))
    write(out/'source_sha256.json',{p.name:digest(p.read_bytes()) for p in src.iterdir()})
    return method

def root_text(i):
    return COMMON+'\nReference dossier:\n'+FAMILIES[i%4]+f'\nCase identifier: {i:04d}. Budget units: {100+i%13}. Planning horizon: {3+i%4} years. Evaluate options A, B and C for this case.\n'
def content(row):
    return ''.join(c['chunk']['choices'][0]['delta'].get('content','') or '' for c in row['chunks'] if c['chunk']['choices'][0]['delta'].get('role') is None)

class Session(trace.Session):
    def __init__(self,out,policy):
        super().__init__(out,policy)
        self.status['scope']='synthetic causal multi-agent workflow queue-onset pilot'
        self.env['VLLM_LMETRIC_CONTEXT_LIMIT']='8192'
        self.status['sampling_override']={'temperature':0}
        self.save()
    def engine_cmd(self,idx):
        cmd=base.FourSession.engine_cmd(self,idx)
        cmd[2]=str(ROOT/'scripts/multi_agent_queue/launch.py')
        return cmd+['--override-generation-config',json.dumps({'temperature':0})]
    def queue(self,idx):return base.tagged(self.out/f'engine_{idx}.log','AGENT_QUEUE')

class SmiMonitor:
    def __init__(self,path):self.path=path;self.stop=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True)
    def run(self):
        with self.path.open('x') as f:
            while not self.stop.is_set():
                start=time.monotonic_ns()
                try:r=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=10);value=dict(monotonic_ns=start,stdout=r.stdout,stderr=r.stderr,returncode=r.returncode)
                except Exception as e:value=dict(monotonic_ns=start,error=repr(e))
                f.write(json.dumps(value)+'\n');f.flush();self.stop.wait(2)
    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join(15)


def workflow(s,i,label,planned_ns=None,release=None):
    if planned_ns:
        delay=(planned_ns-time.monotonic_ns())/1e9
        if delay>0:time.sleep(delay)
    started=time.monotonic_ns();rows=[];node_rows={};root=root_text(i)
    def node(name,parents):
        ready=time.monotonic_ns()
        for p in parents:assert node_rows[p]['end_ns']<=ready
        pieces=[root]
        for p in parents:pieces.append('\nReport from '+p+':\n'+content(node_rows[p]))
        instructions=dict(planner='You are the planning agent. Divide the case into three complementary analyses and state their objectives.',
            worker_0='You are the cost analysis agent. Evaluate costs and tradeoffs for the assigned case.',
            worker_1='You are the reliability analysis agent. Evaluate operational reliability and risks for the case.',
            worker_2='You are the implementation analysis agent. Evaluate feasibility and a practical implementation sequence.',
            summarizer='You are the synthesis agent. Combine the three analyses into one recommendation, explaining the tradeoffs.',
            reviewer='You are the review agent. Check the combined recommendation for gaps and return a final assessment.')
        pieces.append('\nAgent role: '+name+'\n'+instructions[name]+'\nResponse:\n')
        text=''.join(pieces);ids=base.TOKENIZER.encode(text,add_special_tokens=False).ids
        assert len(ids)+OUTPUTS[name]<=base.CONFIG['max_model_len']
        fixture=dict(text=text,input_tokens=ids,output_length=OUTPUTS[name],source_index=i)
        r=s.request(fixture,f'{label}_wf{i:04d}_{name}',planned_ns=planned_ns if name=='planner' else ready)
        r.update(workflow_id=i,agent_id=f'wf{i:04d}:{name}',node=name,parents=parents,ready_ns=ready,
            root_sha256=digest(root.encode()),prompt_sha256=digest(text.encode()))
        if 'error' in r:raise RuntimeError(('agent request failed',i,name,r['error']))
        with s.lock:
            rows.append(r);node_rows[name]=r
            with (s.out/(label+'_agent_nodes.jsonl')).open('a') as f:f.write(json.dumps(r)+'\n')
        return r
    try:
        node('planner',[])
        with futures.ThreadPoolExecutor(max_workers=3) as pool:
            workers=[pool.submit(node,name,['planner']) for name in NODES[1:4]]
            for f in workers:f.result()
        node('summarizer',['planner','worker_0','worker_1','worker_2'])
        node('reviewer',['planner','worker_0','worker_1','worker_2','summarizer'])
        ended=time.monotonic_ns()
        record=dict(workflow_id=i,label=label,planned_ns=planned_ns,start_ns=started,end_ns=ended,
            workflow_latency_ms=(ended-started)/1e6,root_arrival_lateness_ms=(started-planned_ns)/1e6 if planned_ns else None,
            requests=len(rows),node_request_ids={name:r['request_id'] for name,r in node_rows.items()},passed=True)
    except Exception as e:
        record=dict(workflow_id=i,label=label,planned_ns=planned_ns,start_ns=started,end_ns=time.monotonic_ns(),passed=False,error=repr(e),requests=len(rows))
    with s.lock:
        with (s.out/(label+'_workflows.jsonl')).open('a') as f:f.write(json.dumps(record)+'\n')
    return record,rows

def warmup(s):
    root=root_text(0)
    ids=base.TOKENIZER.encode(root,add_special_tokens=False).ids
    def send(i):return s.request(dict(text=root+str(i),input_tokens=base.TOKENIZER.encode(root+str(i),add_special_tokens=False).ids,source_index=-1-i,output_length=16),f'warmup_{i}')
    with futures.ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(send,range(8)))
    assert all('error' not in r for r in rows)
    s.drain();s.verify(filename='warmup_verified.json');s.reconcile(rows,'warmup_reconciled.jsonl');s.reset()


def policy_audit(s,rows):
    # New binaries expose their startup parameters. Require an exact frozen
    # record and a version-aware audit rather than silently using old constants.
    with (s.out/'gateway.log').open() as _source:
        _parameterized='POLICY_PARAMETERS ' in _source.read(65536)
    if _parameterized or s.status.get('policy_parameters'):
        sys.path.insert(0,str(ROOT/'scripts/policy_cpu'))
        from policy_port_audit import audit_session
        return audit_session(s,rows,base)
    extra=collections.defaultdict(list)
    if s.policy=='preble-q':
        for line in base.log_lines(s.out/'gateway.log'):
            if ' PREBLE_CANDIDATE ' in line:
                f=base.fields(line);extra[int(f['request_id'])].append(f)
    n=0
    for r in rows:
        cs=[c for c in r['candidates'] if c['routing_enabled']=='true'];chosen=r['engine']
        if s.policy=='dynamo-q':
            def score(c):
                hits=int(c['hit_tokens'])//128;new=max(0,len(r['input_tokens'])-hits*128)
                blocks=max(0,math.ceil(len(r['input_tokens'])/128)-hits)+int(c['all_tokens'])//128
                return int((new/128+blocks)*1000)
            assert score(next(c for c in cs if int(c['engine'])==chosen))==min(map(score,cs))
        elif s.policy=='preble-q':
            es={int(c['engine']):c for c in extra[r['request_id']][-4:]};assert len(es)==4
            chosen_c=next(c for c in cs if int(c['engine'])==chosen)
            if max(int(c['hit_tokens']) for c in cs)/len(r['input_tokens'])>.5:
                key=lambda c:(int(c['hit_tokens']),-int(es[int(c['engine'])]['preble_load']))
                assert key(chosen_c)==max(map(key,cs))
            else:
                key=lambda c:int(es[int(c['engine'])]['preble_cost_scaled'])
                assert key(chosen_c)==min(map(key,cs))
        n+=1
    return dict(requests=n,score_decisions_verified=True)

def queue_stats(s,start,end):
    streams={i:[r for r in s.queue(i) if start<=r['monotonic_ns']<=end] for i in s.idxs}
    merged=sorted((r['monotonic_ns'],i,r) for i,rs in streams.items() for r in rs)
    state={i:0 for i in s.idxs};prev=start;positive_ns=0;episode_start=None;longest_ns=0;episodes=[];peak=0;first=None
    for timestamp,idx,r in merged+[(end,-1,None)]:
        active=sum(state.values())>0
        if active:positive_ns+=timestamp-prev
        if idx>=0:state[idx]=r['waiting']
        now_active=sum(state.values())>0
        if now_active and not active:
            episode_start=timestamp
            if first is None:first=timestamp
        if active and (not now_active or idx==-1):
            duration=timestamp-episode_start;longest_ns=max(longest_ns,duration)
            episodes.append(dict(start_ns=episode_start,end_ns=timestamp,seconds=duration/1e9));episode_start=None
        peak=max(peak,sum(state.values()));prev=timestamp
    by={}
    for i,rs in streams.items():
        positive=[r for r in rs if r['waiting']>0]
        by[str(i)]=dict(samples=len(rs),positive_samples=len(positive),positive_step_fraction=len(positive)/len(rs) if rs else 0,
            peak_waiting=max((r['waiting'] for r in rs),default=0),peak_running=max((r['running'] for r in rs),default=0),
            waiting_p95=base.percentile([r['waiting'] for r in rs],.95))
        # Independent wrapper must report the same native state for every step.
        independent={r['seq']:r for r in base.tagged(s.out/f'engine_{i}.log','VALIDATION_STEP')}
        assert all(independent[r['seq']]['waiting']==r['waiting'] and independent[r['seq']]['running']==r['running'] for r in rs)
    return dict(first_positive_ns=first,first_queue=first is not None,peak_aggregate_waiting=peak,
        snapshot_held_positive_fraction=positive_ns/max(1,end-start),longest_snapshot_held_positive_seconds=longest_ns/1e9,
        sustained_queue=longest_ns>=10_000_000_000,per_engine=by,episodes=episodes)


def summarize(s,label,records,rows,start,arrival_end,end,extra=None):
    assert all(w['passed'] for w in records),(label,'workflow failures',[w for w in records if not w['passed']])
    assert len(rows)==6*len(records)
    s.drain();s.verify(filename=label+'_verified.json')
    reconciled=s.reconcile(rows,output_name=label+'_reconciled.jsonl')
    audit=policy_audit(s,reconciled)
    queues=queue_stats(s,start,end)
    outputs=sum(len(r['generated_ids']) for r in reconciled)
    assert outputs==len(records)*sum(OUTPUTS.values())
    stats={}
    for key in ('ttft_ms','tpot_ms','latency_ms'):
        values=[r[key] for r in reconciled if r[key] is not None]
        stats[key]=dict(mean=sum(values)/len(values),p50=base.percentile(values,.5),p95=base.percentile(values,.95))
    late=[w['root_arrival_lateness_ms'] for w in records if w.get('root_arrival_lateness_ms') is not None]
    if late:assert base.percentile(late,.95)<100,'workflow sender cannot maintain offered arrivals'
    summary=dict(label=label,policy=s.policy,workflows=len(records),requests=len(reconciled),failures=0,
        start_ns=start,arrival_end_ns=arrival_end,end_ns=end,elapsed_seconds=(end-start)/1e9,
        arrival_span_seconds=(arrival_end-start)/1e9,drain_seconds=max(0,(end-arrival_end)/1e9),
        completed_workflows_per_second=len(records)/((end-start)/1e9),
        model_request_throughput_rps=len(rows)/((end-start)/1e9),
        actual_llm_send_span_rps=(len(rows)-1)/((max(r['sent_ns'] for r in rows)-min(r['sent_ns'] for r in rows))/1e9),
        actual_output_tokens=outputs,actual_input_tokens=sum(len(r['input_tokens']) for r in reconciled),
        actual_hit_tokens=sum(r['actual_hits'] for r in reconciled),prefill_work=sum(r['prefill_work'] for r in reconciled),
        queues_during_root_arrivals=queue_stats(s,start,arrival_end),
        workflow_latency_p50_ms=base.percentile([w['workflow_latency_ms'] for w in records],.5),
        workflow_latency_p95_ms=base.percentile([w['workflow_latency_ms'] for w in records],.95),
        root_lateness_p95_ms=base.percentile(late,.95),metrics=stats,queues=queues,policy_audit=audit,
        final_ledger_closed=True,dependencies_verified=True,extra=extra)
    assert summary['actual_hit_tokens']+summary['prefill_work']==summary['actual_input_tokens']
    write(s.out/(label+'_summary.json'),summary)
    return summary

def calibrate(s,out,method):
    cfg=method['calibration'];cap=cfg['active_workflows']
    for attempt,active in enumerate([cap,cfg['retry_active_workflows_if_no_queue']]):
        s.reset();label=f'calibration_{attempt}'
        shutil.copy2(s.out/'verified_state.json',s.out/(label+'_cold.json'))
        start=time.monotonic_ns();deadline=start+int(cfg['refill_seconds']*1e9)
        measurement_start=start+int(cfg['measurement_seconds'][0]*1e9);measurement_end=start+int(cfg['measurement_seconds'][1]*1e9)
        records=[];rows=[];next_id=0
        progress(out,'calibration_start',active_workflows=active,seconds=cfg['refill_seconds'])
        with SmiMonitor(s.out/(label+'_npu_samples.jsonl')):
            with futures.ThreadPoolExecutor(max_workers=active) as pool:
                pending={pool.submit(workflow,s,i,label):i for i in range(active)};next_id=active;last_status=time.monotonic()
                while pending:
                    done,_=futures.wait(pending,timeout=1,return_when=futures.FIRST_COMPLETED)
                    for f in done:
                        pending.pop(f);w,rs=f.result();records.append(w);rows.extend(rs)
                        assert w['passed'],w
                        if time.monotonic_ns()<deadline:
                            i=next_id;next_id+=1;pending[pool.submit(workflow,s,i,label)]=i
                    if time.monotonic()-last_status>20:
                        progress(out,'calibration_progress',completed=len(records),active=len(pending),elapsed_seconds=(time.monotonic_ns()-start)/1e9);last_status=time.monotonic()
        end=max(w['end_ns'] for w in records)
        summary=summarize(s,label,records,rows,start,deadline,end)
        q=queue_stats(s,measurement_start,measurement_end)
        completed=[w for w in records if measurement_start<=w['end_ns']<measurement_end]
        seconds=(measurement_end-measurement_start)/1e9;capacity=len(completed)/seconds
        saturated=all(e['positive_step_fraction']>=cfg['saturation_min_positive_waiting_step_fraction'] for e in q['per_engine'].values())
        value=dict(reference_workflows_per_second=capacity,reference_llm_rps_nominal=6*capacity,
            measurement_seconds=seconds,completed_workflows_in_window=len(completed),active_workflows=active,
            positive_native_queue_on_all_replicas=saturated,queues=q,source=s.out.name+'/'+label+'_summary.json',
            capacity_is_common_workload_reference_not_hardware_maximum=True)
        write(out/(label+'_capacity.json'),value)
        progress(out,'calibration_result',capacity_wps=capacity,completed=len(completed),saturated=saturated)
        if saturated and len(completed)>=12:
            write(out/'capacity.json',value);return capacity
    raise RuntimeError('Unable to establish a queued common baseline; no percentage labels will be issued')


def tier(s,out,fraction,capacity):
    label='load_'+str(round(fraction*100));s.reset()
    shutil.copy2(s.out/'verified_state.json',s.out/(label+'_cold.json'))
    wps=fraction*capacity;start=time.monotonic_ns()+300_000_000
    plans=[dict(workflow_id=i,planned_ns=start+round(i/wps*1e9),root_sha256=digest(root_text(i).encode())) for i in range(TASKS)]
    write(s.out/(label+'_plan.json'),dict(workflow_start_rps=wps,load_fraction=fraction,capacity_wps=capacity,
        origin_ns=start,workflows=plans,interval_definition='uniform workflow starts; causal child requests are released only after parents finish'))
    progress(out,'tier_start',policy=s.policy,load_percent=round(100*fraction),workflow_start_rps=wps,nominal_llm_rps=6*wps)
    records=[];rows=[]
    with SmiMonitor(s.out/(label+'_npu_samples.jsonl')):
        with futures.ThreadPoolExecutor(max_workers=TASKS) as pool:
            pending={pool.submit(workflow,s,p['workflow_id'],label,p['planned_ns']):p['workflow_id'] for p in plans}
            last_status=time.monotonic()
            while pending:
                done,_=futures.wait(pending,timeout=1,return_when=futures.FIRST_COMPLETED)
                for f in done:
                    pending.pop(f);w,rs=f.result();records.append(w);rows.extend(rs)
                if time.monotonic()-last_status>25:
                    progress(out,'tier_progress',policy=s.policy,load_percent=round(100*fraction),completed=len(records),pending=len(pending),elapsed_seconds=(time.monotonic_ns()-start)/1e9);last_status=time.monotonic()
    end=max(w['end_ns'] for w in records)
    summary=summarize(s,label,records,rows,start,plans[-1]['planned_ns'],end,
        extra=dict(load_fraction=fraction,workflow_start_rps=wps,nominal_llm_rps=6*wps,common_capacity_wps=capacity))
    with (out/'groups.jsonl').open('a') as f:f.write(json.dumps(summary)+'\n')
    progress(out,'tier_complete',policy=s.policy,load_percent=round(100*fraction),first_queue=summary['queues']['first_queue'],
        sustained_queue=summary['queues']['sustained_queue'],peak_waiting=summary['queues']['peak_aggregate_waiting'],
        longest_positive_seconds=summary['queues']['longest_snapshot_held_positive_seconds'],ttft_p95_ms=summary['metrics']['ttft_ms']['p95'])
    report(out)
    return summary


def report(out):
    groups=[json.loads(l) for l in (out/'groups.jsonl').open()] if (out/'groups.jsonl').exists() else []
    rows=[]
    for policy in POLICIES:
        gs=sorted([g for g in groups if g['policy']==policy],key=lambda g:g['extra']['load_fraction'])
        first=next((g for g in gs if g['queues']['first_queue']),None)
        sustained=next((g for g in gs if g['queues']['sustained_queue']),None)
        def observed(g):
            if not g:return None
            pct=round(g['extra']['load_fraction']*100);previous=max([round(x['extra']['load_fraction']*100) for x in gs if x['extra']['load_fraction']<g['extra']['load_fraction'] and not x['queues']['first_queue']],default=None)
            return dict(first_observed_load_percent=pct,previous_tested_no_queue_percent=previous,
                workflow_start_rps=g['extra']['workflow_start_rps'],nominal_llm_rps=g['extra']['nominal_llm_rps'],
                evidence=g['label'],peak_aggregate_waiting=g['queues']['peak_aggregate_waiting'],
                longest_positive_seconds=g['queues']['longest_snapshot_held_positive_seconds'])
        rows.append(dict(policy=policy,tested_loads_percent=[round(g['extra']['load_fraction']*100) for g in gs],first_queue=observed(first),sustained_queue=observed(sustained)))
    (out/'thresholds.json').write_text(json.dumps(rows,indent=2))
    lines=['# 多 Agent 后端排队起点预实验','',
        '六个角色请求：规划 → 三执行并行 → 汇总 → 评审。后续请求使用真实前序输出。固定输出长度，用本地 Qwen2.5-7B 和四张 Ascend 910B2，单卡 8 并发。',
        '','这是合成因果工作流与本地路由移植版的单次预跑，不是公开多 Agent 基准、任务质量评估或官方 Dynamo v1.1.0 完整系统测试。Preble 使用仓库默认 A800 代价模型，未按 NPU 调参。','',
        '各档百分比均相对同一个仅负载策略持续积压测量窗口的工作流完成速率；不沿用旧 Trace A 容量。档位 50%、80%、110%……320%。每档 64 个工作流，384 次模型请求。',
        '','首次排队：任一卡任一实际完成调度步的原生 waiting > 0。持续排队：合并逐步队列快照保持正等待至少 10 秒；快照间状态保持仅为观察估计。百分比是首次观察档位，不是精确物理容量阈值。','',
        '| 策略 | 已测负载 | 首次观察排队 | 首次观察持续排队 |','|---|---|---|---|']
    for r in rows:
        show=lambda x:str(x['first_observed_load_percent'])+'%' if x else '尚未观察到'
        lines.append('|'+r['policy']+'|'+','.join(str(x)+'%' for x in r['tested_loads_percent'])+'|'+show(r['first_queue'])+'|'+show(r['sustained_queue'])+'|')
    lines+=['','全部逐档结果见 groups.jsonl；逐请求原始 SSE、Agent ID、依赖和实际输入输出位于各策略目录。每组核验原生队列与独立包装器一致、实际生成长度、实际缓存命中/预填充工作量、路由评分和最终账本。',
        '','本轮扫描在每个策略都观察到首次排队及至少 10 秒持续排队后停止该策略继续加压；未满足则继续到 320%。这不代表已运行全部 40 个策略×负载组合。',
        '','容量与 NPU 利用率、平均任务启动速率与模型请求瞬时速率均不是同一指标。生成依赖意味着不同策略下游实际输入可能不同；保留全部 prompt 哈希以供复查。']
    (out/'report_zh.md').write_text('\n'.join(lines)+'\n')


def main(out):
    method=setup(out);progress(out,'experiment_start',policies=POLICIES,method=method)
    capacity=None;all_summaries=[];failures=[]
    for index,policy in enumerate(POLICIES):
        s=Session(out/f'policy_{index}_{policy}',policy)
        try:
            progress(out,'engine_start',policy=policy)
            s.start();progress(out,'engines_ready',policy=policy);warmup(s)
            if capacity is None:capacity=calibrate(s,out,method)
            for fraction in FRACTIONS:
                g=tier(s,out,fraction,capacity);all_summaries.append(g)
                if g['queues']['sustained_queue']:break
            s.status['passed']=True;s.save()
        except BaseException as e:
            failure=dict(policy=policy,error=repr(e),traceback=traceback.format_exc())
            failures.append(failure);write(s.out/'failure.json',failure);s.status.update(passed=False,failure=repr(e));s.save()
            progress(out,'policy_failed',**failure)
            if capacity is None:raise
        finally:s.close();report(out)
    report(out)
    write(out/'completion.json',dict(passed=not failures,failures=failures,groups=len(all_summaries),
        workflows=sum(g['workflows'] for g in all_summaries),requests=sum(g['requests'] for g in all_summaries),
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    progress(out,'experiment_complete',groups=len(all_summaries),failures=failures)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
