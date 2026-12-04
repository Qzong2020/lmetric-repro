"""Real four-NPU inference, native queue-onset calibration and frozen comparisons."""
import concurrent.futures as cf
import datetime,hashlib,importlib.util,json,math,os,shutil,sys,time,traceback
from pathlib import Path
import stream_audit
import gzip
import seekable_logs
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('agent_harness',ROOT/'scripts/multi_agent_queue/run.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
base=h.base
POLICIES=h.POLICIES
# Parent harnesses prepend their own script directories; local reports belong here.
sys.path.insert(0,str(Path(__file__).resolve().parent))
def write(p,v):
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def progress(out,stage,**kw):h.progress(out,stage,**kw)

def archive_session(directory):
    """Losslessly compact only closed sessions; retain hashes for both forms."""
    records=[]
    for path in sorted([*directory.glob('*.log'),*directory.glob('*.jsonl')]):
        if path.stat().st_size<1024*1024:continue
        dest=path.with_name(path.name+'.gz');assert not dest.exists()
        digest=hashlib.sha256();size=path.stat().st_size
        with path.open('rb') as src,dest.open('xb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=1,mtime=0) as gz:
                while block:=src.read(4*1024*1024):digest.update(block);gz.write(block)
        with gzip.open(dest,'rb') as f:checked=hashlib.file_digest(f,'sha256').hexdigest()
        assert checked==digest.hexdigest()
        records.append(dict(original=path.name,original_bytes=size,original_sha256=checked,archive=dest.name,archive_bytes=dest.stat().st_size,archive_sha256=sha(dest)))
        path.unlink()
    write(directory/'archive_manifest.json',records)

class Session(h.Session):
    def __init__(self,out,policy):
        self.log_pumps=[]
        if base.CONFIG.get('datasets')==['weka']:out=seekable_logs.LogPath(out)
        super().__init__(out,policy)
        self.status['scope']='Weka / Trace B frozen real-trace replay; local four-policy ports'
        self.env['VLLM_LMETRIC_CONTEXT_LIMIT']=str(base.CONFIG['max_model_len'])
        if base.CONFIG.get('datasets')==['weka']:
            self.env['PYTHONPATH']=str(ROOT/'scripts/real_agent_compare')+':'+self.env['PYTHONPATH']
            self.status['transport']='Connection: close for completion responses; no retry; HTTP admission journal'
            self.status['log_integrity_mode']='process_serialized_stdio'
        self.save()
    def spawn(self,cmd,name,env):
        if base.CONFIG.get('datasets')==['weka']:
            if name.startswith('engine_'):env=dict(env,WEKA_LOG_LOCKFILE=str(self.out/(name+'.lock')))
            return seekable_logs.spawn(self,cmd,name,env)
        return super().spawn(cmd,name,env)
    def close(self):
        if not self.log_pumps:return super().close()
        for p in reversed(self.processes):base.stop_owned(p)
        try:
            records=[pump.join() for pump in self.log_pumps]
            write(self.out/'live_log_archives.json',records)
        except BaseException as e:
            self.status.update(passed=False,log_capture_failure=repr(e));self.save();raise
        self.smi('npu_after.txt');self.status['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat();self.save()
    def drain(self,idxs=None):return super().drain(self.idxs if idxs is None else idxs)
    def states(self):
        return stream_audit.latest_states(self.out/'gateway.log',base.strip_ansi)
    def verify(self,idxs=None,filename='verified_state.json',allow_terminal_error=()):
        return stream_audit.verify(self,base,idxs,filename,allow_terminal_error)
    def engine_cmd(self,idx):
        cmd=super().engine_cmd(idx)
        if base.CONFIG['max_model_len']>32768:
            cmd+=['--hf-overrides',json.dumps({'rope_scaling':{'rope_type':'yarn','factor':4.0,'original_max_position_embeddings':32768}})]
        if base.CONFIG.get('datasets')==['weka']:
            cmd+=['--middleware','backend_transport.CloseCompletionConnections']
        return cmd

def setup(out,dataset):
    stream_audit.install(base)
    validation=json.loads((out/f'{dataset}_validation.json').read_text());assert validation['passed']
    maximum=validation['max_context'];length=16384 if maximum<=16384 else (32768 if maximum<=32768 else 131072)
    seqs=min(8,4095//math.ceil(maximum/128));assert seqs>=1
    cfg=json.loads((ROOT/'configs/four_npu/experiment.json').read_text())
    cfg.update(physical_devices=[3,4,5,6],max_num_seqs=seqs,max_model_len=length,
        engine_base_port=18881,router_port=18890,request_timeout_seconds=1800,
        router_max_concurrent_requests=1024,policies=POLICIES,measured_requests=None,repeats=1,
        scope='real trace queue-onset and 150% comparison',datasets=[dataset],warmup_requests=8,
        loads={'observed_onset':1.0,'one_point_five_onset':1.5},
        load_semantics='Weka: open-loop workflow starts/s times fixed requests/workflow; ready children gated by actual completions, no trace tool waits. Trace B: source timestamp shape scaled to N/nominal_rps.')
    base.CONFIG.update(cfg);base._dual.PHYS_DEVICES=cfg['physical_devices']
    os.environ['LMETRIC_PHYSICAL_DEVICES']='3,4,5,6'
    if not (out/f'{dataset}_config.json').exists():write(out/f'{dataset}_config.json',cfg)
    else:assert json.loads((out/f'{dataset}_config.json').read_text())==cfg
    if not (out/'method.json').exists():
        write(out/'method.json',dict(
            user_decision='Each dataset uses a common onset rate detected using join-shortest-weight-q; compare all four at that rate and 1.5x; one measured run per cell, 16 total',
            native_queue='at least one completed native EngineCore step has scheduler.waiting > 0, independently matched against VALIDATION_STEP; not Router waiting or device utilization',
            onset_search='start at 4 requests/s nominal, double until positive or halve until negative; then two arithmetic bisections between highest tested negative and lowest tested positive; use positive endpoint. Finite-trace observed onset, not exact sustainable capacity',
            calibration_dataset='same frozen request set, prompt/output lengths, arrival shape, dependencies and backend settings as formal groups',
            pacing='Trace B original timestamps scaled to N/rps duration. Weka documented separately in weka_validation.json. Nominal rates count all requests, but DAG dependencies may delay actual dispatch',
            cache='short kernel warmup then verified idle prefix-cache reset before every calibration and formal cell; Preble history resets with cache-reset journal',
            model='/models/Qwen2.5-7B-Instruct; fixed requested output lengths and temperature=0 generation override',
            ports=dict(load_only='3*Router waiting+bs',lmetric='base LMetric, no hotspot protection',preble='AIBrix-derived local port, original A800 costs, not NPU calibrated',dynamo='local decode-node score port, not official Dynamo v1.1.0 full stack'),
            limitations='anonymous hash-reconstructed prompts; no task-quality inference; one repeat; onset can fluctuate; 150% is relative to observed queue onset, not 150% NPU utilization',
            safety='front-door limit 1024; same dataset-specific backend concurrency for every policy; worst full-context reservation fits 4095 usable KV blocks without prefix reuse; failures remain visible'))
    if not (out/'bins').exists():
        (out/'bins').mkdir()
        original=ROOT/'results/multi_agent_queue_20261029T092040Z'
        builds=json.loads((original/'builds.json').read_text())
        for b in builds:
            src=original/'bins'/b['policy'];assert sha(src)==b['sha256'];os.link(src,out/'bins'/b['policy'])
        write(out/'builds.json',dict(reused_tested_builds_from=str(original),builds=builds))
    src=out/'source';src.mkdir(exist_ok=True)
    for p in list((ROOT/'scripts/real_agent_compare').glob('*.py'))+[ROOT/'scripts/multi_agent_queue/run.py',ROOT/'scripts/multi_agent_queue/launch.py',ROOT/'scripts/trace_a_compare/run.py',ROOT/'scripts/four_npu/experiment.py',ROOT/'scripts/dual_npu/experiment.py']:
        dest=src/(dataset+'__'+str(p.relative_to(ROOT)).replace('/','__'))
        if not dest.exists():shutil.copy2(p,dest)
    (out/'source_sha256.json').write_text(json.dumps({p.name:sha(p) for p in src.iterdir()},indent=2))
    return cfg

def warmup(s):
    fixtures=h.trace.short_fixtures()
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(lambda r:s.request(r,'warmup_'+str(r['source_index'])),fixtures))
    assert all('error' not in r for r in rows)
    s.drain();s.verify(filename='warmup_verified.json');s.reconcile(rows,'warmup_reconciled.jsonl');s.reset()

def replay(s,out,dataset,fixtures,rps,label,formal):
    s.reset();shutil.copy2(s.out/'verified_state.json',s.out/(label+'_cold.json'))
    n=len(fixtures);origin=min(r['timestamp_seconds'] for r in fixtures);span=max(r['timestamp_seconds'] for r in fixtures)-origin
    assert n>1 and span>0
    # Scaling preserves source bursts. Weka dependency gates can delay release.
    duration=n/rps;start=time.monotonic_ns()+1_000_000_000
    workflows=len({r['workflow_index'] for r in fixtures}) if dataset=='weka' else None
    per_workflow=n/workflows if workflows else None
    plan={r['source_index']:dict(source_index=r['source_index'],offset_seconds=(r['workflow_index']*per_workflow/rps if dataset=='weka' else (r['timestamp_seconds']-origin)/span*duration),
        parents=r.get('parents',[]),input_tokens=len(r['input_tokens']),output_tokens=r['output_length']) for r in fixtures}
    write(s.out/(label+'_plan.json'),dict(origin_ns=start,nominal_rps=rps,dataset=dataset,requests=list(plan.values())))
    gates={r['source_index']:__import__('threading').Event() for r in fixtures};results={}
    def send(r):
        p=plan[r['source_index']];planned=start+round(p['offset_seconds']*1e9)
        delay=(planned-time.monotonic_ns())/1e9
        if delay>0:time.sleep(delay)
        for parent in p['parents']:
            gates[parent].wait()
            if 'error' in results[parent]:
                row=dict(source_index=r['source_index'],error='dependency failed',end_ns=time.monotonic_ns())
                results[r['source_index']]=row;gates[r['source_index']].set();return row
        ready=time.monotonic_ns()
        row=s.request(r,f'{label}_{r["source_index"]}',planned_ns=planned)
        row.update(agent_id=r.get('agent_id'),parents=p['parents'],ready_ns=ready)
        results[r['source_index']]=row;gates[r['source_index']].set();return row
    progress(out,'group_start',dataset=dataset,policy=s.policy,label=label,formal=formal,rps=rps,requests=n)
    with h.SmiMonitor(s.out/(label+'_npu.jsonl')):
        with cf.ThreadPoolExecutor(max_workers=n) as pool:
            pending={pool.submit(send,r) for r in fixtures};records=[];last=time.monotonic()
            while pending:
                done,pending=cf.wait(pending,timeout=1,return_when=cf.FIRST_COMPLETED)
                records.extend(f.result() for f in done)
                if time.monotonic()-last>=25:
                    progress(out,'group_progress',dataset=dataset,policy=s.policy,label=label,complete=len(records),pending=len(pending),free_disk_gib=round(shutil.disk_usage(out).free/2**30,2),elapsed_seconds=(time.monotonic_ns()-start)/1e9);last=time.monotonic()
    return audit_replay(s,out,dataset,fixtures,rps,label,formal,records,start)

def audit_replay(s,out,dataset,fixtures,rps,label,formal,records,start):
    n=len(fixtures)
    results={row['source_index']:row for row in records}
    workflows=len({r['workflow_index'] for r in fixtures}) if dataset=='weka' else None
    per_workflow=n/workflows if workflows else None
    duration=n/rps
    end=max(r['end_ns'] for r in records);failures=[r for r in records if 'error' in r]
    outcome=dict(requests=n,failures=len(failures),errors=[dict(source_index=r['source_index'],error=r.get('error')) for r in failures])
    if not (s.out/(label+'_outcome.json')).exists():write(s.out/(label+'_outcome.json'),outcome)
    else:assert json.loads((s.out/(label+'_outcome.json')).read_text())==outcome
    with (s.out/(label+'_dependency_outcomes.jsonl'+('.recovered' if (s.out/(label+'_dependency_outcomes.jsonl')).exists() else ''))).open('x') as f:
        for r in records:f.write(json.dumps({k:v for k,v in r.items() if k in ('source_index','agent_id','parents','ready_ns','planned_ns','sent_ns','end_ns','error','request_id')})+'\n')
    assert not failures,('request failures',len(failures))
    progress(out,'group_audit_start',dataset=dataset,policy=s.policy,label=label,formal=formal,requests=n)
    s.drain();ledger=s.verify(filename=label+'_verified.json')
    progress(out,'ledger_audit_complete',dataset=dataset,policy=s.policy,label=label,steps=sum(x['events'] for x in ledger))
    rows=s.reconcile(records,label+'_reconciled.jsonl')
    progress(out,'request_reconciliation_complete',dataset=dataset,policy=s.policy,label=label,requests=len(rows))
    audit=h.policy_audit(s,rows);queues=h.queue_stats(s,start,end)
    if dataset=='weka':
        with (s.out/(label+'_native_queue.jsonl')).open('x') as f:
            for idx in s.idxs:
                for row in s.queue(idx):
                    if start<=row['monotonic_ns']<=end:f.write(json.dumps(dict(engine=idx,**row))+'\n')
        http=[x for idx in s.idxs for x in base.tagged(s.out/f'engine_{idx}.log','VALIDATION_HTTP')]
        for row in rows:
            rid=str(row['request_id'])
            events=[x for x in http if x['external_id']==rid]
            assert [x['phase'] for x in events]==['accepted','response','completed'],('HTTP lifecycle',rid,events)
            assert events[1]['connection']=='close' and events[1]['status']==200
        write(s.out/(label+'_http_verified.json'),dict(passed=True,requests=len(rows),exactly_once_backend_admission=True,no_retries=True))
    for row in rows:
        assert all(results[p]['end_ns']<=row['ready_ns'] for p in row['parents'])
    metrics={}
    for key in ['ttft_ms','tpot_ms','latency_ms','arrival_lateness_ms']:
        values=[r[key] for r in rows if r[key] is not None]
        metrics[key]=dict(n=len(values),mean=sum(values)/len(values),p50=base.percentile(values,.5),p95=base.percentile(values,.95),p99=base.percentile(values,.99)) if values else None
    root_lateness=[r['arrival_lateness_ms'] for r in rows if not r['parents']]
    workflow_latencies=[]
    if dataset=='weka':
        by_namespace=__import__('collections').defaultdict(list)
        fixture_by_id={f['source_index']:f for f in fixtures}
        for row in rows:by_namespace[fixture_by_id[row['source_index']]['namespace']].append(row)
        workflow_latencies=[(max(r['end_ns'] for r in rs)-min(r['sent_ns'] for r in rs))/1e6 for rs in by_namespace.values()]
    if dataset=='weka':
        workflow_records=[]
        for namespace,rs in sorted(by_namespace.items()):
            roots=[r for r in rs if not r['parents']]
            first=min(r['sent_ns'] for r in rs);last=max(r['sent_ns'] for r in rs);finish=max(r['end_ns'] for r in rs)
            workflow_records.append(dict(namespace=namespace,requests=len(rs),first_sent_ns=first,last_sent_ns=last,end_ns=finish,
                completion_ms=(finish-first)/1e6,send_span_seconds=(last-first)/1e9,actual_send_rps=(len(rs)-1)/((last-first)/1e9),
                root_lateness_ms=[r['arrival_lateness_ms'] for r in roots],
                dependency_delay_ms=sum(max(0,r['ready_ns']-r['planned_ns']) for r in rs if r['parents'])/1e6,dependencies_verified=True))
        write(s.out/(label+'_workflows.json'),workflow_records)
    for key,values in [('root_arrival_lateness_ms',root_lateness),('workflow_latency_ms',workflow_latencies)]:
        if values:metrics[key]=dict(n=len(values),mean=sum(values)/len(values),p50=base.percentile(values,.5),p95=base.percentile(values,.95),max=max(values))
    elapsed=(end-start)/1e9;generated=sum(len(r['generated_ids']) for r in rows)
    assert generated==sum(r['output_length'] for r in fixtures)
    interval_events=sorted([(r['sent_ns'],1) for r in rows]+[(r['end_ns'],-1) for r in rows])
    active=peak_inflight=0
    for _,delta in interval_events:active+=delta;peak_inflight=max(active,peak_inflight)
    workflow_intervals=[]
    if dataset=='weka':
        workflow_intervals=sorted([(min(r['sent_ns'] for r in rs),1) for rs in by_namespace.values()]+[(max(r['end_ns'] for r in rs),-1) for rs in by_namespace.values()])
    active=peak_workflows=0
    for _,delta in workflow_intervals:active+=delta;peak_workflows=max(active,peak_workflows)
    load_control=dict(client_peak_inflight=peak_inflight,peak_active_workflows=peak_workflows,
        nominal_workflow_interval_seconds=per_workflow/rps if workflows else None,
        root_lateness_p95_ms=base.percentile(root_lateness,.95),
        dependency_gated_actual_send_rps=(n-1)/((max(r['sent_ns'] for r in rows)-min(r['sent_ns'] for r in rows))/1e9))
    write(s.out/(label+'_load_control.json'),load_control)
    summary=dict(dataset=dataset,policy=s.policy,label=label,formal=formal,nominal_rps=rps,
        workflow_starts_per_second=rps/per_workflow if workflows else None,workflows=workflows,requests=n,failures=0,load_control=load_control,
        elapsed_seconds=elapsed,arrival_duration_seconds=duration,output_tokens=generated,output_tps=generated/elapsed,
        request_throughput_rps=n/elapsed,actual_dispatch_span_seconds=(max(r['sent_ns'] for r in rows)-min(r['sent_ns'] for r in rows))/1e9,
        actual_send_rps=(n-1)/((max(r['sent_ns'] for r in rows)-min(r['sent_ns'] for r in rows))/1e9),
        actual_hit_tokens=sum(r['actual_hits'] for r in rows),input_tokens=sum(len(r['input_tokens']) for r in rows),
        hit_rate=sum(r['actual_hits'] for r in rows)/sum(len(r['input_tokens']) for r in rows),prefill_work=sum(r['prefill_work'] for r in rows),
        queues=queues,metrics=metrics,policy_audit=audit,dependencies_verified=True,ledger_verified=True,
        engine_distribution=dict(__import__('collections').Counter(r['engine'] for r in rows)),artifact_directory=str(s.out))
    write(s.out/(label+'_summary.json'),summary)
    with (out/('groups.jsonl' if formal else 'calibration_groups.jsonl')).open('a') as f:f.write(json.dumps(summary)+'\n')
    progress(out,'group_complete',dataset=dataset,policy=s.policy,label=label,formal=formal,rps=rps,first_queue=queues['first_queue'],
        peak_waiting=queues['peak_aggregate_waiting'],sustained_queue=queues['sustained_queue'],ttft_p95_ms=metrics['ttft_ms']['p95'])
    if formal:
        import report
        report.main(out)
        import export_progress
        export_progress.main(out)
    return summary

def calibrate(s,out,dataset,fixtures):
    tested=[]
    def trial(rps):
        prior=[]
        if dataset=='weka':
            for path in out.glob('weka_calibration_*/cal_*_summary.json'):
                run=json.loads((path.parent/'run.json').read_text())
                g=json.loads(path.read_text())
                if run.get('passed') and run.get('transport') and run.get('log_integrity_mode')=='process_serialized_stdio' and g['nominal_rps']==rps:prior.append(g)
        if prior:
            g=prior[-1];tested.append(g);return g['queues']['first_queue']
        attempt=max([int(p.name.rsplit('_',1)[1]) for p in out.glob('weka_calibration_*') if p.is_dir()],default=-1)+1 if dataset=='weka' else len(tested)
        label='cal_'+str(attempt)
        if dataset=='weka':
            current=Session(out/f'weka_calibration_{attempt}',POLICIES[0])
            try:
                progress(out,'engine_start',dataset=dataset,policy=POLICIES[0],label=label)
                current.start();warmup(current);g=replay(current,out,dataset,fixtures,rps,label,False)
                current.status['passed']=True;current.save()
            except BaseException as e:
                write(current.out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
            finally:current.close()
            archive_session(current.out)
        else:g=replay(s,out,dataset,fixtures,rps,label,False)
        tested.append(g);return g['queues']['first_queue']
    rate=4.0
    if trial(rate):
        high=rate
        while rate>=.03125:
            rate/=2
            if not trial(rate):low=rate;break
            high=rate
        else:raise RuntimeError('queue already present at 0.015625 nominal rps; investigate intrinsic DAG/load control before selecting R')
    else:
        low=rate
        while rate<128:
            rate*=2
            if trial(rate):high=rate;break
            low=rate
        else:raise RuntimeError('no native queue through 128 nominal requests/s')
    for _ in range(2):
        mid=(low+high)/2
        if trial(mid):high=mid
        else:low=mid
    value=dict(dataset=dataset,baseline_policy=POLICIES[0],onset_rps=high,comparison_rps=[high,1.5*high],
        highest_tested_no_queue_rps=low,lowest_tested_positive_queue_rps=high,
        interpretation='observed finite-trace queue-onset bracket; not a maximum capacity estimate',
        evidence=[dict(rps=g['nominal_rps'],first_queue=g['queues']['first_queue'],peak_waiting=g['queues']['peak_aggregate_waiting'],label=g['label']) for g in tested])
    write(out/f'{dataset}_onset.json',value);progress(out,'onset_detected',**value);return value

def main(out,dataset):
    setup(out,dataset)
    fixture_path=out/f'{dataset}.jsonl'
    assert sha(fixture_path)==json.loads((out/f'{dataset}_validation.json').read_text())['fixture_sha256']
    fixtures=[json.loads(l) for l in fixture_path.open()]
    onsetpath=out/f'{dataset}_onset.json'
    if not onsetpath.exists():
        if dataset=='weka':onset=calibrate(None,out,dataset,fixtures)
        else:
            s=Session(out/f'{dataset}_calibration',POLICIES[0])
            try:s.start();warmup(s);onset=calibrate(s,out,dataset,fixtures);s.status['passed']=True;s.save()
            except BaseException as e:
                write(s.out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
            finally:s.close()
    else:onset=json.loads(onsetpath.read_text())
    for i,policy in enumerate(POLICIES):
        if dataset=='weka':
            for multiplier in (1.0,1.5):
                label='load_'+str(round(multiplier*100));directory=out/f'weka_policy_{i}_{policy}_{label}'
                if directory.exists():
                    assert (directory/'complete.json').exists(),str(directory);continue
                s=Session(directory,policy)
                try:
                    progress(out,'engine_start',dataset=dataset,policy=policy,label=label);s.start();warmup(s)
                    replay(s,out,dataset,fixtures,onset['onset_rps']*multiplier,label,True)
                    s.status['passed']=True;s.save()
                except BaseException as e:
                    write(s.out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
                finally:s.close()
                archive_session(s.out)
                write(s.out/'complete.json',dict(passed=True))
            continue
        groupdir=out/f'{dataset}_policy_{i}_{policy}'
        if groupdir.exists():
            if (groupdir/'complete.json').exists():continue
            raise RuntimeError(('incomplete existing group needs explicit recovery',str(groupdir)))
        s=Session(groupdir,policy)
        try:
            progress(out,'engine_start',dataset=dataset,policy=policy);s.start();warmup(s)
            for multiplier in (1.0,1.5):replay(s,out,dataset,fixtures,onset['onset_rps']*multiplier,'load_'+str(round(multiplier*100)),True)
            write(s.out/'complete.json',dict(passed=True));s.status['passed']=True;s.save()
        except BaseException as e:
            write(s.out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
        finally:s.close()
    write(out/f'{dataset}_complete.json',dict(passed=True,groups=8,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    progress(out,'dataset_complete',dataset=dataset,groups=8)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),sys.argv[2])
