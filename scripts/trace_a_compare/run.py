"""Auditable, fail-closed four-replica Trace A experiment (one run per cell)."""
from array import array
import bisect
import collections
import concurrent.futures
from contextlib import contextmanager
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/four_npu'))
import experiment as base
sys.path.insert(0,str(Path(__file__).parent))
from prepare import sha

def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False)

def progress(out,stage,**kw):
    r=dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,**kw)
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps(r,ensure_ascii=False),flush=True)

def setup(out):
    validation=json.loads((out/'candidate_validation.json').read_text()); assert validation['passed']
    assert json.loads((out/'rust_candidate_tokenizer_gate.json').read_text())['passed']
    cfg=json.loads((ROOT/'results/kv_delta_fix_20261028T142403Z/intended_config.json').read_text())
    maximum=validation['max_context']
    # Reserve the ENTIRE longest prompt+output for every running sequence,
    # including block rounding and one unavailable null block. No cache credit.
    per_seq=math.ceil(maximum/128)
    seqs=min(16,4095//per_seq)
    assert seqs>=4
    cfg.update(physical_devices=[0,1,4,6],max_num_seqs=seqs,request_timeout_seconds=600,
        engine_base_port=18581,router_port=18590,policies=['lmetric-q','join-shortest-weight-q'],
        scope='Trace A fixed three time anchors; one run per window/policy/load',repeats=1,
        datasets=['trace_a'],warmup_requests=8)
    base.CONFIG.update(cfg); base._dual.PHYS_DEVICES=cfg['physical_devices']
    os.environ['LMETRIC_PHYSICAL_DEVICES']='0,1,4,6'
    if not (out/'intended_config.json').exists():
        write(out/'intended_config.json',cfg)
        write(out/'concurrency_assessment.json',dict(candidate_max_context=maximum,max_blocks_per_sequence=per_seq,
            kv_blocks=4096,unavailable_null_blocks=1,selected_max_num_seqs=seqs,
            full_reservation_blocks=seqs*per_seq,spare_blocks=4095-seqs*per_seq,
            method='largest concurrency <=16 fitting worst candidate prompt+full output with zero prefix reuse; verify native running during calibration',
            diagnostic_three_not_reused=True))
    else:assert json.loads((out/'intended_config.json').read_text())==cfg
    return cfg

class Session(base.FourSession):
    def __init__(self,out,policy):
        super().__init__(out,policy,4)
        self.status.update(scope='Trace A independent replicas',devices=base.CONFIG['physical_devices'],
                           physical_devices=base.CONFIG['physical_devices'])
        self.env['VLLM_LMETRIC_CONTEXT_LIMIT']='131072'
        self.status['observation']='full journal-v2/SSE, per-step independent pool and queue, request prefill, Router candidates and KV_STATE; identical for both policies'
        self.save()
    def engine_cmd(self,idx):
        cmd=super().engine_cmd(idx);cmd[2]=str(ROOT/'scripts/full_performance/delta_launch.py')
        return cmd+['--hf-overrides',json.dumps({'rope_scaling':base.CONFIG['rope_scaling']})]
    def verify(self,idxs=None,filename='verified_state.json',allow_terminal_error=()):
        """Linear event/pool matching; independently reconstruct v2 token identity."""
        result=[];idxs=self.idxs if idxs is None else idxs
        states=collections.defaultdict(list)
        for s in self.states():states[s['engine']].append(s)
        known={r['request_id']:r for r in self.responses if 'request_id' in r}
        for idx in idxs:
            events=self.events(idx);applied=states[idx]
            assert not any('error' in e for e in events),('unsupported or invalid event',idx)
            assert len(events)==len(applied),(idx,len(events),len(applied))
            pools={(p['completed_step'],p['mutation_seq']):p for p in base.tagged(self.out/f'engine_{idx}.log','VALIDATION_KV_POOL') if not p['pending_mutations']}
            identity={r['internal_id']:str(r['external_id']) for r in base.tagged(self.out/f'engine_{idx}.log','VALIDATION_IDENTITY')}
            physical={};occupancy={};sequence=0;backend_identity={};prefixes={};available={};generated=collections.defaultdict(list)
            for e in events:
                for o in e.get('outputs',[]):generated[o['request_id']].extend(o['new_token_ids'])
            for rid,ids in generated.items():
                assert rid in known
                all_ids=known[rid]['input_tokens']+ids;digest=hashlib.sha256();parts=[]
                for j in range(0,len(all_ids)//128*128,128):
                    digest.update(b''.join(int(t).to_bytes(4,'little') for t in all_ids[j:j+128]));parts.append(digest.copy().hexdigest())
                prefixes[rid]=parts;available[rid]=len(known[rid]['input_tokens'])
            evictions=inserts=0
            for step,(e,s) in enumerate(zip(events,applied),1):
                assert e['step_id']==step==s['step_id'] and e['engine_epoch']==s['engine_epoch'] and s['valid']
                journal=e['kv_journal'];assert journal['version']=='kv-journal-v2'
                owners=[];step_occupancy=dict(occupancy)
                for m in journal['mutations']:
                    sequence+=1;assert m['mutation_seq']==sequence and 'prefix_token_ids' not in m
                    kind=m['type'];bid=str(m.get('block_id'));rid=m.get('request_id')
                    if kind=='cache_reset':assert not occupancy;physical.clear()
                    elif kind=='cache_insert':
                        j=m['logical_index'];assert rid in known and (j+1)*128<=available[rid]
                        ident=(j,prefixes[rid][j]);assert backend_identity.setdefault(m['cache_hash'],ident)==ident
                        assert bid not in physical;physical[bid]=m['cache_hash'];owners.append((str(rid),j,m['block_id']));inserts+=1
                    elif kind=='cache_remove':assert physical.pop(bid)==m['cache_hash'];evictions+=1
                    elif kind=='request_blocks':occupancy[str(rid)]=m['block_ids'];step_occupancy[str(rid)]=m['block_ids']
                    elif kind=='request_release':assert occupancy.pop(str(rid)) is not None
                    else:raise AssertionError(kind)
                for rid,j,bid in owners:assert step_occupancy[rid][j]==bid
                assert sequence==journal['mutation_seq']==s['mutation_seq']
                assert s['physical']==physical and s['requests']==occupancy
                p=pools[(step,sequence)];assert p['actual']==physical
                live={identity[rid]:groups[0] for rid,groups in p['occupancy'].items() if groups and groups[0]}
                assert live==occupancy
                for o in e.get('outputs',[]):available[o['request_id']]+=len(o['new_token_ids'])
            if applied:
                s=applied[-1];assert not occupancy and not s['requests']
                assert all(s[k]==0 for k in ['bs','waiting','prefill','all_tokens','active_entries','exception_entries'])
            result.append(dict(engine=idx,events=len(events),mutation_sequence=sequence,cache_inserts=inserts,
                cache_removes=evictions,epoch=events[-1]['engine_epoch'] if events else None,
                remaining_live_requests=len(occupancy),physical_blocks=len(physical),ledger=applied[-1] if applied else None,
                request_ownership_verified=True,backend_hash_token_prefix_verified=True,generated_tokens_known_at_insertion=True))
        assert len({r['epoch'] for r in result if r['epoch']})==len([r for r in result if r['epoch']])
        (self.out/filename).write_text(json.dumps(result,indent=2));return result

def short_fixtures():
    rows=[]
    for i in range(8):
        ids=base.TOKENIZER.encode(f' Calibration fixture {i}.',add_special_tokens=False).ids
        ids=(ids*math.ceil(313/len(ids)))[:313];text=base.TOKENIZER.decode(ids,skip_special_tokens=False)
        assert base.TOKENIZER.encode(text,add_special_tokens=False).ids==ids
        rows.append(dict(text=text,input_tokens=ids,input_length=len(ids),output_length=32,source_index=-1-i,timestamp_seconds=i*.01))
    return rows

def replay(s,rows,rps,label,measured=False,offline_backlog=None):
    """Open loop: every scheduled request gets its own sleeping sender thread."""
    origin=rows[0]['timestamp_seconds'];span=rows[-1]['timestamp_seconds']-origin
    # Match author BailianDataset.mean_rps: N / (last_timestamp-first_timestamp).
    duration=len(rows)/rps if len(rows)>1 and offline_backlog is None else 0
    offsets=[(r['timestamp_seconds']-origin)/span*duration for r in rows] if span and offline_backlog is None else [0]*len(rows)
    start=time.monotonic_ns()+500_000_000;initial={i:s.events(i)[-1]['step_id'] for i in s.idxs}
    plan=[dict(source_index=r['source_index'],offset_seconds=o,input_length=r['input_length'],output_length=r['output_length']) for r,o in zip(rows,offsets)]
    write(s.out/(label+'_plan.json'),dict(label=label,measured=measured,origin_monotonic_ns=start,offered_rps=rps,requests=plan,
        mode='offline_all_ready' if offline_backlog else 'open_loop',offline_client_concurrency=offline_backlog))
    admission=threading.Semaphore(offline_backlog or len(rows))
    def send(i):
        planned=start+round(offsets[i]*1e9);wait=(planned-time.monotonic_ns())/1e9
        if wait>0:time.sleep(wait)
        with admission:return s.request(rows[i],f'{label}_{i}',planned_ns=planned)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(rows)) as pool:
        futures=[pool.submit(send,i) for i in range(len(rows))];pending=set(futures);terminal=None
        while pending:
            done,pending=concurrent.futures.wait(pending,timeout=1,return_when=concurrent.futures.FIRST_COMPLETED)
            for i in s.idxs:
                p=s.out/f'engine_{i}.log'
                with p.open('rb') as f:
                    f.seek(max(0,p.stat().st_size-65536));tail=f.read().decode(errors='replace')
                if 'LMetric request-v1 does not support preempt/resume' in tail:
                    terminal=dict(engine=i,reason='LMetric request-v1 does not support preempt/resume',label=label)
                    break
            if terminal:
                write(s.out/(label+'_unsupported_path.json'),terminal)
                s.status['unsupported_path']=terminal;s.save()
                for p in reversed(s.processes):base.stop_owned(p)
                break
        records=[f.result() for f in futures]
    if terminal:raise RuntimeError(('unsupported engine path; preserved and stopped',terminal))
    end=max(r['end_ns'] for r in records);drain_start=time.monotonic()
    failures=[r for r in records if 'error' in r]
    early=dict(label=label,measured=measured,planned_requests=len(rows),request_failures=len(failures),
        failure_rate=len(failures)/len(rows),timeout_rate=sum('timed out' in r.get('error','').lower() for r in records)/len(rows),
        errors=[dict(label=r['label'],error=r['error']) for r in failures])
    write(s.out/(label+'_outcome.json'),early)
    if failures:raise RuntimeError(('request failures; affected experiment stopped',early))
    s.drain();ledger=s.verify(filename=label+'_verified.json');records=s.reconcile(records,output_name=label+'_reconciled.jsonl')
    elapsed=(end-start)/1e9;metrics={}
    for k in ['ttft_ms','tpot_ms','latency_ms','arrival_lateness_ms']:
        v=[r[k] for r in records if r[k] is not None]
        metrics[k]=dict(mean=sum(v)/len(v),p50=base.percentile(v,.5),p95=base.percentile(v,.95),p99=base.percentile(v,.99),n=len(v)) if v else dict(n=0,mean=None,p50=None,p95=None,p99=None)
    queues={};loads={}; evictions={}
    for i in s.idxs:
        steps=[x for x in base.tagged(s.out/f'engine_{i}.log','VALIDATION_STEP') if x['seq']>initial[i]]
        waiting=[x['waiting'] for x in steps];running=[x['running'] for x in steps]
        queues[str(i)]=dict(peak_running=max(running,default=0),peak_waiting=max(waiting,default=0),waiting_p95=base.percentile(waiting,.95),
            first_third_waiting_mean=sum(waiting[:max(1,len(waiting)//3)])/max(1,len(waiting)//3) if waiting else 0,
            last_third_waiting_mean=sum(waiting[-max(1,len(waiting)//3):])/max(1,len(waiting)//3) if waiting else 0,
            samples=len(steps))
        chosen=[r for r in records if r['engine']==i]
        loads[str(i)]=dict(requests=len(chosen),input_tokens=sum(len(r['input_tokens']) for r in chosen),output_tokens=sum(len(r['generated_ids']) for r in chosen),
            actual_hit_tokens=sum(r['actual_hits'] for r in chosen),prefill_work=sum(r['prefill_work'] for r in chosen))
        evictions[str(i)]=sum(m['type']=='cache_remove' for e in s.events(i) if e['step_id']>initial[i] for m in e['kv_journal']['mutations'])
    summary=dict(early,policy=s.policy,requests=len(rows),offered_rps=rps,planned_arrival_seconds=duration,
        mode='offline_all_ready' if offline_backlog else 'open_loop',offline_client_concurrency=offline_backlog,
        elapsed_seconds=elapsed,drain_seconds=max(0,elapsed-duration),ledger_verification_seconds=time.monotonic()-drain_start,
        request_throughput_rps=len(records)/elapsed,output_token_throughput_tps=sum(len(r['generated_ids']) for r in records)/elapsed,
        actual_output_tokens=sum(len(r['generated_ids']) for r in records),expected_output_tokens=sum(r['output_length'] for r in rows),
        actual_hit_tokens=sum(r['actual_hits'] for r in records),input_tokens=sum(len(r['input_tokens']) for r in records),
        actual_kv_hit_rate=sum(r['actual_hits'] for r in records)/sum(len(r['input_tokens']) for r in records),
        prefill_work=sum(r['prefill_work'] for r in records),prediction_hit_tokens=sum(r['predicted_hits'] for r in records),
        metrics=metrics,engine_queues=queues,engine_loads=loads,cache_evictions=evictions,
        final_ledger_closed=all(r['remaining_live_requests']==0 for r in ledger),
        plan_sha256=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest())
    assert summary['actual_output_tokens']==summary['expected_output_tokens']
    assert summary['prefill_work']+summary['actual_hit_tokens']==summary['input_tokens']
    write(s.out/(label+'_summary.json'),summary)
    print(json.dumps(dict(label=label,requests=len(rows),rps=rps,elapsed=elapsed,drain=summary['drain_seconds'],metrics=metrics,queues=queues)),flush=True)
    return summary

def run_session(out,name,policy,action):
    progress(out,'session_start',name=name,policy=policy)
    s=Session(out/name,policy);before=time.monotonic();result=None
    try:
        s.start();s.status['startup_seconds']=time.monotonic()-before;s.save()
        result=action(s);s.status.update(passed=True)
    except BaseException as e:
        s.status.update(passed=False,failure=repr(e));progress(out,'session_failed',name=name,error=repr(e));raise
    finally:
        s.save();s.close();progress(out,'session_closed',name=name,elapsed_seconds=time.monotonic()-before,passed=s.status.get('passed',False))
    return result

def diagnostic(out):
    def action(s):
        burst=replay(s,short_fixtures(),100,'four_replica_short')
        assert all(v['requests'] for v in burst['engine_loads'].values())
        s.reset();f=short_fixtures()[0]
        a=s.request(f,'cache_cold');s.drain();s.verify(filename='cache_cold_verified.json');s.reconcile([a],output_name='cache_check.jsonl')
        b=s.request(f,'cache_repeat');s.drain();s.verify(filename='cache_repeat_verified.json');s.reconcile([b],output_name='cache_check.jsonl')
        assert a['actual_hits']==0 and b['actual_hits']==256 and b['predicted_hits']==256
        one=dict(f,output_length=1);r=s.request(one,'single_token_output');s.drain();s.verify(filename='single_token_verified.json');s.reconcile([r],output_name='cache_check.jsonl');assert r['tpot_ms'] is None
        return dict(passed=True,short=burst,cache_hits=[a['actual_hits'],b['actual_hits']],one_token_tpot=r['tpot_ms'])
    write(out/'diagnostic_gate.json',run_session(out,'diagnostic','join-shortest-weight-q',action))

def warmup(s):
    result=replay(s,short_fixtures(),100,'warmup')
    assert all(x['requests'] for x in result['engine_loads'].values())
    s.reset();return result

def calibration(out,rates):
    assert json.loads((out/'diagnostic_gate.json').read_text())['passed']
    candidates=[json.loads(l) for l in (out/'candidates.jsonl').open()]
    rows=[r for r in candidates if r['window']==2][:128]
    criteria=dict(request_failure_rate=0,timeout_rate=0,arrival_lateness_p95_ms_max=100,
        native_waiting_p95_max=4,native_waiting_growth_last_minus_first_max=2,
        drain_seconds_max='max(60,0.5*planned_arrival_seconds)',all_ledger_and_output_checks=True,
        reference='highest tested stable load-only rate; conservative empirical reference, not exact saturation capacity',
        calibration_window=2,calibration_requests=128)
    if (out/'stability_criteria.json').exists():assert json.loads((out/'stability_criteria.json').read_text())==criteria
    else:write(out/'stability_criteria.json',criteria)
    def is_stable(r):
        return (r['metrics']['arrival_lateness_ms']['p95']<=100 and r['drain_seconds']<=max(60,.5*r['planned_arrival_seconds'])
            and all((x['waiting_p95'] or 0)<=4 and x['last_third_waiting_mean']-x['first_third_waiting_mean']<=2 for x in r['engine_queues'].values()))
    groups=[]
    for prior in sorted(out.glob('calibration_*/calibration_summary.json')):
        r=json.loads(prior.read_text());groups.append(dict(rate=r['offered_rps'],stable=is_stable(r),summary=r,session=prior.parent.name))
    for idx,rate in enumerate(rates):
        def action(s):
            warmup(s);return replay(s,rows,rate,'calibration')
        attempt=len([p for p in out.glob('calibration_*') if p.is_dir()])
        r=run_session(out,f'calibration_{attempt:02d}','join-shortest-weight-q',action)
        stable=is_stable(r)
        groups.append(dict(rate=rate,stable=stable,summary=r,session=f'calibration_{attempt:02d}'));progress(out,'calibration_result',rate=rate,stable=stable)
        if not stable:break
    stable=[g for g in groups if g['stable']];assert stable,'no stable reference capacity'
    write(out/'calibration_gate.json',dict(passed=True,reference_capacity_rps=max(g['rate'] for g in stable),groups=groups,criteria=criteria))

def freeze(out):
    capacity=json.loads((out/'offline_capacity_gate.json').read_text());assert capacity['passed']
    cap=capacity['reference_capacity_rps']
    rows=[json.loads(l) for l in (out/'candidates.jsonl').open()]
    count=max(32,round(300*.5*cap));assert count<=512,('candidate pool insufficient',count)
    windows=[]
    for w in range(3):
        selected=[r for r in rows if r['window']==w][:count];p=out/f'window_{w}.jsonl'
        with p.open('x') as f:
            for r in selected:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        rawspan=selected[-1]['timestamp_seconds']-selected[0]['timestamp_seconds']
        windows.append(dict(window=w,requests=count,first_index=selected[0]['source_index'],last_index=selected[-1]['source_index'],
            raw_span_seconds=rawspan,sha256=sha(p),input_tokens=sum(r['input_length'] for r in selected),output_tokens=sum(r['output_length'] for r in selected),
            max_context=max(r['input_length']+r['output_length'] for r in selected),path=str(p)))
    plan=[]
    for w in range(3):
        for li,frac in enumerate([.5,.8]):
            policies=['lmetric-q','join-shortest-weight-q']
            if (w+li)%2:policies.reverse()
            for policy in policies:plan.append(dict(index=len(plan),window=w,policy=policy,load_fraction=frac,offered_rps=cap*frac,
                name=f'measured_w{w}_{int(frac*100)}_{policy}'))
    write(out/'frozen_plan.json',dict(reference_capacity_rps=cap,requests_per_window=count,windows=windows,groups=plan,
        low_arrival_seconds=count/(.5*cap),high_arrival_seconds=count/(.8*cap),
        arrival_rate_convention='N/(last planned arrival-first planned arrival), matching author BailianDataset.mean_rps',
        no_repeats=True,selection_frozen_before_policy_comparison=True,tokenizer_sha256=sha('/models/Qwen2.5-7B-Instruct/tokenizer.json')))
    formal=dict(base.CONFIG)
    formal.update(measured_requests=count,loads={'50_percent':.5*cap,'80_percent':.8*cap},loads_are_absolute_rps=True,
        load_fractions={'50_percent':.5,'80_percent':.8},reference_capacity_rps=cap,
        capacity_source='offline_capacity_gate.json',load_semantics='average N/(last-first) arrival rate at 50%/80% of offline-profiled maximum',
        formal_groups=12,repeats=1,scope='three frozen Trace A windows x two policies x two loads, one run per cell')
    write(out/'formal_config.json',formal)
    startup=[json.loads(p.read_text()).get('startup_seconds',0) for p in out.glob('*/run.json')]
    drain=capacity['validation']['drain_seconds']
    verify=max(g['summary']['ledger_verification_seconds'] for g in capacity['profiles'])
    estimate=sum(count/g['offered_rps']+max(startup)+10+drain+verify for g in plan)
    progress(out,'frozen_after_pilot',count=count,reference_capacity_rps=cap,remaining_wall_hours=estimate/3600,remaining_four_npu_hours=4*estimate/3600,
        estimated_machine_hours_definition='wall clock with four replicas; NPU-hours also reported',windows=windows)

def matrix(out):
    frozen=json.loads((out/'frozen_plan.json').read_text());results=[]
    assert len(frozen['groups'])==12
    for g in frozen['groups']:
        p=out/f"window_{g['window']}.jsonl";assert sha(p)==frozen['windows'][g['window']]['sha256']
        rows=[json.loads(l) for l in p.open()]
        def action(s):
            warmup(s);return replay(s,rows,g['offered_rps'],'measurement',measured=True)
        result=run_session(out,g['name'],g['policy'],action)
        result.update(g);results.append(result)
        with (out/'formal_groups.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        progress(out,'formal_group_complete',completed=len(results),total=12,window=g['window'],policy=g['policy'],load=g['load_fraction'])
    write(out/'matrix_gate.json',dict(passed=True,groups=12,requests=sum(r['requests'] for r in results),results=results))

def offline_capacity(out):
    """Measure all-ready offline throughput before choosing formal arrival rates."""
    assert json.loads((out/'diagnostic_gate.json').read_text())['passed']
    candidates=list(map(json.loads,(out/'candidates.jsonl').open()))
    rows=[r for w in range(3) for r in [x for x in candidates if x['window']==w][:128]]
    assert len(rows)==384
    method=dict(version=2,policy='join-shortest-weight-q',requests=384,per_window=128,
        source='first 128 consecutive requests at each pre-fixed anchor; window order 0,1,2; complete original input/output lengths',
        offline_arrivals='all requests available at origin; no arrival-rate throttle; client concurrency caps 64,128, optionally192',
        backend_concurrency=base.CONFIG['max_num_seqs'],
        capacity='maximum achieved completed requests/(origin to last DONE) over saturated offline profiles, including batch ramp-up and tail',
        saturation_criteria='each replica central 60% of scheduler samples has >=90% samples running at max_num_seqs, >=70% with positive native waiting',
        plateau_criterion='absolute relative throughput difference at consecutive client caps <=10%; else test cap192',
        stable_validation='separate open-loop 80% C on 128 requests from window90%; no failures, exact outputs and closed ledgers; native waiting p95<=8, last-third mean minus first-third <=2; arrival lateness p95<=100ms; drain recorded separately',
        paper_url='https://arxiv.org/html/2603.15202v3#S4.SS1',
        paper_detail_limit='paper states half of offline-profiled maximum, without giving exact profiling parameters in this paragraph; these parameters are explicit local choices',
        supersedes='calibration_gate.json is diagnostic only; no formal rate derives from its highest stable offered rate')
    write(out/'offline_capacity_method.json',method)
    profiles=[];plateau=False
    for cap in [64,128,192]:
        def action(s):
            warmup(s);summary=replay(s,rows,None,'offline',offline_backlog=cap)
            cold=json.loads((s.out/'verified_state.json').read_text());initial={r['engine']:r['ledger']['step_id'] for r in cold}
            saturation={}
            for i in s.idxs:
                steps=[r for r in base.tagged(s.out/f'engine_{i}.log','VALIDATION_STEP') if r['seq']>initial[i]]
                middle=steps[int(.2*len(steps)):int(.8*len(steps))]
                saturation[str(i)]=dict(samples=len(middle),at_max_running_fraction=sum(r['running']==base.CONFIG['max_num_seqs'] for r in middle)/len(middle),
                    positive_waiting_fraction=sum(r['waiting']>0 for r in middle)/len(middle))
            saturated=all(r['at_max_running_fraction']>=.9 and r['positive_waiting_fraction']>=.7 for r in saturation.values())
            result=dict(client_concurrency=cap,summary=summary,saturation=saturation,saturated=saturated)
            write(s.out/'offline_saturation.json',result);return result
        result=run_session(out,f'offline_capacity_c{cap}','join-shortest-weight-q',action);profiles.append(result)
        progress(out,'offline_capacity_result',client_concurrency=cap,throughput_rps=result['summary']['request_throughput_rps'],saturated=result['saturated'],saturation=result['saturation'])
        if len(profiles)>=2:
            a,b=profiles[-2:];relative=abs(a['summary']['request_throughput_rps']/b['summary']['request_throughput_rps']-1)
            plateau=a['saturated'] and b['saturated'] and relative<=.10
            if plateau:break
    assert plateau,('no saturated throughput plateau established',[(p['client_concurrency'],p['saturated'],p['summary']['request_throughput_rps']) for p in profiles])
    capacity=max(r['summary']['request_throughput_rps'] for r in profiles if r['saturated'])
    validation_rows=[r for r in candidates if r['window']==2][:128]
    def validate(s):
        warmup(s);return replay(s,validation_rows,.8*capacity,'capacity_validation')
    v=run_session(out,'offline_capacity_validation','join-shortest-weight-q',validate)
    stable=v['metrics']['arrival_lateness_ms']['p95']<=100 and all((q['waiting_p95'] or 0)<=8 and q['last_third_waiting_mean']-q['first_third_waiting_mean']<=2 for q in v['engine_queues'].values())
    assert stable,('offline maximum 80% failed stability validation; do not silently rescale',v)
    write(out/'offline_capacity_gate.json',dict(passed=True,reference_capacity_rps=capacity,source='measured offline maximum completed-request throughput',
        profiles=profiles,plateau_verified=plateau,validation=v,method=method))
    progress(out,'offline_capacity_gate_passed',reference_capacity_rps=capacity,low_rps=.5*capacity,high_rps=.8*capacity)

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve();setup(out)
    stage=sys.argv[2]
    if stage=='matrix':base.CONFIG.update(json.loads((out/'formal_config.json').read_text()))
    if stage=='diagnostic':diagnostic(out)
    elif stage=='calibration':calibration(out,[float(x) for x in sys.argv[3:]])
    elif stage=='freeze':freeze(out)
    elif stage=='offline_capacity':offline_capacity(out)
    elif stage=='matrix':matrix(out)
    else:raise ValueError(stage)
