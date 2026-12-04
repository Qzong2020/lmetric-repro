"""Bounded one-card validation and measured service proxies; no POST retries."""
import concurrent.futures as cf
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

from session import Session, configure, base, r, ROOT


def write(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False))


def progress(out, stage, **data):
    row=dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,**data)
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    write(out/'status.json',row);print(json.dumps(row),flush=True)


def fixture(length, namespace, output=32, prefix=None):
    # Prefix-preserving text round trips are checked before every real request.
    alphabet=[base.TOKENIZER.encode(' '+chr(97+i),add_special_tokens=False).ids for i in range(16)]
    assert all(len(x)==1 for x in alphabet)
    raw=hashlib.shake_256(str(namespace).encode()).digest(length)
    ids=[alphabet[b%16][0] for b in raw] if prefix is None else prefix
    text=base.TOKENIZER.decode(ids,skip_special_tokens=False)
    assert base.TOKENIZER.encode(text,add_special_tokens=False).ids==ids,('token round trip',length,namespace)
    return dict(text=text,input_tokens=ids,output_length=output,source_index=namespace)


def group(s, fixtures, label):
    gate=__import__('threading').Barrier(len(fixtures))
    def send(i):gate.wait();return s.request(fixtures[i],f'{label}_{i}')
    with cf.ThreadPoolExecutor(max_workers=len(fixtures)) as pool:rows=list(pool.map(send,range(len(fixtures))))
    assert all('error' not in row for row in rows),[(x['label'],x.get('error')) for x in rows]
    s.drain()
    reconciled=s.reconcile(rows,label+'_reconciled.jsonl')
    # Shared audit dispatch is version-aware; missing/mismatching parameters fail.
    audit=r.h.policy_audit(s,reconciled)
    write(s.out/(label+'_audit.json'),audit)
    return reconciled


def timing_summary(s, rows):
    identities={x['internal_id']:int(x['external_id']) for x in base.tagged(s.out/'engine_0.log','VALIDATION_IDENTITY')}
    timing=base.tagged(s.out/'engine_0.log','POLICY_TIMING')
    wanted={x['request_id'] for x in rows}
    totals={rid:dict(prefill_service_proxy_seconds=0.,decode_batch_service_seconds=0.,prefill_steps=0,decode_steps=0,mixed_steps=0) for rid in wanted}
    for step in timing:
        rs=step['requests'];active=[identities[rid] for rid in rs]
        is_prefill=[v['prefill']>0 for v in rs.values()]
        for rid,detail in rs.items():
            ext=identities[rid]
            if ext not in wanted:continue
            rec=totals[ext]
            if all(is_prefill):rec['prefill_service_proxy_seconds']+=step['seconds'];rec['prefill_steps']+=1
            elif not any(is_prefill):rec['decode_batch_service_seconds']+=step['seconds'];rec['decode_steps']+=1
            else:rec['mixed_steps']+=1
    return [dict(request_id=x['request_id'],input_tokens=len(x['input_tokens']),actual_hits=x['actual_hits'],
                 prefill_work=x['prefill_work'],output_tokens=len(x['generated_ids']),
                 ttft_ms=x['ttft_ms'],tpot_ms=x['tpot_ms'],**totals[x['request_id']]) for x in rows]


def sample(s, out, context, hit_fraction, concurrency, repeat, namespace, split):
    label=f'sample_c{context}_h{hit_fraction}_n{concurrency}_r{repeat}'
    progress(out,'sample_start',label=label,context=context,hit_fraction=hit_fraction,concurrency=concurrency,split=split)
    s.reset()
    fixtures=[fixture(context,namespace+i) for i in range(concurrency)]
    hit=int(context*hit_fraction)//128*128
    if hit:
        primers=[fixture(hit+1,namespace+i+100000,1,prefix=f['input_tokens'][:hit+1]) for i,f in enumerate(fixtures)]
        group(s,primers,label+'_prime')
    rows=group(s,fixtures,label)
    for row in rows:assert row['actual_hits']==hit,(label,row['actual_hits'],hit)
    summary=dict(label=label,context=context,planned_hit_tokens=hit,concurrency=concurrency,repeat=repeat,split=split,
                 measured=timing_summary(s,rows),timing_scope=s.status['timing_scope'])
    with (out/'measurements.jsonl').open('a') as f:f.write(json.dumps(summary)+'\n')
    progress(out,'sample_complete',label=label,requests=len(rows),actual_hits=[x['actual_hits'] for x in rows])
    return summary


def main(out):
    configure();write(out/'intended_config.json',base.CONFIG)
    sessions=[]
    try:
        s=Session(out/'preble_single','preble-q',out/'preble-q_parameters.json');sessions.append(s)
        progress(out,'engine_start',policy=s.policy);s.start()
        group(s,[fixture(313,900000+i,8) for i in range(4)],'warmup')
        s.reset();progress(out,'preble_short_gate_passed')
        # Frozen sparse first pass: independent held-out context groups.
        plan=[]
        for context,split in [(1024,'development'),(8192,'development'),(16384,'holdout'),(32768,'development')]:
            for hit in [0.,.5]:
                for repeat in range(3):plan.append((context,hit,1,repeat,split))
        for n in [2,4]:
            for repeat in range(3):plan.append((8192,0.,n,repeat,'concurrency_validation'))
        # Long contexts check profile applicability; not silently used for fitting.
        for context in [65536,130000]:plan.append((context,0.,1,0,'long_context_validation'))
        write(out/'sampling_protocol.json',dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            conditions=plan,output_tokens=32,backend=base.CONFIG,timing_scope=s.status['timing_scope'],
            fit_gate=dict(holdout_median_relative_error_max=.25,holdout_p90_relative_error_max=.50),
            semantics='Every interval is full batch host service; never sum overlapping per-request batch attribution into device time. Fit initially uses concurrency=1 only.'))
        for i,(context,hit,n,repeat,split) in enumerate(plan):sample(s,out,context,hit,n,repeat,1000+i*100,split)
        progress(out,'preble_full_audit_start');s.verify(filename='full_verified.json');s.status['passed']=True;s.save();s.close();sessions.remove(s)
        progress(out,'preble_single_complete')
        s=Session(out/'dynamo_single','dynamo-q',out/'dynamo-q_parameters.json');sessions.append(s)
        progress(out,'engine_start',policy=s.policy);s.start()
        group(s,[fixture(313,910000+i,8) for i in range(4)],'warmup')
        s.reset();group(s,[fixture(1025,920000+i,16) for i in range(4)],'concurrent')
        s.verify(filename='full_verified.json');s.status['passed']=True;s.save();s.close();sessions.remove(s)
        progress(out,'single_card_measurements_complete',npu_runs=2,calibrated=False,
                 next='fit and holdout assessment; multi-replica validation remains pending')
        write(out/'single_card_complete.json',dict(passed=True,npu_runs=2,calibration_fitted=False,multi_replica=False))
    except BaseException as exc:
        write(out/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));progress(out,'failed',error=repr(exc));raise
    finally:
        for session in reversed(sessions):session.close()


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
