"""Independently recalculate client metrics and check all frozen paired inputs."""
import hashlib
import json
from pathlib import Path
import sys

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def percentile(values,q):
    v=sorted(values);p=(len(v)-1)*q;i=int(p);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(p-i)
def close(a,b):assert abs(a-b)<=max(1e-8,abs(b)*1e-10),(a,b)

def main(out,check=False):
    plan=read(out/'frozen_plan.json');anchor=read(out/'anchors.json');assert sha(Path(anchor['source']))==anchor['source_sha256']
    assert sha(Path('/models/Qwen2.5-7B-Instruct/tokenizer.json'))==plan['tokenizer_sha256']
    for b in read(out/'builds.json'):assert sha(out/'bins'/b['policy'])==b['sha256']
    signatures={};results=[];backend_commands=None
    for g in plan['groups']:
        close(g['offered_rps'],plan['reference_capacity_rps']*g['load_fraction'])
        path=out/f"window_{g['window']}.jsonl";assert sha(path)==plan['windows'][g['window']]['sha256']
        fixtures=list(map(json.loads,path.open()));d=out/g['name'];s=read(d/'measurement_summary.json')
        run=read(d/'run.json');assert run['passed'];commands=[e['command'] for e in run['engines']]
        if backend_commands is None:backend_commands=commands
        assert commands==backend_commands and [e['physical_device'] for e in run['engines']]==[0,1,4,6]
        assert len(run['actual_profile'])==4
        assert all(p['tensor_parallel_size']==p['pipeline_parallel_size']==p['data_parallel_size']==1 for p in run['actual_profile'])
        reconciled=list(map(json.loads,(d/'measurement_reconciled.jsonl').open()))
        raw={r['label']:r for r in map(json.loads,(d/'requests.jsonl').open()) if r['label'].startswith('measurement_')}
        assert len(reconciled)==len(raw)==len(fixtures)==s['requests'];assert not any('error' in r for r in raw.values())
        cold=read(d/'verified_state.json');assert len(cold)==4 and all(x['physical_blocks']==0 for x in cold)
        ledgers=read(d/'measurement_verified.json');assert len(ledgers)==4
        for x in ledgers:
            assert x['remaining_live_requests']==0 and not x['ledger']['requests']
            assert all(x['ledger'][k]==0 for k in ['bs','waiting','prefill','all_tokens','active_entries','exception_entries'])
        p=read(d/'measurement_plan.json');close(p['offered_rps'],g['offered_rps'])
        close(p['requests'][-1]['offset_seconds'],len(fixtures)/g['offered_rps'])
        signature=[];totals=dict(input_tokens=0,output_tokens=0,hits=0,work=0)
        values={k:[] for k in ['ttft_ms','tpot_ms','latency_ms','arrival_lateness_ms']}
        for i,(f,r) in enumerate(zip(fixtures,reconciled)):
            assert r['source_index']==f['source_index'];assert r['input_tokens']==f['input_tokens']
            assert r['request']==raw[r['label']]['request'] and r['chunks']==raw[r['label']]['chunks']
            assert r['request']['messages'][0]['content']==f['text'] and r['request']['max_tokens']==f['output_length']
            assert len(r['generated_ids'])==f['output_length']
            chunks=[c for c in raw[r['label']]['chunks'] if c['chunk']['choices'][0]['delta'].get('role') is None
                and c['chunk']['choices'][0]['delta'].get('content') is not None and c['chunk']['choices'][0].get('finish_reason') is None]
            times=[c['received_ns'] for c in chunks];assert times==r['token_times_ns'] and len(times)==f['output_length']
            ttft=(times[0]-r['sent_ns'])/1e6;latency=(r['end_ns']-r['sent_ns'])/1e6;late=(r['sent_ns']-r['planned_ns'])/1e6
            tpot=(times[-1]-times[0])/1e6/(len(times)-1) if len(times)>1 else None
            for k,v in dict(ttft_ms=ttft,tpot_ms=tpot,latency_ms=latency,arrival_lateness_ms=late).items():
                if v is None:assert r[k] is None
                else:close(v,r[k]);values[k].append(v)
            assert r['prefill_work']+r['actual_hits']==len(f['input_tokens']);assert r['actual_hits']%128==0
            totals['input_tokens']+=len(f['input_tokens']);totals['output_tokens']+=len(times);totals['hits']+=r['actual_hits'];totals['work']+=r['prefill_work']
            planned=p['origin_monotonic_ns']+round(p['requests'][i]['offset_seconds']*1e9);assert planned==r['planned_ns']
            signature.append((f['source_index'],sha_bytes(json.dumps(f['input_tokens']).encode()),f['output_length'],p['requests'][i]['offset_seconds']))
        key=(g['window'],g['load_fraction']);assert signatures.setdefault(key,signature)==signature
        for key,v in values.items():
            assert s['metrics'][key]['n']==len(v)
            if v:
                close(s['metrics'][key]['mean'],sum(v)/len(v))
                for stat,q in [('p50',.5),('p95',.95),('p99',.99)]:close(s['metrics'][key][stat],percentile(v,q))
        assert totals['work']==s['prefill_work'] and totals['hits']==s['actual_hit_tokens'] and totals['output_tokens']==s['actual_output_tokens']
        close(totals['hits']/totals['input_tokens'],s['actual_kv_hit_rate'])
        elapsed=(max(r['end_ns'] for r in raw.values())-p['origin_monotonic_ns'])/1e9;close(elapsed,s['elapsed_seconds'])
        close(len(raw)/elapsed,s['request_throughput_rps']);close(totals['output_tokens']/elapsed,s['output_token_throughput_tps'])
        results.append(dict(name=g['name'],requests=len(raw),output_tokens=totals['output_tokens'],cold_caches=4,closed_ledgers=4,
            identical_paired_input_and_plan=True,recalculated_metrics=True,p99_n={k:len(v) for k,v in values.items()}))
    assert len(results)==12 and len(signatures)==6
    value=dict(passed=True,groups=12,requests=sum(r['requests'] for r in results),source_and_binary_hashes_verified=True,results=results,
        scope='independent raw-client metric recalculation and frozen-pair checks; per-step engine/pool ownership evidence retained in each measurement_verified.json')
    target=out/'independent_result_audit.json'
    if check:assert read(target)==value,'recalculated evidence differs from saved audit'
    else:
        with target.open('x') as f:json.dump(value,f,indent=2)
    print(json.dumps(value))

def sha_bytes(b):return hashlib.sha256(b).hexdigest()
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),check='--check' in sys.argv[2:])
