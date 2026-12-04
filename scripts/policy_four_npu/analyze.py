"""Fixed candidate error diagnostics from closed four-card captures; no refit."""
import collections
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import sys
_spec=importlib.util.spec_from_file_location('four_card_assessment_harness',Path(__file__).with_name('run.py'))
harness=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(harness)
from fit import evaluate


def main(out):
    harness.configure()
    protocol=json.loads((out/'protocol.json').read_text())
    candidate=json.loads((out/'preble_candidate.json').read_text())
    sessions=[];measurements=[]
    for plan in protocol['sessions']:
        directory=harness.r.seekable_logs.LogPath(out/plan['name'])
        status=json.loads((directory/'run.json').read_text())
        if not status.get('passed') or not status.get('finished'):
            raise ValueError(('unclosed or unsuccessful session',plan['name']))
        rows=[]
        for path in sorted(directory.glob('*_reconciled.jsonl')):
            rows.extend(json.loads(line) for line in path.open())
        by_id={x['request_id']:x for x in rows};assert len(by_id)==len(rows)
        timing={rid:dict(prefill_service_proxy_seconds=0.,decode_batch_service_seconds=0.,
            prefill_steps=0,decode_steps=0,mixed_steps=0,shared_batch_steps=0) for rid in by_id}
        for idx in range(4):
            identity={x['internal_id']:int(x['external_id']) for x in
                harness.base.tagged(directory/f'engine_{idx}.log','VALIDATION_IDENTITY')}
            for step in harness.base.tagged(directory/f'engine_{idx}.log','POLICY_TIMING'):
                requests=step['requests'];phases=[v['prefill']>0 for v in requests.values()]
                for internal in requests:
                    t=timing[identity[internal]]
                    if len(requests)>1:t['shared_batch_steps']+=1
                    if all(phases):
                        t['prefill_service_proxy_seconds']+=step['seconds'];t['prefill_steps']+=1
                    elif not any(phases):
                        t['decode_batch_service_seconds']+=step['seconds'];t['decode_steps']+=1
                    else:t['mixed_steps']+=1
        for rid,row in by_id.items():
            if not (row['label'].startswith('long_') or row['label'].startswith('cache_seed_')):continue
            measurements.append(dict(session=plan['name'],label=row['label'],request_id=rid,engine=row['engine'],
                input_tokens=len(row['input_tokens']),actual_hits=row['actual_hits'],prefill_work=row['prefill_work'],
                output_tokens=len(row['generated_ids']),ttft_ms=row['ttft_ms'],**timing[rid]))
        per_engine={}
        for idx in range(4):
            isolated=[x for x in measurements if x['session']==plan['name'] and x['engine']==idx
                and not x['mixed_steps'] and not x['shared_batch_steps'] and x['prefill_steps']>0]
            cold=[x for x in isolated if x['actual_hits']==0];warm=[x for x in isolated if x['actual_hits']>0]
            decodes=[x['decode_batch_service_seconds']/x['decode_steps'] for x in isolated if x['decode_steps']>0]
            per_engine[idx]=dict(cold_fixed_legacy=evaluate(cold,1.),
                cold_fixed_candidate=evaluate(cold,candidate['prefill_scale']),
                warm_fixed_legacy=evaluate(warm,1.),warm_fixed_candidate=evaluate(warm,candidate['prefill_scale']),
                isolated_decode_seconds_per_step_median=statistics.median(decodes) if decodes else None)
        sessions.append(dict(name=plan['name'],policy=plan['policy'],requests=len(rows),
            distribution=dict(collections.Counter(x['engine'] for x in rows)),
            evictions=json.loads((directory/'eviction_verified.json').read_text()) if plan['full'] else None,
            weka=json.loads((directory/'weka_functional_952_summary.json').read_text()) if plan['weka'] else None,
            per_engine_proxy_assessment=per_engine))
    result=dict(passed=True,sessions=sessions,parameters_refitted=False,candidate_promoted=False,
        formal_matrix_increment=0,timing_scope='host service proxy; shared batch intervals excluded from isolated errors',
        limitations=['one validation run per profile','no observation-overhead paired control',
            'no official full-system equivalence claim','no calibrated common R or performance winner selected'])
    harness.write(out/'four_card_assessment.json',result)
    with (out/'four_card_proxy_measurements.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(measurements[0]));writer.writeheader();writer.writerows(measurements)
    print(json.dumps({k:v for k,v in result.items() if k!='sessions'},ensure_ascii=False),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
