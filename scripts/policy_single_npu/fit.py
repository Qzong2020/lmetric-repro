"""Assess an A800-shape scaling candidate against isolated host-service samples.

Only development single-request samples choose parameters. Holdout, concurrency
and long-context samples assess applicability; they never select the scale.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def legacy_a800_prefill(missing, context):
    if missing==0:return 0.
    t=float(missing)
    if missing>=384:linear=(.10842571*t+4.21)/1000
    elif missing>=192:linear=(-118+1.25*t-.00256*t*t)/1000
    else:linear=.022
    if context<=1024:attention=.00032
    else:
        attention=(.000186*context+.159)/1000
        if missing<=1024:attention/=2
    quad=(-7.37+.00386*t+.00000216*t*t)/1000 if missing>=4096 else 0.
    return (linear+attention+quad)/.9


def percentile(xs, q):
    xs=sorted(xs);p=(len(xs)-1)*q;i=int(p)
    return xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(p-i)


def evaluate(rows, scale):
    errors=[];points=[]
    for row in rows:
        measured=row['prefill_service_proxy_seconds']
        prediction=scale*legacy_a800_prefill(row['prefill_work'],row['input_tokens'])
        if measured<=0 or not math.isfinite(measured):raise ValueError('missing/nonfinite service timing')
        err=abs(prediction-measured)/measured
        errors.append(err);points.append(dict(label=row['label'],actual_seconds=measured,
            predicted_seconds=prediction,relative_error=err,context=row['input_tokens'],hits=row['actual_hits']))
    return dict(n=len(errors),median_relative_error=statistics.median(errors),
        p90_relative_error=percentile(errors,.9),max_relative_error=max(errors),points=points) if errors else None


def fit(groups, protocol):
    single=[]
    for group in groups:
        if group['concurrency']!=1:continue
        for row in group['measured']:
            if row['mixed_steps'] or row['prefill_steps']<=0 or row['decode_steps']<=0:
                raise ValueError('isolated sample lacks complete phase timing')
            single.append(dict(row,split=group['split'],label=group['label']))
    dev=[x for x in single if x['split']=='development']
    held=[x for x in single if x['split']=='holdout']
    longs=[x for x in single if x['split']=='long_context_validation']
    if not dev or not held:raise ValueError('development and untouched holdout required')
    # Minimize squared relative error on development points only.
    ratios=[legacy_a800_prefill(x['prefill_work'],x['input_tokens'])/x['prefill_service_proxy_seconds'] for x in dev]
    scale=sum(ratios)/sum(x*x for x in ratios)
    decode=statistics.median(x['decode_batch_service_seconds']/x['decode_steps'] for x in dev)
    legacy=evaluate(held,1.);candidate=evaluate(held,scale);long_result=evaluate(longs,scale)
    gate=protocol['fit_gate']
    holdout_pass=(candidate['median_relative_error']<=gate['holdout_median_relative_error_max'] and
                  candidate['p90_relative_error']<=gate['holdout_p90_relative_error_max'])
    long_pass=long_result is not None and all(x['relative_error']<=gate['holdout_p90_relative_error_max'] for x in long_result['points'])
    return dict(prefill_scale=scale,decode_seconds_per_token=decode,development=evaluate(dev,scale),
        holdout_legacy=legacy,holdout_candidate=candidate,long_context_candidate=long_result,
        holdout_gate_passed=holdout_pass,long_context_gate_passed=long_pass,
        deployable_full_target_configuration=False,
        remaining=['multi-replica validation','mixed/concurrent cost-model validation',
                   'profile identity and domain enforcement in serving startup',
                   'observation overhead control'],
        timing_scope='host_schedule_execute_update_before_event_serialization',
        caveat='No pure GPU/NPU prefill timing or sustainable-capacity claim; no Dynamo weight selection from one replica')


def main(out):
    if (out/'fit_assessment.json').exists() or (out/'preble_candidate.binding.json').exists():
        raise FileExistsError('Refusing to overwrite frozen fit/profile evidence; use a fresh assessment directory')
    if not (out/'single_card_complete.json').exists():raise ValueError('hardware sessions not fully audited/closed')
    if not json.loads((out/'closed_capture_audit.json').read_text())['passed']:
        raise ValueError('closed capture audit required before fitting')
    groups=[json.loads(line) for line in (out/'measurements.jsonl').read_text().splitlines()]
    protocol=json.loads((out/'sampling_protocol.json').read_text());result=fit(groups,protocol)
    (out/'fit_assessment.json').write_text(json.dumps(result,indent=2))
    config=dict(schema_version=1,profile_id='a800-shape-910b2-host-proxy-candidate',prefill_model='a800',
        prefill_scale=result['prefill_scale'],decode_seconds_per_token=result['decode_seconds_per_token'],expected_output_tokens=45)
    (out/'preble_candidate_not_activated.json').write_text(json.dumps(config,indent=2))
    binding=dict(state='candidate_not_activated',config_sha256=hashlib.sha256((out/'preble_candidate_not_activated.json').read_bytes()).hexdigest(),
        measurements_sha256=hashlib.sha256((out/'measurements.jsonl').read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((out/'sampling_protocol.json').read_bytes()).hexdigest(),
        backend=protocol['backend'],fit_gate=protocol['fit_gate'],timing_scope=result['timing_scope'],
        trained_contexts=sorted({g['context'] for g in groups if g['split']=='development'}),
        heldout_contexts=sorted({g['context'] for g in groups if g['split']=='holdout'}),
        full_target_deployable=False)
    (out/'preble_candidate.binding.json').write_text(json.dumps(binding,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ['development','holdout_legacy','holdout_candidate','long_context_candidate']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);main(p.parse_args().out.resolve())
