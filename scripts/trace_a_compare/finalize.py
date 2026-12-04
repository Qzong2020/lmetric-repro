"""Archive final provenance/coverage and hash completed artifacts without rerunning inference."""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,r):
    with p.open('x') as f:json.dump(r,f,indent=2,ensure_ascii=False)

def prepare(out):
    gate=read(out/'matrix_gate.json');assert gate['passed'] and gate['groups']==12 and gate['requests']==1824
    assert read(out/'independent_result_audit.json')['passed']
    assert sha(ROOT/'scripts/trace_a_compare/run.py')==sha(out/'source_formal/run.py'),'formal runtime source changed'
    expected=read(out/'evidence/source_after_sha256.json')
    verification={p:dict(expected=h,actual=sha(ROOT/p)) for p,h in expected.items()}
    assert all(r['expected']==r['actual'] for r in verification.values())
    write(out/'source_final_verification.json',dict(passed=True,files=verification))
    for b in read(out/'builds.json'):assert sha(out/'bins'/b['policy'])==b['sha256']
    final=out/'source_final';final.mkdir()
    for p in (ROOT/'scripts/trace_a_compare').glob('*.py'):shutil.copy2(p,final/p.name)
    write(final/'sha256.json',{p.name:sha(p) for p in final.glob('*.py')})
    dependencies=set(expected)|{
        'scripts/four_npu/experiment.py','scripts/dual_npu/experiment.py',
        'scripts/four_npu/launch.py','scripts/kv_journal/launch_gateway.py',
        'scripts/four_npu/verify_local_model.py','configs/four_npu/experiment.json',
        'configs/paper_cpu/inputs.json','blitz-router/Cargo.lock','blitz-router/Cargo.toml',
        'blitz-router/router/Cargo.toml','blitz-router/request-sim/Cargo.toml',
        'blitz-router/request-sim/examples/full_trace_blocks.rs',
        'blitz-router/request-sim/examples/four_npu_tokenizer_check.rs',
        'blitz-router/request-sim/src/token_sampler.rs'}
    copied={}
    for name in sorted(dependencies):
        target=out/'source_dependencies'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target);copied[name]=sha(target)
    write(out/'source_dependencies/sha256.json',copied)
    write(out/'provenance_index.json',dict(formal_runtime_archive='source_formal/run.py',
        formal_runtime_sha256=sha(out/'source_formal/run.py'),final_postprocessing_archive='source_final',
        original_initial_archive='source',offline_capacity_runtime_archive='source_offline_capacity',
        calibration_attempt02_archive='source_calibration_attempt02',reused_dependencies='source_dependencies',
        initial_harness_sha256_note='harness_sha256.json records the initial source snapshot only; phase archives are authoritative'))
    totals=collections.Counter();outputs=collections.Counter();source_indices=set();sessions=[];errors=[]
    for p in sorted(out.glob('*/run.json')):
        r=read(p);assert r.get('finished') and r['passed'];counts=collections.Counter()
        for line in (p.parent/'requests.jsonl').open():
            q=json.loads(line);label=q['label']
            phase='formal' if label.startswith('measurement_') else 'warmup' if label.startswith('warmup_') else 'diagnostic_and_calibration'
            counts[phase]+=1;totals[phase]+=1
            if q['source_index']>=0:source_indices.add(q['source_index'])
            if 'error' in q:errors.append(dict(session=p.parent.name,label=label,error=q['error']))
            outputs[phase]+=sum(c['chunk']['choices'][0]['delta'].get('role') is None
                and c['chunk']['choices'][0]['delta'].get('content') is not None
                and c['chunk']['choices'][0].get('finish_reason') is None for c in q['chunks'])
        sessions.append(dict(session=p.parent.name,requests=sum(counts.values()),counts=dict(counts)))
    assert totals['formal']==1824 and len(source_indices)==456 and not errors
    assert outputs['formal']==sum(w['output_tokens'] for w in read(out/'frozen_plan.json')['windows'])*4
    coverage=dict(passed=True,formal_groups=12,request_counts=dict(totals),total_model_requests=sum(totals.values()),
        actual_output_tokens=dict(outputs),unique_executed_trace_a_requests=len(source_indices),
        complete_trace_requests=read(out/'anchors.json')['requests'],source_fraction=len(source_indices)/read(out/'anchors.json')['requests'],
        request_errors=errors,sessions=sessions,
        non_inference_setup_failure='diagnostic_driver.log: tokenizer gate not yet present; no model launched; preserved separately')
    write(out/'execution_coverage.json',coverage)
    print(json.dumps(coverage,ensure_ascii=False),flush=True)

def manifest(out):
    target=out/'SHA256SUMS';assert not target.exists()
    files=sorted(p for p in out.rglob('*') if p.is_file() and p.name not in ['SHA256SUMS','SHA256SUMS.tmp','progress.jsonl'])
    tmp=out/'SHA256SUMS.tmp';total=sum(p.stat().st_size for p in files);done=0
    with tmp.open('x') as f:
        for p in files:
            f.write(sha(p)+'  '+str(p.relative_to(out))+'\n');done+=p.stat().st_size
            if p.name=='gateway.log':print(json.dumps(dict(hashed_bytes=done,total_bytes=total,last_file=str(p.relative_to(out)))),flush=True)
    tmp.rename(target)
    print(json.dumps(dict(files=len(files),bytes=total,sha256sums_sha256=sha(target))),flush=True)

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    {'prepare':prepare,'manifest':manifest}[sys.argv[2]](out)
