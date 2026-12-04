"""Resume postprocessing of a complete captured replay, without any model POST."""
import gzip,hashlib,importlib.util,json,sys,threading,traceback
from pathlib import Path
spec=importlib.util.spec_from_file_location('captured_replay_runner',Path(__file__).with_name('run.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def read(p):return json.loads(p.read_text())
def main(out,label='cal_1'):
    directory=out/'weka_calibration_1'
    assert (directory/'live_log_archives.json').exists()
    assert read(directory/(label+'_outcome.json'))==dict(requests=952,failures=0,errors=[])
    assert not (directory/(label+'_summary.json')).exists()
    cfg=r.setup(out,'weka')
    fixtures=[json.loads(line) for line in (out/'weka.jsonl').open()]
    assert r.sha(out/'weka.jsonl')==read(out/'weka_validation.json')['fixture_sha256']
    by_id={f['source_index']:f for f in fixtures}
    metadata=[json.loads(line) for line in (directory/(label+'_dependency_outcomes.jsonl')).open()]
    assert len(metadata)==len({row['source_index'] for row in metadata})==952
    by_meta={m['source_index']:m for m in metadata}
    responses=[];by_request={}
    raw=directory/'requests.jsonl';opener=open if raw.exists() else gzip.open
    if not raw.exists():raw=Path(str(raw)+'.gz')
    for line in opener(raw,'rt'):
        row=json.loads(line)
        assert 'error' not in row
        index=row['source_index']
        if index>=0:
            fixture=by_id[index]
            assert row['input_tokens']==fixture['input_tokens']
            assert row['request']['messages'][0]['content']==fixture['text']
            assert row['request']['max_tokens']==fixture['output_length']
            row['input_tokens']=fixture['input_tokens']
            row['request']['messages'][0]['content']=fixture['text']
            meta=by_meta[index]
            for key in ['planned_ns','sent_ns','end_ns','request_id']:
                assert row[key]==meta[key],(index,key)
            assert meta['parents']==fixture['parents'] and meta['agent_id']==fixture['agent_id']
            row.update(meta);by_request[index]=row
        responses.append(row)
    assert len(responses)==960 and set(by_request)==set(by_id)
    records=[by_request[m['source_index']] for m in metadata]
    s=object.__new__(r.Session)
    s.out=r.seekable_logs.LogPath(directory);s.idxs=list(range(4));s.count=4;s.policy=r.POLICIES[0]
    s.responses=responses;s.processes=[];s.lock=threading.Lock();s.status=read(directory/'run.json')
    plan=read(directory/(label+'_plan.json'))
    summary=r.audit_replay(s,out,'weka',fixtures,plan['nominal_rps'],label,False,records,plan['origin_ns'])
    s.status.update(passed=True,audit_recovered_from_captured_replay=True,
                    audit_source_revision='audit_v2_literal_prefixes',no_new_inference=True)
    s.save()
    r.write(directory/'audit_recovery.json',dict(passed=True,requests=952,model_post_count=0,
        original_failure_retained=(directory/'failure.json').exists(),
        reason='Operator interrupted expensive postprocessing after all952requests succeeded; exact marker/index semantics unchanged',
        source_capture='recovery_source_20261031',auditor='audit_v2_literal_prefixes'))
    r.archive_session(s.out)
    print(json.dumps(dict(passed=True,nominal_rps=summary['nominal_rps'],queue=summary['queues'],load_control=summary['load_control'])),flush=True)
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    try:main(out)
    except BaseException as exc:
        (out/'captured_audit_failure.json').write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc()),indent=2));raise
