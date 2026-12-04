"""Verify closed single-card captures, HTTP exactly-once and frozen parameters."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

from session import configure,base,r,ROOT
sys.path.insert(0,str(ROOT/'scripts/policy_cpu'))
from policy_port_audit import audit_session


def main(out):
    if not json.loads((out/'single_card_complete.json').read_text())['passed']:
        raise ValueError('single-card sessions incomplete')
    configure();summary=[]
    names=['preble_single','dynamo_single']
    if (out/'candidate_validation.json').exists():names.append(json.loads((out/'candidate_validation.json').read_text()).get('session','preble_candidate_validation'))
    for name in names:
        directory=r.seekable_logs.LogPath(out/name)
        status=json.loads((directory/'run.json').read_text())
        if not status['passed'] or not status.get('finished'):raise ValueError('session not closed successfully')
        rows=[]
        for path in sorted(directory.glob('*_reconciled.jsonl')):
            rows.extend(json.loads(line) for line in path.read_text().splitlines())
        wanted=[str(x['request_id']) for x in rows]
        if len(wanted)!=len(set(wanted)):raise ValueError('duplicate reconciled request')
        source=[json.loads(line) for line in (directory/'requests.jsonl').read_text().splitlines()]
        if len(source)!=len(rows) or any('error' in row for row in source):raise ValueError('missing or failed request')
        http=base.tagged(directory/'engine_0.log','VALIDATION_HTTP')
        by_id=collections.defaultdict(list)
        for row in http:by_id[row['external_id']].append(row)
        if set(by_id)!=set(wanted):raise ValueError('HTTP admissions differ from saved request IDs')
        for rid in wanted:
            events=by_id[rid]
            if [x['phase'] for x in events]!=['accepted','response','completed']:
                raise ValueError(('HTTP lifecycle',rid,events))
            if events[1]['connection']!='close' or events[1]['status']!=200:raise ValueError('invalid response')
        session=types.SimpleNamespace(out=directory,policy=status['policy'],status=status)
        parameters=audit_session(session,rows,base)
        captures=json.loads((directory/'live_log_archives.json').read_text())
        for record in captures:
            archive=directory/record['archive']
            with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==record['archive_sha256']
            # Independent CLI decoder verifies raw bytes against the live capture hash.
            proc=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            digest=hashlib.sha256();size=0
            while chunk:=proc.stdout.read(4*1024*1024):digest.update(chunk);size+=len(chunk)
            stderr=proc.stderr.read();assert proc.wait(timeout=30)==0,stderr
            assert digest.hexdigest()==record['original_sha256'] and size==record['original_bytes']
        full=json.loads((directory/'full_verified.json').read_text())
        assert len(full)==1 and full[0]['remaining_live_requests']==0
        entry=dict(session=name,requests=len(rows),exactly_once_backend_admission=True,ledger_and_physical_pool_verified=True,
                   captures_lossless_and_independently_decoded=True,parameters=parameters,
                   native_steps=full[0]['events'],cache_inserts=full[0]['cache_inserts'],cache_removes=full[0]['cache_removes'])
        summary.append(entry);print(json.dumps(entry),flush=True)
    groups=[json.loads(line) for line in (out/'measurements.jsonl').read_text().splitlines()]
    protocol=json.loads((out/'sampling_protocol.json').read_text())
    if len(groups)!=len(protocol['conditions']):raise ValueError('missing measurement group')
    for g in groups:
        if len(g['measured'])!=g['concurrency']:raise ValueError('missing measured request')
        for row in g['measured']:
            assert row['actual_hits']==g['planned_hit_tokens'] and row['output_tokens']==protocol['output_tokens']
            assert row['prefill_work']==g['context']-row['actual_hits']
            if g['concurrency']==1:assert row['mixed_steps']==0 and row['prefill_steps']>0 and row['decode_steps']==31
    attempts=[p for p in out.iterdir() if p.is_dir() and (p/'run.json').exists()]
    retained=[]
    for attempt in attempts:
        if attempt.name in names:continue
        saved=attempt/'requests.jsonl'
        retained.append(dict(directory=attempt.name,excluded_from_successful_sessions=True,
            saved_requests=sum(1 for _ in saved.open()) if saved.exists() else 0,
            reason='retained interrupted/failed attempt; not pooled into successful evidence'))
    result=dict(passed=True,npu_runs=len(names),npu_attempts_total=len(attempts),retained_attempts=retained,sessions=summary,measurement_groups=len(groups),
                measured_requests=sum(len(g['measured']) for g in groups),
                multi_replica_verified=False,pure_device_timing=False)
    (out/'closed_capture_audit.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);main(p.parse_args().out.resolve())
