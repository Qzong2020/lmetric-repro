"""Exact 180-second Preble history counts during real four-replica eviction."""
import collections
import importlib.util
import json
from pathlib import Path
import sys
_spec=importlib.util.spec_from_file_location('four_card_history_harness',Path(__file__).with_name('run.py'))
h=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h)


def main(directory):
    h.configure()
    directory=h.r.seekable_logs.LogPath(directory)
    rows=[json.loads(line) for line in (directory/'eviction_all_reconciled.jsonl').open()]
    assert len(rows)==68
    by_id={row['request_id']:row for row in rows};assert len(by_id)==68
    span=(max(x['end_ns'] for x in rows)-min(x['sent_ns'] for x in rows))/1e9
    assert span<180,('expiry-free audit requires span <180s',span)
    evidence=collections.defaultdict(dict);order=[]
    for line in h.base.log_lines(directory/'gateway.log'):
        if ' PREBLE_CANDIDATE ' not in line:continue
        f=h.base.fields(line);rid=int(f['request_id'])
        if rid not in by_id:continue
        idx=int(f['engine'])
        if rid not in evidence:order.append(rid)
        assert idx not in evidence[rid]
        evidence[rid][idx]=int(f['preble_load'])
    assert set(order)==set(by_id)
    admitted={i:0 for i in range(4)};witnesses=[]
    for rid in order:
        assert evidence[rid]==admitted,('history differs from actual previous admissions',rid,evidence[rid],admitted)
        chosen=by_id[rid]['engine']
        witnesses.append(dict(request_id=rid,chosen=chosen,previous_admissions=dict(admitted),observed=evidence[rid]))
        admitted[chosen]+=1
    result=dict(passed=True,requests=68,candidate_counts_checked=272,span_seconds=span,
        final_admissions=admitted,exact_previous_admissions_verified=True,
        eviction_gate=json.loads((directory/'eviction_verified.json').read_text()),
        audit_source_sha256=h.sha(Path(__file__)),witnesses=witnesses)
    h.write(directory/'exact_history_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='witnesses'}),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
