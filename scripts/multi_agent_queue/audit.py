"""Independently check saved multi-agent data flow, paired root plans and onset evidence."""
import collections,hashlib,json,sys
from pathlib import Path

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.open()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(out, output_name='independent_audit.json'):
    method=read(out/'method.json');groups=rows(out/'groups.jsonl');roots={r['workflow_id']:r['text'] for r in read(out/'root_tasks.json')}
    for b in read(out/'builds.json'):assert sha(out/'bins'/b['policy'])==b['sha256']
    for name,digest in read(out/'source_sha256.json').items():assert sha(out/'source'/name)==digest
    capacity=read(out/'capacity.json')['reference_workflows_per_second'];signatures={};results=[]
    for g in groups:
        directory=next(p for p in out.glob('policy_*') if p.name.endswith(g['policy']));label=g['label']
        plan=read(directory/(label+'_plan.json'));wf=rows(directory/(label+'_workflows.jsonl'))
        nodes=rows(directory/(label+'_agent_nodes.jsonl'));reconciled=rows(directory/(label+'_reconciled.jsonl'))
        assert len(wf)==64 and len(nodes)==len(reconciled)==384
        assert all(w['passed'] and w['requests']==6 for w in wf)
        by_workflow=collections.defaultdict(dict)
        for r in nodes:by_workflow[r['workflow_id']][r['node']]=r
        for i,ns in by_workflow.items():
            assert len(ns)==6 and len({r['agent_id'] for r in ns.values()})==6
            for name,r in ns.items():
                text=r['request']['messages'][0]['content'];assert text.startswith(roots[i])
                assert hashlib.sha256(text.encode()).hexdigest()==r['prompt_sha256']
                assert r['ready_ns']<=r['sent_ns']<=r['end_ns']
                assert r['request']['max_tokens']==method['outputs'][name]
                for parent in r['parents']:
                    p=ns[parent];assert p['end_ns']<=r['ready_ns']
                    output=''.join(c['chunk']['choices'][0]['delta'].get('content','') or '' for c in p['chunks'] if c['chunk']['choices'][0]['delta'].get('role') is None)
                    assert '\nReport from '+parent+':\n'+output in text
        assert abs(plan['workflow_start_rps']-plan['load_fraction']*capacity)<1e-10
        signatures.setdefault(plan['load_fraction'],[(r['workflow_id'],r['planned_ns']-plan['origin_ns'],r['root_sha256']) for r in plan['workflows']])
        assert signatures[plan['load_fraction']]==[(r['workflow_id'],r['planned_ns']-plan['origin_ns'],r['root_sha256']) for r in plan['workflows']]
        for r in reconciled:
            assert len(r['generated_ids'])==method['outputs'][r['node']]
            assert r['actual_hits']+r['prefill_work']==len(r['input_tokens'])
        cold=read(directory/(label+'_cold.json'));assert len(cold)==4 and all(r['physical_blocks']==0 for r in cold)
        final=read(directory/(label+'_verified.json'));assert all(r['remaining_live_requests']==0 and not r['ledger']['requests'] for r in final)
        positive=0
        for i in range(4):
            independent=[]
            for line in (directory/f'engine_{i}.log').open():
                marker='AGENT_QUEUE '
                if marker in line:
                    try:r=json.JSONDecoder().raw_decode(line.split(marker,1)[1])[0]
                    except json.JSONDecodeError:continue
                    if g['start_ns']<=r['monotonic_ns']<=g['end_ns']:independent.append(r)
            e=g['queues']['per_engine'][str(i)]
            assert len(independent)==e['samples']
            count=sum(r['waiting']>0 for r in independent);positive+=count
            assert count==e['positive_samples']
            assert max((r['waiting'] for r in independent),default=0)==e['peak_waiting']
        assert (positive>0)==g['queues']['first_queue']
        results.append(dict(policy=g['policy'],load_percent=round(plan['load_fraction']*100),workflows=64,requests=384,
            dependencies_and_parent_text=True,paired_root_arrivals=True,original_queue_samples=True,closed_ledger=True))
    value=dict(passed=True,groups=len(results),requests=384*len(results),results=results,
        scope='independent file readback of DAG, actual parent text, frozen roots/arrival offsets, actual lengths/work, queue sample counts, source/binary hashes and saved pool/ledger gates')
    with (out/output_name).open('x') as f:json.dump(value,f,indent=2)
    print(json.dumps(dict(passed=True,groups=len(results),requests=value['requests'])))
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),sys.argv[2] if len(sys.argv)>2 else 'independent_audit.json')
