"""Real-NPU regression gate for uniform Weka completion connections."""
import importlib.util,json,sys,time,traceback
from pathlib import Path
spec=importlib.util.spec_from_file_location('weka_recovery_runner',Path(__file__).with_name('run.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def main(out):
    r.setup(out,'weka')
    directory=out/'weka_transport_diagnostic_capture_v3_20261031_attempt2'
    s=r.Session(directory,r.POLICIES[0]);result={}
    try:
        s.start();r.warmup(s)
        for idx in s.idxs:
            modes=r.base.tagged(s.out/f'engine_{idx}.log','VALIDATION_LOGGING')
            assert len({x['pid'] for x in modes})>=2
            assert all(x['mode']=='process_serialized_stdio' for x in modes)
        fixture=next(json.loads(line) for line in (out/'weka.jsonl').open() if json.loads(line)['source_index']==889)
        row=s.request(fixture,'previously_failed_node_889')
        assert 'error' not in row,row.get('error')
        s.drain();s.verify(filename='long_request_verified.json');rs=s.reconcile([row],'long_request_reconciled.jsonl')
        assert len(rs[0]['generated_ids'])==143
        short=r.h.trace.short_fixtures();rows=[]
        # All requests are new diagnostic calls, never retries of a measured POST.
        # Revisit hosts on either side of the historical 5s keep-alive boundary.
        for i in range(16):
            if i in [4,8,12]:time.sleep(5.05)
            row=s.request(short[i%len(short)],f'fresh_connection_{i}')
            assert 'error' not in row,row.get('error')
            rows.append(row)
        s.drain();s.verify(filename='transport_verified.json');s.reconcile(rows,'transport_reconciled.jsonl')
        http=r.base.tagged(s.out/'engine_0.log','VALIDATION_HTTP')
        all_http=[x for idx in s.idxs for x in r.base.tagged(s.out/f'engine_{idx}.log','VALIDATION_HTTP')]
        accepted=[x for x in all_http if x['phase']=='accepted'];responses=[x for x in all_http if x['phase']=='response']
        from collections import Counter
        assert all(n==1 for n in Counter(x['external_id'] for x in accepted).values())
        assert len(accepted)==len(responses)==25
        assert all(x['status']==200 and x['connection']=='close' for x in responses)
        assert len({tuple(x['peer']) for x in accepted})==len(accepted)
        result=dict(passed=True,completion_calls=len(accepted),previous_failed_node=889,original_output_tokens=143,
                    duplicate_backend_admissions=0,distinct_tcp_peers=len(accepted),all_responses_close=True,
                    ledger_and_output_verified=True,no_post_retries=True)
        r.write(s.out/'diagnostic.json',result);s.status['passed']=True;s.save()
    except BaseException as e:
        r.write(s.out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
    finally:s.close()
    r.archive_session(s.out)
    r.write(out/'weka_transport_capture_v3_gate.json',result)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
