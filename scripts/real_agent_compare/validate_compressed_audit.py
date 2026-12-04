"""Offline integration check: identical audit and routing decisions from gzip."""
import importlib.util,json,sys,tempfile,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('compressed_validation_runner',Path(__file__).with_name('run.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def main(out):
    source=ROOT/'results/multi_agent_queue_20261029T092040Z/policy_2_preble-q';start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='real_agent_audit_') as d:
        path=r.seekable_logs.LogPath(d);hashes={}
        for name in ['gateway.log']+[f'engine_{i}.log' for i in range(4)]:
            pump=r.seekable_logs.Pump(path/name)
            with (source/name).open('rb') as f:
                while block:=f.read(16*1024*1024):pump.emit(block)
            pump.output.close();pump.index.close();hashes[name]=pump.sha.hexdigest()
            assert r.sha(source/name)==hashes[name]
        rows=[json.loads(x) for x in (source/'requests.jsonl').open()]
        session=types.SimpleNamespace(out=path,idxs=list(range(4)),responses=rows,count=4,policy='preble-q')
        r.stream_audit.install(r.base)
        session.events=lambda idx:[x['event'] for x in r.base.tagged(path/f'engine_{idx}.log','VALIDATION_GATEWAY_SSE')]
        verified=r.stream_audit.verify(session,r.base,filename='verified.json')
        assert verified==json.load((source/'load_80_verified.json').open())
        reconciled=r.base.FourSession.reconcile(session,rows,'reconciled.jsonl')
        policy=r.h.policy_audit(session,reconciled)
        latest=r.stream_audit.latest_states(path/'gateway.log',r.base.strip_ansi)
        assert {s['engine']:s for s in latest}=={s['engine']:s['ledger'] for s in verified}
        result=dict(passed=True,source=str(source),events=sum(s['events'] for s in verified),requests=len(reconciled),
            identical_independent_audit=True,policy_audit=policy,raw_log_sha256=hashes,
            standard_zstd_frames_checksum_validated=True,elapsed_seconds=time.monotonic()-start)
    (out/'zstd_audit_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
