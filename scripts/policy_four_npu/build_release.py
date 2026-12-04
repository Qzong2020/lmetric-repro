"""Build and test both policy ports offline in the release profile."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
FEATURES='vllm-backend,radixtree-blockhash,default-hash-algo,determinent-schedule,'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(out):
    out.mkdir(parents=True,exist_ok=False);(out/'bins').mkdir()
    env=dict(os.environ,LIBRARY_PATH=str(ROOT/'results/multi_agent_queue_20261029T092040Z/build_lib'))
    records=[];builds=[]
    def execute(name,cmd,extra=None):
        start=time.monotonic()
        with (out/(name+'.log')).open('x') as log:
            p=subprocess.run(cmd,cwd=ROOT/'blitz-router',env=dict(env,**(extra or {})),
                             stdout=log,stderr=subprocess.STDOUT,timeout=3600)
        row=dict(name=name,command=cmd,returncode=p.returncode,elapsed_seconds=time.monotonic()-start)
        records.append(row);(out/'checks.json').write_text(json.dumps(records,indent=2))
        print(json.dumps(row),flush=True)
        if p.returncode:raise RuntimeError((name,p.returncode))
        if name.startswith('dynamo_oracle_'):
            assert 'DYNAMO_V1_1_0_ORACLE cases=2000 mismatches=0' in (out/(name+'.log')).read_text(), 'oracle did not execute'
    sources={str(p.relative_to(ROOT)):sha(p) for folder in ['router/src','policy-dsl/src','radixtree/src','vendor/dynamo-v1.1.0']
             for p in (ROOT/'blitz-router'/folder).rglob('*.rs')}
    for p in [ROOT/'blitz-router/Cargo.lock',ROOT/'blitz-router/Cargo.toml',ROOT/'blitz-router/router/Cargo.toml',
              *list((ROOT/'blitz-router/vendor/dynamo-v1.1.0').rglob('Cargo.toml')),ROOT/'blitz-router/vendor/dynamo-v1.1.0/UPSTREAM.json']:
        sources[str(p.relative_to(ROOT))]=sha(p)
    (out/'source_sha256.json').write_text(json.dumps(sources,indent=2))
    for policy in ['preble-q','dynamo-q']:
        common=['--release','-p','router','--no-default-features','--features',FEATURES+policy,
                '--locked','--offline','--jobs','4']
        execute(policy+'_tests',['cargo','+1.88.0','test',*common,'--lib','--','--test-threads=1'])
        if policy=='dynamo-q':
            for weight in ['0','0.25','0.5','2','4']:
                execute('dynamo_oracle_'+weight,['cargo','+1.88.0','test',*common,'--lib',
                    'v1_1_0_randomized_lifecycle_and_choice_oracle','--','--nocapture'],
                    {'PORT_CPU_DYNAMO_WEIGHT':weight})
        execute(policy+'_build',['cargo','+1.88.0','build',*common,'--bin','router'])
        dest=out/'bins'/policy;shutil.copy2(ROOT/'blitz-router/target/release/router',dest)
        check=subprocess.run([str(dest),'--model-name','release-config-check','--client-config','/unused',
            '--check-policy-config'],env=env,capture_output=True,text=True,check=True)
        parameters=json.loads(check.stdout)
        if policy=='dynamo-q':
            assert parameters['block_load_semantics']=='unique_active_complete_prompt_blocks'
            assert parameters['routing_mode']=='aggregated'
            assert parameters['parameters']['upstream_version']=='1.1.0'
            assert parameters['parameters']['upstream_commit']=='0dd5374474c497f3dacc4fabdbac5c6f275e5acb'
        builds.append(dict(policy=policy,profile='release',features=FEATURES+policy,sha256=sha(dest),
                           default_parameters=parameters))
    for path,digest in sources.items():assert sha(ROOT/path)==digest,('source changed during build',path)
    (out/'release_manifest.json').write_text(json.dumps(dict(passed=True,profile='release',builds=builds,
        source_sha256=sha(out/'source_sha256.json'),checks=records),indent=2))
    print('Both release builds and formula/configuration checks passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out.resolve())
