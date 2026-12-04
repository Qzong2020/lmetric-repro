"""Build the extended journals into fresh policy binaries; preserve originals."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import hashlib

ROOT=Path(__file__).resolve().parents[2]


def main():
    out=Path(sys.argv[1]).resolve()
    previous=out/'bins_before_long_context'
    if not previous.exists():
        (out/'bins').rename(previous)
        (out/'bins').mkdir()
    records=[]
    env=dict(os.environ,LIBRARY_PATH=str(out/'build_lib'))
    for policy in ['lmetric-q','join-shortest-weight-q','round-robin-q','most-hit-q']:
        common=['-p','router','--no-default-features','--features',
                'vllm-backend,radixtree-blockhash,default-hash-algo,determinent-schedule,'+policy,
                '--locked','--offline','--jobs','6']
        for label,command in [('tests',['cargo','+1.88.0','test',*common,'--lib','--','--test-threads=1']),
                              ('release',['cargo','+1.88.0','build','--release',*common])]:
            with (out/f'{policy}_{label}_long_context.log').open('x') as f:
                subprocess.run(command,cwd=ROOT/'blitz-router',env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1200)
            print(policy,label,'passed',flush=True)
        path=out/'bins'/policy
        shutil.copy2(ROOT/'blitz-router/target/release/router',path)
        records.append(dict(policy=policy,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),features=common[5]))
    with (out/'long_context_builds.json').open('x') as f:
        json.dump(records,f,indent=2)


if __name__=='__main__':
    main()
