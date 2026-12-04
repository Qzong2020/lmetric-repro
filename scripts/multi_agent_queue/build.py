"""Build four pinned policy ports against the same working tree, offline."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
POLICIES=['join-shortest-weight-q','lmetric-q','preble-q','dynamo-q']
def main(out):
    env=dict(os.environ,LIBRARY_PATH=str(out/'build_lib'))
    records=[]
    for policy in POLICIES:
        features='vllm-backend,radixtree-blockhash,default-hash-algo,determinent-schedule,'+policy
        common=['-p','router','--no-default-features','--features',features,'--locked','--offline','--jobs','6']
        for stage,cmd in [('tests',['cargo','+1.88.0','test',*common,'--lib','--','--test-threads=1']),('release',['cargo','+1.88.0','build','--release',*common])]:
            with (out/f'{policy}_{stage}.log').open('x') as log:
                p=subprocess.run(cmd,cwd=ROOT/'blitz-router',env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
            if p.returncode:raise RuntimeError((policy,stage,p.returncode))
            print(policy,stage,'passed',flush=True)
        dest=out/'bins'/policy;assert not dest.exists()
        shutil.copy2(ROOT/'blitz-router/target/release/router',dest)
        records.append(dict(policy=policy,features=features,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
        (out/'builds.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
