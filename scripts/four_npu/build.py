"""Build and test the four existing author policies with identical features."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ['round-robin-q', 'join-shortest-weight-q', 'most-hit-q', 'lmetric-q']


def main():
    out = Path(sys.argv[1]).resolve()
    attempt = sys.argv[2] if len(sys.argv) > 2 else ''
    env = dict(os.environ, LIBRARY_PATH=str(out / 'build_lib'))
    records = []
    for policy in POLICIES:
        common = ['-p', 'router', '--no-default-features', '--features',
                  'vllm-backend,radixtree-blockhash,default-hash-algo,determinent-schedule,' + policy,
                  '--locked', '--offline', '--jobs', '6']
        for label, cmd in [('tests', ['cargo', '+1.88.0', 'test', *common, '--lib', '--', '--test-threads=1']),
                           ('release', ['cargo', '+1.88.0', 'build', '--release', *common])]:
            with (out / f'{policy}_{label}{attempt}.log').open('x') as log:
                p = subprocess.run(cmd, cwd=ROOT / 'blitz-router', env=env,
                                   stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            if p.returncode:
                raise RuntimeError((policy, label, p.returncode))
            print(policy, label, 'passed', flush=True)
        binary = out / 'bins' / policy
        assert not binary.exists(), 'preserve existing binary; use a new bins directory'
        shutil.copy2(ROOT / 'blitz-router/target/release/router', binary)
        records.append(dict(policy=policy, sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                            build='release', features=common[common.index('--features') + 1]))
    (out / 'builds.json').write_text(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
