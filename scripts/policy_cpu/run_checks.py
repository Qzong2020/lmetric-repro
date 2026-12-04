"""CPU-only local-port build, CLI validation and formula conformance checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
COMMON = ['--release', '-p', 'router', '--no-default-features', '--locked', '--offline', '--jobs', '4']
FEATURES = 'vllm-backend,radixtree-blockhash,default-hash-algo,determinent-schedule,'


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env['LIBRARY_PATH'] = str(ROOT / 'results/multi_agent_queue_20261029T092040Z/build_lib')
    results = []

    def run(name, cmd, *, extra_env=None):
        started = time.monotonic()
        with (out / (name + '.log')).open('x') as log:
            proc = subprocess.run(cmd, cwd=ROOT / 'blitz-router', env=dict(env, **(extra_env or {})),
                                  stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        row = dict(name=name, returncode=proc.returncode, elapsed_seconds=time.monotonic()-started, command=cmd)
        results.append(row)
        (out / 'checks.json').write_text(json.dumps(results, indent=2))
        print(json.dumps(row), flush=True)
        if name.startswith('dynamo_oracle_'):
            assert 'DYNAMO_V1_1_0_ORACLE cases=2000 mismatches=0' in (out/(name+'.log')).read_text(), 'expected oracle did not run'
        if proc.returncode:
            raise RuntimeError(f'{name}: see {out / (name + ".log")}')

    for policy in ['preble-q', 'dynamo-q', 'join-shortest-weight-q', 'lmetric-q']:
        run(policy + '_tests', ['cargo', '+1.88.0', 'test', *COMMON, '--features', FEATURES+policy,
                               '--lib', '--', '--test-threads=1', '--nocapture'])
        if policy == 'dynamo-q':
            for weight in ['0', '0.25', '0.5', '2', '4']:
                run('dynamo_oracle_weight_' + weight, ['cargo', '+1.88.0', 'test', *COMMON,
                    '--features', FEATURES+policy, '--lib',
                    'v1_1_0_randomized_lifecycle_and_choice_oracle', '--', '--nocapture'],
                    extra_env={'PORT_CPU_DYNAMO_WEIGHT': weight})
        if policy not in ['preble-q', 'dynamo-q', 'dynamo-po-q']:
            continue
        run(policy + '_build', ['cargo', '+1.88.0', 'build', *COMMON, '--features', FEATURES+policy, '--bin', 'router'])
        binary = out / ('router-' + policy)
        shutil.copy2(ROOT / 'blitz-router/target/release/router', binary)
        results[-1]['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
        args = [str(binary.resolve()), '--model-name', 'cpu-config-check', '--client-config',
                '/not-used-in-check-mode', '--check-policy-config']
        default = subprocess.run(args, capture_output=True, text=True, check=True, env=env)
        value = json.loads(default.stdout)
        (out / (policy + '_default_parameters.json')).write_text(json.dumps(value, indent=2))
        cfg_name = 'preble' if policy == 'preble-q' else 'dynamo'
        flag = '--' + cfg_name + '-cost-config'
        filename = 'preble_legacy_a800.json' if cfg_name == 'preble' else 'dynamo_v1_1_0.json'
        legacy = ROOT / 'configs/policy_ports' / filename
        explicit = subprocess.run(args+[flag, str(legacy)], capture_output=True, text=True, check=True, env=env)
        assert json.loads(explicit.stdout) == value
        custom = dict(value['parameters'], profile_id='cpu-test-not-calibrated')
        if cfg_name == 'preble':
            custom.update(prefill_scale=1.25, decode_seconds_per_token=0.02, expected_output_tokens=64)
        else:
            custom['overlap_weight'] = 2
        custom_path = out / (policy + '_custom_parameters.json')
        custom_path.write_text(json.dumps(custom, indent=2))
        actual = subprocess.run(args+[flag, str(custom_path.resolve())], capture_output=True, text=True, check=True, env=env)
        assert json.loads(actual.stdout)['parameters'] == custom
        bad_profiles = [dict(custom, schema_version=99), dict(custom, unexpected_field=1),
                        dict(custom, profile_id=''), dict(custom, **({'prefill_scale': 0} if cfg_name == 'preble' else {'overlap_weight': -1})),
                        dict(custom, profile_id=value['parameters']['profile_id'])]
        for i, bad in enumerate(bad_profiles):
            path = out / f'{policy}_invalid_{i}.json'; path.write_text(json.dumps(bad))
            r = subprocess.run(args+[flag, str(path.resolve())], capture_output=True, text=True, env=env)
            assert r.returncode != 0 and 'ArgumentValidation' in r.stderr, r.stderr
        if cfg_name == 'dynamo':
            for field,bad_value in [('upstream_version','1.0.0'),('upstream_commit','incorrect')]:
                path=out/(field+'_invalid.json');path.write_text(json.dumps(dict(custom,**{field:bad_value})))
                rejected=subprocess.run(args+[flag,str(path.resolve())],capture_output=True,text=True,env=env)
                assert rejected.returncode != 0
            rejected=subprocess.run(args+[flag,str(ROOT/'configs/policy_ports/dynamo_legacy_weight1.json')],capture_output=True,text=True,env=env)
            assert rejected.returncode != 0
        missing = subprocess.run(args+[flag, str((out/'does-not-exist.json').resolve())], capture_output=True, text=True, env=env)
        assert missing.returncode != 0
        results.append(dict(name=policy+'_cli', passed=True, valid_cases=3, rejected_cases=len(bad_profiles)+1))
        (out/'checks.json').write_text(json.dumps(results, indent=2))
        print(policy+' CPU CLI validation passed', flush=True)
    (out/'cpu_checks_complete.json').write_text(json.dumps(dict(passed=True, npu_runs=0, checks=len(results),
        scope='CPU conformance and configuration only; no hardware calibration or latency claim'), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    main(parser.parse_args().out.resolve())
