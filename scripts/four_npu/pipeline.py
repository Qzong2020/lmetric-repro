"""Run only missing gated stages, offline, preserving every attempt directory."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--from-stage', choices=['single', 'small', 'pilot', 'matrix'], default='single')
    args = parser.parse_args()
    out = args.out.resolve()
    stages = ['single', 'small', 'pilot', 'matrix']
    for stage in stages[stages.index(args.from_stage):]:
        gate = out / (stage + '_gate.json')
        if gate.exists():
            assert json.loads(gate.read_text())['passed']
            print(stage, 'already passed; preserved', flush=True)
            continue
        attempt = stage + '_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        cmd = [sys.executable, '-u', str(ROOT / 'scripts/four_npu/run.py'), str(out), stage,
               '--name', attempt]
        with (out / (attempt + '_driver.log')).open('x') as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{stage} stopped; inspect {attempt}_driver.log; larger load was not started')
        print(stage, 'passed', flush=True)
    reports = ['runs.csv', 'comparison.json', 'comparison_table.md', 'latency_cdf.png',
               'latency_cdf.pdf', 'throughput_cache_failures.png', 'throughput_cache_failures.pdf']
    if all((out / name).exists() for name in reports):
        print('Existing complete report preserved', flush=True)
    else:
        assert not any((out / name).exists() for name in reports), 'partial report exists; use report.py --output-dir with a new directory'
        subprocess.run([sys.executable, str(ROOT / 'scripts/four_npu/report.py'), str(out)], check=True)


if __name__ == '__main__':
    main()
