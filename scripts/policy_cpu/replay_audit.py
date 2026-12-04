"""Independently audit saved local-port decisions; never starts model services.

Historical data are checked under their legacy parameters. Parameterized runs
must explicitly provide their frozen configuration and recorded block size.
A passing result establishes decision conformance, not model or hardware speed.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct

FIELDS = re.compile(r'\b(request_id|engine|preble_load|preble_cost_scaled)=(\d+)\b')
ANSI = re.compile(r'\x1b\[[0-9;]*m')


def dynamo_score(length, candidate, block_size, weight=1.0):
    if block_size <= 0 or not math.isfinite(weight) or weight <= 0:
        raise ValueError('invalid block size or weight')
    hits = int(candidate['hit_tokens'])
    if hits < 0 or hits % block_size or hits > length:
        raise ValueError('invalid cache hit token count')
    all_tokens = int(candidate['all_tokens'])
    if all_tokens < 0:
        raise ValueError('negative logical live tokens')
    new_blocks = (length + block_size - 1) // block_size - hits // block_size
    logical_blocks = all_tokens // block_size
    return min(2**64-1, int((weight * ((length-hits)/block_size) + new_blocks + logical_blocks)*1000))


def decision_check(row, policy, block_size, preble=None, weight=1.0, threshold=0.5):
    length = len(row['input_tokens'])
    if length <= 0:
        raise ValueError('empty request')
    cs = [c for c in row['candidates'] if c['routing_enabled'] in [True, 'true']]
    if not cs:
        raise ValueError('no eligible candidates for a recorded decision')
    ids = [int(c['engine']) for c in cs]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate candidate')
    chosen = int(row['engine'])
    if chosen not in ids:
        raise ValueError('chosen replica is not eligible')
    if policy == 'dynamo-q':
        scores = {int(c['engine']): dynamo_score(length, c, block_size, weight) for c in cs}
        return scores[chosen] == min(scores.values())
    if policy != 'preble-q' or preble is None:
        raise ValueError('missing Preble score evidence')
    # CLI stores this parameter as Rust f32, then promotes to f64 for comparison.
    threshold=struct.unpack('<f',struct.pack('<f',threshold))[0]
    if not set(ids).issubset(preble):
        raise ValueError('missing Preble candidate evidence')
    if max(int(c['hit_tokens']) for c in cs)/length > threshold:
        key = lambda c: (int(c['hit_tokens']), -int(preble[int(c['engine'])]['preble_load']))
        return key(next(c for c in cs if int(c['engine']) == chosen)) == max(map(key, cs))
    scores = {i: int(preble[i]['preble_cost_scaled']) for i in ids}
    return scores[chosen] == min(scores.values())


def load_rows(directory):
    rows = []
    files = sorted(directory.glob('load_*_reconciled.jsonl.gz'))
    if not files:
        raise ValueError(f'no formal saved rows: {directory}')
    for path in files:
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                rows.append(json.loads(line))
    ids = [r['request_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('historical request IDs are not unique within session')
    return rows, files


def preble_evidence(path, requested):
    wanted = set(requested)
    evidence = {rid: {} for rid in wanted}
    # Stream the complete gateway archive. Retain every target marker, never sample.
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if ' PREBLE_CANDIDATE ' not in line:
                continue
            fields = dict(FIELDS.findall(ANSI.sub('', line)))
            if set(fields) != {'request_id', 'engine', 'preble_load', 'preble_cost_scaled'}:
                raise ValueError('malformed Preble marker')
            rid = int(fields['request_id'])
            if rid not in wanted:
                continue
            engine = int(fields['engine'])
            if engine in evidence[rid]:
                raise ValueError(f'ambiguous duplicate candidate {rid}/{engine}')
            evidence[rid][engine] = fields
    return evidence


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(source, out):
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(passed=False, npu_runs=0, source=str(source), groups=[],
                   scope='saved candidate/decision consistency, not a new inference or performance run',
                   limitations=['Preble costs are checked as recorded; full historical cost-window reconstruction is not performed',
                                'Dynamo logical context proxy is not physical decode KV occupancy'])
    manifests = {}
    for policy in ['preble-q', 'dynamo-q']:
        directories = sorted(source.glob('trace_b_policy_*_' + policy))
        if len(directories) != 1:
            raise ValueError(f'expected one saved session for {policy}')
        directory = directories[0]
        run = json.loads((directory/'run.json').read_text())
        block_size = int(run['config']['block_size'])
        if run['policy'] != policy or not run['passed']:
            raise ValueError('historical session did not pass')
        # Restrict this CLI to the known legacy snapshots; do not assume defaults
        # for future runs with explicit parameters.
        command = run.get('gateway', {}).get('command', [])
        with gzip.open(directory/'gateway.log.gz', 'rt') as header:
            startup = header.read(65536)
        if (run.get('policy_parameters') or run.get('preble_cost_config') or run.get('dynamo_cost_config')
                or any(a.startswith(('--preble-cost-config', '--dynamo-cost-config')) for a in command)
                or 'POLICY_PARAMETERS ' in startup):
            raise ValueError('parameterized run requires an explicit version-aware importer')
        known_sha = {'preble-q': '3b00dd30ff2e503255a46d0f0aadfa95e42256beef2f18ecf20fe6096ac3d393',
                     'dynamo-q': '6938886214186c1d2f01ddc17be0f8a60d86b46c2a77e4751dca4a5688839f56'}
        binary = source/'bins'/policy
        if sha(binary) != known_sha[policy]:
            raise ValueError('unrecognized legacy binary; cannot assume archived default parameters')
        manifests[str(binary.relative_to(source))] = sha(binary)
        rows, files = load_rows(directory)
        extra = preble_evidence(directory/'gateway.log.gz', [r['request_id'] for r in rows]) if policy == 'preble-q' else {}
        failures = []
        for row in rows:
            if not decision_check(row, policy, block_size, extra.get(row['request_id'])):
                failures.append(dict(request_id=row['request_id'], label=row['label']))
        entry = dict(policy=policy, requests=len(rows), block_size=block_size,
                     mismatches=len(failures), failures=failures,
                     parameters='legacy-a800' if policy == 'preble-q' else 'legacy-weight-1')
        summary['groups'].append(entry)
        for path in files+[directory/'run.json']+([directory/'gateway.log.gz'] if extra else []):
            manifests[str(path.relative_to(source))] = sha(path)
        (out/'historical_decision_audit.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(entry), flush=True)
    summary['passed'] = all(g['mismatches'] == 0 for g in summary['groups'])
    (out/'historical_decision_audit.json').write_text(json.dumps(summary, indent=2))
    (out/'historical_input_sha256.json').write_text(json.dumps(manifests, indent=2))
    if not summary['passed']:
        raise SystemExit('historical decision mismatch')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    main(args.source.resolve(), args.out.resolve())
