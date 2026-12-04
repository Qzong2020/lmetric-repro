"""Recompute completed matrix metrics from raw client clocks and backend events."""
import collections
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from experiment import CONFIG, TOKENIZER, tagged


def equal(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-6), (a, b)


def main():
    root = Path(sys.argv[1]).resolve()
    matrix = json.loads((root / 'matrix_gate.json').read_text())
    assert matrix['passed'] and len(matrix['sessions']) == 12
    assert json.loads((root / 'experiment_config.json').read_text()) == CONFIG
    frozen = [json.loads(line) for line in (root / 'trace_b_64.jsonl').open()]
    fixtures = {r['source_index']: r for r in frozen}
    trace_sha = hashlib.sha256((root / 'trace_b_64.jsonl').read_bytes()).hexdigest()
    assert trace_sha == json.loads((root / 'trace_validation.json').read_text())['trace_sha256']
    for binary in json.loads((root / 'builds.json').read_text()):
        assert hashlib.sha256((root / 'bins' / binary['policy']).read_bytes()).hexdigest() == binary['sha256']
    epochs = set()
    totals = collections.Counter()
    records = []
    for session in matrix['sessions']:
        path = root / session['session']
        status = json.loads((path / 'run.json').read_text())
        assert status['passed'] and status['model'] == CONFIG['model']
        assert len(status['actual_runtime']) == len(status['actual_profile']) == 4
        for runtime, profile in zip(status['actual_runtime'], status['actual_profile']):
            assert runtime['num_blocks'] == 4096
            assert runtime['scheduler_block_size'] == runtime['hash_block_size'] == 128
            assert profile['model'] == CONFIG['model'] and profile['max_num_seqs'] == 16
            assert profile['max_model_len'] == 8192 and profile['max_num_batched_tokens'] == 2048
            assert profile['tensor_parallel_size'] == profile['pipeline_parallel_size'] == profile['data_parallel_size'] == 1
        outputs = collections.defaultdict(list)
        work = collections.Counter()
        for index in range(4):
            log = path / f'engine_{index}.log'
            identities = {r['internal_id']: int(r['external_id'])
                          for r in tagged(log, 'VALIDATION_IDENTITY')}
            events = [r['event'] for r in tagged(log, 'VALIDATION_GATEWAY_SSE')]
            assert [r['step_id'] for r in events] == list(range(1, len(events) + 1))
            local_epochs = {r['engine_epoch'] for r in events}
            assert len(local_epochs) == 1 and not local_epochs & epochs
            epochs |= local_epochs
            for event in events:
                assert 'error' not in event
                for output in event['outputs']:
                    outputs[output['request_id']].append((index, output))
            by_step = {event['step_id']: event for event in events}
            for snapshot in tagged(log, 'VALIDATION_REQUEST_WORK'):
                assert sum(r['prefill'] for r in snapshot['requests'].values()) == by_step[snapshot['step_id']]['prefill_tokens']
                for rid, data in snapshot['requests'].items():
                    work[identities[rid]] += data['prefill']
        requests = [json.loads(line) for line in (path / 'requests.jsonl').open()]
        assert len(requests) == 208 and len({r['request_id'] for r in requests}) == 208
        totals['warmup_requests'] += sum(r['label'].startswith('warmup_') for r in requests)
        for group in session['summaries']:
            label = group['label']
            rows = [r for r in requests if r['label'].startswith(label + '_')]
            assert len(rows) == 64 and {r['source_index'] for r in rows} == set(range(64))
            times = collections.defaultdict(list)
            hits = count = inputs = 0
            for row in rows:
                assert row['status'] == 200 and 'error' not in row
                fixture = fixtures[row['source_index']]
                assert row['input_tokens'] == fixture['input_tokens']
                assert row['request']['messages'][0]['content'] == fixture['text']
                assert row['request']['max_tokens'] == fixture['output_length']
                backend = outputs[row['request_id']]
                assert len({i for i, _ in backend}) == 1
                generated = [token for _, o in backend for token in o['new_token_ids']]
                assert len(generated) == fixture['output_length']
                assert backend[0][1]['state'] == 'PREFILL'
                assert sum(o['is_finished'] for _, o in backend) == 1
                actual = backend[0][1]['hit_token_cnt']
                assert actual % 128 == 0 and actual < fixture['input_length']
                assert work[row['request_id']] == fixture['input_length'] - actual
                chunks = [c for c in row['chunks']
                          if c['chunk']['choices'][0]['delta'].get('role') is None
                          and c['chunk']['choices'][0]['delta'].get('content') is not None
                          and c['chunk']['choices'][0].get('finish_reason') is None]
                assert len(chunks) == len(generated)
                assert ''.join(c['chunk']['choices'][0]['delta']['content'] for c in chunks) == TOKENIZER.decode(generated, skip_special_tokens=False)
                clock = [c['received_ns'] for c in chunks]
                assert clock == sorted(clock) and row['sent_ns'] <= clock[0] <= clock[-1] <= row['end_ns']
                times['ttft_ms'].append((clock[0] - row['sent_ns']) / 1e6)
                times['latency_ms'].append((row['end_ns'] - row['sent_ns']) / 1e6)
                if len(generated) > 1:
                    times['tpot_ms'].append((clock[-1] - clock[0]) / 1e6 / (len(generated) - 1))
                inputs += len(row['input_tokens']); count += len(generated); hits += actual
            start = min(r['planned_ns'] for r in rows)
            elapsed = (max(r['end_ns'] for r in rows) - start) / 1e9
            equal(elapsed, group['elapsed_seconds'])
            equal(group['actual_kv_hit_rate'], hits / inputs)
            assert group['actual_hit_tokens'] == hits
            equal(group['output_token_throughput_tps'], count / elapsed)
            equal(group['request_throughput_rps'], len(rows) / elapsed)
            for metric, values in times.items():
                equal(group['metrics'][metric]['mean'], float(np.mean(values)))
                assert group['metrics'][metric]['n'] == len(values)
                for name, q in [('p50', .5), ('p95', .95), ('p99', .99)]:
                    equal(group['metrics'][metric][name], float(np.quantile(values, q, method='linear')))
            final = json.loads((path / (label + '_verified.json')).read_text())
            assert len(final) == 4
            for replica in final:
                assert not replica['requests'] and replica['ledger']['valid']
                assert all(replica['ledger'][k] == 0 for k in
                           ['bs', 'waiting', 'prefill', 'all_tokens', 'active_entries', 'exception_entries'])
            totals.update(measured_requests=len(rows), input_tokens=inputs,
                          output_tokens=count, actual_hit_tokens=hits, groups=1,
                          tpot_defined=len(times['tpot_ms']))
            records.append(dict(session=session['session'], label=label, requests=64,
                                planned_span_rps=group['offered_rps'], actual_hit_tokens=hits,
                                output_tokens=count, verified=True))
        print(session['session'], 'independent audit passed', flush=True)
    assert totals['measured_requests'] == 2304 and totals['groups'] == 36
    assert totals['warmup_requests'] == 192 and len(epochs) == 48
    report = dict(passed=True, totals=dict(totals), distinct_engine_epochs=len(epochs),
                  failures=0, groups=records, trace_sha256=trace_sha,
                  metric_reference='raw client clocks + actual backend token IDs/hits/work; NumPy linear quantiles',
                  scope='formal matrix only; earlier validation and interrupted pilots excluded')
    with (root / 'independent_audit.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(dict(passed=True, totals=dict(totals)), indent=2))


if __name__ == '__main__':
    main()
