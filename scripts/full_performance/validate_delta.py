"""Bounded real-NPU acceptance for v2; never starts a performance matrix."""
import concurrent.futures
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/four_npu'))
import experiment as base


def main():
    out = Path(sys.argv[1]).resolve()
    cfg = json.loads((out / 'intended_config.json').read_text())
    base.CONFIG.update(cfg)
    base.CONFIG['max_num_seqs'] = 3
    s = base.FourSession(out / ('validation_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())), 'lmetric-q', 1)
    s.env['VLLM_LMETRIC_CONTEXT_LIMIT'] = str(cfg['max_model_len'])
    original = s.engine_cmd

    def command(idx):
        args = original(idx)
        args[2] = str(ROOT / 'scripts/full_performance/delta_launch.py')
        return args + ['--hf-overrides', json.dumps({'rope_scaling': cfg['rope_scaling']})]

    s.engine_cmd = command
    s.status.update(stage='incremental_transport_validation', measured=False, rope_scaling=cfg['rope_scaling'])
    s.save()
    try:
        s.start()
        results = []
        tokenizer = base.TOKENIZER

        def fixture(length, output, seed=' test'):
            unit = tokenizer.encode(seed, add_special_tokens=False).ids
            assert len(unit) == 1
            ids = unit * length
            text = tokenizer.decode(ids, skip_special_tokens=False)
            assert tokenizer.encode(text, add_special_tokens=False).ids == ids
            return dict(text=text, input_tokens=ids, input_length=length,
                        output_length=output, source_index=-1)

        def verify(rows, label):
            assert all('error' not in row for row in rows), [row.get('error') for row in rows]
            s.drain()
            ledger = s.verify(filename=label + '_verified.json')
            assert all(not x['requests'] and all(x['ledger'][key] == 0
                       for key in ['bs', 'waiting', 'prefill', 'all_tokens', 'active_entries', 'exception_entries']) for x in ledger)
            records = s.reconcile(rows)
            for row in records:
                item = {key: row[key] for key in ['label', 'ttft_ms', 'tpot_ms', 'latency_ms',
                                                 'actual_hits', 'predicted_hits', 'prefill_work']}
                item.update(input_length=len(row['input_tokens']), output_length=len(row['generated_ids']))
                results.append(item)
                print(json.dumps(item), flush=True)
            return records

        for length, output in [(313, 8), (9000, 8), (33000, 8), (89968, 8), (126195, 332)]:
            s.reset()
            record = verify([s.request(fixture(length, output), f'cold_{length}')], f'cold_{length}')[0]
            assert record['actual_hits'] == 0 and record['prefill_work'] == length
        record = verify([s.request(fixture(126195, 8), 'warm_126195')], 'warm_126195')[0]
        assert record['actual_hits'] == record['predicted_hits'] == (126195 - 1) // 128 * 128
        s.reset()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(s.request, fixture(33000, 16, seed), f'concurrent_{i}')
                       for i, seed in enumerate([' test', ' hello'])]
            verify([p.result(timeout=900) for p in pending], 'concurrent')
        s.reset()
        verify([s.request(fixture(313, 1), 'single_output_token')], 'single_output_token')
        events = s.events(0)
        inserts = [mutation for event in events for mutation in event['kv_journal']['mutations']
                   if mutation['type'] == 'cache_insert']
        assert inserts and all('prefix_token_ids' not in mutation and 'request_id' in mutation for mutation in inserts)
        transport = base.tagged(s.out / 'engine_0.log', 'VALIDATION_TRANSPORT')
        assert len(transport) == len(events)
        assert {row['max_queued_bytes'] for row in transport} == {32 * 1024 * 1024}
        gate = dict(passed=True, measured=False, session=str(s.out), requests=len(results), results=results,
                    events=len(events), cache_inserts=len(inserts), version='kv-journal-v2',
                    maximum_payload_bytes=max(row['payload_bytes'] for row in transport),
                    peak_queued_bytes=max(row['peak_queued_bytes'] for row in transport),
                    queue_budget_bytes=32 * 1024 * 1024,
                    total_sse_bytes=sum(row['payload_bytes'] for row in transport),
                    complete_prefix_tokens_transmitted=0, concurrent_requests=2)
        with (out / 'delta_validation_gate.json').open('x') as f:
            json.dump(gate, f, indent=2)
        s.status.update(passed=True)
        print(json.dumps(gate), flush=True)
    except BaseException as error:
        s.status.update(passed=False, failure=repr(error))
        raise
    finally:
        s.save()
        s.close()


if __name__ == '__main__':
    main()
