"""Independently audit v2 ownership, token identity and queue measurements."""
from array import array
import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/four_npu'))
from experiment import tagged


def main():
    out = Path(sys.argv[1]).resolve()
    gate = json.loads((out / 'delta_validation_gate.json').read_text())
    assert gate['passed'] and not gate['measured']
    session = Path(gate['session'])
    requests = [json.loads(line) for line in (session / 'requests.jsonl').open()]
    assert len(requests) == 9 and all(row.get('status') == 200 and 'error' not in row for row in requests)
    events = [row['event'] for row in tagged(session / 'engine_0.log', 'VALIDATION_GATEWAY_SSE')]
    assert [event['step_id'] for event in events] == list(range(1, len(events) + 1))
    generated = collections.defaultdict(list)
    for event in events:
        assert 'error' not in event
        for output in event['outputs']:
            generated[output['request_id']].extend(output['new_token_ids'])
    known = {row['request_id']: row for row in requests}
    prefixes = {}
    available = {}
    for rid, row in known.items():
        ids = row['input_tokens'] + generated[rid]
        digest = hashlib.sha256()
        values = []
        for start in range(0, len(ids) // 128 * 128, 128):
            block = array('I', ids[start:start + 128])
            if sys.byteorder != 'little':
                block.byteswap()
            digest.update(block.tobytes())
            values.append(digest.copy().hexdigest())
        prefixes[rid] = values
        available[rid] = len(row['input_tokens'])
        assert len(generated[rid]) == row['request']['max_tokens']
    physical = {}
    occupancy = {}
    backend_identity = {}
    sequence = inserts = 0
    for event in events:
        journal = event['kv_journal']
        assert journal['version'] == 'kv-journal-v2'
        pending_owners = []
        step_occupancy = dict(occupancy)
        for mutation in journal['mutations']:
            sequence += 1
            assert mutation['mutation_seq'] == sequence
            assert 'prefix_token_ids' not in mutation
            kind = mutation['type']
            rid = mutation.get('request_id')
            if kind == 'cache_reset':
                assert not occupancy
                physical.clear()
            elif kind == 'cache_insert':
                assert rid in known
                index = mutation['logical_index']
                assert (index + 1) * 128 <= available[rid]
                identity = (index, prefixes[rid][index])
                backend = mutation['cache_hash']
                assert backend_identity.setdefault(backend, identity) == identity
                bid = mutation['block_id']
                assert bid not in physical
                physical[bid] = backend
                pending_owners.append((rid, index, bid))
                inserts += 1
            elif kind == 'cache_remove':
                assert physical.pop(mutation['block_id']) == mutation['cache_hash']
            elif kind == 'request_blocks':
                assert rid in known
                occupancy[rid] = mutation['block_ids']
                step_occupancy[rid] = mutation['block_ids']
            elif kind == 'request_release':
                assert occupancy.pop(rid) is not None
            else:
                raise AssertionError(kind)
        for rid, index, bid in pending_owners:
            assert step_occupancy[rid][index] == bid
        assert sequence == journal['mutation_seq']
        for output in event['outputs']:
            available[output['request_id']] += len(output['new_token_ids'])
    assert not occupancy
    transport = tagged(session / 'engine_0.log', 'VALIDATION_TRANSPORT')
    assert len(transport) == len(events)
    assert all(row['max_queued_bytes'] == 32 * 1024 * 1024 for row in transport)
    assert max(row['peak_queued_bytes'] for row in transport) == gate['peak_queued_bytes']
    assert max(row['payload_bytes'] for row in transport) == gate['maximum_payload_bytes']
    assert sum(row['payload_bytes'] for row in transport) == gate['total_sse_bytes']
    assert inserts == gate['cache_inserts']
    after = (session / 'npu_after.txt').read_text()
    assert after.count('No running processes found') == 4
    result = dict(passed=True, requests=len(requests), events=len(events), cache_inserts=inserts,
                  mutation_sequence=sequence, request_ownership_verified=True,
                  backend_hash_to_token_prefix_identity_verified=True,
                  generated_tokens_already_known_at_insertion=True,
                  remaining_live_requests=len(occupancy), devices_idle_after=True,
                  peak_queued_bytes=gate['peak_queued_bytes'], queue_budget_bytes=gate['queue_budget_bytes'])
    with (out / 'independent_delta_audit.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
