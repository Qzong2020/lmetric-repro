"""Independently replay hotspot arrival/decision logs using Python integer math.

Checks recorded state/score inputs and decisions, not backend cache truth or
unrecorded arrivals. Accepts plain tracing output and tracing JSON output.
"""
import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path


def class_key(value):
    if value is None:
        return None
    return value['block_size'], value['prefix_blocks'], value['hash']


def records(lines):
    for line in lines:
        for tag in ['LMETRIC_ARRIVAL', 'LMETRIC_HOTSPOT']:
            if tag not in line:
                continue
            if line.lstrip().startswith('{'):
                record = json.loads(line)
                fields = record.get('fields', record)
                if fields.get('message') != tag:
                    continue
                row = fields['state']
                row = json.loads(row) if isinstance(row, str) else row
            else:
                offset = line.index(tag)
                row = json.JSONDecoder().raw_decode(line[line.index('state=', offset) + 6:])[0]
            yield tag, row


def audit(events):
    queue, counts, active_ids, states = deque(), Counter(), set(), {}
    admitted = set()
    window = capacity = None
    incomplete_until, last_time = 0, 0
    arrivals = decisions = diversions = alarms = 0

    def pop():
        at, rid, key = queue.popleft()
        active_ids.remove(rid)
        if key is not None:
            counts[key] -= 1
            if not counts[key]:
                del counts[key]
                states.pop(key, None)
        return at

    for tag, row in events:
        assert row['schema_version'] == 1
        now, rid = row['now_ns'], row['request_id']
        assert now >= last_time, ('nonmonotonic clock', rid)
        last_time = now
        if tag == 'LMETRIC_ARRIVAL':
            if window is None:
                window = row['window_seconds'] * 10**9
                capacity = row['max_window_requests']
            assert row['window_seconds'] * 10**9 == window
            assert row['max_window_requests'] == capacity
        assert window is not None, 'missing initial arrival evidence'
        while queue and now - queue[0][0] >= window:
            pop()
        key = class_key(row['class'])
        if tag == 'LMETRIC_ARRIVAL':
            assert rid not in active_ids, ('duplicate arrival', rid)
            queue.append((now, rid, key))
            active_ids.add(rid)
            if key is not None:
                counts[key] += 1
            if len(queue) > capacity:
                incomplete_until = max(incomplete_until, pop() + window)
                states.clear()
            arrivals += 1
        else:
            assert rid not in admitted, ('duplicate admission', rid)
            admitted.add(rid)
            candidates = row['candidates']
            assert len({c['engine'] for c in candidates}) == len(candidates)
            assert candidates, ('no candidate for successful admission', rid)
            scores = {}
            for c in candidates:
                assert c['queued_tokens'] >= 0 and c['bs'] >= 0 and c['hit_blocks'] >= 0
                score = (c['queued_tokens'] + max(0, row['input_tokens'] - c['hit_blocks'] * c['block_size'])) * (c['bs'] + 1)
                assert score == int(c['score']), ('score mismatch', rid, c['engine'])
                scores[c['engine']] = score
            hot = [c['engine'] for c in candidates if key is not None and c['hit_blocks'] >= key[1]]
            cold = [c['engine'] for c in candidates if c['engine'] not in hot]
            assert row['hot'] == hot
            expected = {'class_requests': counts[key] if key is not None else 0,
                        'alarm': False, 'streak_before': 0, 'streak_observed': 0,
                        'threshold': 2 * len(hot), 'diverted': False,
                        'chosen': min(scores, key=lambda i: (scores[i], i)), 'reason': 'unclassified'}
            next_state = None
            if key is not None:
                hit_ratio = max(c['hit_blocks'] for c in candidates) * key[0] / max(1, row['input_tokens'])
                if now < incomplete_until:
                    reason = 'window_truncated'
                elif rid not in active_ids:
                    reason = 'arrival_not_in_window'
                elif not hot:
                    reason = 'no_cached_class_prefix'
                elif not cold:
                    reason = 'all_routable_replicas_cache_prefix'
                elif row['input_tokens'] == 0 or hit_ratio < row['min_hit_ratio']:
                    reason = 'below_hit_gate'
                else:
                    reason = 'within_cache_coverage'
                expected['reason'] = reason
                if reason == 'within_cache_coverage':
                    # Independent form: A_c*(N-M) > (A-A_c)*M.
                    m, n, a, ac = len(hot), len(candidates), len(queue), counts[key]
                    expected['alarm'] = ac * (n - m) > (a - ac) * m
                    if expected['alarm']:
                        signature = tuple((c['engine'], c['engine'] in hot, c['generation']) for c in candidates)
                        old = states.get(key)
                        streak = 0
                        expected['reason'] = 'alarm_armed'
                        if old is not None and old[0] == signature:
                            expected['streak_before'] = old[1]
                            if min(scores[i] for i in hot) <= min(scores[i] for i in cold):
                                streak = old[1] + 1
                                expected['streak_observed'] = streak
                                expected['diverted'] = streak >= 2 * m
                                expected['reason'] = 'confirmed_diversion' if expected['diverted'] else 'confirming'
                                if expected['diverted']:
                                    expected['chosen'] = min(cold, key=lambda i: (scores[i], i))
                                    streak = 0
                            else:
                                expected['reason'] = 'score_already_balances'
                        next_state = signature, streak
                if next_state is None:
                    states.pop(key, None)
                else:
                    states[key] = next_state
            for name, value in expected.items():
                assert row[name] == value, (rid, name, row[name], value)
            decisions += 1
            diversions += row['diverted']
            alarms += row['alarm']
        assert row['window_requests'] == len(queue), ('arrival count mismatch', rid)
        assert row['window_complete'] == (now >= incomplete_until), ('window completeness mismatch', rid)
    assert decisions > 0, 'no admitted hotspot decisions found'
    return {'passed': True, 'arrivals': arrivals, 'decisions': decisions,
            'alarms': alarms, 'diversions': diversions,
            'scope': 'independent state-machine and recorded score-input replay; no backend-cache truth claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.log.open() as stream:
        report = audit(records(stream))
    with args.log.open('rb') as stream:
        report['log_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    report['log'] = str(args.log.resolve())
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
