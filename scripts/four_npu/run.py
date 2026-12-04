"""Fail closed: single request -> small real trace -> load pilot -> matrix."""
import argparse
import json
from pathlib import Path
import random
import sys

from experiment import CONFIG, ROOT, FourSession, replay


def gate(out, name):
    value = json.loads((out / name).read_text())
    assert value['passed'], name
    return value


def session(out, name, policy, count, action):
    s = FourSession(out / name, policy, count)
    try:
        s.start()
        result = action(s)
        s.status.update(passed=True, requests=len(s.responses))
        s.save()
        return result
    except BaseException as e:
        s.status.update(passed=False, failure=repr(e))
        s.save()
        raise
    finally:
        s.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('stage', choices=['single', 'small', 'pilot', 'matrix'])
    parser.add_argument('--name', default=None, help='unique attempt name; never overwrite')
    args = parser.parse_args()
    out = args.out.resolve()
    frozen = out / 'experiment_config.json'
    if frozen.exists():
        assert json.loads(frozen.read_text()) == CONFIG, 'configuration changed; use a new result root'
    else:
        frozen.write_text(json.dumps(CONFIG, indent=2))
    gate(out, 'preflight.json')
    assert gate(out, 'model_integrity.json')['model'] == str(ROOT / CONFIG['model'])
    assert gate(out, 'trace_validation.json')['actual_model'] == CONFIG['model']
    if args.stage in ['pilot', 'matrix']:
        assert gate(out, 'rust_tokenizer_gate.json')['requests'] == CONFIG['measured_requests']
    fixtures = [json.loads(l) for l in (out / 'trace_b_64.jsonl').open()]
    assert len(fixtures) == CONFIG['measured_requests']
    name = args.name or args.stage
    if args.stage == 'single':
        def single(s):
            f = fixtures[4]
            a = s.request(f, 'cold_original_trace_request')
            s.drain(); s.verify(); s.reconcile([a])
            b = s.request(f, 'repeated_prefix_validation_only')
            s.drain(); s.verify(); s.reconcile([b])
            assert a['actual_hits'] == 0
            assert b['actual_hits'] == (len(f['input_tokens']) - 1) // 128 * 128
            return dict(passed=True, session=name, model=CONFIG['model'], scope='two validation requests; repeat is not measured trace',
                        actual_hits=[a['actual_hits'], b['actual_hits']],
                        prefill_work=[a['prefill_work'], b['prefill_work']])
        result = session(out, name, 'lmetric-q', 1, single)
    elif args.stage == 'small':
        gate(out, 'single_gate.json')
        def small(s):
            result = replay(s, fixtures[:16], .08, 'small_real_trace')
            assert len(result['distribution']) == 4, 'must verify all four engines'
            return dict(passed=True, session=name, summary=result)
        result = session(out, name, 'lmetric-q', 4, small)
    elif args.stage == 'pilot':
        gate(out, 'small_gate.json')
        def pilot(s):
            warmup = replay(s, fixtures[:CONFIG['warmup_requests']], .5, 'pilot_warmup')
            groups = []
            for load, factor in CONFIG['loads'].items():
                groups.append(replay(s, fixtures, factor, 'pilot_' + load))
            # The same load factors apply to every policy and repeat. No
            # automatic relabeling as saturation; preserve measured evidence.
            return dict(passed=True, session=name, loads=CONFIG['loads'], warmup=warmup, summaries=groups,
                        interpretation='ordered offered rates; saturation must be assessed from occupancy and queueing')
        result = session(out, name, 'round-robin-q', 4, pilot)
    else:
        gate(out, 'pilot_gate.json')
        assert json.loads((out / 'pilot_gate.json').read_text())['loads'] == CONFIG['loads']
        rng = random.Random(CONFIG['ordering_seed'])
        plan = []
        for repeat in range(CONFIG['repeats']):
            policies = CONFIG['policies'].copy()
            rng.shuffle(policies)
            plan.append(dict(repeat=repeat, policies=policies))
        (out / 'matrix_order.json').write_text(json.dumps(plan, indent=2))
        sessions = []
        for block in plan:
            for policy in block['policies']:
                attempt = f'{name}_r{block["repeat"]}_{policy}'
                def measure(s):
                    warmup = replay(s, fixtures[:CONFIG['warmup_requests']], .5, 'warmup')
                    summaries = []
                    for load, factor in CONFIG['loads'].items():
                        summaries.append(replay(s, fixtures, factor,
                                                f'{load}_r{block["repeat"]}'))
                    return dict(session=attempt, policy=policy, repeat=block['repeat'],
                                warmup=warmup, summaries=summaries)
                sessions.append(session(out, attempt, policy, 4, measure))
        result = dict(passed=True, sessions=sessions, repeats=CONFIG['repeats'],
                      measured_requests=sum(g['requests'] for s in sessions for g in s['summaries']))
    target = out / (args.stage + '_gate.json')
    with target.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
