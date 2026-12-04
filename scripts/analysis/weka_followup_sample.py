"""Additional bounded Weka evidence; preserves original sampled acceptance."""
import argparse
import datetime
import importlib.util
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/real_agent_compare'))
import zstd_codec
spec = importlib.util.spec_from_file_location('existing_sample_helpers', ROOT/'scripts/weka_four_npu/sampled_audit.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
ENTRY = struct.Struct('<QQQQ')
ANSI = re.compile(rb'\x1b\[[0-9;]*m')
TAGS = re.compile(rb'VALIDATION_GATEWAY_SSE |VALIDATION_KV_POOL |KV_STATE state=')
SHUTDOWN = {'lmetric_protocol': 'request-v1', 'error': 'Engine output failed; restart LMetric session'}


def write(path, value):
    a.write(path, value)


def reverse_records(directory, stem, deadline, receipt, cap=1024*1024*1024):
    """Reconstruct complete lines backwards across indexed frames, bounded bytes."""
    archive, entries = a.frame_index(directory, stem, deadline)
    receipt.update(archive=str(archive), total_frames=len(entries), frames_read=0, raw_bytes_read=0)
    carry = b''
    decoder = json.JSONDecoder()
    with archive.open('rb') as stream:
        for index in range(len(entries)-1, -1, -1):
            a.tick(deadline)
            begin, offset, size, compressed = entries[index]
            if receipt['raw_bytes_read']+size > cap:
                receipt['bounded_window_exhausted'] = True
                return
            stream.seek(offset)
            raw = zstd_codec.decompress(stream.read(compressed), size)
            receipt['frames_read'] += 1
            receipt['raw_bytes_read'] += size
            joined = raw+carry
            cut = joined.find(b'\n') if index else -1
            if cut < 0 and index:
                carry = joined
                continue
            complete = joined[cut+1:]
            carry = joined[:cut+1]
            # Every yielded marker belongs to a complete reconstructed line.
            for match in reversed(list(TAGS.finditer(complete))):
                a.tick(deadline)
                tag = match.group().decode().strip()
                end = complete.find(b'\n', match.end())
                if end < 0:
                    receipt['incomplete_final_line'] = True
                    continue
                body = complete[match.end():end]
                # Let callers reject irrelevant large JSON before decoding.
                yield tag, body, dict(frame_index=index, raw_offset=begin+cut+1+match.start())


def decode(body):
    return json.JSONDecoder().raw_decode(ANSI.sub(b'', body).decode())[0]


def pool_empty(pool):
    a.local_pool(pool)
    assert pool['pending_mutations'] == 0
    assert not any(group for groups in pool['occupancy'].values() for group in groups)
    assert pool['free_blocks'] == pool['num_blocks']-1


def terminal(directory, deadline):
    pools, events, states, receipts = {}, {}, {}, []
    errors, shutdown = [], []
    for engine in range(4):
        receipt = dict(stem=f'engine_{engine}.log')
        receipts.append(receipt)
        for tag, body, origin in reverse_records(directory, receipt['stem'], deadline, receipt, cap=64*1024*1024):
            if tag == 'VALIDATION_KV_POOL' and engine not in pools:
                pool = decode(body)
                if pool['pending_mutations'] == 0:
                    pools[engine] = dict(value=pool, evidence=origin)
                    try: pool_empty(pool)
                    except (AssertionError, KeyError, TypeError, ValueError) as error:
                        errors.append(dict(engine=engine, check='terminal_pool', error=repr(error)))
            if tag == 'VALIDATION_GATEWAY_SSE' and engine not in events:
                event = decode(body)['event']
                if 'error' in event:
                    if event == SHUTDOWN: shutdown.append(engine)
                    else: errors.append(dict(engine=engine, check='unexpected_sse_error', event=event))
                else: events[engine] = dict(value=event, evidence=origin)
            if engine in pools and engine in events: break
    receipt = dict(stem='gateway.log')
    receipts.append(receipt)
    for tag, body, origin in reverse_records(directory, 'gateway.log', deadline, receipt):
        if tag != 'KV_STATE state=': continue
        match = re.search(rb'"engine"\s*:\s*(\d+)', body[:384])
        if not match: raise ValueError('Router engine identifier absent from expected header')
        engine = int(match[1])
        if engine not in states:
            states[engine] = dict(value=decode(body), evidence=origin)
        if len(states) == 4: break
    verified, pool_matches, sse_matches = [], [], []
    for engine in range(4):
        if engine not in states: continue
        state = states[engine]['value']
        try:
            assert state['valid'] and not state['requests']
            assert all(state[k] == 0 for k in ['bs','waiting','prefill','all_tokens','active_entries','exception_entries'])
            verified.append(engine)
            if engine in pools:
                pool = pools[engine]['value']
                assert (state['step_id'],state['mutation_seq']) == (pool['completed_step'],pool['mutation_seq'])
                assert state['physical'] == pool['actual']
                pool_matches.append(engine)
            if engine in events:
                event = events[engine]['value']
                if (event['step_id'],event['engine_epoch'],event.get('kv_journal',{}).get('mutation_seq')) == (
                    state['step_id'],state['engine_epoch'],state['mutation_seq']): sse_matches.append(engine)
        except (AssertionError, KeyError, TypeError, ValueError) as error:
            errors.append(dict(engine=engine, check='terminal_cross_source', error=repr(error)))
    return dict(scope='bounded latest sealed records; no historical ledger replay', errors=errors,
        router_empty_engines=verified, independent_pool_match_engines=pool_matches,
        sse_identity_match_engines=sse_matches, known_shutdown_notifications=shutdown,
        status='FAILED' if errors else ('VERIFIED' if len(pool_matches)==4 else 'NOT_VERIFIED'),
        full_sse_terminal_status='VERIFIED' if len(sse_matches)==4 else 'NOT_VERIFIED',
        receipts=receipts,
        pools={str(i):dict(evidence=v['evidence'],completed_step=v['value']['completed_step'],
            mutation_seq=v['value']['mutation_seq'],physical_blocks=len(v['value']['actual']),
            free_blocks=v['value']['free_blocks']) for i,v in pools.items()},
        states={str(i):dict(evidence=v['evidence'],engine_epoch=v['value']['engine_epoch'],
            step_id=v['value']['step_id'],mutation_seq=v['value']['mutation_seq']) for i,v in states.items()})


def dynamo_windows(directory, deadline):
    """Validate local observed windows, never bridge gaps in event numbering."""
    _, entries = a.frame_index(directory, 'gateway.log', deadline)
    frames = sorted({0,len(entries)//4,len(entries)//2,3*len(entries)//4,len(entries)-1})
    records, receipt = a.read_frame_records(directory, 'gateway.log', frames, deadline,
        max_per_tag=128, tags={'DYNAMO_STATE','UPSTREAM_EXPIRY'})
    records = [r for r in records if r['tag']=='DYNAMO_STATE']
    errors, counts, expiration, late, gaps = [], {}, [], [], []
    prior = None
    local = {}
    for record in records:
        e = record['value']; kind=e['kind']; rid=e['request_id']
        counts[kind]=counts.get(kind,0)+1
        if prior is None or e['event'] != prior+1:
            if prior is not None: gaps.append([prior,e['event']])
            local={}
        prior=e['event']
        try:
            assert e.get('schema_version')==2
            assert kind in {'score','admit','expire','prefill_complete','free'}
            if kind=='score':
                block=e['block_size'];weight=e['weight'];costs={}
                assert block>0 and math_isfinite(weight) and weight>=0
                for c in e['candidates']:
                    assert c['potential_prefill_tokens']>=0 and c['potential_decode_blocks']>=0
                    if c['routing_enabled']:
                        costs[c['engine']]=(weight*c['potential_prefill_tokens']/block+c['potential_decode_blocks'],c['tree_size'])
                assert costs[e['chosen']]==min(costs.values())
            elif kind=='admit': local[rid]=dict(engine=e['engine'],tracked=True)
            elif kind=='expire':
                assert e['source']=='upstream_admission_warning'
                expiration.append(dict(request_id=rid,trigger_request_id=e['trigger_request_id'],event=e['event']))
                if rid in local:
                    assert local[rid]['tracked'] and local[rid]['engine']==e['engine']
                    local[rid]['tracked']=False
            elif kind in ('prefill_complete','free'):
                if e.get('tracked') is False: late.append(dict(request_id=rid,kind=kind,event=e['event']))
                if rid in local:
                    assert e['tracked']==local[rid]['tracked']
                    if kind=='free':del local[rid]
        except (AssertionError, KeyError, TypeError, ValueError) as error:
            errors.append(dict(event=e.get('event'),kind=kind,error=repr(error)))
    return dict(status='FAILED' if errors else ('VERIFIED' if records else 'NOT_VERIFIED'),
        scope='sampled observed local formulas and contiguous event fragments only',
        full_lifecycle_status='NOT_VERIFIED', counts=counts, errors=errors,
        expiry_samples=expiration,late_callback_samples=late,event_gaps=gaps,receipt=receipt)


def math_isfinite(value):
    import math
    return math.isfinite(value)


def group(directory, out, seconds):
    started=time.monotonic();deadline=started+seconds
    result=dict(directory=str(directory),acceptance_level='additional_sample',full_independent_audit_passed=False)
    try:
        run=json.loads((directory/'run.json').read_text());result['policy']=run['policy']
        result['terminal']=terminal(directory,deadline)
        if run['policy']=='dynamo-q':result['dynamo']=dynamo_windows(directory,deadline)
        result['global_cache_hit_rate_status']='NOT_VERIFIED'
        result['global_ledger_reconstruction_status']='NOT_VERIFIED'
        result['observation_overhead_ranking_effect_status']='NOT_VERIFIED'
        result['failed']=bool(result['terminal']['errors']) or bool(result.get('dynamo',{}).get('errors'))
    except a.AuditTimeout:
        result.update(timed_out=True,failed=False,status='NOT_VERIFIED')
    except Exception as error:
        result.update(failed=True,status='FAILED',error=repr(error),traceback=traceback.format_exc())
    result['elapsed_seconds']=time.monotonic()-started
    write(out,result)
    return result


def main(root,out,budget):
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();deadline=started+budget-.5
    protocol=dict(total_budget_seconds=budget,source=str(root),user_scope='再抽样10min',
        source_results_immutable=True,no_new_inference=True,full_audit=False)
    write(out/'protocol.json',protocol)
    results=[];directories=sorted(root.glob('weka_policy_*'))
    for index,directory in enumerate(directories):
        remaining=deadline-time.monotonic();allocation=max(.01,remaining/(len(directories)-index))
        path=out/(directory.name+'.json')
        write(out/'status.json',dict(state='RUNNING',current=directory.name,completed=len(results),total=8,
            elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,remaining)))
        try:
            child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--group',str(directory),
                '--out',str(path),'--budget-seconds',str(max(.01,allocation-.25))],
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=max(.01,min(allocation,remaining)))
            if child.returncode!=0:raise RuntimeError(child.stdout.decode(errors='replace')[-2000:])
            results.append(json.loads(path.read_text()))
        except subprocess.TimeoutExpired:
            result=dict(directory=str(directory),timed_out=True,status='NOT_VERIFIED',failed=False)
            write(path,result);results.append(result)
        except Exception as error:
            result=dict(directory=str(directory),status='FAILED',failed=True,error=repr(error))
            write(path,result);results.append(result)
        print(json.dumps(dict(group=directory.name,elapsed_seconds=time.monotonic()-started,
            terminal=results[-1].get('terminal',{}).get('status'),failed=results[-1].get('failed'))),flush=True)
    summary=dict(state='ADDITIONAL_SAMPLE_COMPLETE',groups=results,elapsed_seconds=time.monotonic()-started,
        budget_seconds=budget,full_independent_audit_passed=False,any_failures=any(r.get('failed') for r in results),
        terminal_pool_verified_groups=sum(r.get('terminal',{}).get('status')=='VERIFIED' for r in results),
        terminal_sse_verified_groups=sum(r.get('terminal',{}).get('full_sse_terminal_status')=='VERIFIED' for r in results))
    write(out/'summary.json',summary)
    write(out/'status.json',{k:v for k,v in summary.items() if k!='groups'})
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--group',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--budget-seconds',type=float,default=600)
    args=parser.parse_args()
    if args.group:group(args.group.resolve(),args.out.resolve(),args.budget_seconds)
    else:main(args.root.resolve(),args.out.resolve(),args.budget_seconds)
