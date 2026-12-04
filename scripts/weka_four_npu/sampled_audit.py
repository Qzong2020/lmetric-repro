"""Bounded sampled Weka audit. Never performs or claims a full replay audit.

The 952 formal and 8 warmup client records are checked exhaustively. Heavy log
checks read fixed, reproducible zstd frame windows only; unobserved properties
are NOT_VERIFIED. audit_groups runs each cell in a separately killable process.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/real_agent_compare'))
import zstd_codec

ENTRY=struct.Struct('<QQQQ')
SEED=20261109
TAGS=(b'VALIDATION_KV_POOL ',b'VALIDATION_GATEWAY_SSE ',b'VALIDATION_STEP ',
      b'VALIDATION_IDENTITY ',b'KV_STATE state=',b'DYNAMO_STATE ')
MARKER=re.compile(b'|'.join(re.escape(t) for t in TAGS)+rb'|Expiring stale request: (\d+)')
ANSI=re.compile(rb'\x1b\[[0-9;]*m')


class AuditTimeout(TimeoutError):pass


def tick(deadline):
    if deadline is not None and time.monotonic()>=deadline:raise AuditTimeout('sampled audit deadline reached')


def write(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)


def check(status,scope,checked_count=0,required=False,**detail):
    return dict(status=status,scope=scope,checked_count=checked_count,required=required,**detail)


def percentiles(values):
    values=sorted(values)
    if not values:return dict(count=0,min=None,max=None,mean=None,p50=None,p90=None,p95=None,p99=None)
    def q(p):
        position=(len(values)-1)*p;lo=math.floor(position);hi=math.ceil(position)
        return values[lo]+(values[hi]-values[lo])*(position-lo)
    return dict(count=len(values),min=values[0],max=values[-1],mean=sum(values)/len(values),
                p50=q(.5),p90=q(.9),p95=q(.95),p99=q(.99))


def jsonl(path,deadline):
    path=Path(path)
    if not path.exists() and Path(str(path)+'.gz').exists():path=Path(str(path)+'.gz')
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as stream:
        for line in stream:
            tick(deadline)
            if line.strip():yield json.loads(line)


def fixture_metadata(value,deadline=None):
    """Accept a metadata bundle, fixture list, or path to fixture JSONL/JSON."""
    tick(deadline)
    if isinstance(value,(str,Path)):
        path=Path(value)
        if path.suffix=='.json':value=json.loads(path.read_text())
        else:value=list(jsonl(path,deadline))
    bundle=dict(value) if isinstance(value,dict) and 'fixtures' in value else dict(fixtures=value)
    bundle.setdefault('expected_requests',952);bundle.setdefault('expected_warmup',8)
    bundle.setdefault('expected_workflows',8)
    keys=('source_index','output_length','parents','workflow_index','namespace','agent_id','input_length')
    bundle['fixtures']=[{k:f[k] for k in keys if k in f} for f in bundle['fixtures']]
    return bundle


def frame_index(directory,stem,deadline=None):
    tick(deadline);archive=Path(directory)/(stem+'.zst');index=Path(str(archive)+'.idx')
    raw=index.read_bytes()
    if len(raw)%ENTRY.size or len(raw)>16*1024*1024:raise ValueError('invalid or oversized zstd side index')
    entries=list(ENTRY.iter_unpack(raw));previous=(0,0,0,0)
    for i,e in enumerate(entries):
        if e[0]!=(previous[0]+previous[2]) or e[1]!=(previous[1]+previous[3]):raise ValueError('noncontiguous zstd index')
        if not 0<e[2]<=32*1024*1024 or e[3]<=0:raise ValueError('invalid zstd frame dimensions')
        previous=e
    if entries and entries[-1][1]+entries[-1][3]!=archive.stat().st_size:raise ValueError('archive/index extent mismatch; capture must be sealed')
    return archive,entries


def choose_frames(count,seed,extra_fractions=()):
    if not count:return []
    rng=random.Random(seed)
    indices={0,count//2,count-1,rng.randrange(count)}
    indices.update(min(count-1,max(0,int(x*(count-1)))) for x in extra_fractions)
    return sorted(indices)


def read_frame_records(directory,stem,indices,deadline=None,max_per_tag=6,tags=None):
    """Read selected frames plus their immediate successor for complete records.

    Returns (records, evidence). Adjacent windows merge. Leading partial lines
    are excluded, and trailing partial lines are excluded unless archive EOF.
    This never builds an index by scanning raw logs. Suitable for tail callers.
    """
    archive,entries=frame_index(directory,stem,deadline)
    selected=sorted({i for i in indices if 0<=i<len(entries)})
    expanded=sorted(set(selected)|{i+1 for i in selected if i+1<len(entries)})
    windows=[]
    for i in expanded:
        if windows and i==windows[-1][-1]+1:windows[-1].append(i)
        else:windows.append([i])
    records=[];frames=[];decoder=json.JSONDecoder();allowed=set(tags) if tags else None
    with archive.open('rb') as stream:
        for window in windows:
            tick(deadline);blocks=[]
            for i in window:
                tick(deadline);start,offset,size,compressed=entries[i]
                stream.seek(offset);payload=stream.read(compressed)
                if len(payload)!=compressed:raise ValueError('truncated selected frame')
                blocks.append(zstd_codec.decompress(payload,size))
                frames.append(dict(index=i,raw_bytes=size,compressed_bytes=compressed,
                                   compressed_sha256=hashlib.sha256(payload).hexdigest()))
            data=b''.join(blocks);origin=entries[window[0]][0]
            if window[0]>0:
                cut=data.find(b'\n')
                if cut<0:continue
                origin+=cut+1;data=data[cut+1:]
            if window[-1]!=len(entries)-1:
                cut=data.rfind(b'\n')
                if cut<0:continue
                data=data[:cut+1]
            # Choose a bounded set of records across each complete window.
            matches=collections.defaultdict(list)
            for match in MARKER.finditer(data):
                tag='UPSTREAM_EXPIRY' if match.group(1) else match.group().decode().strip()
                if allowed is None or tag in allowed:matches[tag].append(match)
            for tag,found in matches.items():
                cap=max_per_tag*16 if tag in ('VALIDATION_GATEWAY_SSE','VALIDATION_IDENTITY','DYNAMO_STATE','UPSTREAM_EXPIRY') else max_per_tag
                count=min(cap,len(found))
                slots=sorted({round(i*(len(found)-1)/max(1,count-1)) for i in range(count)})
                for slot in slots:
                    tick(deadline);match=found[slot]
                    if tag=='UPSTREAM_EXPIRY':value=dict(request_id=int(match.group(1)))
                    else:
                        # raw_decode handles immediately concatenated log lines.
                        newline=data.find(b'\n',match.end())
                        text=ANSI.sub(b'',data[match.end():newline if newline>=0 else len(data)]).decode('utf-8')
                        value,_=decoder.raw_decode(text)
                    records.append(dict(tag=tag,value=value,raw_offset=origin+match.start(),stem=stem))
    records.sort(key=lambda r:r['raw_offset'])
    return records,dict(archive=str(archive),total_frames=len(entries),selected_frames=selected,
        actual_frames_read=len(frames),raw_bytes_read=sum(f['raw_bytes'] for f in frames),frames=frames,
        records_checked=len(records),sampling_is_not_a_full_log_scan=True)


def read_log_tail(directory,stem,frames=3,deadline=None,tags=None,max_per_tag=8):
    _,entries=frame_index(directory,stem,deadline)
    return read_frame_records(directory,stem,range(max(0,len(entries)-frames),len(entries)),
                              deadline,max_per_tag,tags)


def select_requests(rows,seed=SEED):
    """Fixed-seed extremes and random requests; no outcome-based dropping."""
    if not rows:return []
    selected={};ordered=sorted(rows,key=lambda r:r['request_id'])
    def pick(items,reason):
        for row in items:selected.setdefault(row['request_id'],set()).add(reason)
    pick(sorted(rows,key=lambda r:(r['output_tokens'],r['request_id']))[:2],'short_output')
    pick(sorted(rows,key=lambda r:(-r['output_tokens'],r['request_id']))[:2],'long_output')
    pick(sorted(rows,key=lambda r:(-r['latency_ms'],r['request_id']))[:2],'highest_latency')
    pick(random.Random(seed).sample(ordered,min(3,len(rows))),'fixed_seed_random')
    pick([r for r in ordered if r['latency_ms']>300000][:4],'request_age_over_300s')
    pick([r for r in rows if r['request_id'] in (69,70,71,414,517,528)],'historical_expiry_priority')
    return [dict(request_id=rid,reasons=sorted(reasons)) for rid,reasons in sorted(selected.items())]


def client_checks(directory,label,bundle,deadline):
    expected={f['source_index']:f for f in bundle['fixtures']};checks={};errors=collections.defaultdict(list)
    formal={};warmup=[];ids=set();count=0
    for row in jsonl(Path(directory)/'requests.jsonl',deadline):
        count+=1;rid=row.get('request_id');source=row.get('source_index');is_formal=str(row.get('label','')).startswith(label+'_')
        if rid is None or rid in ids:errors['client_counts'].append(['duplicate_or_missing_id',rid])
        ids.add(rid)
        if row.get('status')!=200 or row.get('error'):errors['client_status'].append([source,row.get('status'),row.get('error')])
        target=expected.get(source) if is_formal else None
        if is_formal and (source in formal or target is None):errors['client_counts'].append(['duplicate_or_unexpected_source',source])
        if not is_formal and not str(row.get('label','')).startswith('warmup_'):errors['client_counts'].append(['unexpected_label',row.get('label')])
        budget=target['output_length'] if target else row.get('request',{}).get('max_tokens')
        chunks=row.get('chunks',[]);times=[];finish=[]
        for i,c in enumerate(chunks):
            choices=c.get('chunk',{}).get('choices',[])
            if len(choices)!=1:errors['client_output'].append([source,'invalid_choices']);continue
            choice=choices[0];delta=choice.get('delta',{})
            if choice.get('finish_reason') is not None:finish.append(i)
            if delta.get('role') is None and delta.get('content') is not None and choice.get('finish_reason') is None:
                times.append(c.get('received_ns'))
        if budget is None or len(times)!=budget or row.get('request',{}).get('max_tokens')!=budget or finish!=[len(chunks)-1]:
            errors['client_output'].append([source,'output_budget_or_finish_mismatch',len(times),budget])
        sent=row.get('sent_ns');end=row.get('end_ns')
        valid_times=isinstance(sent,int) and isinstance(end,int) and bool(times) and all(isinstance(t,int) for t in times)
        valid_times=valid_times and sent<=times[0]<=times[-1]<=end and all(a<=b for a,b in zip(times,times[1:]))
        if not valid_times:errors['client_timing'].append([source,'invalid_or_nonmonotonic_client_times'])
        compact=dict(source_index=source,request_id=rid,sent_ns=sent,end_ns=end,
            planned_ns=row.get('planned_ns'),output_tokens=len(times),input_tokens=len(row.get('input_tokens',[])),
            ttft_ms=(times[0]-sent)/1e6 if valid_times else None,
            tpot_ms=(times[-1]-times[0])/(len(times)-1)/1e6 if valid_times and len(times)>1 else None,
            latency_ms=(end-sent)/1e6 if valid_times else None)
        if is_formal:formal[source]=compact
        else:warmup.append(compact)
    valid_counts=(len(expected)==len(bundle['fixtures'])==bundle['expected_requests'] and
        set(formal)==set(expected) and len(warmup)==bundle['expected_warmup'] and
        count==bundle['expected_requests']+bundle['expected_warmup'])
    if not valid_counts:errors['client_counts'].append(['coverage',count,len(formal),len(warmup),len(expected)])
    for name in ('client_counts','client_status','client_output','client_timing'):
        checks[name]=check('FAILED' if errors[name] else 'VERIFIED','all client formal and warmup records',count,True,
                           errors=errors[name][:12])
    deps={};path=Path(directory)/(label+'_dependency_outcomes.jsonl')
    for row in jsonl(path,deadline):
        source=row['source_index']
        if source in deps:errors['dependencies'].append(['duplicate_dependency_metadata',source])
        deps[source]=row
    if set(deps)!=set(expected):errors['dependencies'].append(['missing_or_extra_dependency_metadata'])
    for source,fixture in expected.items():
        tick(deadline);row=formal.get(source);meta=deps.get(source)
        if not row or not meta:continue
        if meta.get('parents')!=fixture.get('parents',[]):errors['dependencies'].append([source,'parents_differ'])
        if fixture.get('agent_id') is not None and meta.get('agent_id')!=fixture['agent_id']:errors['dependencies'].append([source,'agent_id_differ'])
        if any(meta.get(k)!=row[k] for k in ('request_id','sent_ns','end_ns','planned_ns')):errors['dependencies'].append([source,'client_metadata_differ'])
        ready=meta.get('ready_ns')
        if not isinstance(ready,int) or not isinstance(row['sent_ns'],int) or ready>row['sent_ns']:
            errors['dependencies'].append([source,'invalid_ready_time']);continue
        for parent in fixture.get('parents',[]):
            if parent not in formal or formal[parent]['end_ns']>ready:errors['dependencies'].append([source,'parent_not_completed',parent])
        row['workflow_index']=fixture.get('workflow_index',fixture.get('namespace'));row['ready_ns']=ready
    # Independently reject a cyclic or dangling fixture DAG.
    remaining=set(expected);done=set()
    while remaining:
        tick(deadline);ready={i for i in remaining if set(expected[i].get('parents',[]))<=done}
        if not ready:errors['dependencies'].append(['fixture_dependency_cycle_or_dangling_parent']);break
        remaining-=ready;done|=ready
    checks['dependencies']=check('FAILED' if errors['dependencies'] else 'VERIFIED','all formal parent metadata and completion order',len(expected),True,errors=errors['dependencies'][:12])
    return list(formal.values()),warmup,checks


def local_pool(pool):
    n=pool['num_blocks'];free=pool['free_blocks'];actual=pool['actual'];occupied=set()
    assert isinstance(n,int) and n>0 and isinstance(free,int) and 0<=free<=n
    for bid,value in actual.items():
        assert 0<=int(bid)<n and isinstance(value,str) and len(value)==64
        int(value,16)
    for groups in pool['occupancy'].values():
        assert isinstance(groups,list)
        for group in groups:
            for bid in group:assert isinstance(bid,int) and 0<=bid<n;occupied.add(bid)
    # Pinned vLLM reserves null block 0 outside the allocator free queue.
    occupied.discard(0)
    assert len(occupied)+free+1==n,('allocator conservation',len(occupied),free,n)
    assert isinstance(pool['mutation_seq'],int) and pool['mutation_seq']>=0


def heavy_checks(directory,rows,deadline,seed):
    checks={};evidence=[];samples=select_requests([r for r in rows if r['latency_ms'] is not None],seed)
    row_by_id={r['request_id']:r for r in rows};selected_ids={r['request_id'] for r in samples}
    engine_records={};gateway=[];sampling_errors=[]
    fractions=[]
    if rows:
        start=min(r['sent_ns'] for r in rows if isinstance(r['sent_ns'],int));end=max(r['end_ns'] for r in rows if isinstance(r['end_ns'],int))
        # Byte fraction is a bounded search heuristic, not a request-time index.
        fractions=[(row_by_id[i]['sent_ns']-start)/max(1,end-start) for i in sorted(selected_ids)[:4]]
    for engine in range(4):
        stem=f'engine_{engine}.log'
        try:
            _,entries=frame_index(directory,stem,deadline)
            rec,info=read_frame_records(directory,stem,choose_frames(len(entries),seed+engine),deadline)
            engine_records[engine]=rec;evidence.append(info)
        except FileNotFoundError:engine_records[engine]=[]
        except (ValueError,AssertionError,UnicodeDecodeError,json.JSONDecodeError) as err:
            sampling_errors.append([stem,str(err)]);engine_records[engine]=[]
    try:
        _,entries=frame_index(directory,'gateway.log',deadline)
        gateway,info=read_frame_records(directory,'gateway.log',choose_frames(len(entries),seed+10,fractions),deadline)
        evidence.append(info)
    except FileNotFoundError:pass
    except (ValueError,AssertionError,UnicodeDecodeError,json.JSONDecodeError) as err:sampling_errors.append(['gateway.log',str(err)])
    checks['sample_integrity']=check('FAILED' if sampling_errors else ('VERIFIED' if any(e['actual_frames_read'] for e in evidence) else 'NOT_VERIFIED'),
        'only selected indexed zstd frames; CRC/decompression and selected JSON',sum(e['actual_frames_read'] for e in evidence),errors=sampling_errors)
    pools=[];events={};steps=[];pool_errors=[];counts={};sampled_hits=[];sampled_prefill=[];sse_errors=[];sse_count=0
    for engine,records in engine_records.items():
        counts[engine]=len(records)
        for record in records:
            value=record['value'];tag=record['tag']
            if tag=='VALIDATION_GATEWAY_SSE':
                event=value['event']
                if 'error' in event:
                    if event!={'lmetric_protocol':'request-v1','error':'Engine output failed; restart LMetric session'}:
                        sse_errors.append([engine,'unexpected_error',event])
                    continue
                sse_count+=1
                if not isinstance(event.get('step_id'),int) or not event.get('engine_epoch'):
                    sse_errors.append([engine,'missing_step_identity'])
                if 'step_id' in event:events[(engine,event.get('engine_epoch'),event['step_id'],event.get('kv_journal',{}).get('mutation_seq'))]=event
                for output in event.get('outputs',[]):
                    if output.get('request_id') in selected_ids:sampled_hits.append(dict(request_id=output['request_id'],hit_tokens=output.get('hit_token_cnt')))
                if 'prefill_tokens' in event:sampled_prefill.append(event['prefill_tokens'])
            elif tag=='VALIDATION_KV_POOL':
                try:local_pool(value);pools.append((engine,value))
                except (AssertionError,KeyError,TypeError,ValueError) as err:pool_errors.append([engine,str(err)])
            elif tag=='VALIDATION_STEP':steps.append(value)
    checks['sampled_sse_records']=check('FAILED' if sse_errors else ('VERIFIED' if sse_count else 'NOT_VERIFIED'),
        'sampled SSE identities and known terminal-error shape only',sse_count,errors=sse_errors)
    checks['sampled_pool_invariants']=check('FAILED' if pool_errors else ('VERIFIED' if pools else 'NOT_VERIFIED'),
        'sampled independent allocator snapshots: bounds and free/live/reserved block conservation',len(pools),errors=pool_errors,per_engine_record_counts=counts)
    states={}
    for record in gateway:
        if record['tag']=='KV_STATE state=':
            state=record['value'];key=(state['engine'],state.get('engine_epoch'),state['step_id'],state.get('mutation_seq'))
            states[key]=state
    terminal_path=Path(directory)/'online_terminal_state.json';terminal=[];terminal_errors=[]
    if terminal_path.exists():
        value=json.loads(terminal_path.read_text())
        for engine in range(4):
            state=value.get('states',{}).get(str(engine));event=value.get('events',{}).get(str(engine))
            if not state or not event:continue
            try:
                assert state['valid'] and 'error' not in event
                assert state['engine']==engine and state['engine_epoch']==event['engine_epoch'] and state['step_id']==event['step_id']
                assert not state['requests'] and all(state[k]==0 for k in ('bs','waiting','prefill','all_tokens','active_entries','exception_entries'))
                terminal.append(engine)
                states[(engine,state['engine_epoch'],state['step_id'],state.get('mutation_seq'))]=state
            except (AssertionError,KeyError,TypeError) as err:terminal_errors.append([engine,str(err)])
    checks['terminal_snapshot']=check('FAILED' if terminal_errors else ('VERIFIED' if len(terminal)==4 else 'NOT_VERIFIED'),
        'saved matching terminal SSE/Router snapshots; not historical ledger reconstruction',len(terminal),errors=terminal_errors)
    matched=[];match_errors=[]
    for engine,pool in pools:
        if pool['pending_mutations']:continue
        for key,event in events.items():
            if key[0]==engine and key[2:]==(pool['completed_step'],pool['mutation_seq']) and key in states:
                try:assert states[key]['valid'] and states[key]['physical']==pool['actual'];matched.append(dict(engine=engine,epoch=key[1],step_id=key[2],mutation_seq=key[3]))
                except AssertionError:match_errors.append([engine,key[2],'physical_pool_mismatch'])
    checks['sampled_physical_match']=check('FAILED' if match_errors else ('VERIFIED' if matched else 'NOT_VERIFIED'),
        'exact engine/epoch/step/mutation matched independent pool and Router map only',len(matched),matches=matched,errors=match_errors)
    formula=[];formula_errors=[];expiries=[];late=[]
    for record in gateway:
        tag=record['tag'];e=record['value']
        if tag=='UPSTREAM_EXPIRY':expiries.append(dict(source='sampled_upstream_warning',**e))
        if tag!='DYNAMO_STATE':continue
        if e.get('kind')=='expire':expiries.append(e)
        if e.get('kind') in ('free','prefill_complete') and e.get('tracked') is False:late.append(e)
        if e.get('kind')!='score':continue
        try:
            block=e['block_size'];weight=e['weight'];assert block>0 and math.isfinite(weight) and weight>=0
            cs=e['candidates'];assert len({c['engine'] for c in cs})==len(cs)
            costs={}
            for c in cs:
                assert c['potential_prefill_tokens']>=0 and c['potential_decode_blocks']>=0 and c['tree_size']>=0
                if c['routing_enabled']:costs[c['engine']]=(weight*c['potential_prefill_tokens']/block+c['potential_decode_blocks'],c['tree_size'])
            assert costs[e['chosen']]==min(costs.values())
            formula.append(e['request_id'])
        except (AssertionError,KeyError,TypeError,ValueError) as err:formula_errors.append([e.get('request_id'),str(err)])
    checks['sampled_dynamo_formula']=check('FAILED' if formula_errors else ('VERIFIED' if formula else 'NOT_VERIFIED'),
        'recorded local formula and chosen tie-break only; active sequences not independently reconstructed',len(formula),request_ids=formula,errors=formula_errors)
    checks['dynamo_expiry_lifecycle']=check('NOT_VERIFIED','gaps between sampled frames prevent complete expiry/late-callback lifecycle verification',
        len(expiries)+len(late),sampled_expiry_records=expiries,sampled_late_callbacks=late)
    checks['global_ledger_reconstruction']=check('NOT_VERIFIED','full journal/SSE/state sequence replay explicitly omitted')
    checks['global_hits_and_prefill']=check('NOT_VERIFIED','full per-request independent hit and prefill evidence omitted')
    checks['native_queue_coverage']=check('NOT_VERIFIED','sampled native queue observations do not establish onset or whole-run maxima',len(steps))
    matched_ids=sorted({x['request_id'] for x in sampled_hits})
    checks['selected_request_evidence']=check('VERIFIED' if matched_ids else 'NOT_VERIFIED',
        'selected request IDs actually found in sampled SSE output; no full completion claim',len(matched_ids),request_ids=matched_ids)
    return checks,dict(seed=seed,requests=samples,request_search='fixed frame byte-fraction heuristic, not exact time index',
        frame_evidence=evidence,sampled_hit_observations=sampled_hits,sampled_prefill_event_tokens=sampled_prefill,
        sampled_native_waiting_max=max((s.get('waiting',0) or 0 for s in steps),default=None))


def skeleton(directory,label,rate,formal):
    return dict(schema_version=1,acceptance_level='sampled',full_independent_audit_passed=False,
        passed=False,directory=str(directory),label=label,nominal_rps=rate,formal=formal,
        hit_rate=None,actual_hit_tokens=None,actual_prefill_work=None,ledger_verified=None,
        scope='all client records plus bounded indexed-frame samples; unsampled properties remain NOT_VERIFIED',checks={})


def save(directory,result):
    write(Path(directory)/'sampled_audit.json',result);write(Path(directory)/'sampled_summary.json',result)
    return result


def audit_group(directory,label,rate,fixtures_metadata,deadline,seed=SEED,formal=True):
    started=time.monotonic();result=skeleton(directory,label,rate,formal)
    try:
        bundle=fixture_metadata(fixtures_metadata,deadline)
        run=Path(directory)/'run.json'
        if run.exists():result['policy']=json.loads(run.read_text()).get('policy')
        rows,warmup,checks=client_checks(directory,label,bundle,deadline);result['checks'].update(checks)
        valid=[r for r in rows if r['latency_ms'] is not None]
        result.update(requests=len(rows),warmup_requests=len(warmup),failures=0 if checks['client_status']['status']=='VERIFIED' else None,
            metric_requests_covered=len(valid),dependencies_verified=checks['dependencies']['status']=='VERIFIED')
        result['metrics']={field:percentiles([r[field] for r in valid if r[field] is not None]) for field in ('ttft_ms','tpot_ms','latency_ms')}
        workflows=collections.defaultdict(list)
        for row in valid:workflows[row.get('workflow_index')].append(row)
        workflow_values=[(max(r['end_ns'] for r in rs)-min(r['sent_ns'] for r in rs))/1e6 for index,rs in workflows.items() if index is not None]
        result['metrics']['workflow_ms']=percentiles(workflow_values)
        result['checks']['workflow_coverage']=check('VERIFIED' if len(workflow_values)==bundle['expected_workflows'] else 'FAILED',
            'all fixture workflow instances',len(workflow_values),True,expected=bundle['expected_workflows'])
        span=(max(r['end_ns'] for r in valid)-min(r['sent_ns'] for r in valid))/1e9 if valid else 0
        result.update(duration_seconds=span,output_tokens=sum(r['output_tokens'] for r in valid),
            output_tps=sum(r['output_tokens'] for r in valid)/span if span>0 else None,
            request_rps=len(valid)/span if span>0 else None,workflow_tps=len(workflow_values)/span if span>0 else None)
        sampled,details=heavy_checks(directory,rows,deadline,seed);result['checks'].update(sampled);result['sampling']=details
        result['passed']=all(c['status']=='VERIFIED' for c in result['checks'].values() if c['required']) and not any(c['status']=='FAILED' for c in result['checks'].values())
    except AuditTimeout as err:
        result['timed_out']=True;result['checks']['budget']=check('NOT_VERIFIED',str(err),required=True)
    except Exception as err:
        result['checks']['audit_error']=check('FAILED','audit input or selected evidence error',required=True,error=repr(err))
    result['elapsed_seconds']=time.monotonic()-started
    return save(directory,result)


def timeout_summary(group,reason):
    result=skeleton(group['directory'],group['label'],group['rate'],group.get('formal',True))
    result.update(timed_out=True,checks=dict(budget=check('NOT_VERIFIED',reason,required=True)))
    return save(group['directory'],result)


def audit_groups(groups,fixtures_metadata,total_budget_seconds=600,seed=SEED,output=None):
    """Hard wall-clock budget shared by every group, including worker startup."""
    started=time.monotonic();deadline=started+max(0,total_budget_seconds)-.2;results=[]
    with tempfile.TemporaryDirectory(prefix='weka_sampled_audit_') as tmp:
        try:bundle=fixture_metadata(fixtures_metadata,deadline)
        except AuditTimeout:bundle=None
        if bundle is not None:
            metadata=Path(tmp)/'fixtures.json';write(metadata,bundle)
        for i,group in enumerate(groups):
            remaining=deadline-time.monotonic()
            if bundle is None or remaining<=.05:
                results.append(timeout_summary(group,'shared audit budget exhausted before this group'));continue
            allocation=remaining/(len(groups)-i)
            token=uuid.uuid4().hex
            spec=dict(group=group,fixtures=str(metadata),deadline=min(deadline,time.monotonic()+allocation),seed=seed,worker_token=token)
            path=Path(tmp)/f'group_{i}.json';write(path,spec)
            try:
                with (Path(group['directory'])/'sampled_worker.log').open('w') as log:
                    worker=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker-spec',str(path)],
                        stdout=log,stderr=subprocess.STDOUT,timeout=min(allocation,max(.01,deadline-time.monotonic())))
                if worker.returncode not in (0,2):
                    results.append(timeout_summary(group,f'audit worker exited {worker.returncode}; no acceptance'))
                else:
                    saved=json.loads((Path(group['directory'])/'sampled_summary.json').read_text())
                    if saved.get('worker_token')!=token:raise ValueError('stale/missing worker token')
                    results.append(saved)
            except subprocess.TimeoutExpired:
                results.append(timeout_summary(group,'hard subprocess timeout within shared audit budget'))
            except (OSError,ValueError) as err:
                results.append(timeout_summary(group,'worker result NOT_VERIFIED: '+str(err)))
    result=dict(acceptance_level='sampled',full_independent_audit_passed=False,passed=bool(groups) and all(r['passed'] for r in results),
        budget_seconds=total_budget_seconds,elapsed_seconds=time.monotonic()-started,groups=results)
    if output:write(output,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups-json',type=Path);parser.add_argument('--fixtures',type=Path)
    parser.add_argument('--budget-seconds',type=float,default=600);parser.add_argument('--out',type=Path)
    parser.add_argument('--seed',type=int,default=SEED);parser.add_argument('--worker-spec',type=Path)
    args=parser.parse_args()
    if args.worker_spec:
        value=json.loads(args.worker_spec.read_text());g=value['group']
        result=audit_group(g['directory'],g['label'],g['rate'],value['fixtures'],value['deadline'],value['seed'],g.get('formal',True))
        result['worker_token']=value['worker_token'];save(g['directory'],result)
    else:
        if not args.groups_json or not args.fixtures:parser.error('--groups-json and --fixtures required')
        result=audit_groups(json.loads(args.groups_json.read_text()),args.fixtures,args.budget_seconds,args.seed,args.out)
    print(json.dumps(result,allow_nan=False));return 0 if result['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
