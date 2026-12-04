"""Independent replay of Dynamo v1.1.0 default aggregated routing state.

Uses raw prefix SHA256 identity instead of upstream's XXH3 sequence hash.
The bijection proves observed sequence deduplication matches input prefixes.
Output-block tracking, prefill decay and replica sync are disabled explicitly.
"""
import collections
import hashlib
import json
import math
import re
import struct

COMMIT='0dd5374474c497f3dacc4fabdbac5c6f275e5acb'
AUDITOR_REVISION='expiry-lifecycle-v2'
ANSI=re.compile(r'\x1b\[[0-9;]*m')
MARKERS=re.compile(r'DYNAMO_STATE |Expiring stale request: (\d+)')


def log_records(lines):
    """Read both event types in byte-stream order, including joined log lines.

    New adapters number explicit expiry records. Historical adapters emitted only
    the upstream WARN; insert a separate unnumbered lifecycle observation at its
    actual position, never infer expiry from wall-clock age. The line iterator
    must reconstruct lines across compressed frames (LogPath does this).
    """
    decoder=json.JSONDecoder();schema=None;warnings=[]
    for line in lines:
        if 'DYNAMO_STATE ' not in line and 'Expiring stale request:' not in line:continue
        line=ANSI.sub('',line)
        for match in MARKERS.finditer(line):
            if match.group(1) is not None:
                rid=int(match.group(1))
                if schema==2:warnings.append(rid)
                else:yield dict(kind='expire',request_id=rid,legacy_warning=True)
                continue
            e,_=decoder.raw_decode(line,match.end())
            version=e.get('schema_version',1)
            if schema is None:schema=version
            assert version==schema and version in (1,2),('mixed/unknown Dynamo event schema',version,schema)
            if schema==2:
                if e['kind']=='expire':
                    # WARN output can be disabled; explicit numbered records are
                    # authoritative. When present, warnings must match exactly.
                    if e['request_id'] in warnings:
                        assert warnings.pop(0)==e['request_id'],('Dynamo expiry warning/order mismatch',e)
                else:assert not warnings,('Dynamo expiry warning missing explicit event',warnings,e)
            yield e
    assert not warnings,('unmatched Dynamo expiry warnings',warnings)


def session_records(s, base):
    if hasattr(base,'log_lines'):
        return log_records(base.log_lines(s.out/'gateway.log'))
    path=s.out/'gateway.log'
    if path.exists():
        def read():
            with path.open(errors='replace') as stream:yield from log_records(stream)
        return read()
    # Unit/in-memory consumers may supply explicit structured records directly.
    return base.tagged(s.out/'gateway.log','DYNAMO_STATE')


def audit(s, rows, base, parameters):
    if parameters['upstream_version']!='1.1.0' or parameters['upstream_commit']!=COMMIT:
        raise ValueError('Dynamo upstream identity mismatch')
    weight=parameters['overlap_weight'];block_size=int(s.status['config']['block_size'])
    if not math.isfinite(weight) or weight<0:raise ValueError('invalid Dynamo weight')
    records=session_records(s,base)
    wanted={r['request_id']:r for r in rows};scored={};admitted={};released=set();live={};tracked={};expired={}
    prefix_to_hash={};hash_to_prefix={};last=0
    known={r['request_id']:r for r in getattr(s,'responses',rows) if 'request_id' in r}
    known.update(wanted)
    for e in records:
        if not e.get('legacy_warning'):
            last+=1
            assert e['event']==last,('Dynamo event gap',last,e)
        rid=e['request_id'];kind=e['kind']
        if kind=='score':
            assert rid not in scored,('duplicate score',rid)
            assert e['block_size']==block_size and e['weight']==weight
            seq=e['sequence'];length=e['input_length'];assert len(seq)==length//block_size
            if rid in known:
                raw=known[rid];tokens=raw.get('input_tokens')
                if tokens is None:tokens=raw.get('request',{}).get('input_ids')
                if tokens is None:raise ValueError(('missing raw input tokens',rid,list(raw)))
                assert len(tokens)==length
                sha=hashlib.sha256()
                for j,h in enumerate(seq):
                    sha.update(struct.pack('<'+'I'*block_size,*tokens[j*block_size:(j+1)*block_size]))
                    prefix=sha.digest()
                    assert prefix_to_hash.setdefault(prefix,h)==h,('same raw prefix, unequal Dynamo hash',rid,j)
                    assert hash_to_prefix.setdefault(h,prefix)==prefix,('distinct raw prefixes, equal Dynamo hash',rid,j)
            cs=e['candidates'];assert len({c['engine'] for c in cs})==len(cs)
            scores={}
            for c in cs:
                worker=c['engine'];unique=set();pending=0
                for a in tracked.values():
                    if a['engine']==worker:unique.update(a['sequence']);pending+=a['prefill_tokens']
                expected_blocks=len(unique)+sum(h not in unique for h in seq)
                expected_prefill=pending+length-c['hit_blocks']*block_size
                assert c['potential_decode_blocks']==expected_blocks,('Dynamo shared-block state',rid,worker,c,expected_blocks)
                assert c['potential_prefill_tokens']==expected_prefill,('Dynamo pending prefill state',rid,worker,c,expected_prefill)
                if c['routing_enabled']:
                    scores[worker]=(weight*(expected_prefill/block_size)+expected_blocks,c['tree_size'])
                if rid in wanted:
                    old=next(x for x in wanted[rid]['candidates'] if int(x['engine'])==worker)
                    assert c['hit_blocks']*block_size==int(old['hit_tokens'])
                    assert c['routing_enabled']==(old['routing_enabled'] in [True,'true'])
            assert scores and e['chosen'] in scores
            assert scores[e['chosen']]==min(scores.values()),('Dynamo v1.1.0 selection mismatch',rid,scores,e['chosen'])
            if rid in wanted:assert int(wanted[rid]['engine'])==e['chosen']
            scored[rid]=e
        elif kind=='admit':
            assert rid in scored and rid not in admitted
            score=scored[rid];chosen=next(c for c in score['candidates'] if c['engine']==e['engine'])
            assert e['engine']==score['chosen'] and e['sequence']==score['sequence']
            # Cache-epoch changes may change hits between score and admission;
            # the recorded DECISION/predicted_hits is checked by request reconcile.
            if rid in wanted:
                assert e['prefill_tokens']==score['input_length']-int(wanted[rid]['predicted_hits'])
            assert 0<=e['prefill_tokens']<=score['input_length']
            live[rid]=dict(e);tracked[rid]=live[rid];admitted[rid]=e
        elif kind=='expire':
            assert rid in live and rid in tracked and rid not in expired,('Dynamo duplicate/unknown expiry',rid)
            if not e.get('legacy_warning'):
                trigger=e['trigger_request_id']
                assert trigger in scored and trigger not in admitted,('Dynamo expiry outside admission',rid,trigger)
                assert e['engine']==tracked[rid]['engine']==scored[trigger]['chosen'],('Dynamo expiry worker mismatch',e)
                assert e['source']=='upstream_admission_warning'
            del tracked[rid];expired[rid]=e
        elif kind=='prefill_complete':
            assert rid in live,('Dynamo prefill completion without admission',rid)
            if 'tracked' in e:assert e['tracked']==(rid in tracked),('Dynamo prefill tracker flag',rid,e)
            assert rid in tracked or rid in expired,('Dynamo missing tracker lifecycle',rid)
            if rid in tracked:tracked[rid]['prefill_tokens']=0
        elif kind=='free':
            assert rid in live and rid not in released,('Dynamo duplicate/unknown release',rid)
            if 'tracked' in e:assert e['tracked']==(rid in tracked),('Dynamo free tracker flag',rid,e)
            assert rid in tracked or rid in expired,('Dynamo missing tracker lifecycle',rid)
            tracked.pop(rid,None);del live[rid];released.add(rid)
        else:raise ValueError(('unknown Dynamo state event',kind))
    assert not live, ('Dynamo request lifecycle did not drain', list(live))
    assert not tracked, ('Dynamo score tracker did not drain', list(tracked))
    assert set(wanted).issubset(scored) and set(wanted).issubset(admitted) and set(wanted).issubset(released)
    return dict(auditor_revision=AUDITOR_REVISION,expiry_events_verified=len(expired),expired_request_ids=list(expired),
        remaining_tracked_requests=len(tracked),request_and_score_lifecycles_separate=True,upstream_version='1.1.0',upstream_commit=COMMIT,events=last,score_events_verified=len(scored),admissions_verified=len(admitted),
        releases_verified=len(released),score_decisions_verified=True,
        active_shared_blocks_reconstructed=True,pending_prefill_reconstructed=True,
        raw_prefix_hash_bijection_verified=True,prefixes=len(prefix_to_hash),
        tree_size_tiebreak_verified=True,tracked_output_blocks=False,
        completed_requests_verified=len(wanted),remaining_live_requests=len(live))
