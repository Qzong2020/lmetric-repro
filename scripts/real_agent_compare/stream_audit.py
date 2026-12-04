"""Bounded-memory equivalents of the existing per-step independent audits."""
import collections,hashlib,itertools,json,re

_INDEXES={}
_MARKERS=re.compile(rb'VALIDATION_[A-Z_]+ |AGENT_QUEUE |KV_STATE state=')
_ENGINE=re.compile(rb'"engine"\s*:\s*(\d+)')
_MAP_CACHE={}
_MAP_PATTERNS={field:re.compile(r'"'+field+r'"\s*:\s*(\{[^{}]*\})') for field in ('actual','physical')}

def decode_row(line,decoder,path,field=None):
    """Memoize identical immutable block maps; every row is still verified."""
    if field:
        match=_MAP_PATTERNS[field].search(line)
        if match:
            body=match.group(1);engine=re.search(r'"engine"\s*:\s*(\d+)',line[:256])
            key=(str(path),field,engine.group(1) if engine else None)
            cached=_MAP_CACHE.get(key)
            if cached is not None and cached[0]==body:value=cached[1]
            else:value=json.loads(body);_MAP_CACHE[key]=(body,value)
            a,b=match.span(1);row,_=decoder.raw_decode(line[:a]+'null'+line[b:])
            assert field in row and row[field] is None
            row[field]=value;return row
    return decoder.raw_decode(line)[0]

class LogIndex:
    """Index JSON byte offsets once, then skip unrelated large block snapshots."""
    def __init__(self,path):
        self.path=path;self.inode=None;self.cursor=0;self.offsets=collections.defaultdict(list);self.engines=collections.defaultdict(list)
    def update(self):
        stat=self.path.stat()
        if stat.st_ino!=self.inode or stat.st_size<self.cursor:
            self.inode=stat.st_ino;self.cursor=0;self.offsets.clear();self.engines.clear()
        with self.path.open('rb') as f:
            f.seek(self.cursor)
            while True:
                start=f.tell();line=f.readline()
                if not line or not line.endswith(b'\n'):break
                for match in _MARKERS.finditer(line):
                    marker=match.group();tag='KV_STATE' if marker==b'KV_STATE state=' else marker[:-1].decode()
                    offset=start+match.end();self.offsets[tag].append(offset)
                    if tag=='KV_STATE':
                        engine=_ENGINE.search(line[match.end():match.end()+256]);assert engine is not None
                        self.engines[int(engine.group(1))].append(offset)
                self.cursor=f.tell()
        return self
    def records(self,offsets,strip_ansi,field=None):
        decoder=json.JSONDecoder()
        with self.path.open('rb') as f:
            for offset in offsets:
                f.seek(offset);line=strip_ansi(f.readline().decode(errors='replace'))
                yield decode_row(line,decoder,self.path,field)

def index(path):
    key=str(path.resolve())
    if key not in _INDEXES:_INDEXES[key]=LogIndex(path)
    return _INDEXES[key].update()

def iter_tagged(path,tag,strip_ansi):
    indexed=index(path)
    yield from indexed.records(list(indexed.offsets[tag]),strip_ansi,field='actual' if tag=='VALIDATION_KV_POOL' else None)

def state_rows(path,strip_ansi,engine=None):
    indexed=index(path)
    offsets=indexed.offsets['KV_STATE'] if engine is None else indexed.engines[engine]
    yield from indexed.records(list(offsets),strip_ansi,field='physical')

def latest_states(path,strip_ansi):
    indexed=index(path)
    return list(indexed.records([offsets[-1] for offsets in indexed.engines.values() if offsets],strip_ansi,field='physical'))

def install(base):
    # Existing reconcile/queue readers now scan selected records, without first
    # duplicating the complete engine log in memory. Record semantics unchanged.
    def tagged(path,tag):return list(iter_tagged(path,tag,base.strip_ansi))
    base.tagged=tagged;base._dual.tagged=tagged

def completion_events(records, allow_terminal_error=False):
    """Separate a known final shutdown notification from execution steps."""
    terminated=False
    for event in records:
        if 'error' in event:
            assert allow_terminal_error and not terminated, ('unexpected terminal event',event)
            assert event=={'lmetric_protocol':'request-v1',
                'error':'Engine output failed; restart LMetric session'}, ('unknown terminal event',event)
            terminated=True
            continue
        assert not terminated, 'execution event after terminal notification'
        yield event


def verify(s,base,idxs=None,filename='verified_state.json',allow_terminal_error=()):
    result=[];idxs=s.idxs if idxs is None else idxs
    known={r['request_id']:r for r in s.responses if 'request_id' in r}
    for idx in idxs:
        path=s.out/f'engine_{idx}.log'
        def events():return completion_events(
            (x['event'] for x in iter_tagged(path,'VALIDATION_GATEWAY_SSE',base.strip_ansi)),idx in allow_terminal_error)
        applied=state_rows(s.out/'gateway.log',base.strip_ansi,engine=idx)
        pools=(p for p in iter_tagged(path,'VALIDATION_KV_POOL',base.strip_ansi) if not p['pending_mutations'])
        identity={r['internal_id']:str(r['external_id']) for r in iter_tagged(path,'VALIDATION_IDENTITY',base.strip_ansi)}
        physical={};occupancy={};sequence=0;backend_identity={};prefixes={};available={};generated=collections.defaultdict(list)
        for e in events():
            assert 'error' not in e,('invalid engine event',idx,e)
            for o in e.get('outputs',[]):generated[o['request_id']].extend(o['new_token_ids'])
        for rid,ids in generated.items():
            assert rid in known
            all_ids=known[rid]['input_tokens']+ids;digest=hashlib.sha256();parts=[]
            for j in range(0,len(all_ids)//128*128,128):
                digest.update(b''.join(int(t).to_bytes(4,'little') for t in all_ids[j:j+128]));parts.append(digest.copy().hexdigest())
            prefixes[rid]=parts;available[rid]=len(known[rid]['input_tokens'])
        evictions=inserts=0;count=0;last=None
        for step,(e,state) in enumerate(itertools.zip_longest(events(),applied),1):
            assert e is not None and state is not None,('event/state length mismatch',idx,step)
            assert e['step_id']==step==state['step_id'] and e['engine_epoch']==state['engine_epoch'] and state['valid']
            journal=e['kv_journal'];assert journal['version']=='kv-journal-v2'
            owners=[];step_occupancy=dict(occupancy)
            for m in journal['mutations']:
                sequence+=1;assert m['mutation_seq']==sequence and 'prefix_token_ids' not in m
                kind=m['type'];bid=str(m.get('block_id'));rid=m.get('request_id')
                if kind=='cache_reset':assert not occupancy;physical.clear()
                elif kind=='cache_insert':
                    j=m['logical_index'];assert rid in known and (j+1)*128<=available[rid]
                    ident=(j,prefixes[rid][j]);assert backend_identity.setdefault(m['cache_hash'],ident)==ident
                    assert bid not in physical;physical[bid]=m['cache_hash'];owners.append((str(rid),j,m['block_id']));inserts+=1
                elif kind=='cache_remove':assert physical.pop(bid)==m['cache_hash'];evictions+=1
                elif kind=='request_blocks':occupancy[str(rid)]=m['block_ids'];step_occupancy[str(rid)]=m['block_ids']
                elif kind=='request_release':assert occupancy.pop(str(rid)) is not None
                else:raise AssertionError(kind)
            for rid,j,bid in owners:assert step_occupancy[rid][j]==bid
            assert sequence==journal['mutation_seq']==state['mutation_seq']
            assert state['physical']==physical and state['requests']==occupancy
            target=(step,sequence)
            for p in pools:
                key=(p['completed_step'],p['mutation_seq'])
                if key==target:break
                assert key<=target,('missing independent pool snapshot',idx,target,key)
            else:raise AssertionError(('missing pool snapshot',idx,target))
            assert p['actual']==physical
            live={identity[rid]:groups[0] for rid,groups in p['occupancy'].items() if groups and groups[0]}
            assert live==occupancy
            for o in e.get('outputs',[]):available[o['request_id']]+=len(o['new_token_ids'])
            count=step;last=state
        if last:
            assert not occupancy and not last['requests']
            assert all(last[k]==0 for k in ['bs','waiting','prefill','all_tokens','active_entries','exception_entries'])
        result.append(dict(engine=idx,events=count,mutation_sequence=sequence,cache_inserts=inserts,cache_removes=evictions,
            epoch=last['engine_epoch'] if last else None,remaining_live_requests=len(occupancy),physical_blocks=len(physical),ledger=last,
            request_ownership_verified=True,backend_hash_token_prefix_verified=True,generated_tokens_known_at_insertion=True))
    assert len({r['epoch'] for r in result if r['epoch']})==len([r for r in result if r['epoch']])
    (s.out/filename).write_text(json.dumps(result,indent=2));return result
