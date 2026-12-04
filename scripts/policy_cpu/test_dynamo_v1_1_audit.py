import copy
import types
import unittest
from pathlib import Path
from dynamo_v1_1_audit import audit,COMMIT


class DynamoStateAuditTests(unittest.TestCase):
    def setUp(self):
        self.parameters=dict(upstream_version='1.1.0',upstream_commit=COMMIT,overlap_weight=1.)
        self.rows=[];self.events=[]
        def score(rid,length,seq,choice,values):
            cs=[dict(engine=i,routing_enabled=True,hit_blocks=h,tree_size=tree,
                     potential_prefill_tokens=p,potential_decode_blocks=b) for i,(h,tree,p,b) in enumerate(values)]
            self.events.append(dict(kind='score',request_id=rid,input_length=length,sequence=seq,
                block_size=128,weight=1.,chosen=choice,candidates=cs))
            self.rows.append(dict(request_id=rid,input_tokens=[7]*length,engine=choice,
                predicted_hits=cs[choice]['hit_blocks']*128,
                candidates=[dict(engine=i,hit_tokens=c['hit_blocks']*128,routing_enabled=True) for i,c in enumerate(cs)]))
        def event(kind,rid,**kw):self.events.append(dict(kind=kind,request_id=rid,**kw))
        score(1,256,[11,12],0,[(0,0,256,2),(0,1,256,2)])
        event('admit',1,engine=0,sequence=[11,12],prefill_tokens=256)
        score(2,256,[11,12],1,[(2,10,256,2),(0,0,256,2)])
        event('admit',2,engine=1,sequence=[11,12],prefill_tokens=256)
        event('prefill_complete',1)
        score(3,129,[11],0,[(1,10,1,2),(0,0,385,2)])
        event('admit',3,engine=0,sequence=[11],prefill_tokens=1)
        for rid in [3,1,2]:event('free',rid)
        for i,e in enumerate(self.events,1):e['event']=i
        self.s=types.SimpleNamespace(out=Path('/unused'),status=dict(config=dict(block_size=128)),responses=self.rows)
        self.base=types.SimpleNamespace(tagged=lambda *a:self.events)

    def test_shared_blocks_prefill_and_tree_tie(self):
        result=audit(self.s,self.rows,self.base,self.parameters)
        self.assertEqual(result['remaining_live_requests'],0)
        self.assertTrue(result['active_shared_blocks_reconstructed'])

    def test_reject_wrong_pending_prefill_or_duplicate_blocks(self):
        for field in ['potential_prefill_tokens','potential_decode_blocks']:
            original=copy.deepcopy(self.events)
            self.events[5]['candidates'][0][field]+=1
            with self.assertRaises(AssertionError):audit(self.s,self.rows,self.base,self.parameters)
            self.events=original

    def test_reject_wrong_tree_tie(self):
        self.events[2]['chosen']=0
        with self.assertRaises(AssertionError):audit(self.s,self.rows,self.base,self.parameters)

    def test_reject_hash_or_event_gaps(self):
        original=copy.deepcopy(self.events)
        self.events[2]['sequence'][0]=99
        with self.assertRaises(AssertionError):audit(self.s,self.rows,self.base,self.parameters)
        self.events=original;self.events[4]['event']+=1
        with self.assertRaises(AssertionError):audit(self.s,self.rows,self.base,self.parameters)

    def test_reject_wrong_upstream_identity(self):
        self.parameters['upstream_commit']='wrong'
        with self.assertRaises(ValueError):audit(self.s,self.rows,self.base,self.parameters)


class ExpiryAuditTests(unittest.TestCase):
    def setUp(self):
        self.parameters=dict(upstream_version='1.1.0',upstream_commit=COMMIT,overlap_weight=1.)
        self.events=[];self.rows=[]
        def score(rid,blocks,pending):
            self.events.append(dict(kind='score',request_id=rid,block_size=128,weight=1.,
                input_length=128,sequence=[rid+10],chosen=0,candidates=[
                    dict(engine=0,routing_enabled=True,hit_blocks=0,tree_size=0,
                         potential_decode_blocks=blocks,potential_prefill_tokens=pending),
                    dict(engine=1,routing_enabled=False,hit_blocks=0,tree_size=0,
                         potential_decode_blocks=1,potential_prefill_tokens=128)]))
            self.rows.append(dict(request_id=rid,input_tokens=[rid]*128,engine=0,predicted_hits=0,
                candidates=[dict(engine=i,hit_tokens=0,routing_enabled=(i==0)) for i in range(2)]))
        def event(kind,rid,**kw):self.events.append(dict(kind=kind,request_id=rid,**kw))
        score(1,1,128);event('admit',1,engine=0,sequence=[11],prefill_tokens=128)
        score(2,2,256)
        event('expire',1,engine=0,trigger_request_id=2,source='upstream_admission_warning')
        event('admit',2,engine=0,sequence=[12],prefill_tokens=128)
        event('prefill_complete',1,tracked=False)
        score(3,2,256);event('admit',3,engine=0,sequence=[13],prefill_tokens=128)
        for rid in (1,2,3):event('free',rid,tracked=(rid!=1))
        self.number()
        self.s=types.SimpleNamespace(out=Path('/unused'),status=dict(config=dict(block_size=128)),responses=self.rows)
        self.base=types.SimpleNamespace(tagged=lambda *a:self.events)

    def number(self):
        for i,e in enumerate(self.events,1):e.update(event=i,schema_version=2)

    def test_expiry_late_prefill_and_release(self):
        result=audit(self.s,self.rows,self.base,self.parameters)
        self.assertEqual(result['expired_request_ids'],[1])
        self.assertEqual(result['completed_requests_verified'],3)
        self.assertEqual(result['remaining_live_requests'],0)
        self.assertEqual(result['remaining_tracked_requests'],0)

    def test_expiry_does_not_count_as_client_completion(self):
        self.events=[e for e in self.events if not (e['kind']=='free' and e['request_id']==1)]
        self.number()
        with self.assertRaisesRegex(AssertionError,'request lifecycle did not drain'):
            audit(self.s,self.rows,self.base,self.parameters)

    def test_reject_missing_duplicate_unknown_wrong_worker_and_trigger_expiry(self):
        original=copy.deepcopy(self.events)
        mutations=[lambda: self.events.pop(3),
            lambda: self.events.insert(4,dict(self.events[3])),
            lambda: self.events[3].update(request_id=99),
            lambda: self.events[3].update(engine=1),
            lambda: self.events[3].update(trigger_request_id=1),
            lambda: self.events[5].update(tracked=True),
            lambda: self.events[-3].update(tracked=True),
            lambda: self.events[6]['candidates'][0].update(potential_decode_blocks=3)]
        for mutation in mutations:
            self.events=copy.deepcopy(original);mutation();self.number()
            with self.assertRaises(AssertionError):audit(self.s,self.rows,self.base,self.parameters)

    def raw(self,legacy=False,warnings=True):
        number=0;parts=[]
        for record in self.events:
            e=dict(record)
            if e['kind']=='expire':
                if warnings:parts.append('\x1b[33m WARN Expiring stale request: 1\x1b[0m')
                if legacy:continue
            if legacy:
                e.pop('schema_version',None);e.pop('tracked',None)
            number+=1;e['event']=number
            parts.append(' INFO DYNAMO_STATE '+__import__('json').dumps(e))
        return '\n'.join(parts)+'\n'

    def test_legacy_warnings_and_new_explicit_events_same_line_order(self):
        from dynamo_v1_1_audit import log_records
        for legacy in (True,False):
            # All markers share a single line, as can occur with merged stdout.
            data=self.raw(legacy).replace('\n','')+'\n'
            self.base.tagged=lambda *a:list(log_records([data]))
            result=audit(self.s,self.rows,self.base,self.parameters)
            self.assertEqual(result['expiry_events_verified'],1)
        # New explicit events remain authoritative when original WARN is filtered.
        self.base.tagged=lambda *a:list(log_records(self.raw(warnings=False).splitlines(True)))
        self.assertEqual(audit(self.s,self.rows,self.base,self.parameters)['expiry_events_verified'],1)

    def test_reject_warning_event_mismatch_and_missing_explicit_expiry(self):
        from dynamo_v1_1_audit import log_records
        with self.assertRaises(AssertionError):
            list(log_records(self.raw().replace('Expiring stale request: 1','Expiring stale request: 99').splitlines(True)))
        self.events.pop(3);self.number()
        raw=self.raw()
        raw=raw.replace(' INFO DYNAMO_STATE {"kind": "admit", "request_id": 2',
            ' WARN Expiring stale request: 1\n INFO DYNAMO_STATE {"kind": "admit", "request_id": 2')
        with self.assertRaises(AssertionError):list(log_records(raw.splitlines(True)))

    def test_compressed_frames_split_warn_marker_and_json(self):
        import json,struct,sys,tempfile
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'real_agent_compare'))
        import seekable_logs,zstd_codec
        for legacy in (True,False):
            with tempfile.TemporaryDirectory() as tmp:
                path=seekable_logs.LogPath(Path(tmp)/'gateway.log')
                raw=self.raw(legacy).encode();offset=0
                with Path(str(path)+'.zst').open('wb') as f,Path(str(path)+'.zst.idx').open('wb') as idx:
                    for begin in range(0,len(raw),17):
                        block=raw[begin:begin+17];compressed=zstd_codec.compress(block)
                        f.write(compressed);idx.write(struct.pack('<QQQQ',begin,offset,len(block),len(compressed)))
                        offset+=len(compressed)
                def lines(p):
                    with p.open() as stream:yield from stream
                self.s.out=seekable_logs.LogPath(tmp)
                # Production base has tagged but no log_lines method. Audit must
                # open LogPath directly rather than drop legacy WARN records.
                self.base=types.SimpleNamespace(tagged=lambda *a: (_ for _ in ()).throw(AssertionError('must read raw log')))
                self.assertEqual(audit(self.s,self.rows,self.base,self.parameters)['expiry_events_verified'],1)


if __name__=='__main__':unittest.main()
