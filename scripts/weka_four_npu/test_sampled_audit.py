import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import time
import types
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('bounded_weka_sampled_audit',Path(__file__).with_name('sampled_audit.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def archive(directory,stem,blocks):
    offset=raw_offset=0
    with (directory/(stem+'.zst')).open('wb') as stream,(directory/(stem+'.zst.idx')).open('wb') as index:
        for block in blocks:
            payload=a.zstd_codec.compress(block);stream.write(payload)
            index.write(a.ENTRY.pack(raw_offset,offset,len(block),len(payload)))
            offset+=len(payload);raw_offset+=len(block)


class SampledAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.out=Path(self.tmp.name)
        self.bundle=dict(expected_requests=2,expected_warmup=1,expected_workflows=1,fixtures=[
            dict(source_index=0,parents=[],output_length=2,input_length=128,namespace='workflow0'),
            dict(source_index=1,parents=[0],output_length=2,input_length=128,namespace='workflow0')])
        def row(index,rid,label,sent):
            chunks=[dict(received_ns=sent+1,chunk=dict(choices=[dict(delta=dict(role='assistant',content=''),finish_reason=None)]))]
            chunks.extend(dict(received_ns=sent+i+2,chunk=dict(choices=[dict(delta=dict(content='x'),finish_reason=None)])) for i in range(2))
            chunks.append(dict(received_ns=sent+4,chunk=dict(choices=[dict(delta={},finish_reason='length')])))
            return dict(source_index=index,request_id=rid,label=label,status=200,input_tokens=[7]*128,
                request=dict(max_tokens=2),sent_ns=sent,end_ns=sent+5,planned_ns=None,chunks=chunks)
        self.rows=[row(1700000,9,'warmup_0',1),row(0,0,'load_100_0',10),row(1,1,'load_100_1',20)]
        self.metadata=[dict(source_index=i,request_id=i,parents=f['parents'],ready_ns=10*i+9,
            sent_ns=10*i+10,end_ns=10*i+15,planned_ns=None) for i,f in enumerate(self.bundle['fixtures'])]
        (self.out/'run.json').write_text(json.dumps(dict(policy='join-shortest-weight-q')))
        self.save_clients()
        for engine in range(4):
            pool=dict(num_blocks=8,free_blocks=6,actual={'1':'a'*64},occupancy={'internal':[[1]]},
                mutation_seq=1,pending_mutations=0,completed_step=1)
            event=dict(engine_epoch='epoch',step_id=1,kv_journal=dict(mutation_seq=1),outputs=[dict(request_id=0,hit_token_cnt=0)],prefill_tokens=128)
            text='VALIDATION_KV_POOL '+json.dumps(pool)+'\nVALIDATION_GATEWAY_SSE '+json.dumps(dict(event=event))+'\n'
            archive(self.out,f'engine_{engine}.log',[text.encode()])
        states=[dict(engine=e,engine_epoch='epoch',step_id=1,mutation_seq=1,valid=True,physical={'1':'a'*64}) for e in range(4)]
        archive(self.out,'gateway.log',[''.join('KV_STATE state='+json.dumps(s)+'\n' for s in states).encode()])

    def save_clients(self):
        (self.out/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        (self.out/'load_100_dependency_outcomes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.metadata))

    def run_audit(self,seconds=10):
        return a.audit_group(self.out,'load_100',4.,self.bundle,time.monotonic()+seconds)

    def test_full_client_metrics_plus_local_samples_never_claim_full_replay(self):
        result=self.run_audit()
        self.assertTrue(result['passed'],result['checks']);self.assertEqual(result['policy'],'join-shortest-weight-q')
        self.assertEqual(result['acceptance_level'],'sampled');self.assertFalse(result['full_independent_audit_passed'])
        self.assertIsNone(result['hit_rate']);self.assertIsNone(result['actual_prefill_work']);self.assertIsNone(result['ledger_verified'])
        self.assertEqual(result['metrics']['ttft_ms']['count'],2);self.assertEqual(result['metrics']['workflow_ms']['count'],1)
        self.assertEqual(result['checks']['sampled_physical_match']['checked_count'],4)
        self.assertEqual(result['checks']['global_ledger_reconstruction']['status'],'NOT_VERIFIED')

    def test_missing_duplicate_requests_and_short_output_fail(self):
        original=copy.deepcopy(self.rows)
        for mutation in ('missing','duplicate','short'):
            self.rows=copy.deepcopy(original)
            if mutation=='missing':self.rows.pop()
            elif mutation=='duplicate':self.rows[2]['request_id']=0
            else:self.rows[1]['chunks'].pop(1)
            self.save_clients();result=self.run_audit();self.assertFalse(result['passed'],mutation)
            self.assertTrue(any(c['status']=='FAILED' for c in result['checks'].values()))

    def test_dependency_metadata_timing_and_dag_are_checked(self):
        original=copy.deepcopy(self.metadata)
        for kind in ('early','parent','identity'):
            self.metadata=copy.deepcopy(original)
            if kind=='early':self.metadata[1]['ready_ns']=14
            elif kind=='parent':self.metadata[1]['parents']=[]
            else:self.metadata[1]['request_id']=99
            self.save_clients();result=self.run_audit();self.assertFalse(result['passed'])
            self.assertEqual(result['checks']['dependencies']['status'],'FAILED')

    def test_corrupt_selected_archive_never_passes(self):
        path=self.out/'engine_0.log.zst';payload=bytearray(path.read_bytes());payload[-1]^=255;path.write_bytes(payload)
        result=self.run_audit();self.assertFalse(result['passed'])
        self.assertEqual(result['checks']['sample_integrity']['status'],'FAILED')

    def test_wrong_sampled_pool_and_router_map_are_rejected(self):
        data='VALIDATION_KV_POOL '+json.dumps(dict(num_blocks=8,free_blocks=7,actual={},occupancy={'x':[[1]]},mutation_seq=1))+'\n'
        archive(self.out,'engine_0.log',[data.encode()]);result=self.run_audit();self.assertFalse(result['passed'])
        self.assertEqual(result['checks']['sampled_pool_invariants']['status'],'FAILED')

    def test_wrong_recorded_dynamo_formula_is_rejected_without_claiming_reconstruction(self):
        score=dict(kind='score',request_id=0,block_size=128,weight=1.,chosen=1,candidates=[
            dict(engine=0,routing_enabled=True,potential_prefill_tokens=128,potential_decode_blocks=1,tree_size=0),
            dict(engine=1,routing_enabled=True,potential_prefill_tokens=256,potential_decode_blocks=2,tree_size=0)])
        archive(self.out,'gateway.log',[('DYNAMO_STATE '+json.dumps(score)+'\n').encode()])
        result=self.run_audit();self.assertFalse(result['passed']);self.assertEqual(result['checks']['sampled_dynamo_formula']['status'],'FAILED')

    def test_missing_optional_terminal_and_heavy_evidence_is_explicit(self):
        for path in self.out.glob('*.zst*'):path.unlink()
        (self.out/'online_terminal_state.json').write_text(json.dumps(dict(passed=False,check_status='NOT_VERIFIED')))
        result=self.run_audit();self.assertTrue(result['passed'])
        self.assertEqual(result['checks']['terminal_snapshot']['status'],'NOT_VERIFIED')
        self.assertEqual(result['checks']['sample_integrity']['checked_count'],0)

    def test_empty_archives_are_not_verified(self):
        for stem in ['engine_0.log','engine_1.log','engine_2.log','engine_3.log','gateway.log']:
            archive(self.out,stem,[])
        result=self.run_audit()
        self.assertEqual(result['checks']['sample_integrity']['status'],'NOT_VERIFIED')
        self.assertEqual(result['checks']['sample_integrity']['checked_count'],0)

    def test_deterministic_extremes_and_fixed_seed_samples(self):
        rows=[dict(request_id=i,output_tokens=i+1,latency_ms=i*100000) for i in range(20)]
        self.assertEqual(a.select_requests(rows),a.select_requests(list(reversed(rows))))
        chosen={r['request_id'] for r in a.select_requests(rows)};self.assertTrue({0,1,18,19}<=chosen)
        self.assertEqual(a.choose_frames(100,42),a.choose_frames(100,42))
        self.assertTrue({0,50,99}<=set(a.choose_frames(100,42)))

    def test_frames_reassemble_split_json_and_utf8_joined_records(self):
        data=('prefix\nVALIDATION_STEP '+json.dumps(dict(seq=1,text='中文'),ensure_ascii=False)+
            'VALIDATION_STEP '+json.dumps(dict(seq=2))+'\n').encode()
        cut=data.index('中文'.encode())+1
        archive(self.out,'split.log',[data[:cut],data[cut:]])
        records,evidence=a.read_frame_records(self.out,'split.log',[0],time.monotonic()+2)
        self.assertEqual([r['value']['seq'] for r in records],[1,2]);self.assertEqual(evidence['actual_frames_read'],2)

    def test_expired_cooperative_deadline_cannot_pass(self):
        result=self.run_audit(-1);self.assertFalse(result['passed']);self.assertTrue(result['timed_out'])
        self.assertEqual(result['checks']['budget']['status'],'NOT_VERIFIED')

    def test_hard_timeout_and_stale_result_cannot_pass(self):
        group=dict(directory=str(self.out),label='load_100',rate=4.,formal=True)
        (self.out/'sampled_summary.json').write_text(json.dumps(dict(passed=True,worker_token='old')))
        with patch.object(a.subprocess,'run',side_effect=subprocess.TimeoutExpired('worker',1)):
            result=a.audit_groups([group],self.bundle,1)
        self.assertFalse(result['passed']);self.assertTrue(result['groups'][0]['timed_out'])
        with patch.object(a.subprocess,'run',return_value=types.SimpleNamespace(returncode=0)):
            result=a.audit_groups([group],self.bundle,1)
        self.assertFalse(result['passed']);self.assertIn('NOT_VERIFIED',result['groups'][0]['checks']['budget']['scope'])
        result=a.audit_groups([group],self.bundle,0);self.assertFalse(result['passed'])

    def test_real_isolated_worker_cli(self):
        group=dict(directory=str(self.out),label='load_100',rate=4.,formal=True)
        result=a.audit_groups([group],self.bundle,5,output=self.out/'aggregate.json')
        self.assertTrue(result['passed'],result);self.assertLess(result['elapsed_seconds'],5)

    def test_gzip_client_records_supported(self):
        raw=(self.out/'requests.jsonl').read_bytes();(self.out/'requests.jsonl.gz').write_bytes(a.gzip.compress(raw));(self.out/'requests.jsonl').unlink()
        self.assertTrue(self.run_audit()['passed'])


if __name__=='__main__':unittest.main()
