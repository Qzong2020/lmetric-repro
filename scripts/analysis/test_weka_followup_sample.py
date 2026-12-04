import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest

spec=importlib.util.spec_from_file_location('followup',Path(__file__).with_name('weka_followup_sample.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def archive(root,stem,blocks):
    offset=raw_offset=0
    with (root/(stem+'.zst')).open('wb') as stream,(root/(stem+'.zst.idx')).open('wb') as index:
        for raw in blocks:
            compressed=m.zstd_codec.compress(raw)
            stream.write(compressed)
            index.write(m.ENTRY.pack(raw_offset,offset,len(raw),len(compressed)))
            raw_offset+=len(raw);offset+=len(compressed)


class FollowupTests(unittest.TestCase):
    def test_reverse_reader_preserves_cross_frame_json_utf8_and_joined_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            row='VALIDATION_KV_POOL '+json.dumps({'test':'中'},ensure_ascii=False)+'\n'
            data=('header\n'+row+row+'shutdown\n').encode()
            archive(root,'engine_0.log',[data[i:i+7] for i in range(0,len(data),7)])
            rows=list(m.reverse_records(root,'engine_0.log',time.monotonic()+5,{}))
            self.assertEqual([m.decode(r[1]) for r in rows],[{'test':'中'},{'test':'中'}])

    def test_tail_cross_source_mismatch_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);states=[]
            for engine in range(4):
                pool=dict(num_blocks=8,free_blocks=7,actual={},occupancy={},mutation_seq=2,pending_mutations=0,completed_step=4)
                event=dict(step_id=4,engine_epoch=str(engine),kv_journal=dict(mutation_seq=2))
                data=('VALIDATION_KV_POOL '+json.dumps(pool)+'\nVALIDATION_GATEWAY_SSE '+json.dumps(dict(event=event))+'\n').encode()
                archive(root,f'engine_{engine}.log',[data,b'closing\n',b'done\n'])
                states.append(dict(engine=engine,engine_epoch=str(engine),step_id=4,mutation_seq=2,
                    valid=True,requests={},physical={},**{k:0 for k in ['bs','waiting','prefill','all_tokens','active_entries','exception_entries']}))
            def save():archive(root,'gateway.log',[(''.join('KV_STATE state='+json.dumps(s)+'\n' for s in states)).encode()])
            save();result=m.terminal(root,time.monotonic()+5)
            self.assertEqual(result['status'],'VERIFIED');self.assertEqual(result['full_sse_terminal_status'],'VERIFIED')
            states[0]['physical']={'1':'a'*64};save()
            result=m.terminal(root,time.monotonic()+5)
            self.assertEqual(result['status'],'FAILED')

    def test_checksum_corruption_raises_and_cannot_produce_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive(root,'engine_0.log',[b'VALIDATION_KV_POOL {}\n'])
            path=root/'engine_0.log.zst';data=bytearray(path.read_bytes());data[-1]^=1;path.write_bytes(data)
            with self.assertRaises(ValueError):list(m.reverse_records(root,'engine_0.log',time.monotonic()+5,{}))

    def test_budget_and_window_limit_do_not_claim_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive(root,'engine_0.log',[b'VALIDATION_KV_POOL {}\n'])
            with self.assertRaises(m.a.AuditTimeout):list(m.reverse_records(root,'engine_0.log',time.monotonic()-1,{}))
            receipt={}
            self.assertEqual(list(m.reverse_records(root,'engine_0.log',time.monotonic()+5,receipt,cap=1)),[])
            self.assertTrue(receipt['bounded_window_exhausted'])


if __name__=='__main__':unittest.main()
