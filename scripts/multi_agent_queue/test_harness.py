"""Check causal parent data flow and queue onset classification before NPU use."""
import importlib.util,json,tempfile,threading,time,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('agent_queue_harness',Path(__file__).with_name('run.py'))
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
class HarnessTests(unittest.TestCase):
    def test_children_receive_completed_real_parent_text(self):
        with tempfile.TemporaryDirectory() as d:
            class FakeSession:
                out=Path(d);lock=threading.Lock()
                def __init__(self):self.calls={};self.finished={}
                def request(self,fixture,label,planned_ns=None):
                    name=label.split('_wf0000_')[-1]
                    if name.startswith('worker_'):assert 'planner' in self.finished and 'OUTPUT(planner)' in fixture['text']
                    if name=='summarizer':
                        for worker in ('worker_0','worker_1','worker_2'):assert worker in self.finished and 'OUTPUT('+worker+')' in fixture['text']
                    if name=='reviewer':assert 'summarizer' in self.finished and 'OUTPUT(summarizer)' in fixture['text']
                    self.calls[name]=fixture['text'];time.sleep(.01)
                    r=dict(label=label,request_id=len(self.calls),end_ns=time.monotonic_ns(),chunks=[dict(chunk=dict(choices=[dict(delta=dict(content='OUTPUT('+name+')'))]))])
                    self.finished[name]=r;return r
            h.COMMON='Shared ';h.FAMILIES=['family ']*4
            s=FakeSession();w,rows=h.workflow(s,0,'test')
            self.assertTrue(w['passed'],w)
            self.assertEqual(len(rows),6)
            self.assertEqual(set(s.calls),set(h.NODES))
    def test_queue_onset_distinguishes_short_and_sustained_intervals(self):
        with tempfile.TemporaryDirectory() as d:
            class FakeSession:
                out=Path(d);idxs=[0]
                def queue(self,idx):return self.rows
            s=FakeSession()
            def classify(seconds):
                s.rows=[dict(monotonic_ns=1_000_000_000,seq=1,running=8,waiting=1),dict(monotonic_ns=(1+seconds)*1_000_000_000,seq=2,running=8,waiting=0)]
                (s.out/'engine_0.log').write_text(''.join('VALIDATION_STEP '+json.dumps(r)+'\n' for r in s.rows))
                return h.queue_stats(s,0,(seconds+2)*1_000_000_000)
            q=classify(1);self.assertTrue(q['first_queue']);self.assertFalse(q['sustained_queue'])
            q=classify(12);self.assertTrue(q['first_queue']);self.assertTrue(q['sustained_queue'])
            self.assertEqual(q['longest_snapshot_held_positive_seconds'],12)
if __name__=='__main__':unittest.main()
