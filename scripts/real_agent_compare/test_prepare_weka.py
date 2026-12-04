"""Regression checks for real explicit anchors hidden behind disjoint probes."""
import json,unittest
from pathlib import Path
import prepare_weka as w

class TopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces={}
        with (w.ROOT/'data/weka/traces.jsonl').open() as source:
            for i,line in enumerate(source):
                if i in (7,10,13):cls.traces[i]=json.loads(line)
                if i==13:break
        cls.detect=staticmethod(w.chain_detector())
    def test_parallel_inner_calls_and_parent_join_are_retained(self):
        nodes,edges,agents,branches=w.topology(self.traces[7],self.detect)
        self.assertEqual(len(nodes),25)
        child=[b for b in branches if b['kind']=='explicit_subagent'][0]
        self.assertEqual((child['preceding'],child['join'],child['chains']),(2,4,14))
        self.assertEqual(len([k for k,parents in edges.items() if ('root',2) in parents and k[0]==3]),14)
        self.assertEqual(len([p for p in edges[('root',4)] if p[0]==3]),14)
    def test_actual_source_parent_keeps_its_child_after_chain_split(self):
        nodes,edges,agents,branches=w.topology(self.traces[10],self.detect)
        self.assertEqual(len(nodes),73)
        child=[b for b in branches if b['kind']=='explicit_subagent'][0]
        self.assertEqual((child['preceding'],child['join']),(12,14))
        self.assertIn(('root',12),edges[(13,0)])
        self.assertIn((13,34),edges[('root',14)])
        for k,parents in edges.items():self.assertNotIn(k,parents)
    def test_selected_workflow_has_three_retained_fork_join_branches(self):
        nodes,edges,agents,branches=w.topology(self.traces[13],self.detect)
        self.assertEqual(len(nodes),119)
        explicit=[b for b in branches if b['kind']=='explicit_subagent']
        self.assertEqual(len(explicit),3)
        self.assertTrue(all((b['preceding'],b['join'])==(7,11) for b in explicit))
        for b in explicit:
            self.assertEqual(len([p for p in edges[('root',11)] if p[0]==b['outer']]),b['chains'])
if __name__=='__main__':unittest.main()
