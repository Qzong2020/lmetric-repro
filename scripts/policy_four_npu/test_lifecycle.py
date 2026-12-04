"""Regression for a deliberately stopped backend in survivor drain checks."""
import importlib.util
from pathlib import Path
import types
import unittest
_spec=importlib.util.spec_from_file_location('four_lifecycle_harness',Path(__file__).with_name('run.py'))
h=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(h)


class LifecycleTests(unittest.TestCase):
    def process(self,pid,code):return types.SimpleNamespace(pid=pid,poll=lambda:code)
    def test_expected_stop_allows_transient_survivor_drain(self):
        fake=types.SimpleNamespace(processes=[self.process(1,0),self.process(2,None)],expected_stopped={1})
        calls=[]
        h.Session.wait_for(fake,lambda:calls.append(True) or len(calls)>1,timeout=1)
        self.assertEqual(len(calls),2)
    def test_unexpected_exit_remains_fatal(self):
        fake=types.SimpleNamespace(processes=[self.process(1,0),self.process(2,1)],expected_stopped={1})
        with self.assertRaises(RuntimeError):h.Session.wait_for(fake,lambda:True)
    def test_expected_stop_cannot_hide_a_running_process(self):
        fake=types.SimpleNamespace(processes=[self.process(1,None)],expected_stopped={1})
        with self.assertRaises(AssertionError):h.Session.wait_for(fake,lambda:True)


class TerminalEventTests(unittest.TestCase):
    terminal={'lmetric_protocol':'request-v1','error':'Engine output failed; restart LMetric session'}
    def check(self,events,allowed=True):return list(h.r.stream_audit.completion_events(events,allowed))
    def test_final_shutdown_notification_is_separate(self):
        self.assertEqual(self.check([{'step_id':1},self.terminal]),[{'step_id':1}])
    def test_live_errors_remain_fatal(self):
        with self.assertRaises(AssertionError):self.check([self.terminal],False)
    def test_unknown_error_remains_fatal(self):
        with self.assertRaises(AssertionError):self.check([dict(self.terminal,error='unexpected')])
    def test_duplicate_or_nonfinal_notification_is_fatal(self):
        for events in [[self.terminal,self.terminal],[self.terminal,{'step_id':2}]]:
            with self.assertRaises(AssertionError):self.check(events)


if __name__=='__main__':unittest.main()
