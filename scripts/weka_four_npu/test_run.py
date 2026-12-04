import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest

spec = importlib.util.spec_from_file_location('weka_formal_runner_test', Path(__file__).with_name('run.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.events = {i: dict(step_id=3, engine_epoch=str(i)) for i in range(4)}
        self.states = {i: dict(step_id=3, engine_epoch=str(i), valid=True, requests={},
            bs=0, waiting=0, prefill=0, all_tokens=0, active_entries=0, exception_entries=0) for i in range(4)}

    def test_all_cards_must_be_present_and_current(self):
        self.assertTrue(m.terminal_consistent(self.events, self.states, range(4)))
        del self.events[3]
        self.assertFalse(m.terminal_consistent(self.events, self.states, range(4)))

    def test_epoch_step_and_live_ledger_block_sealing(self):
        for field, value in [('step_id', 2), ('engine_epoch', 'old'), ('requests', {'x': [1]}), ('bs', 1)]:
            states = copy.deepcopy(self.states)
            states[0][field] = value
            self.assertFalse(m.terminal_consistent(self.events, states, range(4)))

    def test_backend_error_and_invalid_ledger_fail(self):
        self.events[0]['error'] = 'backend failed'
        with self.assertRaises(AssertionError):
            m.terminal_consistent(self.events, self.states, range(4))
        del self.events[0]['error']
        self.states[0]['valid'] = False
        with self.assertRaises(AssertionError):
            m.terminal_consistent(self.events, self.states, range(4))


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.session = types.SimpleNamespace(out=self.out,
            progress=types.SimpleNamespace(update=lambda *args, **kwargs: None))
        self.fixtures = [dict(source_index=i, output_length=1, parents=[] if i == 0 else [0]) for i in range(952)]
        chunk = dict(chunk=dict(choices=[dict(delta=dict(content='x'), finish_reason=None)]))
        self.rows = [dict(source_index=i, request_id=i, status=200, request=dict(max_tokens=1),
            chunks=[copy.deepcopy(chunk)], parents=f['parents'], ready_ns=2, end_ns=1)
            for i, f in enumerate(self.fixtures)]

    def call(self):
        return m.capture(self.session, self.out, 'weka', self.fixtures, 4., 'load_100', True, self.rows, 0)

    def test_capture_never_claims_full_acceptance(self):
        result = self.call()
        self.assertEqual(result['state'], 'CAPTURED_PENDING_AUDIT')
        self.assertFalse(result['full_independent_audit_passed'])
        self.assertTrue(result['formal'])
        self.assertFalse((self.out/'complete.json').exists())

    def test_missing_duplicate_and_wrong_output_rejected(self):
        original = copy.deepcopy(self.rows)
        for mutation in ['missing', 'duplicate', 'output']:
            directory = self.out/mutation
            directory.mkdir()
            self.session.out = directory
            self.rows = copy.deepcopy(original)
            if mutation == 'missing':
                self.rows.pop()
            elif mutation == 'duplicate':
                self.rows[1]['request_id'] = 0
            else:
                self.rows[1]['chunks'] = []
            with self.assertRaises(AssertionError):
                self.call()

    def test_dependency_violation_rejected(self):
        self.rows[1]['ready_ns'] = 0
        with self.assertRaises(AssertionError):
            self.call()


class ProgressTests(unittest.TestCase):
    def test_summary_without_closed_acceptance_is_not_counted(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            directory = out/'weka_policy_0_join-shortest-weight-q_load_100'
            directory.mkdir()
            (directory/'replay_capture.json').write_text('{}')
            (out/'groups.jsonl').write_text(json.dumps(dict(artifact_directory=str(directory)))+'\n')
            m.report(out)
            state = json.loads((out/'progress_summary.json').read_text())
            self.assertEqual(state['weka_completed'], 0)
            self.assertEqual(state['weka_captured'], 1)
            self.assertFalse(state['complete'])


if __name__ == '__main__':
    unittest.main()
