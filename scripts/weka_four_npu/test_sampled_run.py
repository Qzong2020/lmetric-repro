import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('sampled_runner_test', Path(__file__).with_name('sampled_run.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class SampledRunnerTests(unittest.TestCase):
    def test_timeout_never_becomes_passed(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            child = types.SimpleNamespace(pid=987654321,
                wait=__import__('unittest.mock').mock.Mock(side_effect=[subprocess.TimeoutExpired('worker', 1), 0]))
            with patch.object(m.subprocess, 'Popen', return_value=child), patch('os.killpg') as stop:
                result, elapsed = m.audit_worker(out, [], 1., 'test')
            self.assertEqual(result['status'], 'TIMED_OUT')
            self.assertFalse(result['passed'])
            self.assertFalse(result['full_independent_audit_passed'])
            self.assertEqual(result['returncode'], 124)
            stop.assert_called_once()

    def test_sampled_results_do_not_set_legacy_full_passed(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            directory = out/'weka_calibration_0'
            directory.mkdir()
            (directory/'run.json').write_text(json.dumps(dict(passed=False)))
            (directory/'sampled_audit.json').write_text(json.dumps(dict(passed=True)))
            m.mark_sample_results(out)
            run = json.loads((directory/'run.json').read_text())
            self.assertTrue(run['sampled_audit_passed'])
            self.assertFalse(run['passed'])
            self.assertFalse(run['full_independent_audit_passed'])
            self.assertEqual(run['audit_state'], 'SAMPLED_PASSED')

    def test_unsuccessful_worker_cannot_accept_a_passed_report(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            (out/'test_report.json').write_text(json.dumps(dict(passed=True)))
            child = types.SimpleNamespace(wait=lambda timeout: 2)
            with patch.object(m.subprocess, 'Popen', return_value=child):
                result, _ = m.audit_worker(out, [], 1., 'test')
            self.assertFalse(result['passed'])
            self.assertEqual(result['returncode'], 2)

    def test_incomplete_budget_report_is_not_completion(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            (out/'completion.json').write_text(json.dumps(dict(state='SAMPLED_INCOMPLETE')))
            m.report(out)
            state = json.loads((out/'progress_summary.json').read_text())
            self.assertFalse(state['complete'])
            self.assertFalse(state['full_independent_audit_passed'])

    def test_compact_metadata_covers_same_frozen_dag(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            (out/'weka_calibration_0').mkdir()
            rows = [dict(source_index=i, parents=[] if i%119 == 0 else [i-1],
                         input_tokens=128, output_tokens=2) for i in range(952)]
            (out/'weka_calibration_0/cal_0_plan.json').write_text(json.dumps(dict(requests=rows)))
            deps = [dict(namespace=f'workflow_{i}', edges={str(j):rows[j]['parents']
                    for j in range(i*119, (i+1)*119)}) for i in range(8)]
            (out/'weka_dependencies.json').write_text(json.dumps(deps))
            result = m.fixture_metadata_from_saved_plan(out)
            self.assertEqual(len(result), 952)
            self.assertEqual(result[119]['namespace'], 'workflow_1')
            self.assertEqual(result[951]['parents'], [950])

    def test_tail_reader_only_requests_bounded_suffix(self):
        class Reader:
            entries = [(i*100, 0, 100, 10) for i in range(1000)]
            requested = []
            def __init__(self, path): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def seek(self, offset): self.requested.append(offset)
            def read(self): return b'partial\nvalid\n'
        with patch.object(m.r.seekable_logs, 'Reader', Reader):
            self.assertEqual(m.tail_bytes(Path('/unused')), b'valid\n')
        self.assertEqual(Reader.requested, [99800])


if __name__ == '__main__':
    unittest.main()
