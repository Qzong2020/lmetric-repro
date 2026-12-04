import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('single_reference_test', Path(__file__).with_name('single_reference.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class SingleReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.directory = self.out/'weka_calibration_0'
        self.directory.mkdir()
        self.summary = dict(policy='join-shortest-weight-q', nominal_rps=4., requests=952,
            failures=0, ledger_verified=True, dependencies_verified=True,
            queues=dict(first_queue=True, peak_aggregate_waiting=3, sustained_queue=False))
        self.write('run.json', dict(passed=True, finished='2026-11-09', full_independent_audit_passed=True))
        self.write('replay_capture.json', dict(nominal_rps=4., requests=952))
        self.write('cal_0_summary.json', self.summary)
        self.write('complete.json', dict(passed=True))
        self.write('live_log_archives.json', [])
        self.write('archive_manifest.json', [])
        (self.out/'inherited_baseline.json').write_text(json.dumps(dict(source_directory='/original/whole_session')))
        self.progress = types.SimpleNamespace(update=lambda *args, **kwargs: None)

    def write(self, name, value):
        (self.directory/name).write_text(json.dumps(value))

    def test_one_pass_sets4_and6_without_launching_more_trials(self):
        with patch.object(m.m, 'run_capture', side_effect=AssertionError('extra inference forbidden')):
            result = m.single_reference(self.out, [], self.progress)
        self.assertEqual(result['comparison_rps'], [4., 6.])
        self.assertEqual(result['calibration_rounds'], 1)
        self.assertFalse(result['further_rate_search'])
        self.assertEqual(result['rate_kind'], 'single_load_only_reference_not_queue_onset')
        self.assertIsNone(result['highest_tested_no_queue_rps'])

    def test_no_queue_observation_is_reported_without_search(self):
        self.summary['queues']['first_queue'] = False
        self.write('cal_0_summary.json', self.summary)
        result = m.single_reference(self.out, [], self.progress)
        self.assertFalse(result['observed_queue']['first_queue'])
        self.assertEqual(result['reference_rps'], 4.)

    def test_capture_only_baseline_cannot_be_accepted(self):
        (self.directory/'complete.json').unlink()
        self.assertFalse(m.baseline_ready(self.out))
        with self.assertRaises(AssertionError):
            m.single_reference(self.out, [], self.progress)

    def test_wrong_rate_failed_audit_and_incomplete_requests_rejected(self):
        for change in [dict(nominal_rps=2.), dict(requests=951), dict(failures=1), dict(ledger_verified=False)]:
            self.write('cal_0_summary.json', dict(self.summary, **change))
            with self.assertRaises(AssertionError):
                m.baseline_ready(self.out)
        self.write('cal_0_summary.json', self.summary)
        self.write('run.json', dict(passed=True, finished='2026-11-09', full_independent_audit_passed=False))
        with self.assertRaises(AssertionError):
            m.baseline_ready(self.out)


if __name__ == '__main__':
    unittest.main()
