import copy
import json
import unittest

from audit_lmetric_hotspot import audit, records


def fixture():
    key = {'block_size': 16, 'prefix_blocks': 1, 'hash': 42}
    candidates = [{'engine': i, 'generation': 1, 'queued_tokens': 0, 'bs': 0,
                   'block_size': 16, 'hit_blocks': int(i == 0),
                   'score': '16' if i == 0 else '32'} for i in range(4)]
    events = []
    for i in range(1, 4):
        events.append(('LMETRIC_ARRIVAL', {'schema_version': 1, 'request_id': i,
            'now_ns': i * 10, 'class': key, 'window_seconds': 60,
            'max_window_requests': 1000, 'window_requests': i, 'window_complete': True}))
        events.append(('LMETRIC_HOTSPOT', {'schema_version': 1, 'request_id': i,
            'now_ns': i * 10 + 1, 'class': key, 'window_requests': i, 'class_requests': i,
            'window_complete': True, 'input_tokens': 32, 'min_hit_ratio': 0.5,
            'candidates': candidates, 'hot': [0], 'alarm': True,
            'streak_before': max(0, i - 2), 'streak_observed': i - 1, 'threshold': 2,
            'diverted': i == 3, 'chosen': 1 if i == 3 else 0,
            'reason': ['alarm_armed', 'confirming', 'confirmed_diversion'][i - 1]}))
    return events


class AuditTests(unittest.TestCase):
    def test_confirmed_diversion(self):
        result = audit(fixture())
        self.assertEqual((result['arrivals'], result['decisions'], result['diversions']), (3, 3, 1))

    def test_plain_and_json_tracing_formats(self):
        events = fixture()
        plain = [f' INFO scheduling: {tag} state={json.dumps(row)}\n' for tag, row in events]
        structured = [json.dumps({'fields': {'message': tag, 'state': json.dumps(row)}}) for tag, row in events]
        self.assertEqual(audit(records(plain)), audit(records(structured)))

    def test_corrupted_score_is_rejected(self):
        events = copy.deepcopy(fixture())
        events[-1][1]['candidates'][0]['score'] = '15'
        with self.assertRaises(AssertionError):
            audit(events)

    def test_false_diversion_wrong_counts_and_wrong_streak_are_rejected(self):
        for field, value in [('diverted', False), ('class_requests', 1),
                             ('window_requests', 4), ('streak_observed', 3), ('chosen', 0)]:
            events = copy.deepcopy(fixture())
            events[-1][1][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit(events)

    def test_missing_and_duplicate_arrival_are_rejected(self):
        events = fixture()
        for changed in [events[:2] + events[3:], events[:1] + events]:
            with self.assertRaises(AssertionError):
                audit(changed)

    def test_missing_decisions_are_not_a_pass(self):
        with self.assertRaises(AssertionError):
            audit([])


if __name__ == '__main__':
    unittest.main()
