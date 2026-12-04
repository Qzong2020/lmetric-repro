import copy
import unittest
from replay_audit import decision_check, dynamo_score


class ReplayTests(unittest.TestCase):
    def row(self):
        return dict(input_tokens=[1]*129, engine=0, candidates=[
            dict(engine=0, hit_tokens=128, all_tokens=0, routing_enabled='true'),
            dict(engine=1, hit_tokens=0, all_tokens=0, routing_enabled='true')])

    def test_partial_block_round_up_and_generic_block_size(self):
        self.assertEqual(dynamo_score(129, self.row()['candidates'][0], 128), 1007)
        self.assertEqual(dynamo_score(17, dict(hit_tokens=16, all_tokens=32), 16), 3062)
        self.assertEqual(dynamo_score(128, dict(hit_tokens=128, all_tokens=0), 128), 0)

    def test_weight_can_change_decision(self):
        row = self.row()
        row['candidates'][0]['all_tokens'] = 256
        row['engine'] = 1
        self.assertTrue(decision_check(row, 'dynamo-q', 128, weight=0.25))
        self.assertFalse(decision_check(row, 'dynamo-q', 128, weight=4))

    def test_bad_or_ineligible_decision_is_rejected(self):
        row = self.row(); row['engine'] = 1
        self.assertFalse(decision_check(row, 'dynamo-q', 128))
        row['candidates'][1]['routing_enabled'] = 'false'
        with self.assertRaises(ValueError): decision_check(row, 'dynamo-q', 128)
        row = self.row(); row['candidates'].append(copy.copy(row['candidates'][0]))
        with self.assertRaises(ValueError): decision_check(row, 'dynamo-q', 128)

    def test_invalid_hit_or_weight_rejected(self):
        for hit in [-128, 1, 256]:
            with self.assertRaises(ValueError): dynamo_score(129, dict(hit_tokens=hit, all_tokens=0), 128)
        for weight in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError): dynamo_score(129, self.row()['candidates'][0], 128, weight)

    def test_preble_threshold_uses_rust_f32_precision(self):
        row=dict(input_tokens=[1]*10,engine=0,candidates=[
            dict(engine=0,hit_tokens=7,routing_enabled='true'),
            dict(engine=1,hit_tokens=0,routing_enabled='true')])
        evidence={0:dict(preble_load=2,preble_cost_scaled=500),1:dict(preble_load=0,preble_cost_scaled=1)}
        # 7/10 is greater than f32(0.7), so the Rust policy uses the hit branch.
        self.assertTrue(decision_check(row,'preble-q',1,evidence,threshold=.7))

    def test_preble_threshold_tie_and_disabled_replica(self):
        row = dict(input_tokens=[1]*256, engine=1, candidates=[
            dict(engine=0, hit_tokens=128, routing_enabled='true'),
            dict(engine=1, hit_tokens=0, routing_enabled='true'),
            dict(engine=2, hit_tokens=256, routing_enabled='false')])
        evidence = {0: dict(preble_load=0, preble_cost_scaled=500), 1: dict(preble_load=4, preble_cost_scaled=100)}
        # Exactly 0.5 uses cost branch; disabled cache cannot force the hit branch.
        self.assertTrue(decision_check(row, 'preble-q', 128, evidence))
        row['candidates'][0]['hit_tokens'] = 256; row['engine'] = 0
        self.assertTrue(decision_check(row, 'preble-q', 128, evidence))
        with self.assertRaises(ValueError): decision_check(row, 'preble-q', 128, {})


if __name__ == '__main__': unittest.main()
