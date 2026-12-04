import copy
import unittest
from fit import fit,legacy_a800_prefill


class FitTests(unittest.TestCase):
    def data(self):
        result=[]
        for split,context in [('development',1024),('development',8192),('holdout',16384),('long_context_validation',65536)]:
            row=dict(input_tokens=context,actual_hits=0,prefill_work=context,
                prefill_service_proxy_seconds=legacy_a800_prefill(context,context)*.5,
                decode_batch_service_seconds=.31,decode_steps=31,prefill_steps=1,mixed_steps=0)
            result.append(dict(label=split+str(context),split=split,concurrency=1,measured=[row]))
        return result

    def protocol(self):return dict(fit_gate=dict(holdout_median_relative_error_max=.25,holdout_p90_relative_error_max=.5))

    def test_known_scale_recovered_without_promoting_deployment(self):
        value=fit(self.data(),self.protocol())
        self.assertAlmostEqual(value['prefill_scale'],.5)
        self.assertAlmostEqual(value['decode_seconds_per_token'],.01)
        self.assertTrue(value['holdout_gate_passed']);self.assertFalse(value['deployable_full_target_configuration'])

    def test_holdout_cannot_change_fit_and_can_fail_gate(self):
        a=self.data();b=copy.deepcopy(a);b[2]['measured'][0]['prefill_service_proxy_seconds']*=100
        x=fit(a,self.protocol());y=fit(b,self.protocol())
        self.assertEqual(x['prefill_scale'],y['prefill_scale']);self.assertFalse(y['holdout_gate_passed'])

    def test_incomplete_or_mixed_timing_fails(self):
        rows=self.data();rows[0]['measured'][0]['mixed_steps']=1
        with self.assertRaises(ValueError):fit(rows,self.protocol())


if __name__=='__main__':unittest.main()
