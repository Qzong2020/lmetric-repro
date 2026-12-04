import copy
import json
from pathlib import Path
import re
import tempfile
import types
import unittest
from unittest.mock import patch
from policy_port_audit import audit_session,sha


class VersionedAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        p=Path(self.tmp.name);self.s=types.SimpleNamespace(out=p,policy='dynamo-q')
        self.profile=p/'config.json';self.binary=p/'router'
        self.binary.write_bytes(b'frozen-binary')
        self.config=dict(schema_version=1,profile_id='test-weight-2',overlap_weight=2.)
        self.profile.write_text(json.dumps(self.config))
        record=dict(policy='dynamo-q',parameters=self.config,calibration_status='not_ascend_calibrated')
        self.loader_record=copy.deepcopy(record)
        self.loader_patch=patch('policy_port_audit.subprocess.run',side_effect=lambda *a,**k:types.SimpleNamespace(stdout=json.dumps(self.loader_record)))
        self.loader_patch.start();self.addCleanup(self.loader_patch.stop)
        self.s.status=dict(policy_parameters=copy.deepcopy(record),policy_config_sha256=sha(self.profile),
            binary_sha256=sha(self.binary),config=dict(block_size=128),
            gateway=dict(command=[str(self.binary),'--kvcache-block-size','128','--dynamo-cost-config',str(self.profile)]))
        (p/'gateway.log').write_text('POLICY_PARAMETERS '+json.dumps(record)+'\n')
        self.base=types.SimpleNamespace(log_lines=lambda p:p.read_text().splitlines(),
            fields=lambda s:dict(re.findall(r'(\w+)=(\S+)',s)))
        self.rows=[dict(request_id=1,input_tokens=[1]*129,engine=0,candidates=[
            dict(engine='0',hit_tokens='128',all_tokens='128',routing_enabled='true'),
            dict(engine='1',hit_tokens='0',all_tokens='0',routing_enabled='true')])]

    def test_matching_weight_and_identity_pass(self):
        result=audit_session(self.s,self.rows,self.base)
        self.assertTrue(result['parameters_verified']);self.assertEqual(result['overlap_weight'],2.)

    def test_startup_or_frozen_parameter_mismatch_fails(self):
        self.s.status['policy_parameters']['parameters']['overlap_weight']=.25
        with self.assertRaises(ValueError):audit_session(self.s,self.rows,self.base)
        self.s.status.pop('policy_parameters')
        with self.assertRaises(ValueError):audit_session(self.s,self.rows,self.base)

    def test_modified_profile_and_binary_fail(self):
        self.profile.write_text('{}')
        with self.assertRaises(ValueError):audit_session(self.s,self.rows,self.base)
        self.profile.write_text(json.dumps(self.config));self.binary.write_bytes(b'changed')
        with self.assertRaises(ValueError):audit_session(self.s,self.rows,self.base)

    def test_missing_flag_or_wrong_block_size_fail(self):
        command=self.s.status['gateway']['command'];command[-2]='--unrelated'
        with self.assertRaises(ValueError):audit_session(self.s,self.rows,self.base)
        command[-2]='--dynamo-cost-config';command[2]='16'
        with self.assertRaises(ValueError):audit_session(self.s,self.rows,self.base)

    def test_effective_loader_record_handles_cross_language_ulp(self):
        # The file is byte-frozen, while the serving parser returns its effective f64.
        self.config['overlap_weight']=0.054650853274193556
        self.profile.write_text(json.dumps(self.config));self.s.status['policy_config_sha256']=sha(self.profile)
        self.loader_record['parameters']['overlap_weight']=0.05465085327419355
        self.s.status['policy_parameters']=copy.deepcopy(self.loader_record)
        (self.s.out/'gateway.log').write_text('POLICY_PARAMETERS '+json.dumps(self.loader_record)+'\n')
        self.rows[0]['candidates'][0]['all_tokens']='0'
        self.assertTrue(audit_session(self.s,self.rows,self.base)['parameters_verified'])
        self.loader_record['parameters']['overlap_weight']=2.
        with self.assertRaises(ValueError):audit_session(self.s,self.rows,self.base)

    def test_wrong_decision_fails_even_with_valid_metadata(self):
        self.rows[0]['engine']=1
        with self.assertRaises(ValueError):audit_session(self.s,self.rows,self.base)


if __name__=='__main__':unittest.main()
