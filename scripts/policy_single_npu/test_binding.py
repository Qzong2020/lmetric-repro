import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from binding import BACKEND_FIELDS,sha,validate


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.model=self.root/'model';self.model.mkdir()
        f=self.model/'weights';f.write_bytes(b'weights')
        self.identity=self.root/'identity.json';self.identity.write_text(json.dumps(dict(model=str(self.model),files=[dict(file='weights',bytes=7,sha256=sha(f))])))
        self.cfg=self.root/'config.json';self.cfg.write_text('{}')
        self.backend={key:1 for key in BACKEND_FIELDS};self.backend['model']=str(self.model)
        self.bound=dict(config_sha256=sha(self.cfg),backend=dict(self.backend),model_identity_file=str(self.identity),
            model_identity_sha256=sha(self.identity),hardware_name='910B2')
        self.path=self.root/'binding.json';self.save()

    def save(self):self.path.write_text(json.dumps(self.bound))

    def test_matching_files_and_backend_pass(self):
        self.assertEqual(validate(self.path,self.cfg,self.backend)['hardware_name'],'910B2')

    def test_wrong_backend_and_hardware_fail(self):
        wrong=dict(self.backend,max_num_seqs=8)
        with self.assertRaises(ValueError):validate(self.path,self.cfg,wrong)
        self.bound['hardware_name']='other';self.save()
        with self.assertRaises(ValueError):validate(self.path,self.cfg,self.backend)

    def test_changed_model_or_profile_fails(self):
        (self.model/'weights').write_bytes(b'changed')
        with self.assertRaises(ValueError):validate(self.path,self.cfg,self.backend)
        (self.model/'weights').write_bytes(b'weights');self.cfg.write_text('{"changed":1}')
        with self.assertRaises(ValueError):validate(self.path,self.cfg,self.backend)

    def test_changed_manifest_fails(self):
        self.identity.write_text('{}')
        with self.assertRaises(ValueError):validate(self.path,self.cfg,self.backend)


if __name__=='__main__':unittest.main()
