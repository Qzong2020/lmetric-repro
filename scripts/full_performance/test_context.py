"""Verify explicit context opt-in retains all other event restrictions."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'engines/vllm'))
from vllm.v1.engine.lmetric_events import validate_config
from vllm.v1.engine.lmetric_kv_journal import KVJournal


def config(length):
    return NS(parallel_config=NS(tensor_parallel_size=1,pipeline_parallel_size=1,data_parallel_size=1),
              model_config=NS(enforce_eager=True,max_model_len=length,runner_type='generate',is_multimodal_model=False),
              cache_config=NS(enable_prefix_caching=True),scheduler_config=NS(max_num_seqs=16),
              speculative_config=None,kv_transfer_config=None,ec_transfer_config=None,lora_config=None)


class ContextContract(unittest.TestCase):
    def test_journal_default_and_explicit_prefix_bounds(self):
        with patch.dict(os.environ, {}, clear=True):
            journal=KVJournal('default',128,4096)
            with self.assertRaises(RuntimeError):
                journal.insert(1,b'a',0,128,64,[7]*8320)
        with patch.dict(os.environ, {'VLLM_LMETRIC_CONTEXT_LIMIT':'131072'}):
            journal=KVJournal('long',128,4096)
            journal.insert(1,b'a',0,128,1023,[7]*131072)
            self.assertEqual(len(journal.drain()['mutations'][-1]['prefix_token_ids']),131072)
            with self.assertRaises(RuntimeError):
                journal.insert(2,b'b',0,128,1024,[7]*131200)

    def test_default_rejects_unvalidated_long_context(self):
        with patch.dict(os.environ, {'VLLM_LMETRIC_KV_EVENTS':'1'}, clear=True):
            validate_config(config(8192))
            with self.assertRaises(ValueError):
                validate_config(config(8193))

    def test_explicit_opt_in_is_bounded_and_keeps_other_guards(self):
        with patch.dict(os.environ, {'VLLM_LMETRIC_KV_EVENTS':'1','VLLM_LMETRIC_CONTEXT_LIMIT':'131072'}):
            validate_config(config(131072))
            with self.assertRaises(ValueError):
                validate_config(config(131073))
            cfg=config(131072)
            cfg.model_config.enforce_eager=False
            with self.assertRaises(ValueError):
                validate_config(cfg)
            cfg=config(131072)
            cfg.scheduler_config.max_num_seqs=17
            with self.assertRaises(ValueError):
                validate_config(cfg)

    def test_opt_in_cannot_exceed_experimental_bound(self):
        with patch.dict(os.environ, {'VLLM_LMETRIC_CONTEXT_LIMIT':'262144'}):
            with self.assertRaises(ValueError):
                validate_config(config(1024))


if __name__ == '__main__':
    unittest.main()
