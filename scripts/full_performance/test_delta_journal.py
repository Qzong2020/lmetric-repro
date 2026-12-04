"""Exercise real BlockPool v2 hooks, identity translation and bounded payloads."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engines/vllm'))
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.engine.lmetric_events import EventHub
from vllm.v1.engine.lmetric_kv_journal import KVJournal


class DeltaJournalTests(unittest.TestCase):
    def test_real_pool_v2_uses_request_reference_without_reading_prefix(self):
        class NoPrefix:
            def __getitem__(self, key):
                raise AssertionError('v2 must not copy the full token prefix')

        pool = BlockPool(8, True, 128)
        journal = KVJournal('e', 128, 8, version='kv-journal-v2')
        pool.lmetric_journal = journal
        journal.drain()
        request = NS(request_id='internal', all_token_ids=NoPrefix(),
                     block_hashes=[hashlib.sha256(bytes([i])).digest() for i in range(3)])
        blocks = pool.get_new_blocks(3)
        pool.cache_full_blocks(request, blocks, 0, 3, 128, 0)
        events = journal.drain()['mutations']
        self.assertEqual([e['logical_index'] for e in events], [0, 1, 2])
        self.assertTrue(all(e['request_id'] == 'internal' for e in events))
        self.assertTrue(all('prefix_token_ids' not in e for e in events))
        pool.free_blocks(blocks)
        self.assertEqual(journal.drain()['mutations'], [])
        pool.evict_blocks({blocks[1].block_id})
        self.assertEqual(journal.drain()['mutations'][0]['type'], 'cache_remove')

    def test_long_prefix_payload_fits_original_byte_budget(self):
        with patch.dict(os.environ, {'VLLM_LMETRIC_CONTEXT_LIMIT': '131072'}):
            journal = KVJournal('e', 128, 4096, version='kv-journal-v2')
            journal.drain()
            for index in range(1024):
                journal.insert_request(index + 1, bytes(32), 0, 128, index, 'long')
            event = journal.drain()
            wire_bytes = len(json.dumps(event, separators=(',', ':')))
            self.assertLess(wire_bytes, 512 * 1024)
            self.assertEqual(len(event['mutations']), 1024)
            self.assertEqual(event['version'], 'kv-journal-v2')
            with self.assertRaises(RuntimeError):
                journal.insert_request(1025, bytes(32), 0, 128, 1024, 'long')

    def test_v2_refuses_legacy_proof_and_mixed_versions(self):
        journal = KVJournal('e', 128, 8, version='kv-journal-v2')
        with self.assertRaises(RuntimeError):
            journal.insert(1, bytes(32), 0, 128, 0, [7] * 128)
        journal = KVJournal('e', 128, 8)
        with self.assertRaises(RuntimeError):
            journal.insert_request(1, bytes(32), 0, 128, 0, 'r')


class DeltaIdentityTests(unittest.IsolatedAsyncioTestCase):
    async def test_insert_owner_translated_before_final_release(self):
        hub = EventHub()
        hub.subscribe()
        hub.register('internal', '101')
        event = dict(outputs=[dict(request_id='internal', is_finished=True)],
                     kv_journal=dict(version='kv-journal-v2', mutations=[
                         dict(type='cache_insert', request_id='internal', logical_index=0),
                         dict(type='request_release', request_id='internal')]))
        hub.publish(event)
        result = await hub.queue.get()
        self.assertEqual([e['request_id'] for e in result['kv_journal']['mutations']], [101, 101])
        self.assertFalse(hub.identities)
        self.assertEqual(hub.max_queued_bytes, 32 * 1024 * 1024)


if __name__ == '__main__':
    unittest.main()
