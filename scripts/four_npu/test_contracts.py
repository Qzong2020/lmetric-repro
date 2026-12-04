"""CPU contract checks for concurrent chunked-prefill attribution, no inference."""
import importlib.util
import ast
import contextlib
import functools
import io
import json
import os
import re
import tempfile
from pathlib import Path
import time
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('four_contract_events',
    ROOT / 'engines/vllm/vllm/v1/engine/lmetric_events.py')
events = importlib.util.module_from_spec(spec)
spec.loader.exec_module(events)


class ConcurrentContracts(unittest.TestCase):
    def test_indexed_log_parser_handles_interleaving_and_partial_final_write(self):
        source = ROOT / 'scripts/dual_npu/experiment.py'
        node = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'tagged')
        ansi = re.compile(r'\x1b\[[0-9;]*m')
        scope = dict(re=re, json=json, strip_ansi=lambda text: ansi.sub('', text))
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'log.txt'
            path.write_text('prefix \x1b[32mTAG {"a":1}\x1b[0mother log\nTAG {"b":[2]}\nTAG {')
            self.assertEqual(scope['tagged'](path, 'TAG'), [{'a':1}, {'b':[2]}])

    def test_observer_keeps_original_when_reused_wrapper_rebinds_globals(self):
        source = ROOT / 'scripts/four_npu/launch.py'
        node = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'observed')
        original = lambda *args: 'completed'
        scope = dict(original=original, functools=functools, json=json, os=os)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
        scope['original'] = lambda *args: self.fail('reused wrapper rebound global')
        with contextlib.redirect_stdout(io.StringIO()):
            result = scope['observed'](NS(seq=1, epoch='e'),
                                       NS(lmetric_snapshot={'requests': {}}), {}, None)
        self.assertEqual(result, 'completed')

    def test_interleaved_prefill_and_decode_preserve_per_request_work(self):
        tracker = events.RequestEvents.__new__(events.RequestEvents)
        tracker.epoch = 'cpu-contract'
        tracker.protocol = events.PROTOCOL
        tracker.kv_journal = None
        tracker.seq = 0
        tracker.hits = {}
        tracker.first_outputs = set()
        tracker.runtime = dict(async_scheduling=False, scheduler_block_size=128, kv_groups=1)
        scheduler = NS(requests={
            rid: NS(client_index=0, mm_features=[], prompt_token_ids=list(range(length)),
                    num_prompt_tokens=length, prefill_stats=NS(num_local_cached_tokens=0))
            for rid, length in [('a', 256), ('b', 128)]})
        first = NS(preempted_req_ids=[],
                   scheduled_new_reqs=[NS(req_id='a', num_computed_tokens=0),
                                       NS(req_id='b', num_computed_tokens=0)],
                   scheduled_cached_reqs=NS(resumed_req_ids=[], req_ids=[], num_computed_tokens=[]),
                   num_scheduled_tokens={'a': 128, 'b': 128})
        tracker.capture(scheduler, first, time.monotonic())
        eco = NS(outputs=[NS(request_id='b', new_token_ids=[7], finished=False)])
        tracker.complete(first, {0: eco}, lambda: NS(outputs=[]))
        self.assertEqual(first.lmetric_snapshot['requests']['a']['prefill'], 128)
        self.assertEqual(eco.lmetric_event['prefill_tokens'], 256)
        self.assertEqual([r['request_id'] for r in eco.lmetric_event['outputs']], ['b'])
        self.assertEqual(eco.lmetric_event['outputs'][0]['state'], 'PREFILL')
        second = NS(preempted_req_ids=[], scheduled_new_reqs=[],
                    scheduled_cached_reqs=NS(resumed_req_ids=[], req_ids=['a', 'b'],
                                              num_computed_tokens=[128, 128]),
                    num_scheduled_tokens={'a': 128, 'b': 1})
        tracker.capture(scheduler, second, time.monotonic())
        eco2 = NS(outputs=[NS(request_id='a', new_token_ids=[8], finished=True),
                           NS(request_id='b', new_token_ids=[9], finished=True)])
        tracker.complete(second, {0: eco2}, lambda: NS(outputs=[]))
        self.assertEqual(eco2.lmetric_event['prefill_tokens'], 128)
        self.assertEqual(second.lmetric_snapshot['requests']['b']['prefill'], 0)
        self.assertEqual([r['state'] for r in eco2.lmetric_event['outputs']], ['PREFILL', 'DECODE'])
        self.assertEqual(tracker.first_outputs, set())
        self.assertEqual(tracker.hits, {})

    def test_preemption_remains_explicitly_unsupported(self):
        tracker = events.RequestEvents.__new__(events.RequestEvents)
        with self.assertRaisesRegex(RuntimeError, 'preempt/resume'):
            tracker.capture(NS(), NS(preempted_req_ids=['a']), time.monotonic())


if __name__ == '__main__':
    unittest.main()
