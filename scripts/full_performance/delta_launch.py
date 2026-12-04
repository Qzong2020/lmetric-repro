"""Observe actual SSE byte counts and queue peaks without changing budgets."""
import functools
import json
import os
from pathlib import Path

from vllm.v1.engine.lmetric_events import EventHub

_publish = EventHub.publish


@functools.wraps(_publish)
def observed_publish(self, event, _original=_publish):
    result = _original(self, event)
    journal = event.get('kv_journal', {})
    assert journal.get('version') == 'kv-journal-v2'
    mutations = journal.get('mutations', [])
    assert all('prefix_token_ids' not in mutation for mutation in mutations)
    self.validation_peak_bytes = max(getattr(self, 'validation_peak_bytes', 0), self.queued_bytes)
    print('VALIDATION_TRANSPORT ' + json.dumps(dict(
        pid=os.getpid(), step_id=event['step_id'],
        payload_bytes=len(json.dumps(event, separators=(',', ':'))),
        queued_bytes=self.queued_bytes, peak_queued_bytes=self.validation_peak_bytes,
        max_queued_bytes=self.max_queued_bytes, version=journal['version'],
        cache_inserts=sum(m['type'] == 'cache_insert' for m in mutations),
    )), flush=True)
    return result


EventHub.publish = observed_publish
_wrapper = Path(__file__).resolve().parents[1] / 'four_npu/launch.py'
exec(compile(_wrapper.read_text(), str(_wrapper), 'exec'), globals())
