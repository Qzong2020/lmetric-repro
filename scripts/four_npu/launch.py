"""Reuse the existing observation wrapper, adding per-request prefill proof."""
import functools
import json
import os
from pathlib import Path

from vllm.v1.engine.lmetric_events import RequestEvents

original = RequestEvents.complete


@functools.wraps(original)
def observed(self, output, core_outputs, make_output, _complete=original):
    result = _complete(self, output, core_outputs, make_output)
    print('VALIDATION_REQUEST_WORK ' + json.dumps({
        'pid': os.getpid(), 'step_id': self.seq, 'epoch': self.epoch,
        'requests': output.lmetric_snapshot['requests'],
    }), flush=True)
    return result


RequestEvents.complete = observed
# Execute in this module so multiprocessing reimports both observation hooks;
# the reused wrapper's existing __main__ guard prevents recursive server start.
_wrapper = Path(__file__).resolve().parents[1] / 'kv_journal/launch_gateway.py'
exec(compile(_wrapper.read_text(), str(_wrapper), 'exec'), globals())
