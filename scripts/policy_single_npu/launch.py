"""Add host service-proxy intervals; preserve all existing engine observations.

The interval includes scheduler, execution/result wait, sampling and output
update. It excludes event serialization and is NOT device kernel time.
"""
import functools
import json
import os
from pathlib import Path
import time

from serialized_stdio import install
install()
import vllm.v1.engine.core as core

_schedule = core.EngineCore._schedule_with_lmetric
_complete = core.EngineCore._complete_with_lmetric


@functools.wraps(_schedule)
def scheduled(self, *args, **kwargs):
    started = time.monotonic_ns()
    result = _schedule(self, *args, **kwargs)
    result.policy_service_started_ns = started
    return result


@functools.wraps(_complete)
def completed(self, scheduler_output, core_outputs):
    ended = time.monotonic_ns()
    started = scheduler_output.policy_service_started_ns
    snapshot = scheduler_output.lmetric_snapshot
    result = _complete(self, scheduler_output, core_outputs)
    tracker = getattr(self, 'lmetric_tracker', None)
    print('POLICY_TIMING ' + json.dumps(dict(
        pid=os.getpid(), step_id=tracker.seq, epoch=tracker.epoch,
        start_ns=started, end_ns=ended, seconds=(ended-started)/1e9,
        timing_scope='host_schedule_execute_update_before_event_serialization',
        scheduled_tokens=scheduler_output.total_num_scheduled_tokens,
        requests=snapshot['requests'],
    )), flush=True)
    return result


core.EngineCore._schedule_with_lmetric = scheduled
core.EngineCore._complete_with_lmetric = completed
_wrapper = Path(__file__).resolve().parents[1] / 'multi_agent_queue/launch.py'
exec(compile(_wrapper.read_text(), str(_wrapper), 'exec'), globals())
