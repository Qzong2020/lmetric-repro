"""Ascend-only vLLM launcher for the guarded four-replica goodput run."""
import functools
import json
import os
import runpy
import time

from fastapi import Request, Response
from vllm.entrypoints.openai import serving_metrics
from vllm.platforms import current_platform
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.lmetric_events import EventHub
from vllm.v1.request import RequestStatus


def record(event, **fields):
    # One write keeps the JSON record intact across frontend and EngineCore.
    line = json.dumps(dict(event=event, at=time.monotonic(), pid=os.getpid(), **fields))
    os.write(1, f"GOODPUT {line}\n".encode())


initialize = EngineCore.__init__
schedule = EngineCore._schedule_with_lmetric
complete = EngineCore._complete_with_lmetric
reset = EngineCore.reset_prefix_cache
publish = EventHub.publish
frames = EventHub.frames


@functools.wraps(initialize)
def initialize_engine(self, *args, **kwargs):
    if current_platform.device_type != "npu":
        raise RuntimeError("The four-NPU launcher requires the Ascend platform")
    initialize(self, *args, **kwargs)
    config = self.vllm_config
    tracker = self.lmetric_tracker
    if tracker is None or tracker.kv_journal is None or self.batch_queue is not None:
        raise RuntimeError("Expected synchronous EngineCore with the KV journal")
    pool = self.scheduler.kv_cache_manager.block_pool
    if len(pool.cached_block_hash_to_block):
        raise RuntimeError("New replica cache must be empty")
    self.goodput_work = {}
    self.goodput_pending_stops = {}
    self.goodput_step_open = False
    record("profile", model=config.model_config.model, dtype=str(config.model_config.dtype),
           eager=config.model_config.enforce_eager,
           tensor_parallel_size=config.parallel_config.tensor_parallel_size,
           pipeline_parallel_size=config.parallel_config.pipeline_parallel_size,
           data_parallel_size=config.parallel_config.data_parallel_size,
           max_num_seqs=self.scheduler.max_num_running_reqs,
           max_model_len=config.model_config.max_model_len,
           max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
           gpu_memory_utilization=config.cache_config.gpu_memory_utilization,
           blocks=pool.num_gpu_blocks, epoch=tracker.epoch, **tracker.runtime)


def attach_stops(core, event):
    tracker = core.lmetric_tracker
    stopped = {}
    for rid, generated_tokens in core.goodput_pending_stops.items():
        stopped[rid] = core.goodput_work.pop(rid, 0)
        tracker.hits.pop(rid, None)
        tracker.first_outputs.discard(rid)
        record("native_stop", internal_id=rid, step=tracker.seq, generated_tokens=generated_tokens)
    event["stopped_prefill"] = stopped
    core.goodput_pending_stops.clear()


@functools.wraps(schedule)
def schedule_engine(self):
    output = schedule(self)
    self.goodput_step_open = True
    return output


@functools.wraps(complete)
def complete_engine(self, scheduler_output, core_outputs):
    for rid, work in scheduler_output.lmetric_snapshot["requests"].items():
        self.goodput_work[rid] = self.goodput_work.get(rid, 0) + work["prefill"]
    outputs = complete(self, scheduler_output, core_outputs)
    event = outputs[0].lmetric_event
    if self.goodput_pending_stops:
        attach_stops(self, event)
    for result in event["outputs"]:
        if result["is_finished"]:
            self.goodput_work.pop(result["request_id"], None)
    self.goodput_step_open = False
    record("step", step=event["step_id"], step_ms=event["latency"],
           waiting=len(self.scheduler.waiting), running=len(self.scheduler.running),
           prefill_tokens=event["prefill_tokens"])
    return outputs


def abort_engine(self, request_ids):
    # The core drains aborts both while idle and between schedule and completion.
    generated = {rid: self.scheduler.requests[rid].num_output_tokens
                 for rid in request_ids if rid in self.scheduler.requests}
    stopped = self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)
    for rid, _ in stopped:
        if rid in self.scheduler.requests:
            raise RuntimeError("Engine retained an aborted request")
        self.goodput_pending_stops[rid] = generated[rid]
    if self.goodput_pending_stops and not self.goodput_step_open:
        output = self.lmetric_tracker.control_output(EngineCoreOutputs)
        attach_stops(self, output.lmetric_event)
        self.output_queue.put_nowait((0, output))


@functools.wraps(reset)
def reset_engine(self, *args, **kwargs):
    success = reset(self, *args, **kwargs)
    pool = self.scheduler.kv_cache_manager.block_pool
    record("reset", success=success, active=len(self.scheduler.requests),
           cached=len(pool.cached_block_hash_to_block), step=self.lmetric_tracker.seq)
    return success


@functools.wraps(publish)
def publish_event(self, event):
    stopped = event.get("stopped_prefill", {})
    if stopped:
        event = dict(event, stopped_prefill={self.identities[rid]: count for rid, count in stopped.items()})
    publish(self, event)
    for rid in stopped:
        external = self.identities.pop(rid)
        self.external_ids.remove(external)
        record("stop_ack", internal_id=rid, request_id=external, step=event["step_id"])


@functools.wraps(frames)
async def observed_frames(self):
    record("subscribed")
    async for frame in frames(self):
        yield frame


@serving_metrics.router.post("/lmetric-goodput/abort/{request_id}")
async def abort_request(request_id: int, request: Request):
    engine = request.app.state.engine_client
    internal = next((rid for rid, external in engine.lmetric_hub.identities.items()
                     if external == request_id), None)
    if internal is None:
        return Response(status_code=404)
    await engine.abort(internal, internal=True)
    return Response(status_code=204)


EngineCore.__init__ = initialize_engine
EngineCore._schedule_with_lmetric = schedule_engine
EngineCore._complete_with_lmetric = complete_engine
EngineCore.abort_requests = abort_engine
EngineCore.reset_prefix_cache = reset_engine
EventHub.publish = publish_event
EventHub.frames = observed_frames


if __name__ == "__main__":
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")
