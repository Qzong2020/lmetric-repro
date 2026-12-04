"""Launch a journal-enabled vLLM replica with native cancellation evidence."""
import functools
import json
import os
from pathlib import Path
import time

from fastapi import Request, Response
from vllm.entrypoints.openai import api_server, serving_metrics
from vllm.platforms import current_platform
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.lmetric_events import EventHub
from vllm.v1.request import RequestStatus


def record(event, **fields):
    message = json.dumps(dict(event=event, ns=time.monotonic_ns(), pid=os.getpid(), **fields))
    os.write(1, f"GOODPUT {message}\n".encode())


init = EngineCore.__init__
schedule = EngineCore._schedule_with_lmetric
complete = EngineCore._complete_with_lmetric
add = AsyncLLM._add_request
publish = EventHub.publish
reset = EngineCore.reset_prefix_cache


@functools.wraps(init)
def init_engine(self, *args, **kwargs):
    if not current_platform.is_cuda():
        raise RuntimeError("Four-card experiment requires the vLLM CUDA platform")
    init(self, *args, **kwargs)
    config = self.vllm_config
    tracker = self.lmetric_tracker
    if tracker is None or tracker.kv_journal is None or self.batch_queue is not None:
        raise RuntimeError("Four-card experiment requires synchronous KV journal mode")
    pool = self.scheduler.kv_cache_manager.block_pool
    if pool.cached_block_hash_to_block._cache:
        raise RuntimeError("New replica has cached prefixes")
    self.goodput_work = {}
    self.goodput_pending_stops = {}
    self.goodput_step_open = False
    record("profile", model=config.model_config.model, platform="cuda",
           time_namespace=str(Path("/proc/self/ns/time").readlink()),
           dtype=str(config.model_config.dtype), eager=config.model_config.enforce_eager,
           tensor_parallel_size=config.parallel_config.tensor_parallel_size,
           pipeline_parallel_size=config.parallel_config.pipeline_parallel_size,
           data_parallel_size=config.parallel_config.data_parallel_size,
           max_num_seqs=config.scheduler_config.max_num_seqs,
           max_model_len=config.model_config.max_model_len,
           max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
           gpu_memory_utilization=config.cache_config.gpu_memory_utilization,
           available_kv_bytes=self.available_gpu_memory_for_kv_cache,
           num_blocks=pool.num_gpu_blocks, epoch=tracker.epoch, **tracker.runtime)


def append_stop_event(core, event):
    tracker = core.lmetric_tracker
    event["stopped_prefill"] = {}
    for request_id, stop in core.goodput_pending_stops.items():
        event["stopped_prefill"][request_id] = core.goodput_work.pop(request_id, 0)
        tracker.hits.pop(request_id, None)
        tracker.first_outputs.discard(request_id)
        record("native_stop", internal_id=request_id, step=tracker.seq, **stop)
    core.goodput_pending_stops.clear()


@functools.wraps(schedule)
def schedule_engine(self, *args, **kwargs):
    output = schedule(self, *args, **kwargs)
    self.goodput_step_open = True
    return output


@functools.wraps(complete)
def complete_engine(self, scheduler_output, core_outputs):
    for request_id, work in scheduler_output.lmetric_snapshot["requests"].items():
        self.goodput_work[request_id] = self.goodput_work.get(request_id, 0) + work["prefill"]
    outputs = complete(self, scheduler_output, core_outputs)
    event = outputs[0].lmetric_event
    if self.goodput_pending_stops:
        append_stop_event(self, event)
    for result in event["outputs"]:
        if result["is_finished"]:
            self.goodput_work.pop(result["request_id"], None)
    self.goodput_step_open = False
    record("step", step=event["step_id"], step_ms=event["latency"],
           waiting=len(self.scheduler.waiting), running=len(self.scheduler.running),
           prefill_tokens=event["prefill_tokens"])
    return outputs


def abort_engine(self, request_ids):
    # May run after a batch returns, before its outputs are applied.
    snapshot = {}
    for request_id in request_ids:
        request = self.scheduler.requests.get(request_id)
        if request is not None:
            snapshot[request_id] = request.num_output_tokens
    stopped = self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)
    applied_ns = time.monotonic_ns()
    for request_id, _ in stopped:
        if request_id in self.scheduler.requests:
            raise RuntimeError("Aborted request retained scheduler resources")
        self.goodput_pending_stops[request_id] = dict(
            generated_tokens=snapshot[request_id], applied_ns=applied_ns)
    if self.goodput_pending_stops and not self.goodput_step_open:
        output = self.lmetric_tracker.control_output(EngineCoreOutputs)
        append_stop_event(self, output.lmetric_event)
        self.output_queue.put_nowait((0, output))


@functools.wraps(reset)
def reset_engine(self, *args, **kwargs):
    success = reset(self, *args, **kwargs)
    pool = self.scheduler.kv_cache_manager.block_pool
    record("reset", success=success, active=len(self.scheduler.requests),
           cached=len(pool.cached_block_hash_to_block._cache),
           epoch=self.lmetric_tracker.epoch, step=self.lmetric_tracker.seq)
    return success


@functools.wraps(add)
async def add_request(self, request, *args, **kwargs):
    await add(self, request, *args, **kwargs)
    hub = self.lmetric_hub
    if request.request_id in hub.identities:
        if not hasattr(hub, "goodput_ids"):
            hub.goodput_ids = {}
        external = hub.identities[request.request_id]
        hub.goodput_ids[external] = request.request_id
        record("identity", internal_id=request.request_id, request_id=external)


@functools.wraps(publish)
def publish_event(self, event):
    stopped = event.get("stopped_prefill", {})
    if stopped:
        event = dict(event, stopped_prefill={
            self.identities[internal]: count for internal, count in stopped.items()
        })
    finished = [output["request_id"] for output in event["outputs"] if output["is_finished"]]
    external_ids = [self.identities[rid] for rid in (*finished, *stopped)]
    publish(self, event)
    for internal in stopped:
        self.external_ids.remove(self.identities.pop(internal))
    for external in external_ids:
        getattr(self, "goodput_ids", {}).pop(external, None)


@serving_metrics.router.post("/lmetric-goodput/abort/{request_id}")
async def abort_request(request_id: int, request: Request):
    engine = request.app.state.engine_client
    internal = getattr(engine.lmetric_hub, "goodput_ids", {}).get(request_id)
    if internal is None:
        return Response(status_code=404)
    await engine.abort(internal, internal=True)
    return Response(status_code=204)


EngineCore.__init__ = init_engine
EngineCore._schedule_with_lmetric = schedule_engine
EngineCore._complete_with_lmetric = complete_engine
EngineCore.abort_requests = abort_engine
EngineCore.reset_prefix_cache = reset_engine
AsyncLLM._add_request = add_request
EventHub.publish = publish_event


if __name__ == "__main__":
    api_server.cli_env_setup()
    parser = api_server.make_arg_parser(api_server.FlexibleArgumentParser())
    args = parser.parse_args()
    api_server.validate_parsed_serve_args(args)
    api_server.uvloop.run(api_server.run_server(args))
