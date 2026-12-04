"""Record request boundaries without logging every scheduler step or KV entry."""
import functools
import json
import os
from pathlib import Path
import runpy
import time

from serialized_stdio import install

install()
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.lmetric_events import EventHub


def emit(event, **fields):
    print("WEKA_EVENT " + json.dumps({"event": event, "pid": os.getpid(), **fields},
                                   separators=(",", ":")), flush=True)


def clock():
    return dict(time_namespace=Path("/proc/self/ns/time").readlink().as_posix(),
                clock_id=time.CLOCK_MONOTONIC, clock_ns=time.monotonic_ns())


init = EngineCore.__init__
add_request = EngineCore.add_request
schedule = EngineCore._schedule_with_lmetric
complete = EngineCore._complete_with_lmetric
reset_cache = EngineCore.reset_prefix_cache
register = EventHub.register
frames = EventHub.frames


@functools.wraps(init)
def initialized(self, *args, **kwargs):
    init(self, *args, **kwargs)
    self.weka_requests = {}
    config = self.vllm_config
    scheduler = self.scheduler
    cache = scheduler.kv_cache_config
    tracker = self.lmetric_tracker
    emit("profile", **clock(), model=config.model_config.model, dtype=str(config.model_config.dtype),
         max_model_len=config.model_config.max_model_len,
         rope=getattr(config.model_config.hf_config, "rope_scaling", None),
         max_num_seqs=scheduler.max_num_running_reqs,
         max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
         tensor_parallel_size=config.parallel_config.tensor_parallel_size,
         pipeline_parallel_size=config.parallel_config.pipeline_parallel_size,
         data_parallel_size=config.parallel_config.data_parallel_size,
         scheduler=type(scheduler).__qualname__,
         eager=config.model_config.enforce_eager, async_scheduling=self.async_scheduling,
         memory_utilization=config.cache_config.gpu_memory_utilization,
         profiled_kv_bytes=self.available_gpu_memory_for_kv_cache,
         kv_specs=[repr(group.kv_cache_spec) for group in cache.kv_cache_groups],
         blocks=cache.num_blocks, block_size=tracker.runtime["scheduler_block_size"],
         hash_block_size=tracker.runtime["hash_block_size"], epoch=tracker.epoch)


@functools.wraps(add_request)
def admitted(self, request, *args, **kwargs):
    result = add_request(self, request, *args, **kwargs)
    self.weka_requests[request.request_id] = dict(admitted_ns=time.monotonic_ns(),
        first_prefill_ns=None, first_backend_token_ns=None, last_backend_token_ns=None,
        prefill_tokens=0, tokens=[])
    return result


@functools.wraps(schedule)
def scheduled(self, *args, **kwargs):
    output = schedule(self, *args, **kwargs)
    scheduled_ns = time.monotonic_ns()
    for request_id, work in output.lmetric_snapshot["requests"].items():
        record = self.weka_requests[request_id]
        record["prefill_tokens"] += work["prefill"]
        if work["prefill"] and record["first_prefill_ns"] is None:
            record["first_prefill_ns"] = scheduled_ns
            record["hits"] = work["hits"]
    return output


@functools.wraps(complete)
def completed(self, scheduler_output, core_outputs):
    output_ns = time.monotonic_ns()
    result = complete(self, scheduler_output, core_outputs)
    event = result[0].lmetric_event
    for output in event["outputs"]:
        request_id = output["request_id"]
        record = self.weka_requests[request_id]
        if output["new_token_ids"]:
            if record["first_backend_token_ns"] is None:
                record["first_backend_token_ns"] = output_ns
            record["last_backend_token_ns"] = output_ns
            record["tokens"].extend(output["new_token_ids"])
        if output["is_finished"]:
            emit("request", internal_id=request_id, epoch=event["engine_epoch"],
                 step=event["step_id"], **self.weka_requests.pop(request_id))
    return result


@functools.wraps(reset_cache)
def reset(self, *args, **kwargs):
    result = reset_cache(self, *args, **kwargs)
    pool = self.scheduler.kv_cache_manager.block_pool
    emit("cache_reset", reset_ok=result, active=len(self.scheduler.requests),
         physical=len(pool.cached_block_hash_to_block), free_blocks=pool.get_num_free_blocks(),
         epoch=self.lmetric_tracker.epoch, mutation_seq=pool.lmetric_journal.seq)
    return result


@functools.wraps(register)
def registered(self, internal_id, external_id):
    result = register(self, internal_id, external_id)
    emit("identity", internal_id=internal_id, request_id=int(external_id))
    return result


@functools.wraps(frames)
async def observed_frames(self):
    emit("subscribed", **clock())
    async for frame in frames(self):
        yield frame


EngineCore.__init__ = initialized
EngineCore.add_request = admitted
EngineCore._schedule_with_lmetric = scheduled
EngineCore._complete_with_lmetric = completed
EngineCore.reset_prefix_cache = reset
EventHub.register = registered
EventHub.frames = observed_frames

if __name__ == "__main__":
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")
