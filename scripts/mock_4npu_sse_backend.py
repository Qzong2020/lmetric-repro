#!/usr/bin/env python3
"""CPU HTTP fixture for the completions + metric SSE contract Blitz consumes."""
import argparse
import asyncio
import hashlib
import json
import time

from aiohttp import web


BLOCK = 128
CAPACITY = 4096


class Replica:
    def __init__(self, args):
        self.args = args
        self.steps = 0
        self.sequence = 0
        self.subscriber = asyncio.Queue()
        self.subscribed = False
        self.prefixes = {}
        self.inflight = set()
        self.workers = 0

    def log(self, event, **fields):
        print(json.dumps(dict(event=event, replica=self.args.replica, at=time.monotonic(), **fields)),
              flush=True)

    def emit(self, *, outputs=(), mutations=(), prefill=0, stopped=None):
        journal = []
        for kind, fields in mutations:
            self.sequence += 1
            journal.append(dict(type=kind, group_id=0, block_size=BLOCK,
                                mutation_seq=self.sequence, **fields))
        self.steps += 1
        frame = dict(lmetric_protocol="request-kv-v1", engine_epoch=f"mock-{self.args.replica}",
                     step_id=self.steps, latency=0, outputs=list(outputs), prefill_tokens=prefill,
                     latency_kind="schedule_to_completion_host_ms", execution_mode="sync",
                     event_kind="completion" if outputs else "control", kv_events=True,
                     block_size=BLOCK, kv_groups=1, stopped_prefill=stopped or {},
                     kv_journal=dict(version="kv-journal-v2", observation_kind="scheduler_cache_metadata",
                                     num_blocks=CAPACITY, mutation_seq=self.sequence, mutations=journal))
        self.subscriber.put_nowait(frame)

    async def health(self, _request):
        return web.json_response(dict(subscribed=self.subscribed, active=len(self.inflight)))

    async def metrics(self, request):
        if self.subscribed:
            raise web.HTTPConflict()
        self.subscribed = True
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        self.emit(mutations=[("cache_reset", dict(reason="initial_empty"))])
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(self.subscriber.get(), 1)
                    data = b"data: " + json.dumps(frame).encode() + b"\n\n"
                except TimeoutError:
                    data = b": heartbeat\n\n"
                await stream.write(data)
        except (ConnectionError, asyncio.CancelledError):
            return stream
        finally:
            self.subscribed = False

    async def reset(self, _request):
        if self.inflight:
            raise web.HTTPConflict()
        self.prefixes.clear()
        self.emit(mutations=[("cache_reset", dict(reason="explicit_reset"))])
        self.log("reset")
        return web.Response()

    def prefill(self, rid, prompt):
        hits = 0
        occupancy = []
        inserts = []
        for i, end in enumerate(range(BLOCK, len(prompt), BLOCK)):
            key = tuple(prompt[:end])
            bid = self.prefixes.get(key)
            if bid is None:
                bid = len(self.prefixes) + 1
                if bid >= CAPACITY:
                    raise RuntimeError("Mock cache capacity exhausted")
                self.prefixes[key] = bid
                digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
                inserts.append(("cache_insert", dict(block_id=bid, cache_hash=digest,
                                                      logical_index=i, request_id=rid)))
            elif not inserts:
                hits += BLOCK
            occupancy.append(bid)
        return hits, [("request_blocks", dict(request_id=rid, block_ids=occupancy)), *inserts]

    async def completion(self, request):
        body = await request.json()
        rid = int(request.headers["X-Request-Id"])
        prompt = body["prompt"]
        budget = body["max_tokens"]
        if not self.subscribed or body["min_tokens"] != budget:
            raise web.HTTPBadRequest()
        busy = bool(self.inflight)
        self.inflight.add(rid)
        generated = 0
        delay = self.args.first_ms
        if budget == 128:
            self.workers += 1
            forced = self.args.hot_first_every and (self.workers - 1) % self.args.hot_first_every == 0
            if self.args.hot_ms and (busy or forced):
                delay = self.args.hot_ms
        self.log("request", request_id=rid, budget=budget, delay_ms=delay, concurrent=busy)
        stream = None
        try:
            if body.get("stream"):
                stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await stream.prepare(request)
            await asyncio.sleep(delay / 1000)
            hits, mutations = self.prefill(rid, prompt)
            for index in range(budget):
                if index:
                    await asyncio.sleep(self.args.token_ms / 1000)
                final = index + 1 == budget
                if final:
                    mutations.append(("request_release", dict(request_id=rid)))
                self.emit(outputs=[dict(request_id=rid, new_token_ids=[220],
                                        state="DECODE" if index else "PREFILL", is_finished=final,
                                        hit_token_cnt=hits, prev_computed_tokens=0)],
                          prefill=0 if index else len(prompt) - hits, mutations=mutations)
                generated += 1
                mutations = []
                if stream is not None:
                    chunk = dict(id=f"cmpl-{rid}", choices=[dict(text=" ", finish_reason=None)])
                    await stream.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            if stream is not None:
                await stream.write(b"data: [DONE]\n\n")
                return stream
            return web.json_response(dict(id=f"cmpl-{rid}", choices=[dict(text=" " * budget)]))
        except (ConnectionError, asyncio.CancelledError):
            self.log("disconnect", request_id=rid, generated_tokens=generated, budget=budget)
            if generated < budget:
                mutations = [("request_release", dict(request_id=rid))] if generated else []
                self.emit(mutations=mutations, stopped={rid: len(prompt) - hits if generated else 0})
            raise
        finally:
            self.inflight.remove(rid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--replica", type=int, required=True)
    parser.add_argument("--first-ms", type=float, default=23)
    parser.add_argument("--token-ms", type=float, default=3)
    parser.add_argument("--hot-ms", type=float, default=0)
    parser.add_argument("--hot-first-every", type=int, default=0)
    args = parser.parse_args()
    replica = Replica(args)
    app = web.Application()
    app.router.add_get("/health", replica.health)
    app.router.add_get("/v1/metrics", replica.metrics)
    app.router.add_post("/v1/completions", replica.completion)
    app.router.add_post("/reset_prefix_cache", replica.reset)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True, print=None)


if __name__ == "__main__":
    main()
