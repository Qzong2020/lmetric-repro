"""Replay frozen Agent model calls with per-task dependency and tool gaps."""
import argparse
import asyncio
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import aiohttp

from export_trace import read_capture


@dataclass(frozen=True)
class Call:
    index: int
    parents: tuple[int, ...]
    gap: float
    messages: list
    input_tokens: int
    output_tokens: int
    options: dict


def load(path, allow_mock=False):
    trace = json.loads(path.read_text())
    if trace["schema_version"] != 1 or trace["provenance"] not in ({"real", "mock"} if allow_mock else {"real"}):
        raise ValueError(f"Unsupported replay provenance or schema in {path}")
    source = path.with_name("calls.jsonl")
    if read_capture(source, trace["provenance"]) != trace:
        raise ValueError(f"Capture and replay data differ in {path}")
    calls = []
    for index, row in enumerate(trace["requests"]):
        parents = tuple(row["parents"])
        gap = row["after_parent_seconds"]
        usage = row["observed_usage"]
        payload = row["payload"]
        if (row["source_index"] != index or parents != ((index-1,) if index else ())
                or not math.isfinite(gap) or gap < 0 or not usage or not isinstance(row["input_tokens"], int)
                or row["input_tokens"] <= 0 or not isinstance(usage.get("completion_tokens"), int)
                or not 0 < usage["completion_tokens"] <= payload["max_tokens"]):
            raise ValueError(f"Invalid or incomplete model call {index} in {path}")
        if trace["provenance"] == "real" and usage["prompt_tokens"] != row["input_tokens"]:
            raise ValueError(f"Prompt token count drift for call {index} in {path}")
        options = {k: v for k, v in payload.items() if k not in ("messages", "model", "stream", "max_tokens")}
        calls.append(Call(index, parents, gap, payload["messages"], row["input_tokens"], usage["completion_tokens"], options))
    if not calls or len(calls) != trace["complete_response_calls"]:
        raise ValueError(f"Incomplete model call coverage in {path}")
    return calls


async def send(client, endpoint, model, call):
    started = time.monotonic_ns()
    ids, finish, done = set(), [], False
    token_times = []
    async with client.post(endpoint, json={**call.options, "model": model, "messages": call.messages,
                                           "stream": True, "max_tokens": call.output_tokens}) as stream:
        stream.raise_for_status()
        async for line in stream.content:
            if not line.startswith(b"data:"):
                continue
            now = time.monotonic_ns()
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            ids.add(int(chunk["id"].rsplit("-", 1)[1]))
            choice, = chunk["choices"]
            if choice["finish_reason"] is not None:
                finish.append(choice["finish_reason"])
            elif not choice["delta"].get("role") and choice["delta"].get("content") is not None:
                token_times.append(now)
    if not done or len(ids) != 1 or finish != ["length"] or len(token_times) != call.output_tokens:
        raise RuntimeError(f"Incomplete replay stream for call {call.index}: {len(ids)=}, {done=}, {finish=}, {len(token_times)=}")
    return dict(call=call.index, parents=call.parents, request_id=ids.pop(), sent_ns=started, end_ns=time.monotonic_ns(),
                first_ns=token_times[0], last_ns=token_times[-1], input_tokens=call.input_tokens, output_tokens=call.output_tokens)


async def replay(client, endpoint, model, traces, task_concurrency, arrivals):
    if task_concurrency < 1 or len(traces) != len(arrivals) or any(not math.isfinite(s) or s < 0 for s in arrivals):
        raise ValueError("Invalid task replay schedule")
    slots = asyncio.Semaphore(task_concurrency)
    origin = time.monotonic_ns()

    async def task(index, calls, arrival):
        planned = origin + round(arrival * 10**9)
        await asyncio.sleep(max(0, (planned-time.monotonic_ns())/10**9))
        async with slots:
            admitted = time.monotonic_ns()
            receipts = []
            for call in calls:
                earliest = receipts[-1]["end_ns"] + round(call.gap*10**9) if call.parents else admitted
                await asyncio.sleep(max(0, (earliest-time.monotonic_ns())/10**9))
                receipt = await send(client, endpoint, model, call)
                if receipt["sent_ns"] < earliest:
                    raise RuntimeError("Dependency or tool gap was shortened")
                receipts.append(dict(**receipt, task=index, planned_task_ns=planned,
                                     admitted_task_ns=admitted, dependency_ready_ns=earliest))
            return receipts

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(task(i, calls, arrival)) for i, (calls, arrival) in enumerate(zip(traces, arrivals, strict=True))]
    return [row for completed in tasks for row in completed.result()]


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="local-qwen25-14b")
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--arrival-interval", type=float, default=0)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    traces = [load(path) for path in args.trace]
    arrivals = [n*args.arrival_interval for n in range(len(traces))]

    async def execute():
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=args.timeout)) as client:
            return await replay(client, args.endpoint, args.model, traces, args.concurrency, arrivals)

    receipts = asyncio.run(execute())
    with args.out.open("x") as stream:
        json.dump(dict(provenance="real_captured_prompts_fixed_observed_output_length", concurrency=args.concurrency,
                       arrivals_seconds=arrivals, receipts=receipts), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli()
