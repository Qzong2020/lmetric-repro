#!/usr/bin/env python3
"""Replay the frozen six-node DAG against a running Blitz HTTP gateway."""
import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import time

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
ROOTS = ROOT / "results/multi_agent_queue_20261029T092040Z/root_tasks.json"
NODES = ("planner", "worker_0", "worker_1", "worker_2", "summarizer", "reviewer")
BUDGETS = dict(zip(NODES, (64, 128, 128, 128, 96, 64)))
ROLES = dict(zip(NODES, (
    "You are the planning agent. Divide the case into three complementary analyses and state their objectives.",
    "You are the cost analysis agent. Evaluate costs and tradeoffs for the assigned case.",
    "You are the reliability analysis agent. Evaluate operational reliability and risks for the case.",
    "You are the implementation analysis agent. Evaluate feasibility and a practical implementation sequence.",
    "You are the synthesis agent. Combine the three analyses into one recommendation, explaining the tradeoffs.",
    "You are the review agent. Check the combined recommendation for gaps and return a final assessment.",
)))
FROZEN_ROOT_SHA256 = "da43c3b445d90e518520be9e311d51b7e42dfd56bc6aaa8c28783b1e65dc691d"
LOADS = (80, 90, 100, 110)
TTFT = 0.250
TPOT = 0.080
E2E = 25.0
STATUSES_ERROR = {"http_error", "engine_error", "protocol_error", "transport_error"}


def write_jsonl(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def read_roots(path=ROOTS):
    raw = path.read_bytes()
    if path == ROOTS and hashlib.sha256(raw).hexdigest() != FROZEN_ROOT_SHA256:
        raise ValueError("Archived root_tasks.json checksum changed")
    roots = json.loads(raw)
    if len(roots) != 64 or [r["workflow_id"] for r in roots] != list(range(64)):
        raise ValueError(f"Expected 64 frozen workflow IDs in {path}")
    return roots


class EngineError(Exception):
    pass


class Workflow:
    def __init__(self, root, task_id, mode, http, url, model, *, tpot_ms=TPOT * 1000):
        self.root = root
        self.task_id = task_id
        self.mode = mode
        self.http = http
        self.url = url
        self.model = model
        self.tpot_seconds = tpot_ms / 1000
        self.rows = {}
        self.inflight = {}
        self.first_violation = None

    def violate(self, row, reason):
        if row.get("violation") or row.get("cancel_reason"):
            return
        row.update(violation=reason, violation_at=time.monotonic())
        if self.first_violation is not None:
            return
        self.first_violation = dict(node=row["node"], reason=reason, at=row["violation_at"])
        if self.mode != "cancel":
            return
        current = asyncio.current_task()
        for task, peer in self.inflight.items():
            if peer.get("last_token_at") is not None or task.done():
                continue
            peer.update(cancel_reason=reason if peer is row else "sibling_violation",
                        close_at=time.monotonic())
            response = peer.get("_response")
            if response is not None:
                response.close()
            if task is not current:
                task.cancel()

    async def request(self, row, prompt):
        loop = asyncio.get_running_loop()
        row["sent_at"] = time.monotonic()
        row["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
        deadline = row["sent_at"] + TTFT
        timer = loop.call_at(deadline, self.violate, row, "ttft")
        body = dict(model=self.model, stream=True, temperature=0.6,
                    max_tokens=row["output_budget"], messages=[dict(role="user", content=prompt)])
        parts = []
        received = 0
        done = False
        finish_reason = None
        try:
            async with self.http.post(self.url, json=body, headers={
                "X-LMetric-Run-Request": row["label"],
            }) as response:
                row["_response"] = response
                row["http_status"] = response.status
                response.raise_for_status()
                event = None
                async for line in response.content:
                    if not line.strip():
                        event = None
                    elif line.startswith(b"event:"):
                        event = line[6:].strip()
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if event == b"error":
                        raise EngineError(payload.decode(errors="replace"))
                    if payload == b"[DONE]":
                        done = True
                        break
                    now = time.monotonic()
                    chunk = json.loads(payload)
                    if "error" in chunk:
                        raise EngineError(str(chunk["error"]))
                    row["request_id"] = int(chunk["id"].rsplit("-", 1)[-1])
                    choice = chunk["choices"][0]
                    delta = choice["delta"]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                        continue
                    if delta.get("role") is not None:
                        continue
                    content = delta.get("content")
                    if not isinstance(content, str):
                        raise ValueError("Missing token content")
                    parts.append(content)
                    received += 1
                    if received == 1:
                        row["first_token_at"] = now
                        timer.cancel()
                        if now > deadline:
                            self.violate(row, "ttft")
                            if row.get("cancel_reason"):
                                break
                        budget = (row["output_budget"] - 1) * self.tpot_seconds
                        deadline = now + budget
                        if budget:
                            timer = loop.call_at(deadline, self.violate, row, "tpot")
                    if received == row["output_budget"]:
                        row["last_token_at"] = now
                        timer.cancel()
                        if row["output_budget"] > 1 and now > deadline:
                            self.violate(row, "tpot")
                if row.get("cancel_reason"):
                    row["status"] = "m1_cancelled"
                elif done and received == row["output_budget"] and finish_reason is not None:
                    row["status"] = "completed"
                else:
                    raise ValueError(f"Incomplete stream ({received} tokens, done={done}, finish={finish_reason})")
        except asyncio.CancelledError:
            if not row.get("cancel_reason"):
                raise
            row["status"] = "m1_cancelled"
        except aiohttp.ClientResponseError as exc:
            row.update(status="http_error", error=str(exc))
        except EngineError as exc:
            row.update(status="engine_error", error=str(exc))
        except (aiohttp.ClientError, TimeoutError) as exc:
            if row.get("cancel_reason"):
                row["status"] = "m1_cancelled"
            else:
                row.update(status="transport_error", error=str(exc))
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            row.update(status="protocol_error", error=str(exc))
        finally:
            timer.cancel()
            row.pop("_response", None)
            first = row.get("first_token_at")
            last = row.get("last_token_at")
            row.update(received_tokens=received, text="".join(parts), end_at=time.monotonic(),
                       ttft_ms=(first - row["sent_at"]) * 1000 if first is not None else None,
                       tpot_ms=(last - first) * 1000 / (received - 1)
                       if last is not None and received > 1 else None)

    async def node(self, name, parents):
        row = dict(task_id=self.task_id, node=name, output_budget=BUDGETS[name],
                   label=f"{self.task_id}:{name}", parents=list(parents))
        self.rows[name] = row
        if self.mode == "cancel" and self.first_violation:
            row["status"] = "m1_blocked"
            return
        if any(self.rows[p]["status"] != "completed" for p in parents):
            row["status"] = "dependency_failed"
            return
        prompt = self.root["text"] + "".join(
            f"\nReport from {p}:\n{self.rows[p]['text']}" for p in parents
        ) + f"\nAgent role: {name}\n{ROLES[name]}\nResponse:\n"
        task = asyncio.current_task()
        self.inflight[task] = row
        try:
            await self.request(row, prompt)
        finally:
            self.inflight.pop(task)

    async def run(self, planned=None):
        if planned is not None:
            await asyncio.sleep(max(0, planned - time.monotonic()))
        start = time.monotonic()
        await self.node("planner", ())
        await asyncio.gather(*(self.node(n, ("planner",)) for n in NODES[1:4]))
        await self.node("summarizer", NODES[:4])
        await self.node("reviewer", NODES[:5])
        end = time.monotonic()
        completed = all(row["status"] == "completed" for row in self.rows.values())
        all_slo = completed and self.first_violation is None
        return dict(task_id=self.task_id, workflow_id=self.root["workflow_id"], planned_at=planned,
                    start_at=start, end_at=end, e2e_ms=(end - start) * 1000,
                    state="DOOMED" if self.first_violation else "HEALTHY" if completed else "FAILED",
                    completed=completed, all_slo=all_slo, joint_slo=all_slo and end - start <= E2E,
                    first_violation=self.first_violation)


async def run_group(*, url, model, out, policy, mode, roots, load=None, capacity=None,
                    calibration_seconds=None, active=24, tag="task", source="ascend", tpot_ms=TPOT * 1000):
    out.mkdir(parents=True, exist_ok=False)
    rate = capacity * load / 100 if load is not None else None
    meta = dict(policy=policy, m1_mode=mode, load_pct=load, starts_per_second=rate,
                capacity=capacity, source=source, calibration_seconds=calibration_seconds,
                ttft_ms=TTFT * 1000, average_tpot_ms=tpot_ms, e2e_ms=E2E * 1000)
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300),
                                    connector=aiohttp.TCPConnector(limit=0)) as http:
        with (out / "requests.jsonl").open("x") as requests, (out / "tasks.jsonl").open("x") as tasks:
            async def run_task(index, planned=None):
                workflow = Workflow(roots[index % len(roots)], f"{tag}-{index}", mode, http, url, model,
                                    tpot_ms=tpot_ms)
                row = await workflow.run(planned)
                for node in NODES:
                    write_jsonl(requests, workflow.rows[node])
                write_jsonl(tasks, row)
                return row

            if calibration_seconds:
                start = time.monotonic()
                indices = iter(range(1_000_000))

                async def slot():
                    rows = []
                    while time.monotonic() < start + calibration_seconds:
                        row = await run_task(next(indices))
                        if not row["completed"]:
                            raise RuntimeError(f"Calibration workflow failed: {row}")
                        rows.append(row)
                    return rows

                rows = sum(await asyncio.gather(*(slot() for _ in range(active))), [])
                lo, hi = start + calibration_seconds / 4, start + calibration_seconds * 3 / 4
                window = [row for row in rows if lo <= row["end_at"] < hi]
                return dict(capacity=len(window) / (hi - lo), count=len(window),
                            window_start=lo, window_end=hi, active=active)
            start = time.monotonic() + 0.1
            await asyncio.gather(*(run_task(i, start + i / rate) for i in range(len(roots))))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18790/v1/chat/completions")
    parser.add_argument("--model", default="local-qwen25-14b")
    parser.add_argument("--policy", required=True, choices=("lmetric", "lmetric-m2"))
    parser.add_argument("--m1-mode", choices=("none", "cancel"), default="none")
    parser.add_argument("--load-pct", type=int, choices=LOADS, required=True)
    parser.add_argument("--capacity-tasks-s", type=float, required=True,
                        help="Measured 14B common baseline capacity, or an explicit CPU fixture rate")
    parser.add_argument("--max-tasks", type=int, choices=range(1, 65), default=64, metavar="1..64")
    parser.add_argument("--root-tasks", type=Path, default=ROOTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.capacity_tasks_s) or args.capacity_tasks_s <= 0:
        parser.error("--capacity-tasks-s must be finite and positive")
    asyncio.run(run_group(url=args.url, model=args.model, out=args.out, policy=args.policy,
                          mode=args.m1_mode, roots=read_roots(args.root_tasks)[:args.max_tasks],
                          load=args.load_pct, capacity=args.capacity_tasks_s))
    with (args.out / "requests.jsonl").open() as stream:
        return int(any(json.loads(line)["status"] in STATUSES_ERROR for line in stream))


if __name__ == "__main__":
    raise SystemExit(main())
