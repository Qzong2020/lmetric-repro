"""Run the archived six-agent DAG on four independent CUDA replicas."""
import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/multi_agent_queue_20261029T092040Z"
MODEL = Path("/models/Qwen2.5-14B-Instruct")
MODEL_NAME = "local-qwen25-14b"
MILESTONES = ROOT / "go/slo-aware-agent-serving/results"
A_CALIBRATION = MILESTONES / "task-goodput-milestone-a/calibration.json"
B5 = MILESTONES / "task-goodput-milestone-b5/six_node.json"
MODEL_INTEGRITY = ROOT / "results/qwen25_14b_verified_20261121/model_integrity.json"
NODES = ("planner", "worker_0", "worker_1", "worker_2", "summarizer", "reviewer")
BUDGET = dict(zip(NODES, (64, 128, 128, 128, 96, 64)))
ROLE = dict(zip(NODES, (
    "You are the planning agent. Divide the case into three complementary analyses and state their objectives.",
    "You are the cost analysis agent. Evaluate costs and tradeoffs for the assigned case.",
    "You are the reliability analysis agent. Evaluate operational reliability and risks for the assigned case.",
    "You are the implementation analysis agent. Evaluate feasibility and a practical implementation sequence.",
    "You are the synthesis agent. Combine the three analyses into one recommendation, explaining the tradeoffs.",
    "You are the review agent. Check the combined recommendation for gaps and return a final assessment.",
)))
POLICIES = (
    ("LMetric", "lmetric-q", "off"),
    ("LMetric + M2", "lmetric-m2", "off"),
    ("LMetric + M1-Cancel", "lmetric-q", "cancel"),
    ("LMetric + M1-Cancel + M2", "lmetric-m2", "cancel"),
)
FRACTIONS = (80, 90, 100, 110)
TTFT = 250_000_000
TPOT = 80_000_000
E2E = 25_000_000_000
NS = 1_000_000_000
BASE_PORT = 18781
GATEWAY_PORT = 18790
FEATURES = "vllm-backend,radixtree-blockhash,default-hash-algo,determinent-schedule,reqwest/native-tls-vendored"
PROFILE = {
    "max_model_len": 8192, "max_num_seqs": 8, "max_num_batched_tokens": 2048,
    "gpu_memory_utilization": 0.9, "block_size": 16,
    "tensor_parallel_size": 1, "pipeline_parallel_size": 1, "data_parallel_size": 1,
}
ROOT_SHA256 = "da43c3b445d90e518520be9e311d51b7e42dfd56bc6aaa8c28783b1e65dc691d"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def append(path, data):
    with path.open("a") as output:
        output.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def log_rows(path, marker=None):
    with path.open() as source:
        for line in source:
            if not line.endswith("\n"):
                continue
            if marker:
                _, found, line = line.partition(marker)
                if not found:
                    continue
            elif not line.startswith("{"):
                continue
            yield json.loads(line)


def percentile(samples, q=0.95):
    return sorted(samples)[math.ceil(q * len(samples)) - 1] if samples else None


def gpu_query(out, gpus):
    raw = []
    for option in ("--query-gpu=index,uuid,name,memory.total,memory.used",
                   "--query-compute-apps=gpu_uuid,pid,used_gpu_memory"):
        try:
            cmd = ["nvidia-smi", option, "--format=csv,noheader,nounits"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            raw.append(dict(command=cmd, returncode=result.returncode,
                            stdout=result.stdout, stderr=result.stderr))
            require(result.returncode == 0, f"{option} failed")
        except OSError as exc:
            raw.append(dict(command=cmd, error=str(exc)))
            raise RuntimeError("nvidia-smi 不可用，无法运行 CUDA 四卡矩阵") from exc
        finally:
            save(out, raw)
    rows = [line.split(", ", 4) for line in raw[0]["stdout"].splitlines()]
    by_index = {int(index): dict(index=int(index), uuid=uuid, name=name,
                                 memory_total_mib=int(total), memory_used_mib=int(used))
                for index, uuid, name, total, used in rows}
    require(set(gpus) <= set(by_index), f"GPU indices unavailable: {gpus}")
    selected = [by_index[index] for index in gpus]
    return selected, raw[1]["stdout"]


class TaskRun:
    def __init__(self, group, task_id, root, mode, planned_ns=None):
        self.group = group
        self.task_id = task_id
        self.root = root
        self.mode = mode
        self.planned_ns = planned_ns
        self.rows = {}
        self.inflight = {}
        self.state = "HEALTHY"
        self.first_violation = None

    def violate(self, row, kind):
        if row.get("violation") is not None:
            return
        now = time.monotonic_ns()
        row.update(violation=kind, violation_ns=now)
        if self.first_violation is not None:
            return
        self.first_violation = dict(node=row["node"], reason=kind, ns=now)
        self.state = "DOOMED"
        if self.mode == "cancel":
            for task, peer in self.inflight.items():
                if task != asyncio.current_task() and peer.get("last_token_ns") is None and not task.done():
                    peer["m1_reason"] = "sibling_violation"
                    response = peer.get("_response")
                    peer["close_ns"] = time.monotonic_ns()
                    if response is not None:
                        response.close()
                    task.cancel()

    async def node(self, name, parents):
        row = dict(task_id=self.task_id, node=name, output_budget=BUDGET[name],
                   label=f"{self.task_id}_{name}", parents=parents, chunks=[])
        self.rows[name] = row
        if self.mode == "cancel" and self.state == "DOOMED":
            row["status"] = "m1_blocked"
        elif any(self.rows[parent]["status"] != "completed" for parent in parents):
            row["status"] = "dependency_failed"
        else:
            prompt = self.root["text"] + "".join(
                f"\nReport from {parent}:\n{self.rows[parent]['text']}" for parent in parents
            ) + f"\nAgent role: {name}\n{ROLE[name]}\nResponse:\n"
            self.inflight[asyncio.current_task()] = row
            try:
                await self.group.request(row, prompt, self)
            finally:
                self.inflight.pop(asyncio.current_task())
        append(self.group.path / "requests.jsonl", row)

    async def run(self):
        if self.planned_ns is not None:
            await asyncio.sleep(max(0, (self.planned_ns - time.monotonic_ns()) / NS))
        start = time.monotonic_ns()
        await self.node("planner", [])
        await asyncio.gather(*(self.node(name, ["planner"]) for name in NODES[1:4]))
        await self.node("summarizer", list(NODES[:4]))
        await self.node("reviewer", list(NODES[:5]))
        end = time.monotonic_ns()
        completed = all(row["status"] == "completed" for row in self.rows.values())
        passed = completed and self.first_violation is None
        task = dict(task_id=self.task_id, workflow_id=self.root["workflow_id"],
                    root_sha256=hashlib.sha256(self.root["text"].encode()).hexdigest(),
                    planned_ns=self.planned_ns, start_ns=start, end_ns=end, state=self.state,
                    completed=completed, all_slo=passed, joint_slo=passed and end - start <= E2E,
                    first_violation=self.first_violation)
        append(self.group.path / "tasks.jsonl", task)
        return task


class Group:
    def __init__(self, args, path, policy, gpu_list, binary, cost=None):
        self.args, self.path, self.policy = args, path, policy
        self.gpus, self.binary, self.cost = gpu_list, binary, cost
        self.processes = []
        self.path.mkdir()

    def spawn(self, stack, command, env, name):
        path = self.path / f"{name}.log"
        with path.open("x") as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                    env=env, cwd=ROOT, start_new_session=True)
        self.processes.append(proc)
        stack.push_async_callback(self.stop, proc)
        append(self.path / "processes.jsonl", dict(component=name, pid=proc.pid,
               command=list(map(str, command)), cuda_visible_devices=env.get("CUDA_VISIBLE_DEVICES")))
        return proc

    @staticmethod
    async def stop(proc):
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            for _ in range(100):
                if proc.poll() is not None:
                    break
                await asyncio.sleep(0.1)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)

    async def wait(self, check, seconds, description):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            require(all(proc.poll() is None for proc in self.processes),
                    f"{self.path}: process exited while waiting for {description}")
            if await check():
                return
            await asyncio.sleep(0.2)
        raise TimeoutError(f"{self.path}: {description}")

    async def health(self, port):
        async def ready():
            try:
                async with self.http.get(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                    return response.status == 200
            except (aiohttp.ClientError, TimeoutError):
                return False
        await self.wait(ready, 900, f"health:{port}")

    async def start(self, stack):
        self.http = await stack.enter_async_context(aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=300), connector=aiohttp.TCPConnector(limit=0)))
        gpu_list, processes = gpu_query(self.path / "gpu_before.json", self.args.gpus)
        require(all(gpu["uuid"] not in processes for gpu in gpu_list), "Selected GPU owns a compute process")
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   VLLM_LMETRIC_EVENTS="1", VLLM_LMETRIC_KV_EVENTS="1", VLLM_SERVER_DEV_MODE="1",
                   VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="1",
                   LMETRIC_REQUIRE_KV_JOURNAL="1", LMETRIC_GOODPUT_ABORT="1",
                   LOG_LEVEL="info,scheduling=debug,cache_tracking=off,request_timing=debug")
        for replica, gpu in enumerate(self.gpus):
            command = [self.args.python, "-u", ROOT / "scripts/launch_six_node_4gpu_engine.py",
                       "--model", MODEL, "--served-model-name", MODEL_NAME,
                       "--host", "127.0.0.1", "--port", str(BASE_PORT + replica),
                       "--dtype", "bfloat16", "--enable-prefix-caching", "--enforce-eager",
                       "--no-async-scheduling", "--enable-chunked-prefill",
                       "--generation-config", "vllm", "--override-generation-config", '{"temperature":0}']
            for parameter, value in PROFILE.items():
                command.extend(["--" + parameter.replace("_", "-"), str(value)])
            self.spawn(stack, command, dict(env, CUDA_VISIBLE_DEVICES=gpu["uuid"]), f"engine_{replica}")
        await asyncio.gather(*(self.health(BASE_PORT + replica) for replica in range(4)))
        _, processes = gpu_query(self.path / "gpu_loaded.json", self.args.gpus)
        self.profiles = []
        for replica, gpu in enumerate(self.gpus):
            events = list(log_rows(self.path / f"engine_{replica}.log", "GOODPUT "))
            profiles = [row for row in events if row["event"] == "profile"]
            require(len(profiles) == 1, f"Expected one EngineCore on replica {replica}")
            profile = profiles[0]
            expected = dict(PROFILE)
            expected["scheduler_block_size"] = expected.pop("block_size")
            expected.update(hash_block_size=PROFILE["block_size"], model=str(MODEL),
                            dtype="torch.bfloat16", protocol="request-kv-v1",
                            eager=True, async_scheduling=False, batch_queue_size=1,
                            platform="cuda", time_namespace=str(Path("/proc/self/ns/time").readlink()))
            require(all(profile.get(key) == value for key, value in expected.items()), profile)
            require(any(line.startswith(f"{gpu['uuid']}, {profile['pid']},")
                        for line in processes.splitlines()), f"GPU binding unverified: {profile}")
            self.profiles.append(profile)
        require(len({item["epoch"] for item in self.profiles}) == 4, "Replica epochs aliased")
        require(len({item["num_blocks"] for item in self.profiles}) == 1, "Replica KV capacity differs")
        save(self.path / "profiles.json", self.profiles)
        save(self.path / "clients.json", [f"http://127.0.0.1:{BASE_PORT + replica}" for replica in range(4)])
        if self.cost is not None:
            env["LMETRIC_M2_COST"] = str(self.cost)
        command = [self.binary, "--client-config", self.path / "clients.json", "--hostname", "127.0.0.1",
                   "--port", str(GATEWAY_PORT), "--tokenizer-name", MODEL, "--use-tokenizer", "--json-output",
                   "--model-name", MODEL_NAME, "--kvcache-block-size", str(PROFILE["block_size"]),
                   "--max-concurrent-requests", "256", "--max-best-of", "1", "--validation-workers", "2",
                   "--max-input-length", str(PROFILE["max_model_len"] - 1),
                   "--max-total-tokens", str(PROFILE["max_model_len"]), "--chat-template-mode", "none"]
        self.spawn(stack, command, env, "gateway")
        await self.health(GATEWAY_PORT)

        async def subscribed():
            return all('"GET /v1/metrics HTTP/1.1" 200' in
                       (self.path / f"engine_{i}.log").read_text() for i in range(4))
        await self.wait(subscribed, 30, "four backend journal subscriptions")

    async def request(self, row, prompt, task=None):
        body = dict(model=MODEL_NAME, messages=[{"role": "user", "content": prompt}],
                    max_tokens=row["output_budget"], stream=True, temperature=0.6)
        row.update(sent_ns=time.monotonic_ns(), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        row["request"] = body
        timer = None
        policy_cancel = task is not None and task.mode == "cancel"
        deadline = row["sent_ns"] + TTFT
        parts = []
        received = 0
        response = None
        try:
            async with asyncio.timeout_at(deadline / NS if policy_cancel else None) as timer:
                response = await self.http.post(f"http://127.0.0.1:{GATEWAY_PORT}/v1/chat/completions",
                    json=body, headers={"X-LMetric-Run-Request": row["label"]})
                row["_response"] = response
                row["http_status"] = response.status
                response.raise_for_status()
                done = False
                async for line in response.content:
                    if line.startswith(b"event: error"):
                        raise RuntimeError(line.decode().strip())
                    if not line.startswith(b"data:"):
                        continue
                    now = time.monotonic_ns()
                    value = line[5:].strip()
                    if value == b"[DONE]":
                        done = True
                        break
                    chunk = json.loads(value)
                    row["chunks"].append(dict(ns=now, chunk=chunk))
                    row["request_id"] = int(chunk["id"].rsplit("-", 1)[-1])
                    choice = chunk["choices"][0]
                    delta = choice["delta"]
                    if delta.get("role") is not None or choice.get("finish_reason") is not None:
                        continue
                    require(isinstance(delta.get("content"), str), "Invalid token event")
                    received += 1
                    parts.append(delta["content"])
                    if received == 1:
                        row["first_token_ns"] = now
                        if task and now > deadline:
                            task.violate(row, "ttft")
                            if policy_cancel:
                                row["m1_reason"] = "ttft"
                                break
                        deadline = now + (row["output_budget"] - 1) * TPOT
                        if policy_cancel and row["output_budget"] > 1:
                            timer.reschedule(deadline / NS)
                    if received == row["output_budget"]:
                        row["last_token_ns"] = now
                        if task and row["output_budget"] > 1 and now > deadline:
                            task.violate(row, "tpot")
                        timer.reschedule(None)
                if row.get("m1_reason"):
                    row["close_ns"] = time.monotonic_ns()
                    row["status"] = "m1_cancelled"
                else:
                    require(done and received == row["output_budget"], "Incomplete fixed-budget stream")
                    row["status"] = "completed"
        except TimeoutError as exc:
            if policy_cancel and timer is not None and timer.expired():
                kind = "tpot" if row.get("first_token_ns") is not None else "ttft"
                row.update(close_ns=time.monotonic_ns(), m1_reason=kind, status="m1_cancelled")
                task.violate(row, kind)
            else:
                row.update(status="unexpected_error", error=repr(exc))
        except asyncio.CancelledError:
            if row.get("m1_reason") != "sibling_violation":
                raise
            row["status"] = "m1_cancelled"
        except Exception as exc:
            row.update(status="unexpected_error", error=repr(exc))
        finally:
            if response is not None:
                response.close()
            row.pop("_response", None)
            row.update(end_ns=time.monotonic_ns(), received_tokens=received, text="".join(parts))

    async def warmup(self):
        rows = [dict(label=f"warmup_{i}", output_budget=16) for i in range(16)]
        await asyncio.gather(*(self.request(row, f"{i:04d} " + "Warm up this CUDA replica. " * 90)
                               for i, row in enumerate(rows)))
        save(self.path / "warmup.json", rows)
        require(all(row["status"] == "completed" for row in rows), "Warmup failed")
        warm_ids = {row["request_id"] for row in rows}
        engines = {event["engine"] for event in log_rows(self.path / "gateway.log")
                   if event.get("message") == "REQUEST_FINISH" and event["request_id"] in warm_ids}
        require(engines == set(range(4)), f"Warmup reached replicas {engines}")
        for replica in range(4):
            async with self.http.post(f"http://127.0.0.1:{BASE_PORT + replica}/reset_prefix_cache") as response:
                response.raise_for_status()
        resets = [[row for row in log_rows(self.path / f"engine_{i}.log", "GOODPUT ")
                   if row["event"] == "reset"][-1] for i in range(4)]
        require(all(row["success"] and row["active"] == row["cached"] == 0 for row in resets), resets)

        async def applied():
            boundaries = {event["engine"]: event for event in log_rows(self.path / "gateway.log")
                          if event.get("message") == "ROUTER_KV_BOUNDARY"}
            return all(i in boundaries and boundaries[i]["step"] >= row["step"]
                       and boundaries[i]["physical"] == boundaries[i]["bs"] == boundaries[i]["waiting"] == 0
                       for i, row in enumerate(resets))
        await self.wait(applied, 15, "all four prefix reset journals applied")
        save(self.path / "cache_reset.json", resets)

    async def fixed_arrivals(self, roots, mode, rate):
        start = time.monotonic_ns() + 300_000_000
        plans = [start + round(index / rate * NS) for index in range(len(roots))]
        save(self.path / "arrival_plan.json", dict(rate=rate, planned_ns=plans))
        await asyncio.gather(*(TaskRun(self, str(root["workflow_id"]), root, mode, plan).run()
                               for root, plan in zip(roots, plans)))

    async def refill(self, roots, active):
        start = time.monotonic_ns()
        counter = iter(range(1_000_000))
        save(self.path / "calibration_plan.json", dict(
            active=active, start_ns=start, refill_seconds=120, windows_seconds=[[30, 60], [60, 90]]))

        async def slot():
            while time.monotonic_ns() < start + 120 * NS:
                index = next(counter)
                task = await TaskRun(self, f"cal{index}", roots[index % len(roots)], "off").run()
                require(task["completed"], task)
        await asyncio.gather(*(slot() for _ in range(active)))
        return start

    def gateway(self):
        return list(log_rows(self.path / "gateway.log"))

    def engine_logs(self):
        return [list(log_rows(self.path / f"engine_{i}.log", "GOODPUT ")) for i in range(4)]

    async def drain(self):
        async def drained():
            health = []
            for i in range(4):
                async with self.http.get(f"http://127.0.0.1:{BASE_PORT + i}/health", timeout=3) as response:
                    health.append(response.status == 200)
            boundaries = {row["engine"]: row for row in self.gateway()
                          if row.get("message") == "ROUTER_KV_BOUNDARY"}
            return all(health) and len(boundaries) == 4 and all(
                row["valid"] and row["bs"] == row["waiting"] == row["all_tokens"] ==
                row["prefill"] == row["active"] == row["exceptions"] == 0
                for row in boundaries.values())
        await self.wait(drained, 30, "all engine and router requests drained")
        gpu_query(self.path / "gpu_after.json", self.args.gpus)


def audit_group(group):
    requests = list(log_rows(group.path / "requests.jsonl"))
    tasks = list(log_rows(group.path / "tasks.jsonl"))
    events = group.gateway()
    by_label = {row["run_request"]: row["request_id"] for row in events
                if row.get("message") == "GOODPUT_REQUEST"}
    by_request = {row["request_id"]: row["engine"] for row in events
                  if row.get("message") == "DECISION"}
    finishes = {row["request_id"]: row for row in events if row.get("message") == "REQUEST_FINISH"}
    acks = {row["request_id"]: row for row in events if row.get("message") == "GOODPUT_STOP_ACK"}
    decisions = {row["request_id"]: row for row in events if row.get("message") == "M2_DECISION"}
    native_stops = {}
    for replica, engine_events in enumerate(group.engine_logs()):
        ids = {row["internal_id"]: row["request_id"] for row in engine_events if row["event"] == "identity"}
        for event in engine_events:
            if event["event"] == "native_stop":
                native_stops[ids[event["internal_id"]]] = dict(event, replica=replica)

    errors = [row for row in events if row.get("level") == "ERROR" or row.get("message") == "BACKEND_FAULT"]
    for replica in range(4):
        for line in (group.path / f"engine_{replica}.log").read_text().splitlines():
            if re.search(r"\bERROR\b|CUDA out of memory|EngineCore.*died", line):
                errors.append(dict(replica=replica, error=line))
    reconciled = []
    stop_samples = []
    route_counts = Counter()
    replicas = {}
    healthy = {task["task_id"] for task in tasks if task["all_slo"]}
    for row in requests:
        request_id = row.get("request_id", by_label.get(row["label"]))
        if row["status"] == "unexpected_error":
            errors.append(dict(request=row["label"], error=row["error"]))
        replica = by_request.get(request_id)
        if row["status"] == "completed":
            if request_id not in finishes or finishes[request_id]["generated_tokens"] != row["output_budget"]:
                errors.append(dict(request=row["label"], error="missing fixed-budget engine finish"))
        if replica is not None:
            replicas.setdefault(row["task_id"], set()).add(replica)
        decision = decisions.get(request_id)
        if group.policy == "lmetric-m2" and replica is not None:
            if decision is None or decision["engine"] != replica:
                errors.append(dict(request=row["label"], error="missing M2 decision"))
            else:
                route_counts[decision["decision"]] += 1
        stop = native_stops.get(request_id)
        if stop:
            applied_ms = (stop["applied_ns"] - row.get("close_ns", stop["applied_ns"])) / 1e6
            if (row["status"] != "m1_cancelled" or applied_ms < 0 or request_id not in acks
                    or stop["replica"] != replica or stop["generated_tokens"] >= row["output_budget"]):
                errors.append(dict(request=row["label"], error="unreconciled native abort", native=stop))
            else:
                stop_samples.append(dict(request_id=request_id, task_id=row["task_id"], node=row["node"],
                    replica=replica, latency_ms=applied_ms,
                    generated_tokens=stop["generated_tokens"], output_budget=row["output_budget"]))
        elif row["status"] == "m1_cancelled" and replica is not None and request_id not in finishes:
            errors.append(dict(request=row["label"], error="dispatched cancellation lacks backend terminal state"))
        if "sent_ns" not in row:
            continue
        first, last = row.get("first_token_ns"), row.get("last_token_ns")
        close = row.get("close_ns", row["end_ns"])
        violation = row.get("violation")
        if violation is None and row["status"] == "m1_cancelled":
            if first is None and close - row["sent_ns"] >= TTFT:
                violation = "ttft"
            elif first is not None and last is None and close - first >= (row["output_budget"] - 1) * TPOT:
                violation = "tpot"
        reconciled.append(dict(label=row["label"], task_id=row["task_id"], request_id=request_id,
            engine=replica, status=row["status"], violation=violation,
            first_observed_ms=(first - row["sent_ns"]) / 1e6 if first is not None else None,
            first_censored_lower_ms=(close - row["sent_ns"]) / 1e6
                if first is None else None,
            mean_tpot_ms=(last - first) / ((row["output_budget"] - 1) * 1e6)
                if last is not None and first is not None else None,
            m2=decision))
    for request_id, stop in native_stops.items():
        if not any(row["request_id"] == request_id for row in reconciled):
            errors.append(dict(error="unmatched native abort", request_id=request_id, native=stop))

    save(group.path / "reconciled.json", reconciled)
    save(group.path / "native_stops.json", stop_samples)
    save(group.path / "unexpected_errors.json", errors)
    censored = [row["first_censored_lower_ms"] for row in reconciled if row["first_observed_ms"] is None]
    observed = [row["first_observed_ms"] for row in reconciled if row["first_observed_ms"] is not None]
    lower95 = percentile(observed + censored)
    upper95 = percentile(observed + [math.inf] * len(censored))
    if upper95 == math.inf:
        upper95 = None
    evaluable = sum(row["status"] == "completed" or row["violation"] is not None for row in reconciled)
    completed = [row for row in tasks if row["completed"]]
    starts = sorted(row["sent_ns"] for row in requests if row["node"] == "planner" and "sent_ns" in row)
    actual_rate = (len(starts) - 1) * NS / (starts[-1] - starts[0]) if len(starts) > 1 else None
    group_summary = dict(tasks=len(tasks), actual_rate=actual_rate, all_slo=len(healthy), joint_slo=sum(row["joint_slo"] for row in tasks),
        completed=len(completed), violations=sum(row["violation"] is not None for row in reconciled),
        evaluable=evaluable, sent=len(reconciled), ttft_censored=len(censored),
        observed_ttft_p95_ms=percentile(observed), all_ttft_p95_lower_ms=lower95, all_ttft_p95_upper_ms=upper95,
        healthy_ttft_p95_ms=percentile([row["first_observed_ms"] for row in reconciled
                                        if row["task_id"] in healthy and row["first_observed_ms"] is not None]),
        one_replica=sum(len(replicas.get(row["task_id"], ())) == 1 for row in completed),
        blocked=sum(row["status"] == "m1_blocked" for row in requests),
        cancelled=sum(row["status"] == "m1_cancelled" for row in requests),
        routes=dict(route_counts), unexpected_errors=len(errors),
        native_stop_count=len(stop_samples), native_decode_stops=sum(row["generated_tokens"] > 0 for row in stop_samples),
        native_stop_p50_ms=percentile([row["latency_ms"] for row in stop_samples], 0.5),
        native_stop_p95_ms=percentile([row["latency_ms"] for row in stop_samples]))
    save(group.path / "summary.json", group_summary)
    require(not errors, f"{len(errors)} unexpected events in {group.path / 'unexpected_errors.json'}")
    return group_summary


def check_m2(group):
    decisions = {}
    candidates = {}
    for event in group.gateway():
        if event.get("message") == "M2_CANDIDATE":
            # Capture again on a discarded admission attempt.
            pool = candidates.setdefault(event["request_id"], {})
            pool[event["engine"]] = event
        elif event.get("message") == "M2_DECISION":
            decisions[event["request_id"]] = event
    for request_id, decision in decisions.items():
        pool = list(candidates[request_id].values())
        deepest = max(candidate["hit_blocks"] for candidate in pool)
        safe = [c for c in pool if c["ttft_ms"] <= 250]
        pack = [c for c in safe if c["hit_blocks"] == deepest and deepest > 0]
        expected = "pack" if pack else ("split" if deepest else "cold") if safe else "fallback"
        choices = pack or safe or pool
        best = min(choices, key=lambda c: (
            c["queue_ms"] + c["miss_ms"], -c["hit_blocks"], c["engine"]))
        require((decision["decision"], decision["engine"]) == (expected, best["engine"]), decision)
    samples = [row for row in json.loads((group.path / "reconciled.json").read_text()) if row["m2"]]
    guarded = [row for row in samples if row["m2"]["ttft_ms"] <= 250]
    observed = [row for row in samples if row["first_observed_ms"] is not None]
    misses = [row for row in guarded if (row["first_observed_ms"] is not None
              and row["first_observed_ms"] > 250) or row["violation"] == "ttft"]
    unknown = [row for row in guarded if row["first_observed_ms"] is None and row["violation"] != "ttft"]
    eligible = len(guarded) - len(unknown)
    stats = dict(routes=len(samples), guarded=eligible, missed=len(misses), censored=len(unknown),
        observed_underprediction_p95_ms=percentile([row["first_observed_ms"] - row["m2"]["ttft_ms"]
                                                  for row in observed]))
    save(group.path / "m2_gate.json", stats)
    require(eligible and len(misses) <= 0.05 * eligible, f"M2 TTFT guard failed in {group.path}: {stats}")


def fit_m2(groups, path):
    import numpy as np
    from scipy.optimize import nnls

    features, ttft = [], []
    for group in groups:
        events = group.gateway()
        candidates = {(row["request_id"], row["engine"]): row for row in events
                      if row.get("message") == "CANDIDATE"}
        misses = {row["request_id"]: row["new_tokens"] for row in events if row.get("message") == "DECISION"}
        for row in json.loads((group.path / "reconciled.json").read_text()):
            prediction = candidates[(row["request_id"], row["engine"])]
            miss = misses[row["request_id"]]
            features.append([1, prediction["waiting"], max(0, prediction["bs"] - prediction["waiting"]),
                             max(0, prediction["prefill"]) + miss])
            ttft.append(row["first_observed_ms"])
    features, ttft = np.asarray(features), np.asarray(ttft)
    # Scale token counts for the fit and enforce a strictly positive marginal
    # prefill cost, including if hot-cache observations dominate calibration.
    features[:, 3] /= 1000
    prefill_floor_ms = 1.0  # 1 ms per 1000 uncached tokens
    train = np.arange(ttft.size) % 5 != 0
    # Limit the leverage of heavily queued samples on the low-latency guard.
    weights = 1 / np.maximum(ttft[train], 250)
    cost, _ = nnls(features[train] * weights[:, None],
                   (ttft[train] - prefill_floor_ms * features[train, 3]) * weights)
    cost[3] += prefill_floor_ms
    reference = json.loads(B5.read_text())
    factor = reference["route_safety_factor"]
    residual = ttft[~train] - factor * (features[~train] @ cost)
    guard_holdout = (~train) & (factor * (features @ cost) <= 250)
    if guard_holdout.any():
        residual = ttft[guard_holdout] - factor * (features[guard_holdout] @ cost)
    margin = max(reference["route_safety_margin_us"] / 1000, percentile(residual.tolist()))
    keys = ("intercept_ms", "waiting_ms", "active_ms", "prefill_token_ms")
    cost[3] /= 1000
    save(path, dict(zip(keys, cost.tolist()), margin_ms=margin, safety_factor=factor))
    save(path.with_name("m2_fit.json"), dict(
        sources=[str(group.path.relative_to(path.parent)) for group in groups],
        train_count=int(train.sum()), holdout_count=int((~train).sum()),
        guard_holdout_count=int(guard_holdout.sum()),
        holdout_positive_error_p95_ms=percentile(residual.tolist()),
        reference=str(A_CALIBRATION.relative_to(ROOT)), params=json.loads(path.read_text())))


@asynccontextmanager
async def session(args, path, policy, gpus, bins, cost=None):
    group = Group(args, path, policy, gpus, bins / policy, cost)
    print(f"Starting {path.name}", flush=True)
    async with AsyncExitStack() as stack:
        await group.start(stack)
        await group.warmup()
        yield group


def read_roots():
    path = ARCHIVE / "root_tasks.json"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == ROOT_SHA256, "Archived roots differ")
    roots = json.loads(path.read_text())
    require([root["workflow_id"] for root in roots] == list(range(64)), "Expected 64 frozen task IDs")
    return roots


def verify_model():
    manifest = json.loads(MODEL_INTEGRITY.read_text())
    require(manifest["passed"] and manifest["dtype"] == "BF16" and manifest["shards"] == 8, manifest)
    for file in manifest["files"]:
        require((MODEL / file["name"]).stat().st_size == file["bytes"], f"Weight manifest mismatch: {file['name']}")
    return dict(model=str(MODEL), pinned_revision=manifest["revision"], weights_bytes=manifest["tensor_bytes"],
                integrity_archive=str(MODEL_INTEGRITY.relative_to(ROOT)))


def build_routers(out):
    bins = out / "bins"
    bins.mkdir()
    for policy in ("lmetric-q", "lmetric-m2"):
        command = ["cargo", "+1.88.0", "build", "--release", "--locked", "-p", "router", "-j", "6",
                   "--no-default-features", "--features", f"{FEATURES},{policy}"]
        append(out / "build_commands.jsonl", command)
        with (out / f"{policy}_release.log").open("x") as log:
            subprocess.run(command, cwd=ROOT / "blitz-router", stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=1800)
        shutil.copy2(ROOT / "blitz-router/target/release/router", bins / policy)
        with (bins / policy).open("rb") as binary:
            append(out / "binary_sha256.jsonl", {policy: hashlib.file_digest(binary, "sha256").hexdigest()})
    return bins


def assess_capacity(group, start, active):
    lo, hi = start + 30 * NS, start + 90 * NS
    tasks = [task for task in log_rows(group.path / "tasks.jsonl")
             if task["completed"] and lo <= task["end_ns"] < hi]
    wait_fractions = []
    for rows in group.engine_logs():
        steps = [row for row in rows if row["event"] == "step" and lo <= row["ns"] < hi]
        wait_fractions.append(sum(row["waiting"] > 0 for row in steps) / len(steps) if steps else 0)
    window_counts = [sum(task["end_ns"] < start + 60 * NS for task in tasks),
                     sum(task["end_ns"] >= start + 60 * NS for task in tasks)]
    capacity = dict(tasks_per_second=len(tasks) / 60, active=active,
                    completed_half_window_counts=window_counts, waiting_fraction_by_replica=wait_fractions,
                    saturated=len(tasks) >= 12 and all(fraction >= 0.5 for fraction in wait_fractions),
                    source=group.path.name)
    save(group.path / "capacity.json", capacity)
    return capacity


async def experiment(args, out, info):
    info.update(verify_model())
    save(out / "environment.json", info)
    gpus, processes = gpu_query(out / "gpu_preflight.json", args.gpus)
    info["gpus"] = gpus
    save(out / "environment.json", info)
    require(all(gpu["uuid"] not in processes for gpu in gpus), "Selected GPU owns a compute process")
    roots = read_roots()
    bins = build_routers(out)

    for active in (24, 48):
        async with session(args, out / f"calibration_{active}", "lmetric-q", gpus, bins) as cal:
            start = await cal.refill(roots, active)
            await cal.drain()
            audit_group(cal)
            capacity = assess_capacity(cal, start, active)
        if capacity["saturated"]:
            break
    require(capacity["saturated"], "Could not establish sustained four-replica saturation")
    rates = {percent: percent / 100 * capacity["tasks_per_second"] for percent in FRACTIONS}
    save(out / "capacity.json", dict(capacity, tier_rates_tasks_per_second=rates))
    cost = out / "m2_cost.json"
    smoke_groups = []
    for index, (label, policy, mode) in enumerate(POLICIES):
        async with session(args, out / f"smoke_80_{index}", policy, gpus, bins,
                           cost if policy == "lmetric-m2" else None) as group:
            await group.fixed_arrivals(roots[:16], mode, rates[80])
            await group.drain()
            summary = audit_group(group)
            if policy == "lmetric-m2":
                check_m2(group)
            save(group.path / "group.json", dict(summary, label=label, load_pct=80, rate=rates[80]))
            smoke_groups.append(summary)
        if index == 0:
            fit_m2([cal, group], cost)
    require(all(summary["native_stop_count"] for summary in smoke_groups[2:]),
            "Each M1 smoke group needs a native cancellation acknowledgement")
    require(sum(summary["native_decode_stops"] for summary in smoke_groups[2:]),
            "Smoke test needs a native abort after decode started")
    require(sum(summary["routes"].get("pack", 0) for summary in smoke_groups[1::2]),
            "Smoke test did not exercise Pack")
    save(out / "smoke_gate.json", dict(passed=True, groups=smoke_groups))
    if args.smoke_only:
        return

    for percent in FRACTIONS:
        for index, (label, policy, mode) in enumerate(POLICIES):
            async with session(args, out / f"full_{percent}_{index}", policy, gpus, bins,
                               cost if policy == "lmetric-m2" else None) as group:
                await group.fixed_arrivals(roots, mode, rates[percent])
                await group.drain()
                summary = audit_group(group)
                save(group.path / "group.json", dict(summary, label=label, load_pct=percent, rate=rates[percent]))
            report(out)


def p95_text(row):
    lower, upper = row["all_ttft_p95_lower_ms"], row["all_ttft_p95_upper_ms"]
    if lower is None:
        return "—"
    if upper is None:
        return f"≥{lower:.2f}"
    if lower == upper:
        return f"{lower:.2f}"
    return f"[{lower:.2f}, {upper:.2f}]"


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def fmt_rate(value):
    return "—" if value is None else f"{value:.6f}"


def report(out, failure=None):
    groups = {path.parent.name: json.loads(path.read_text()) for path in out.glob("*/group.json")}
    info = json.loads((out / "environment.json").read_text())
    rates = {}
    if (out / "capacity.json").exists():
        rates = json.loads((out / "capacity.json").read_text())["tier_rates_tasks_per_second"]
    complete_groups = sum(key.startswith("full_") for key in groups)
    status = f"全量矩阵完成 {complete_groups}/16 组"
    lines = ["# 四卡六节点真机实验", "", f"**{status}。**", ""]
    if failure:
        lines.extend([f"运行终止于 {failure}。见 [原始错误](run_error.json)。", ""])
    gpu_names = ", ".join(f"{gpu['index']} {gpu['name']} {gpu['memory_total_mib']} MiB"
                          for gpu in info.get("gpus", [])) or "未能取得 CUDA GPU 列表"
    lines.extend([
        "## 环境与接线", "",
        f"- {gpu_names}。[GPU 检查](gpu_preflight.json)",
        f"- 计划使用 Qwen2.5-14B-Instruct BF16，四个独立 TP=PP=DP=1 实例。显存利用率参数 "
        f"{PROFILE['gpu_memory_utilization']}，每副本最多 {PROFILE['max_num_seqs']} 个序列，"
        f"每批 {PROFILE['max_num_batched_tokens']} token，上下文 {PROFILE['max_model_len']}，"
        f"KV block {PROFILE['block_size']} token。[环境参数](environment.json)",
        "- 历史归档使用 7B。14B 四档按同机 LMetric 闭环饱和窗口完成吞吐重新标定。"
        f"四档计划 tasks/s 为 {', '.join(f'{p}% = {r:.6f}' for p, r in rates.items()) or '待标定'}。",
        "- 真机方案配置 M2 的 TTFT 守门路由，暂未启用引擎侧 KV 驱逐提示。"
        "组间重启四个副本，预热后验证原生与路由端缓存清空。",
    ])
    if rates:
        lines.append("- [饱和窗口与四档计划到达率](capacity.json)")
    checked = list(out.glob("*/unexpected_errors.json"))
    stops = [row for p in out.glob("*/native_stops.json") for row in json.loads(p.read_text())]
    errors = sum(len(json.loads(p.read_text())) for p in checked) if checked else None
    latency = [row["latency_ms"] for row in stops]
    lines.append(f"- M1 原生提前中止 {len(stops) if checked else '待测'} 个。客户端关闭到调度器移除 "
                 f"P50/P95 为 {fmt(percentile(latency, .5))}/{fmt(percentile(latency))} ms。"
                 f"已核查组的非预期事件数为 {errors if errors is not None else '待测'}。")
    if (out / "smoke_gate.json").exists():
        lines.append("- 四种组合各跑 16 个配对冒烟任务，检查结果见 [smoke_gate.json](smoke_gate.json)。")
    lines.extend(["", "## 真机主表", "",
        "| 负载 | 策略 | 六节点全达标 (/64) | 25s E2E 联合达标 (/64) | 最终完成 (/64) | 单请求违约率 | 健康任务 TTFT P95 (ms) | 全部请求 TTFT P95 (ms) | 单卡任务占比 | M1 拦截未发/取消在飞数 | M2 Pack/Split/Fallback 占比 | 实际 tasks/s | 原始日志 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for percent in FRACTIONS:
        for index, (label, _, _) in enumerate(POLICIES):
            key = f"full_{percent}_{index}"
            row = groups.get(key)
            if row is None:
                lines.append(f"| {percent}% | {label} | — | — | — | — | — | — | — | — | — | — | — |")
                continue
            total_routes = sum(row["routes"].values())
            mix = "/".join(f"{row['routes'].get(k, 0) / total_routes:.1%}"
                           for k in ("pack", "split", "fallback")) if total_routes else "—"
            violation = f"{row['violations'] / row['evaluable']:.1%}" if row["evaluable"] else "—"
            one_replica = f"{row['one_replica'] / row['completed']:.1%}" if row["completed"] else "—"
            lines.append(f"| {percent}% | {label} | {row['all_slo']} | {row['joint_slo']} | {row['completed']} | "
                         f"{violation} ({row['evaluable']}/{row['sent']} 可判定) | {fmt(row['healthy_ttft_p95_ms'])} | "
                         f"{p95_text(row)} | {one_replica} | {row['blocked']}/{row['cancelled']} | {mix} | "
                         f"{fmt_rate(row['actual_rate'])} | [客户端]({key}/requests.jsonl) · [路由]({key}/gateway.log) · "
                         f"[中止]({key}/native_stops.json) |")
    lines.extend(["",
        "违约率以已确认违约或完整返回的请求为分母。全部请求的 TTFT P95 对未见首 token 的连接按断开时刻右删失，"
        "区间和下界保留统计不确定性。单卡占比以完整六节点任务为分母。M2 比例的分母含 cold。", "",
        "## Sim-to-Real", "",
        "CPU 归档保留 LB 策略和 Sticky 策略两个参考口径。B.5 的 +M1+M2 使用 Demote，真机组合使用 Cancel。"
        "CPU 冻结了 80% prompt 轨迹，沿用原 7B 到达率。真机从冻结根任务和实际父输出生成子 prompt，使用 14B 重新标定。"
        f" [B.5 原始六节点数据]({os.path.relpath(B5, out)})", "",
        "| 负载 | 策略 | B.5 LB 六节点/联合 | B.5 Sticky 六节点/联合 | 真机六节点/联合 |",
        "| --- | --- | --- | --- | --- |",
    ])
    cpu = {(row["load_pct"], row["label"], row["baseline"]): row for row in json.loads(B5.read_text())["runs"]}
    for percent in FRACTIONS:
        for index, label in ((0, "Baseline"), (2, "+M1-Cancel"), (3, "+M1+M2")):
            sim_cells = []
            for baseline in ("Baseline-LB", "Baseline-Sticky"):
                row = cpu[(percent, label, baseline)]
                sim_cells.append(f"{row['goodput_count']}/{row['joint_met_count']}")
            row = groups.get(f"full_{percent}_{index}")
            real = f"{row['all_slo']}/{row['joint_slo']}" if row else "—"
            lines.append(f"| {percent}% | {POLICIES[index][0]} | {' | '.join(sim_cells)} | {real} |")
    lines.extend(["", "B.5 两个路由口径下，M1-Cancel 在四档均提高六节点达标数。"])
    paired = [p for p in FRACTIONS if all(f"full_{p}_{i}" in groups for i in (0, 2, 3))]
    for percent in paired:
        baseline, cancel, both = (groups[f"full_{percent}_{i}"] for i in (0, 2, 3))
        one = cancel["all_slo"] - baseline["all_slo"]
        two = both["all_slo"] - cancel["all_slo"]
        lines.append(f"- {percent}% 真机 M1 相对 LMetric 为 {one:+d}/64，叠加 M2 为 {two:+d}/64。"
                     f"单开 M1 原生中止 {cancel['native_stop_count']} 个，组合的路由决策为 {both['routes']}。"
                     f" [M1 逐请求数据](full_{percent}_2/reconciled.json) · [组合逐请求数据](full_{percent}_3/reconciled.json)")
    if len(paired) < 4:
        lines.append("真机结果缺失的档位无法判断趋势是否复现或归因真机偏差。")
    fence = chr(96) * 3
    lines.extend(["", "## 复现", "",
        "在四张空闲的 NVIDIA GPU 上运行。引擎 Python 需要能导入包含 LMetric KV journal 的 CUDA 版 vLLM。",
        "", fence + "bash", "cd /root/lmetric-repro",
        info["command"], fence, "",
        "[运行参数](environment.json) · [历史方法]("
        f"{os.path.relpath(ARCHIVE / 'method.json', out)}) · [历史模型和启动参数]("
        f"{os.path.relpath(ARCHIVE / 'intended_config.json', out)})",
    ])
    (out / "four_gpu_report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs=4, type=int, default=(0, 1, 2, 3))
    parser.add_argument("--python", type=Path, default=Path(sys.executable),
                        help="Python environment containing the journal-enabled CUDA vLLM build")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.gpus)) != 4 or min(args.gpus) < 0:
        parser.error("--gpus must contain four distinct nonnegative CUDA device indices")
    args.python = args.python.absolute()
    out = ROOT / "results" / f"task_goodput_4gpu_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out.mkdir()
    print(out, flush=True)
    info = dict(command=shlex.join([sys.executable, *sys.argv]), profile=PROFILE,
                root_tasks=str(ARCHIVE / "root_tasks.json"), root_sha256=ROOT_SHA256,
                archive_model=json.loads((ARCHIVE / "intended_config.json").read_text())["model"],
                policy_features=FEATURES, ttft_ms=250, mean_tpot_ms=80, e2e_ms=25_000)
    save(out / "environment.json", info)
    try:
        asyncio.run(experiment(args, out, info))
    except (Exception, KeyboardInterrupt) as exc:
        save(out / "run_error.json", {"class": type(exc).__name__, "error": str(exc)})
        report(out, type(exc).__name__)
        raise
    report(out)


if __name__ == "__main__":
    main()
