#!/usr/bin/env python3
"""Manage the CPU fixture, or run the guarded Ascend six-node experiment."""
import argparse
import asyncio
from contextlib import AsyncExitStack
import json
from math import ceil
from pathlib import Path
import os
import re
import signal
import socket
from statistics import mean, median
import subprocess
import sys
import time

import aiohttp

from run_six_node_4npu_goodput import LOADS, ROOT, STATUSES_ERROR, TPOT, Workflow, read_roots, run_group

SCRIPTS = ROOT / "scripts"
MODEL = Path("/models/Qwen2.5-14B-Instruct")
MODEL_NAME = "local-qwen25-14b"
MILESTONES = ROOT / "go/slo-aware-agent-serving/results"
PROFILE = dict(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
               max_model_len=8192, max_num_seqs=8, max_num_batched_tokens=2048,
               gpu_memory_utilization=0.92, num_gpu_blocks_override=1056, block_size=128)
ZERO_FIELDS = ("bs", "waiting", "all_tokens", "prefill", "active", "exceptions")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def records(path, prefix=""):
    with path.open() as stream:
        for line in stream:
            if line.startswith(prefix + "{") and line.endswith("\n"):
                yield json.loads(line[len(prefix):])


def loopback(port):
    return f"http://127.0.0.1:{port}"


def ports_free(ports):
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))


def smi(*args):
    return subprocess.run(["npu-smi", "info", *args], check=True,
                          capture_output=True, text=True, timeout=15).stdout


async def stop_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(proc.wait(), 12)
    except TimeoutError:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await asyncio.wait_for(proc.wait(), 5)


class Session:
    def __init__(self, args, stack, path, policy, cost, mock, transport, physical=None):
        self.args, self.stack, self.path = args, stack, path
        self.policy, self.cost, self.mock = policy, cost, mock
        self.transport, self.physical = transport, physical
        self.engines = [loopback(args.engine_base_port + i) for i in range(4)]
        self.gateway = loopback(args.router_port)
        self.processes = []

    async def launch(self, command, path, env):
        with path.open("xb") as log:
            proc = await asyncio.create_subprocess_exec(
                *map(str, command), cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        self.processes.append(proc)
        self.stack.push_async_callback(stop_group, proc)

    async def wait(self, condition, description, seconds=30):
        deadline = time.monotonic() + seconds
        while time.monotonic() <= deadline:
            require(all(proc.returncode is None for proc in self.processes),
                    f"Worker exited while waiting for {description}. See {self.path}")
            result = await condition()
            if result:
                return result
            await asyncio.sleep(0.1)
        raise TimeoutError(f"{description}. See {self.path}")

    async def healthy(self, base):
        try:
            async with self.http.get(base + "/health") as response:
                return response.status == 200
        except (aiohttp.ClientError, TimeoutError):
            return False

    def router_records(self, message=None):
        return [r for r in records(self.path / "router.log")
                if message is None or r.get("message") == message]

    def engine_records(self, i, event=None):
        return [r for r in records(self.path / f"engine_{i}.log", "" if self.mock else "GOODPUT ")
                if event is None or r["event"] == event]

    async def start(self):
        self.path.mkdir()
        started = time.monotonic()
        self.http = await self.stack.enter_async_context(
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)))
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   TOKIO_WORKER_THREADS="4", RAYON_NUM_THREADS="2", NO_COLOR="1",
                   LMETRIC_REQUIRE_KV_JOURNAL="1", LMETRIC_GOODPUT_ABORT="1",
                   LMETRIC_GOODPUT_CANCEL_TRANSPORT=self.transport,
                   VLLM_LMETRIC_CONTEXT_LIMIT=str(PROFILE["max_model_len"]),
                   LOG_LEVEL="info,scheduling=debug,request_timing=debug,cache_tracking=off")
        engine_env = dict(env, VLLM_LMETRIC_EVENTS="1", VLLM_LMETRIC_KV_EVENTS="1",
                          VLLM_SERVER_DEV_MODE="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                          PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT / "engines/vllm"), os.getenv("PYTHONPATH")))))
        commands = []
        for i in range(4):
            port = self.args.engine_base_port + i
            if self.mock:
                command = [sys.executable, SCRIPTS / "mock_4npu_sse_backend.py",
                           "--port", port, "--replica", i]
                if i == 0:
                    command += ["--hot-ms", 410, "--hot-first-every", 5]
                replica_env = env
            else:
                command = [sys.executable, "-u", SCRIPTS / "launch_six_node_4npu_engine.py",
                           "--model", MODEL, "--served-model-name", MODEL_NAME,
                           "--host", "127.0.0.1", "--port", port, "--dtype", "bfloat16",
                           "--enforce-eager", "--no-async-scheduling", "--enable-prefix-caching",
                           "--enable-chunked-prefill", "--generation-config", "vllm",
                           "--override-generation-config", '{"temperature":0}']
                for key, value in PROFILE.items():
                    command += ["--" + key.replace("_", "-"), value]
                replica_env = dict(engine_env, ASCEND_RT_VISIBLE_DEVICES=str(i))
            commands.append(list(map(str, command)))
            await self.launch(command, self.path / f"engine_{i}.log", replica_env)

        async def engines_healthy():
            return all(await asyncio.gather(*(self.healthy(base) for base in self.engines)))

        await self.wait(engines_healthy, "four engine health checks", self.args.startup_timeout)
        if not self.mock:
            self.verify_profiles()
        clients = self.path / "clients.json"
        save(clients, self.engines)
        if self.cost:
            env["LMETRIC_M2_COST"] = str(self.cost)
        command = [self.args.bins / self.policy, "--client-config", clients,
                   "--hostname", "127.0.0.1", "--port", self.args.router_port,
                   "--tokenizer-name", self.args.tokenizer, "--use-tokenizer", "--json-output",
                   "--model-name", MODEL_NAME, "--kvcache-block-size", PROFILE["block_size"],
                   "--max-concurrent-requests", 256, "--max-best-of", 1, "--validation-workers", 2,
                   "--max-input-length", PROFILE["max_model_len"] - 1,
                   "--max-total-tokens", PROFILE["max_model_len"], "--chat-template-mode", "none"]
        save(self.path / "commands.json", dict(engines=commands, router=list(map(str, command)),
                                              cancel_transport=self.transport))
        await self.launch(command, self.path / "router.log", env)
        await self.wait(lambda: self.healthy(self.gateway), "router health")
        if not self.mock:
            async def subscribed():
                return all(self.engine_records(i, "subscribed") for i in range(4))

            await self.wait(subscribed, "four engine journal subscriptions")
        await self.reset(self.path / "initial_reset.json", fresh=not self.mock)
        if not self.mock:
            await self.warmup()
            await self.reset(self.path / "warmup_reset.json")
        ready = time.monotonic()
        save(self.path / "startup.json", dict(started_at=started, ready_at=ready, elapsed_seconds=ready - started))

    async def warmup(self):
        async def send(i):
            url = self.gateway + "/v1/chat/completions"
            work = Workflow(None, f"warmup-{i}", "none", self.http, url, MODEL_NAME)
            row = dict(label=f"warmup-{i}", node="warmup", output_budget=16)
            await work.request(row, f"Kernel warmup sample {i:04d}: " + "continue the example " * 140)
            require(row["status"] == "completed", f"Kernel warmup failed: {row}")
            return row

        warmups = await asyncio.gather(*(send(i) for i in range(8)))
        ids = {row["request_id"] for row in warmups}
        replicas = {r["engine"] for r in self.router_records("DECISION") if r["request_id"] in ids}
        require(replicas == set(range(4)), f"Warmup coverage: {replicas}")
        save(self.path / "warmup.json", warmups)

    def verify_profiles(self):
        state = smi()
        (self.path / "npu_loaded.txt").write_text(state)
        processes = re.findall(r"^\|\s*(\d+)\s+0\s*\|\s*(\d+)\s*\|[^|]*\|[^|]*\|\s*(\d+)\s*\|",
                               state, re.MULTILINE)
        profiles = []
        for index, physical in enumerate(self.physical):
            profile, = self.engine_records(index, "profile")
            expected = {key: val for key, val in PROFILE.items()
                        if key not in {"num_gpu_blocks_override", "block_size"}}
            expected.update(model=str(MODEL), dtype="torch.bfloat16", blocks=PROFILE["num_gpu_blocks_override"],
                            scheduler_block_size=128, hash_block_size=128, eager=True,
                            async_scheduling=False, batch_queue_size=1, protocol="request-kv-v1")
            require(all(profile.get(key) == value for key, value in expected.items()), profile)
            bound = [int(card) for card, host, container in processes
                     if str(profile["pid"]) in (host, container)]
            require(bound == [physical], f"Replica {index} PID {profile['pid']} physical binding {bound}, expected {physical}")
            profiles.append(profile)
        require(len({profile["epoch"] for profile in profiles}) == 4, "Engine epochs must be independent")
        save(self.path / "profiles.json", profiles)

    async def settled(self, after=None, empty=False):
        latest = {r["engine"]: r for r in self.router_records("ROUTER_KV_BOUNDARY")}
        require(all(r["valid"] for r in latest.values()), f"Invalid router ledger at {self.path}")
        return latest if len(latest) == 4 and all(
            all(r[key] == 0 for key in ZERO_FIELDS)
            and (not empty or r["physical"] == 0)
            and (not after or r["step"] > after[i])
            for i, r in latest.items()) else None

    async def reset(self, proof, fresh=False):
        # A new real EngineCore queues its initial empty marker until the first
        # explicit reset. Later resets always wait for the previous group to drain.
        previous = {} if fresh else await self.wait(self.settled, "four idle router ledgers", 90)

        async def reset_engine(base):
            async with self.http.post(base + "/reset_prefix_cache", timeout=30) as response:
                response.raise_for_status()

        await asyncio.gather(*(reset_engine(base) for base in self.engines))
        after = {i: row["step"] for i, row in previous.items()}
        current = await self.wait(lambda: self.settled(after, empty=True),
                                  "four acknowledged empty cache ledgers", 60)
        if not self.mock:
            for i, row in current.items():
                engine = self.engine_records(i, "reset")[-1]
                require(engine["success"] and engine["active"] == 0 and engine["cached"] == 0
                        and row["step"] == engine["step"], f"Reset engine/router mismatch: {engine}, {row}")
        save(proof, current)

    async def replay(self, path, roots, mode, *, load=None, capacity=None, seconds=None, active=24):
        result = await run_group(url=self.gateway + "/v1/chat/completions", model=MODEL_NAME,
                                 out=path, policy=self.policy, mode=mode, roots=roots,
                                 load=load, capacity=capacity, calibration_seconds=seconds, active=active,
                                 tag=path.name, source="mock" if self.mock else "ascend", tpot_ms=self.args.tpot_ms)
        unexpected = [r for r in records(path / "requests.jsonl") if r["status"] in STATUSES_ERROR]
        require(not unexpected, f"{path}: {len(unexpected)} unexpected errors")
        sent = {r["label"] for r in records(path / "requests.jsonl") if "sent_at" in r}

        async def drained():
            events = self.router_records()
            ids = {r["request_id"] for r in events
                   if r.get("message") == "GOODPUT_REQUEST" and r["run_request"] in sent}
            terminal = {r["request_id"] for r in events
                        if r.get("message") in {"REQUEST_FINISH", "GOODPUT_STOP_ACK"}}
            if len(ids) == len(sent) and ids <= terminal:
                return await self.settled()
            return None

        await self.wait(drained, "all dispatched requests terminal and four ledgers drained", 90)
        (path / "router.log").symlink_to(self.path / "router.log")
        for i in range(4):
            (path / f"engine_{i}.log").symlink_to(self.path / f"engine_{i}.log")
        return result


async def mock_experiment(args):
    ports = [args.router_port, *range(args.engine_base_port, args.engine_base_port + 4)]
    roots = read_roots()[:16]
    # These linear costs describe the deliberately injected CPU fixture, independently of NPU calibration.
    cost = args.out / "mock_cost.json"
    save(cost, dict(intercept_ms=23, waiting_ms=210, active_ms=210,
                    prefill_token_ms=0.015, margin_ms=12, safety_factor=1.08))
    for policy in ("lmetric", "lmetric-m2"):
        ports_free(ports)
        async with AsyncExitStack() as stack:
            session = Session(args, stack, args.out / ("session-" + policy), policy, cost, True, "disconnect")
            await session.start()
            for mode in ("none", "cancel"):
                label = f"{policy}-{mode}-100"
                if mode == "cancel":
                    await session.reset(args.out / f"reset-{label}.json")
                print(f"Starting mock {label}", flush=True)
                await session.replay(args.out / label, roots, mode, load=100, capacity=1.0)
        ports_free(ports)
    save(args.out / "mock_cleanup.json", dict(ports=ports, all_rebindable=True))


def inspect_devices(path):
    listing = smi("-l")
    physical = [int(number) for number in re.findall(r"NPU ID\s*:\s*(\d+)", listing)]
    state = smi()
    require(len(set(physical)) == 4 and state.count("910B2") == 4,
            f"Expected an allocation with four 910B2 cards, found {physical}")
    require(all(f"No running processes found in NPU {i}" in state for i in physical),
            "Allocated cards must be idle.")
    path.write_text(listing + "\n" + state)
    return physical


async def probe_disconnect(session, path):
    tag = "native-disconnect-probe"
    budget = 128
    rid = None
    closed_at = None
    body = dict(model=MODEL_NAME, stream=True, max_tokens=budget, temperature=0.6,
                messages=[dict(role="user", content="Continue this numeric sequence " * 100)])
    async with session.http.post(session.gateway + "/v1/chat/completions", json=body,
                                 headers={"X-LMetric-Run-Request": tag}, timeout=30) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            chunk = json.loads(line[5:])
            rid = int(chunk["id"].rsplit("-", 1)[-1])
            delta = chunk["choices"][0]["delta"]
            if delta.get("role") is None and "content" in delta:
                closed_at = time.monotonic()
                response.close()
                break
    require(closed_at is not None, "Disconnect probe never obtained a token")

    async def native_stop():
        acknowledgements = [r for r in session.router_records("GOODPUT_STOP_ACK")
                            if r["request_id"] == rid]
        if acknowledgements:
            router, = acknowledgements
            replica = router["engine"]
            matches = [r for r in session.engine_records(replica, "stop_ack") if r["request_id"] == rid]
            if not matches:
                return None
            ack, = matches
            native, = [r for r in session.engine_records(replica, "native_stop")
                       if r["internal_id"] == ack["internal_id"]]
            require(native["step"] == ack["step"] and closed_at <= native["at"]
                    and 0 < native["generated_tokens"] < budget, f"Missing early native stop: {native}")
            return dict(request_id=rid, budget=budget, close_at=closed_at,
                        close_to_stop_ms=(native["at"] - closed_at) * 1000, native=native, engine_ack=ack,
                        router_ack=router, transport=session.transport)
        return None

    evidence = await session.wait(native_stop, "early engine stop from TCP disconnect", 15)
    save(path, evidence)


async def probe_idle(session, roots, path):
    samples = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as http:
        for i, root in enumerate(roots[:4]):
            idle = await session.wait(lambda: session.settled(empty=True), "four empty ledgers before idle probe")
            task_id = f"idle-probe-{i}"
            workflow = Workflow(root, task_id, "none", http,
                                session.gateway + "/v1/chat/completions", MODEL_NAME)
            await workflow.node("planner", ())
            row = workflow.rows["planner"]
            require(row["status"] == "completed" and row["tpot_ms"] is not None,
                    f"Idle probe failed: {row}")
            rid = row["request_id"]

            async def drained():
                finished = any(r["request_id"] == rid for r in session.router_records("REQUEST_FINISH"))
                return finished and await session.settled()

            await session.wait(drained, f"idle probe {rid} finished and all ledgers drained")
            decision, = [r for r in session.router_records("DECISION") if r["request_id"] == rid]
            fields = ("label", "request_id", "status", "http_status", "output_budget", "received_tokens",
                      "sent_at", "first_token_at", "last_token_at", "ttft_ms", "tpot_ms")
            samples.append(dict(
                {key: row[key] for key in fields},
                workflow_id=root["workflow_id"], engine=decision["engine"],
                prompt_tokens=decision["new_tokens"] + decision["predicted_hits"],
                idle_replicas={i: {key: idle[i][key] for key in ("bs", "waiting")}
                               for i in range(4)},
            ))
            await session.reset(path.with_name(f"reset-{task_id}.json"))

    stats = {}
    for metric in ("ttft_ms", "tpot_ms"):
        values = sorted(row[metric] for row in samples)
        stats[metric] = dict(p50=median(values), p95=values[ceil(0.95 * len(values)) - 1],
                             mean=mean(values))
    save(path, dict(sample_count=len(samples), p95_method="nearest_rank", **stats, requests=samples))


def fit_14b_cost(session, sample_groups, path):
    import numpy as np
    from scipy.optimize import nnls

    events = session.router_records()
    candidates = {(r["request_id"], r["engine"]): r for r in events if r.get("message") == "CANDIDATE"}
    decisions = {r["request_id"]: r for r in events if r.get("message") == "DECISION"}
    inputs = []
    actual = []
    for group in sample_groups:
        for row in records(group / "requests.jsonl"):
            if row["status"] != "completed":
                continue
            rid = row["request_id"]
            decision = decisions[rid]
            obs = candidates[rid, decision["engine"]]
            remaining = max(0, obs["prefill"]) + decision["new_tokens"]
            inputs.append([1, obs["waiting"], max(0, obs["bs"] - obs["waiting"]), remaining / 1000])
            actual.append(row["ttft_ms"])
    x, y = np.asarray(inputs), np.asarray(actual)
    require(len(y) >= 40, "Insufficient 14B TTFT calibration samples")
    train = np.arange(len(y)) % 5 != 0
    rank = int(np.linalg.matrix_rank(x[train]))
    # Weight the fit toward the guard region and constrain all service costs
    # to be nonnegative. The small floor keeps fallback KV-aware.
    weight = 1 / np.maximum(y[train], 250)
    floor = 1.0  # ms per 1000 uncached tokens
    design = x[train] * weight[:, None]
    target = (y[train] - floor * x[train, 3]) * weight
    prior = None
    if rank < x.shape[1]:
        profile = json.loads((MILESTONES / "task-goodput-milestone-a/mock_profile.json").read_text())
        decode_steps = [r["step_ms"] for i in range(4) for r in session.engine_records(i, "step")
                        if r["running"] and not r["prefill_tokens"] and r["step_ms"] > 0]
        native_step = float(np.median(decode_steps)) if decode_steps else float(np.quantile(y, 0.25))
        scale = native_step / profile["decode"][0]
        prior = np.array([(profile["prefill"][0] + profile["prefill"][2]) * scale, native_step,
                          native_step / profile["max_seqs"],
                          max(0, profile["prefill"][1] * scale * 1000 / profile["block_size"] - floor)])
        # Use the A step coefficients only to resolve a deficient design.
        # Scale the prior by measured service time in this engine session.
        design = np.vstack((design, 0.001 * np.eye(x.shape[1])))
        target = np.concatenate((target, 0.001 * prior))
    coeffs, _ = nnls(design, target)
    coeffs[3] += floor
    b5 = json.loads((MILESTONES / "task-goodput-milestone-b5/six_node.json").read_text())
    factor = b5["route_safety_factor"]
    margin = b5["route_safety_margin_us"] / 1000
    estimates = factor * (x[~train] @ coeffs)
    guard_samples = estimates <= 250
    if guard_samples.any():
        residual = (y[~train] - estimates)[guard_samples]
        margin = max(margin, float(np.quantile(residual, 0.90)))
    cost = dict(zip(("intercept_ms", "waiting_ms", "active_ms", "prefill_token_ms"),
                    [*coeffs[:3], coeffs[3] / 1000]), margin_ms=margin, safety_factor=factor)
    save(path, cost)
    save(path.with_name("cost_fit.json"), dict(samples=len(y), holdout=int((~train).sum()),
         holdout_at_guard=int(guard_samples.sum()), holdout_underestimate=int((y[~train] > estimates + margin).sum()),
         rank=rank, prior=prior.tolist() if prior is not None else None,
         coefficients=cost, sample_groups=[group.name for group in sample_groups]))


async def capacity_14b(session, args, roots):
    smoke = args.stage == "smoke"
    queued = False
    for active in ((16, 24, 32) if smoke else (24, 48)):
        if smoke and active == 32 and queued:
            break
        path = args.out / f"calibration-{active}"
        print(f"Starting 14B LMetric capacity calibration, {active} active workflows, "
              f"{args.calibration_seconds / 2:g}s measurement window", flush=True)
        result = await session.replay(path, roots, "none", seconds=args.calibration_seconds, active=active)
        waiting = []
        for i in range(4):
            steps = [r for r in session.engine_records(i, "step")
                     if result["window_start"] <= r["at"] < result["window_end"]]
            waiting.append(sum(r["waiting"] > 0 for r in steps) / len(steps) if steps else 0)
        result["positive_waiting_fraction"] = waiting
        sufficient_queue = min(waiting) >= 0.5
        queued |= sufficient_queue
        result["accepted"] = result["count"] >= 10 and sufficient_queue
        save(path / "capacity.json", result)
        await session.reset(args.out / f"reset-{path.name}.json")
        if result["accepted"]:
            return result["capacity"], path
    raise RuntimeError("14B capacity calibration did not establish a queued four-replica reference.")


async def ascend_experiment(args):
    ports = [args.router_port, *range(args.engine_base_port, args.engine_base_port + 4)]
    manifest_path = ROOT / "results/qwen25_14b_verified_20261121/model_integrity.json"
    manifest = json.loads(manifest_path.read_text())
    require(manifest["passed"] and manifest["dtype"] == "BF16" and manifest["shards"] == 8, manifest_path)
    for item in manifest["files"]:
        require((MODEL / item["name"]).stat().st_size == item["bytes"], f"Model file differs: {item['name']}")
    roots = read_roots()
    if args.stage == "smoke":
        roots = roots[:16]
    cost = args.out / "m2_cost.json"
    transport = "disconnect" if args.stage == "smoke" else args.cancel_transport
    levels = (100,) if args.stage == "smoke" else LOADS
    preflight = inspect_devices(args.out / "npu_before.txt")
    capacity = args.capacity_tasks_s
    calibration = None
    if args.cost_config:
        cost = args.cost_config
    if args.swq:
        save(args.out / "arrivals.json",
             dict(reference_tasks_s=capacity, rates_tasks_s={i: capacity * i / 100 for i in LOADS},
                  source=str(args.reuse_smoke / "arrivals.json") if args.reuse_smoke else "supplied measured 14B reference"))
    for policy in args.policies:
        ports_free(ports)
        physical = inspect_devices(args.out / f"npu_before_{policy}.txt")
        require(physical == preflight, "Logical/physical allocation changed between policy sessions")
        async with AsyncExitStack() as stack:
            session = Session(args, stack, args.out / ("session-" + policy),
                              policy, cost if policy == "lmetric-m2" else None,
                              False, transport, physical)
            await session.start()
            if policy == "lmetric":
                if args.stage == "smoke":
                    await probe_disconnect(session, args.out / "native_disconnect.json")
                    await session.reset(args.out / "reset-native-disconnect.json")
                    await probe_idle(session, roots, args.out / "idle_probe.json")
                if capacity is None:
                    capacity, calibration = await capacity_14b(session, args, read_roots())
                save(args.out / "arrivals.json",
                     dict(reference_tasks_s=capacity, rates_tasks_s={i: capacity * i / 100 for i in LOADS},
                          source=str(calibration) if calibration else "supplied measured 14B reference"))
            fits = [calibration] if calibration is not None else []
            for load in levels:
                for mode in ("none", "cancel"):
                    label = f"{policy}-{mode}-{load}"
                    path = args.out / label
                    print(f"Starting Ascend {label} at {capacity * load / 100:.4f} tasks/s", flush=True)
                    await session.replay(path, roots, mode, load=load, capacity=capacity)
                    await session.reset(args.out / f"reset-{label}.json")
                    if policy == "lmetric" and mode == "none":
                        fits.append(path)
            if policy == "lmetric" and not args.cost_config:
                fit_14b_cost(session, fits, cost)
        ports_free(ports)
    inspect_devices(args.out / "npu_after.txt")
    command = [sys.executable, SCRIPTS / "summarize_4npu_goodput.py", args.out,
               "--out", args.out / "four_npu_report.md", "--expect-tpot-ms", str(args.tpot_ms)]
    subprocess.run(command, cwd=ROOT, check=True)

async def with_shutdown(coroutine):
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await coroutine
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mock", "smoke", "matrix", "plan"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bins", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=MODEL)
    parser.add_argument("--engine-base-port", type=int, default=18781)
    parser.add_argument("--router-port", type=int, default=18790)
    parser.add_argument("--startup-timeout", type=int)
    parser.add_argument("--tpot-ms", type=float, default=TPOT * 1000,
                        help="Average TPOT SLO in milliseconds for workflow replay and reporting")
    parser.add_argument("--capacity-tasks-s", type=float, help="Reuse a measured 14B reference from smoke")
    parser.add_argument("--cost-config", type=Path, help="Reuse the Ascend M2 coefficient JSON from smoke")
    parser.add_argument("--reuse-smoke", type=Path, help="Reuse a successful Ascend smoke capacity and M2 fit")
    parser.add_argument("--swq", action="store_true", help="Run only the SWQ matrix arms")
    parser.add_argument("--calibration-seconds", type=int,
                        help="Calibration launch interval in seconds. The middle half is measured.")
    parser.add_argument("--cancel-transport", choices=("disconnect", "explicit-and-disconnect"),
                        default="disconnect", help="Matrix transport. Smoke isolates native TCP abort.")
    args = parser.parse_args()
    if args.swq and args.stage != "matrix":
        parser.error("--swq requires the matrix stage")
    args.policies = ("swq",) if args.swq else ("lmetric", "lmetric-m2")
    if not 0 < args.tpot_ms < float("inf"):
        parser.error("--tpot-ms must be finite and positive")
    ports = {args.router_port, *range(args.engine_base_port, args.engine_base_port + 4)}
    if len(ports) != 5 or min(ports) <= 0 or max(ports) > 65535:
        parser.error("Specify five distinct valid TCP ports")
    for name in ("bins", "tokenizer"):
        setattr(args, name, getattr(args, name).resolve())
    if args.startup_timeout is None:
        args.startup_timeout = 60 if args.stage == "mock" else 300
    if args.stage == "plan":
        print(json.dumps(dict(model=str(MODEL), profile=PROFILE, engine_ports=list(
            range(args.engine_base_port, args.engine_base_port + 4)), router_port=args.router_port,
            tiers=LOADS, smoke_tasks=16, matrix_tasks=64, average_tpot_ms=args.tpot_ms), indent=2))
        return
    if args.out is None:
        parser.error("--out is required for experiments")
    args.out = args.out.resolve()
    if args.reuse_smoke:
        if args.stage != "matrix" or args.capacity_tasks_s is not None or args.cost_config is not None:
            parser.error("--reuse-smoke is for matrix and supplies both calibration inputs")
        smoke = args.reuse_smoke.resolve(strict=True)
        args.reuse_smoke = smoke
        if not all((smoke / item).is_file() for item in
                   ("native_disconnect.json", "four_npu_report.md", "arrivals.json", "m2_cost.json")):
            parser.error("--reuse-smoke needs completed Ascend smoke evidence and its local M2 fit")
        args.capacity_tasks_s = json.loads((smoke / "arrivals.json").read_text())["reference_tasks_s"]
        args.cost_config = smoke / "m2_cost.json"
    if args.cost_config:
        args.cost_config = args.cost_config.resolve(strict=True)
        data = json.loads(args.cost_config.read_text())
        costs = {"intercept_ms", "waiting_ms", "active_ms", "prefill_token_ms", "margin_ms", "safety_factor"}
        if set(data) != costs or not all(0 <= val < float("inf") for val in data.values()) or (
                data["prefill_token_ms"] <= 0 or data["safety_factor"] < 1):
            parser.error("Invalid 14B M2 cost configuration")
    if args.swq and args.capacity_tasks_s is None:
        parser.error("--swq needs --reuse-smoke or --capacity-tasks-s")
    if args.capacity_tasks_s is not None and not 0 < args.capacity_tasks_s < float("inf"):
        parser.error("--capacity-tasks-s must be finite and positive")
    if args.calibration_seconds is None:
        # run_group measures the middle half of the launch interval.
        args.calibration_seconds = 240 if args.stage == "smoke" else 60
    if args.calibration_seconds < 40:
        parser.error("--calibration-seconds must be at least 40 seconds")
    if args.stage != "mock" and not os.getenv("ASCEND_HOME_PATH"):
        parser.error("Use run_four_npu_goodput.sh for Ascend stages to load CANN")
    for policy in args.policies:
        if not os.access(args.bins / policy, os.X_OK):
            parser.error(f"CPU-built router binary missing: {args.bins / policy}")
    args.out.mkdir(parents=True, exist_ok=False)
    coroutine = mock_experiment(args) if args.stage == "mock" else ascend_experiment(args)
    try:
        asyncio.run(with_shutdown(coroutine))
    except (Exception, KeyboardInterrupt, asyncio.CancelledError) as exc:
        save(args.out / "failure.json", dict(error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
