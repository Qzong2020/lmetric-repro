"""Fresh 14B Weka matrix, with per-cell retries and request-boundary audits."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import contextlib
import gzip
from graphlib import TopologicalSorter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
import urllib.request

from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import audit_lmetric_hotspot as hotspot

MODEL = Path("/models/Qwen2.5-14B-Instruct")
MODEL_NAME = "local-qwen25-14b"
FIXTURE = ROOT / "results/weka_trace_b_compare_20261030T170218Z/weka.jsonl"
POLICIES = ("join-shortest-weight-q", "most-hit-q", "lmetric-q", "lmetric-hotspot-q", "preble-q", "dynamo-q")
RATES = (4, 6)
ROPE = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
PROFILE = dict(max_model_len=131072, max_num_seqs=1, max_num_batched_tokens=2048,
               tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
               dtype="torch.bfloat16", eager=True, async_scheduling=False, memory_utilization=.92,
               blocks=1056, block_size=128, hash_block_size=128)
CONFIGS = {
    "preble-q": ("--preble-cost-config", ROOT / "configs/policy_ports/preble_legacy_a800.json"),
    "dynamo-q": ("--dynamo-cost-config", ROOT / "configs/policy_ports/dynamo_v1_1_0.json"),
    "lmetric-hotspot-q": ("--lmetric-hotspot-config", ROOT / "configs/lmetric_hotspot.json"),
}
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ENGINE_PORT = 19281
ROUTER_PORT = 19290
TIMEOUT = 7200
NS = 10**9


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def fixture_index(path, tokenizer):
    fixture_hash = hashlib.sha256()
    rows = {}
    with path.open("rb") as stream:
        offset = 0
        for line in stream:
            fixture_hash.update(line)
            full = json.loads(line)
            index = full["source_index"]
            row = {key: full[key] for key in ("source_index", "parents", "namespace", "workflow_index", "output_length")}
            row.update(input_length=len(full["input_tokens"]), offset=offset, size=len(line))
            require(index not in rows, ("duplicate source index", index))
            tokens = tokenizer.encode(full["text"], add_special_tokens=False).ids
            require(tokens == full["input_tokens"], ("14B tokenizer and fixture mismatch", index))
            row["text_sha256"] = hashlib.sha256(full["text"].encode()).hexdigest()
            rows[index] = row
            offset += len(line)
    for index, row in rows.items():
        require(all(parent in rows and rows[parent]["namespace"] == row["namespace"] for parent in row["parents"]),
                ("DAG namespace or missing parent", index))
    require(len(tuple(TopologicalSorter({index: row["parents"] for index, row in rows.items()}).static_order())) == len(rows),
            "Weka DAG coverage")
    require(len(rows) == 952 and len({row["namespace"] for row in rows.values()}) == 8, "Weka cardinality")
    require(max(row["input_length"] + row["output_length"] for row in rows.values()) == 118677, "Weka max budget")
    return dict(sha256=fixture_hash.hexdigest(), rows=list(rows.values()))


def get_text(row):
    with FIXTURE.open("rb") as stream:
        stream.seek(row["offset"])
        full = json.loads(stream.read(row["size"]))
    require(hashlib.sha256(full["text"].encode()).hexdigest() == row["text_sha256"], "fixture text changed")
    return full["text"]


def smi():
    return subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=True, timeout=15).stdout


def idle_devices():
    listing = subprocess.run(["npu-smi", "info", "-l"], capture_output=True, text=True, check=True, timeout=15).stdout
    physical = [int(value) for value in re.findall(r"NPU ID\s*:\s*(\d+)", listing)]
    state = smi()
    require(len(physical) == 4 and state.count("910B2") == 4, ("expected four Ascend 910B2", physical))
    return physical, state


def engine_events(path, event=None):
    with path.open(errors="replace") as stream:
        for line in stream:
            _, marker, data = line.partition("WEKA_EVENT ")
            if marker:
                try:
                    row, _ = json.JSONDecoder().raw_decode(data)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        continue
                    raise
                if event is None or row["event"] == event:
                    yield row


def router_events(path):
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("{"):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise


def engine_command(index):
    return [sys.executable, "-u", str(Path(__file__).with_name("launch_14b.py")), "--model", str(MODEL),
            "--served-model-name", MODEL_NAME, "--host", "127.0.0.1", "--port", str(ENGINE_PORT + index),
            "--tensor-parallel-size", "1", "--pipeline-parallel-size", "1", "--max-model-len", str(PROFILE["max_model_len"]),
            "--max-num-seqs", str(PROFILE["max_num_seqs"]), "--max-num-batched-tokens", str(PROFILE["max_num_batched_tokens"]),
            "--gpu-memory-utilization", str(PROFILE["memory_utilization"]), "--num-gpu-blocks-override", str(PROFILE["blocks"]),
            "--enforce-eager", "--no-async-scheduling", "--enable-prefix-caching", "--enable-chunked-prefill",
            "--block-size", str(PROFILE["block_size"]), "--hf-overrides", json.dumps({"rope_scaling": ROPE}),
            "--middleware", "backend_transport.CloseCompletionConnections"]


def environment():
    return dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_LMETRIC_EVENTS="1",
                VLLM_LMETRIC_KV_EVENTS="1", LMETRIC_REQUIRE_KV_JOURNAL="1", VLLM_SERVER_DEV_MODE="1",
                VLLM_LMETRIC_CONTEXT_LIMIT=str(PROFILE["max_model_len"]), OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="2", NO_COLOR="1",
                LOG_LEVEL="info,scheduling=debug,request_timing=debug,dynamo_v1_1=info,cache_tracking=off",
                PYTHONPATH=":".join((str(ROOT / "engines/vllm"), str(ROOT / "scripts/real_agent_compare"),
                                     os.getenv("PYTHONPATH", ""))))


def check_profile(profile, index, physical, state):
    for key, value in PROFILE.items():
        require(profile[key] == value, ("runtime drift", index, key, profile[key], value))
    require(profile["model"] == str(MODEL) and all(profile["rope"].get(k) == v for k, v in ROPE.items()), "model or YaRN drift")
    require(profile["time_namespace"] == os.readlink("/proc/self/ns/time") and profile["clock_id"] == time.CLOCK_MONOTONIC, "different clocks")
    require(0 <= time.monotonic_ns() - profile["clock_ns"] < 7200 * NS, "clock domain mismatch")
    require(len(profile["kv_specs"]) == 1 and profile["profiled_kv_bytes"] >= PROFILE["blocks"] * 128 * 196608, "KV capacity")
    processes = re.findall(r"^\|\s*(\d+)\s+0\s*\|\s*(\d+)\s*\|[^|]*\|[^|]*\|\s*(\d+)\s*\|", state, flags=re.M)
    require([int(card) for card, host, container in processes if str(profile["pid"]) in (host, container)] == [physical[index]],
            ("wrong device mapping", index, physical[index], profile["pid"]))


class Session:
    def __init__(self, root, directory, policy, indices, physical):
        self.root, self.directory, self.policy, self.indices, self.physical = root, directory, policy, indices, physical
        self.children = []
        self.env = environment()
        self.profiles = []

    def spawn(self, args, log, env):
        with (self.directory / log).open("xb") as stream:
            child = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        self.children.append(child)
        return child

    def check(self):
        for child in self.children:
            require(child.poll() is None, ("owned service exited", child.pid, child.returncode))

    def until(self, check, timeout, label):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check()
            result = check()
            if result:
                return result
            time.sleep(.25)
        raise TimeoutError(label)

    def health(self, port):
        def ready():
            try:
                with HTTP.open(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                    return response.status == 200
            except OSError:
                return False
        self.until(ready, 600, ("health", port))

    def router_command(self):
        command = [str(self.root / "bins" / self.policy), "--client-config", str(self.directory / "clients.json"),
                   "--hostname", "127.0.0.1", "--port", str(ROUTER_PORT), "--tokenizer-name", str(MODEL),
                   "--use-tokenizer", "--model-name", MODEL_NAME, "--kvcache-block-size", "128", "--max-concurrent-requests", "1024",
                   "--max-best-of", "1", "--validation-workers", "2", "--max-input-length", "131071", "--max-total-tokens", "131072",
                   "--chat-template-mode", "none", "--json-output"]
        if self.policy in CONFIGS:
            flag, config = CONFIGS[self.policy]
            command.extend((flag, str(self.root / config.name)))
        return command

    def start(self, attach_engine=False):
        if not attach_engine:
            state = smi()
            (self.directory / "npu_before.txt").write_text(state)
            require(all(f"No running processes found in NPU {card}" in state for card in self.physical), "allocated devices occupied")
            for index in self.indices:
                self.spawn(engine_command(index), f"engine_{index}.log", dict(self.env, ASCEND_RT_VISIBLE_DEVICES=str(index)))
                if len(self.indices) > 1:
                    time.sleep(2)
        for index in self.indices:
            self.health(ENGINE_PORT + index)
        state = smi()
        (self.directory / "npu_loaded.txt").write_text(state)
        for index in self.indices:
            profile, = engine_events(self.directory / f"engine_{index}.log", "profile")
            check_profile(profile, index, self.physical, state)
            self.profiles.append(profile)
        require(len({p["epoch"] for p in self.profiles}) == len(self.indices), "duplicate backend epochs")
        write(self.directory / "profiles.json", self.profiles)
        write(self.directory / "clients.json", [f"http://127.0.0.1:{ENGINE_PORT + i}" for i in self.indices])
        command = self.router_command()
        if self.policy in CONFIGS:
            config = subprocess.run(command + ["--check-policy-config"], capture_output=True, text=True, check=True, env=self.env)
            write(self.directory / "policy_parameters.json", json.loads(config.stdout))
        write(self.directory / "commands.json", dict(engines=[engine_command(i) for i in self.indices], router=command))
        router = self.spawn(command, "router.log", self.env)
        require(os.readlink(f"/proc/{router.pid}/ns/time") == os.readlink("/proc/self/ns/time"), "router clock namespace")
        self.health(ROUTER_PORT)
        for index in self.indices:
            self.until(lambda: list(engine_events(self.directory / f"engine_{index}.log", "subscribed")), 60, "SSE subscription")

    def reset(self, label):
        path = self.directory / "router.log"
        previous_counts = [len(list(engine_events(self.directory / f"engine_{i}.log", "cache_reset"))) for i in self.indices]
        for index in self.indices:
            request = urllib.request.Request(f"http://127.0.0.1:{ENGINE_PORT + index}/reset_prefix_cache", data=b"")
            with HTTP.open(request, timeout=30) as response:
                require(response.status == 200, "backend reset HTTP")
        proof = []
        for index, previous in zip(self.indices, previous_counts, strict=True):
            resets = self.until(lambda: list(engine_events(self.directory / f"engine_{index}.log", "cache_reset"))[previous:], 45, "engine reset")
            reset, = resets
            require(reset["reset_ok"] and reset["physical"] == reset["active"] == 0 and reset["free_blocks"] == PROFILE["blocks"] - 1,
                    ("backend cache not empty", reset))
            def applied():
                for row in router_events(path):
                    if row.get("message") == "ROUTER_KV_BOUNDARY" and row["engine"] == index and row["mutation_seq"] == reset["mutation_seq"]:
                        return row
                return None
            router = self.until(applied, 60, ("router reset", index, reset))
            require(router["valid"] and all(router[k] == 0 for k in ("physical", "bs", "waiting", "prefill", "all_tokens", "active", "exceptions")),
                    ("router cache not empty", router))
            proof.append(dict(engine=index, backend=reset, router=router))
        write(self.directory / f"cache_{label}.json", proof)

    def close(self):
        for child in reversed(self.children):
            if child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
        for child in self.children:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        (self.directory / "npu_after.txt").write_text(smi())


def send(directory, fixture, text, planned_ns=None, ready_ns=None):
    index = fixture["source_index"]
    body = dict(model=MODEL_NAME, messages=[dict(role="user", content=text)],
                max_tokens=fixture["output_length"], stream=True, temperature=.6)
    request = urllib.request.Request(f"http://127.0.0.1:{ROUTER_PORT}/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    row = dict(fixture=fixture, planned_ns=planned_ns, ready_ns=ready_ns, sent_ns=time.monotonic_ns())
    output = []
    request_ids = set()
    first_ns = last_ns = None
    finish = None
    done = False
    try:
        with gzip.open(directory / f"request_{index}.sse.gz", "xb", compresslevel=2) as raw:
            with HTTP.open(request, timeout=TIMEOUT) as response:
                row["status"] = response.status
                for line in response:
                    now = time.monotonic_ns()
                    raw.write(str(now).encode() + b" " + line)
                    if not line.startswith(b"data:"):
                        continue
                    item = line[5:].strip()
                    if item == b"[DONE]":
                        done = True
                        break
                    chunk = json.loads(item)
                    request_ids.add(int(chunk["id"].rsplit("-", 1)[-1]))
                    choice, = chunk["choices"]
                    if choice.get("finish_reason") is not None:
                        finish = choice["finish_reason"]
                    elif not choice["delta"].get("role") and choice["delta"].get("content") is not None:
                        output.append(choice["delta"]["content"])
                        first_ns = first_ns or now
                        last_ns = now
        require(done and len(request_ids) == 1 and finish == "length", ("incomplete SSE", index, finish, done))
        require(len(output) == fixture["output_length"], ("output length mismatch", index, len(output), fixture["output_length"]))
        row.update(request_id=request_ids.pop(), first_ns=first_ns, last_ns=last_ns, output_tokens=len(output),
                   output_sha256=hashlib.sha256("".join(output).encode()).hexdigest())
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        row["error"] = repr(exc)
    row["end_ns"] = time.monotonic_ns()
    write(directory / f"request_{index}.json", row)
    return row


def short_rows(tokenizer, length=32):
    for i in range(8):
        ids = tokenizer.encode(f" Calibration fixture {i}.", add_special_tokens=False).ids
        ids = (ids * math.ceil(313 / len(ids)))[:313]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        require(tokenizer.encode(text, add_special_tokens=False).ids == ids, "warmup tokenizer roundtrip")
        yield dict(input_length=313, output_length=length, source_index=-1-i, parents=[]), text


def audit_requests(session, client_rows, tokenizer):
    directory = session.directory
    gateway = defaultdict(lambda: defaultdict(list))
    logged = list(router_events(directory / "router.log"))
    for event in logged:
        message = event.get("message", "")
        if "request_id" in event:
            gateway[event["request_id"]][message].append(event)
        elif message.startswith("DYNAMO_STATE "):
            state = json.loads(message.partition(" ")[2])
            if state["kind"] == "score":
                gateway[state["request_id"]]["DYNAMO_SCORE"].append(state)
    backend = {}
    for index in session.indices:
        identities = {}
        for event in engine_events(directory / f"engine_{index}.log"):
            if event["event"] == "identity":
                require(event["internal_id"] not in identities, ("duplicate identity", event))
                identities[event["internal_id"]] = event["request_id"]
        for event in engine_events(directory / f"engine_{index}.log", "request"):
            request_id = identities[event["internal_id"]]
            require(request_id not in backend, ("duplicate backend completion", request_id))
            backend[request_id] = (index, event)
    results = []
    seen = set()
    for row in client_rows:
        require("error" not in row and row["status"] == 200, ("client error", row))
        request_id = row["request_id"]
        require(request_id not in seen, ("duplicate client request", request_id))
        seen.add(request_id)
        evidence = gateway[request_id]
        enqueue, = evidence["ROUTER_ENQUEUE"]
        dispatch, = evidence["ROUTER_DISPATCH"]
        decision, = evidence["DECISION"]
        admit, = evidence["REQUEST_ADMIT"]
        index, engine = backend[request_id]
        require(index == decision["engine"] == admit["engine"], ("different assigned engine", request_id))
        fixture = row["fixture"]
        require(admit["input_length"] == fixture["input_length"] and admit["max_new_tokens"] == fixture["output_length"],
                ("router changed budget", request_id))
        require(row["output_tokens"] == len(engine["tokens"]) == fixture["output_length"], ("token budget", request_id))
        output = tokenizer.decode(engine["tokens"], skip_special_tokens=False)
        require(hashlib.sha256(output.encode()).hexdigest() == row["output_sha256"], ("client/backend output mismatch", request_id))
        require(engine["prefill_tokens"] + engine["hits"] == fixture["input_length"], ("input/prefill budget", request_id))
        candidates = evidence["CANDIDATE"][-len(session.indices):]
        require(sorted(c["engine"] for c in candidates) == session.indices, ("missing candidate", request_id))
        enabled = [c for c in candidates if c["routing_enabled"]]
        require(len(enabled) == len(session.indices), ("replica disabled", request_id))
        by_index = {c["engine"]: c for c in enabled}
        for candidate in enabled:
            lmetric = (max(0, candidate["prefill"]) + fixture["input_length"] - candidate["hit_tokens"]) * (candidate["bs"] + 1)
            require(candidate["lmetric_score"] == lmetric and candidate["shortest_weight_score"] == 3*candidate["waiting"]+candidate["bs"],
                    ("incorrect score input", request_id, candidate))
        if session.policy == "most-hit-q":
            require(index == max(enabled, key=lambda c: (c["hit_tokens"], c["engine"]))["engine"], ("affinity score or tie", request_id))
        if session.policy in ("join-shortest-weight-q", "lmetric-q"):
            score = "shortest_weight_score" if session.policy == "join-shortest-weight-q" else "lmetric_score"
            require(by_index[index][score] == min(c[score] for c in enabled), ("minimum score", request_id))
        if session.policy == "preble-q":
            parameters = json.loads((directory / "policy_parameters.json").read_text())
            extra = {c["engine"]: c for c in evidence["PREBLE_CANDIDATE"][-len(session.indices):]}
            require(set(extra) == set(by_index), ("missing Preble costs", request_id))
            max_hits = max(c["hit_tokens"] for c in enabled)
            if max_hits / fixture["input_length"] > parameters["match_ratio_threshold"]:
                key = lambda c: (-c["hit_tokens"], extra[c["engine"]]["preble_load"])
            else:
                key = lambda c: extra[c["engine"]]["preble_cost_scaled"]
            require(key(by_index[index]) == min(key(c) for c in enabled), ("Preble score", request_id))
        if session.policy == "dynamo-q":
            score, = evidence["DYNAMO_SCORE"]
            costs = {c["engine"]: (score["weight"]*c["potential_prefill_tokens"]/score["block_size"] + c["potential_decode_blocks"], c["tree_size"])
                     for c in score["candidates"] if c["routing_enabled"]}
            require(index == score["chosen"] and costs[index] == min(costs.values()), ("Dynamo score", request_id))
        sent, first, last, end = (row[k] for k in ("sent_ns", "first_ns", "last_ns", "end_ns"))
        arrived, posted, accepted, prefill, backend_first, backend_last = (
            enqueue["t_ns"], dispatch["t_ns"], engine["admitted_ns"], engine["first_prefill_ns"],
            engine["first_backend_token_ns"], engine["last_backend_token_ns"])
        require(sent <= arrived <= posted <= accepted <= prefill <= backend_first <= first <= last <= end
                and backend_first <= backend_last <= last, ("invalid clock order", row, engine, enqueue, dispatch))
        results.append(dict(**row, engine=index, router_enqueued_ns=arrived, router_dispatched_ns=posted,
            backend_admitted_ns=accepted, first_prefill_scheduled_ns=prefill,
            first_backend_token_ns=backend_first, last_backend_token_ns=backend_last, actual_hits=engine["hits"],
            prefill_tokens=engine["prefill_tokens"], route_wait_ns=posted-arrived, backend_wait_ns=prefill-accepted,
            other_ttft_ns=(arrived-sent)+(accepted-posted)+(first-prefill), decode_ns=last-first,
            finalization_ns=end-last))
    return results


def write_joined(directory, filename, results):
    with (directory / filename).open("x") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_gate(out, fixtures, tokenizer, physical, attach):
    directory = out / "gate"
    if not attach:
        directory.mkdir()
    session = Session(out, directory, POLICIES[0], [0], physical)
    try:
        session.start(attach_engine=attach)
        session.reset("gate_start")
        short = list(short_rows(tokenizer, 8))[:4]
        with ThreadPoolExecutor(max_workers=len(short)) as pool:
            rows = list(pool.map(lambda pair: send(directory, *pair), short))
        aligned = audit_requests(session, rows, tokenizer)
        require(any(row["backend_wait_ns"] > 10**8 for row in aligned), "competitive timing probe did not expose native wait")
        write_joined(directory, "short_timing.jsonl", aligned)
        session.reset("before_longest")
        fixture = max(fixtures, key=lambda v: v["input_length"] + v["output_length"])
        row = send(directory, fixture, get_text(fixture))
        longest, = audit_requests(session, [row], tokenizer)
        require(longest["actual_hits"] == 0, "longest probe was not cold")
        write_joined(directory, "longest_timing.jsonl", [longest])
        session.reset("after_longest")
        write(out / "frozen_profile.json", dict(passed=True, model=str(MODEL), physical_devices=physical, **PROFILE,
            runtime=session.profiles[0], rope_scaling=ROPE, tested_longest=fixture, short_timing_requests=len(aligned),
            concurrency_reason="request-v1 rejects preemption; one active sequence fits without reuse"))
    finally:
        session.close()


def replay(session, fixtures, nominal):
    origin = time.monotonic_ns() + NS
    earliest = {f["source_index"]: origin + round(f["workflow_index"]*119*NS/nominal) for f in fixtures}
    write(session.directory / "arrival_plan.json", dict(origin_ns=origin, nominal_rps=nominal,
        rules="workflow starts every 119 / nominal RPS seconds; each request waits for all parents", planned_ns=earliest))
    todo = {f["source_index"]: f for f in fixtures}
    running, done = {}, {}
    last_check = 0
    pool = ThreadPoolExecutor(max_workers=len(fixtures))
    try:
        while todo or running:
            session.check()
            now = time.monotonic_ns()
            for index, fixture in list(todo.items()):
                if now < earliest[index] or any(p not in done for p in fixture["parents"]):
                    continue
                del todo[index]
                ready = max([earliest[index]] + [done[p]["end_ns"] for p in fixture["parents"]])
                def task(f=fixture, planned=earliest[index], ready_at=ready):
                    return send(session.directory, f, get_text(f), planned, ready_at)
                running[pool.submit(task)] = index
            if now-last_check > 20*NS:
                last_check = now
                write(session.root / "status.json", dict(stage="weka_replay", driver_pid=os.getpid(),
                    policy=session.policy, nominal_rps=nominal, attempt=session.directory.name,
                    completed=len(done), in_flight=len(running), pending=len(todo), heartbeat_ns=now))
                with (session.directory / "npu_samples.log").open("a") as log:
                    log.write(f"CLOCK_MONOTONIC_NS {now}\n{smi()}\n")
            if not running:
                time.sleep(.1)
                continue
            finished, _ = wait(running, timeout=.1, return_when=FIRST_COMPLETED)
            for future in finished:
                index = running.pop(future)
                row = future.result()
                require("error" not in row, ("request failed", index, row.get("error")))
                done[index] = row
    except BaseException:
        session.close()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    require(len(done) == len(fixtures), "incomplete group")
    return list(done.values())


PHASES = ("route_wait_ns", "backend_wait_ns", "other_ttft_ns", "decode_ns", "finalization_ns")


def workflow_metrics(rows):
    by_source = {row["fixture"]["source_index"]: row for row in rows}
    require(len(by_source) == len(rows), "duplicate fixture index")
    groups = defaultdict(list)
    for index, row in by_source.items():
        fixture = row["fixture"]
        parents = fixture["parents"]
        require(row["planned_ns"] <= row["ready_ns"] <= row["sent_ns"] and
                all(by_source[parent]["end_ns"] <= row["ready_ns"] for parent in parents), ("DAG timing", index))
        groups[fixture["namespace"]].append(index)
    results = []
    for namespace, members in groups.items():
        start = min(by_source[index]["sent_ns"] for index in members)
        tail = max(members, key=lambda index: by_source[index]["end_ns"])
        path = []
        current = tail
        while True:
            path.append(current)
            parents = by_source[current]["fixture"]["parents"]
            if not parents:
                break
            current = max(parents, key=lambda index: by_source[index]["end_ns"])
        duration = by_source[tail]["end_ns"] - start
        phases = {key: sum(by_source[index][key] for index in path) for key in PHASES}
        gaps = duration - sum(phases.values())
        require(gaps >= 0, ("negative dependency gap", namespace, gaps))
        results.append(dict(namespace=namespace, path=list(reversed(path)), workflow_seconds=duration/NS,
            dependency_gap_seconds=gaps/NS, **{key.removesuffix("_ns")+"_seconds": value/NS for key, value in phases.items()}))
    require(len(results) == 8, "workflow coverage")
    return results


def quantiles(values):
    levels = statistics.quantiles(values, n=100, method="inclusive") if len(values) > 1 else [values[0]]*99
    return dict(mean=statistics.mean(values), p50=levels[49], p95=levels[94], p99=levels[98], max=max(values))


def summarize(session, rows, nominal):
    workflows = workflow_metrics(rows)
    sent = [row["sent_ns"] for row in rows]
    span = (max(row["end_ns"] for row in rows) - min(sent))/NS
    hit = sum(row["actual_hits"] for row in rows)
    prefill = sum(row["prefill_tokens"] for row in rows)
    result = dict(passed=True, model=str(MODEL), nominal_rps=nominal, policy=session.policy, requests=len(rows),
        physical_devices=session.physical, replica_profiles=session.profiles, send_rps=(len(rows)-1)*NS/(max(sent)-min(sent)),
        completed_rps=len(rows)/span, duration_seconds=span, output_tokens=sum(r["output_tokens"] for r in rows),
        actual_hit_tokens=hit, actual_prefill_tokens=prefill, hit_rate=hit/(hit+prefill),
        requests_per_physical_card={str(card): sum(r["engine"] == i for r in rows) for i, card in enumerate(session.physical)},
        request_seconds={key.removesuffix("_ns"): quantiles([row[key]/NS for row in rows]) for key in PHASES},
        workflow_means={key: statistics.mean(w[key] for w in workflows) for key in workflows[0] if key.endswith("_seconds")},
        workflows=workflows, audit_scope="all requests joined across client, router and engine; independent cache reset boundary checks",
        unseparated=["actual device prefill execution versus rest of prefill-to-first-token host time", "full KV mutation replay"])
    if session.policy == "lmetric-hotspot-q":
        with (session.directory / "router.log").open() as stream:
            evidence = list(hotspot.records(stream))
        result["hotspot_audit"] = hotspot.audit(evidence)
        require(result["hotspot_audit"]["arrivals"] == result["hotspot_audit"]["decisions"] == len(rows)+8, "hotspot event coverage")
        measured = {row["request_id"]: row for row in rows}
        decisions = [event for tag, event in evidence if tag == "LMETRIC_HOTSPOT" and event["request_id"] in measured]
        require(len(decisions) == len(rows), "hotspot measured coverage")
        diversions = [measured[event["request_id"]]["fixture"]["source_index"] for event in decisions if event["diverted"]]
        result["hotspot"] = dict(alarm_decisions=sum(event["alarm"] for event in decisions),
            alarms_armed=sum(event["reason"] == "alarm_armed" for event in decisions), diversions=len(diversions), source_indices=diversions)
    return result


def passed_cells(out):
    passed = {}
    for path in sorted(out.glob("weka_*_attempt_*/summary.json")):
        value = json.loads(path.read_text())
        require(value["passed"] and value["model"] == str(MODEL) and value["requests"] == 952, ("invalid completed cell", path))
        cell = (value["policy"], value["nominal_rps"])
        require(cell not in passed, ("ambiguous completed cell", cell))
        passed[cell] = (path.parent, value)
    return passed


def comparison(out):
    cells = passed_cells(out)
    columns = ("workflow_seconds", "route_wait_seconds", "backend_wait_seconds", "other_ttft_seconds", "decode_seconds")
    table = ["# Qwen2.5-14B-Instruct Weka", "",
        "每格依次为实际发送 RPS、关键路径平均总时长、路由等待、后端等待、首 token 前其余耗时、解码耗时。时间单位为秒。", "",
        "| 策略 | 4 RPS 档 | 6 RPS 档 |", "| --- | --- | --- |"]
    for policy in POLICIES:
        cell_text = []
        for rate in RATES:
            if (policy, rate) in cells:
                path, result = cells[policy, rate]
                means = result["workflow_means"]
                numbers = [f"{result['send_rps']:.3f}"] + [f"{means[key]:.1f}" for key in columns]
                cell_text.append(f"[{', '.join(numbers)}]({path.name}/summary.json)")
            else:
                cell_text.append("待核验")
        table.append(f"| {policy} | {' | '.join(cell_text)} |")
    effects = {}
    for rate in RATES:
        if ("lmetric-q", rate) not in cells or ("lmetric-hotspot-q", rate) not in cells:
            continue
        base_path, base = cells["lmetric-q", rate]
        hot_path, hot = cells["lmetric-hotspot-q", rate]
        indices = set(hot["hotspot"]["source_indices"])
        means = {}
        for name, path in (("base_lmetric", base_path), ("hotspot_lmetric", hot_path)):
            with (path / "joined.jsonl").open() as stream:
                rows = [row for line in stream if (row := json.loads(line))["fixture"]["source_index"] in indices]
            require(len(rows) == len(indices), "missing paired diversion")
            means[name] = {k: statistics.mean(row[k]/NS for row in rows) if rows else None for k in PHASES[:2]}
        effects[rate] = dict(**hot["hotspot"], paired_diverted_request_mean_seconds=means,
            mean_workflow_phase_delta_seconds={k: hot["workflow_means"][k]-base["workflow_means"][k] for k in columns},
            interpretation="paired across full policy runs; other routing decisions and queue states can also differ")
    (out / "comparison.md").write_text("\n".join(table) + "\n")
    write(out / "comparison.json", dict(passed_cells=len(cells), total_cells=12,
        groups=[dict(policy=policy, nominal_rps=rate, summary=str(cells[policy, rate][0]/"summary.json") if (policy, rate) in cells else None)
                for policy in POLICIES for rate in RATES], hotspot_effects=effects))


def seal(out, fixture):
    files = [out / name for name in ("fixture_index.json", "frozen_profile.json")]
    files += [out / "bins" / policy for policy in POLICIES]
    for _, original in CONFIGS.values():
        copy = out / original.name
        if not copy.exists():
            shutil.copyfile(original, copy)
        require(sha(copy) == sha(original), ("policy config drift", original))
        files.append(copy)
    paths = [Path(__file__), Path(__file__).with_name("launch_14b.py"), Path(hotspot.__file__)]
    files += paths + [MODEL / "config.json", MODEL / "tokenizer.json", MODEL / "generation_config.json"]
    protocol = dict(model=str(MODEL), fixture=str(FIXTURE), fixture_sha256=fixture["sha256"],
        artifacts={str(path.resolve()): sha(path) for path in files},
        policies=POLICIES, nominal_rps=RATES, cells=12, measured_requests_per_cell=952,
        inherits_previous_result=False, warmup_requests=8, repeats=1,
        cache_initial_state="warm up kernels, then match empty backend and router journals; unique process epochs per cell",
        affinity_tie="last eligible replica in ascending router replica order among equal maximum prefix hits",
        clock="Linux CLOCK_MONOTONIC on the same host and time namespace, nanoseconds")
    path = out / "protocol.json"
    if path.exists():
        require(json.loads(path.read_text()) == json.loads(json.dumps(protocol)), "frozen protocol drift")
    else:
        write(path, protocol)


def run_matrix(out, fixture, tokenizer, only_policy=None, only_rate=None):
    frozen = json.loads((out / "frozen_profile.json").read_text())
    require(frozen["passed"], "gate has not passed")
    seal(out, fixture)
    physical = frozen["physical_devices"]
    cells = passed_cells(out)
    comparison(out)
    for nominal in RATES:
        for policy in POLICIES:
            if (policy, nominal) in cells or (only_policy and policy != only_policy) or (only_rate and nominal != only_rate):
                continue
            tag = f"weka_{nominal}rps_{policy}"
            for _ in range(2):
                attempt = 1 + max((int(p.name.rsplit("_", 1)[-1]) for p in out.glob(tag+"_attempt_*")), default=0)
                directory = out / f"{tag}_attempt_{attempt:02d}"
                directory.mkdir()
                session = Session(out, directory, policy, list(range(4)), physical)
                try:
                    write(out / "status.json", dict(stage="weka_startup", driver_pid=os.getpid(), policy=policy, nominal_rps=nominal, attempt=directory.name))
                    session.start()
                    session.reset("before_warmup")
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        warm = list(pool.map(lambda pair: send(directory, *pair), short_rows(tokenizer)))
                    write_joined(directory, "warmup_timing.jsonl", audit_requests(session, warm, tokenizer))
                    session.reset("before_measurement")
                    rows = replay(session, fixture["rows"], nominal)
                    session.reset("after_measurement")
                    aligned = audit_requests(session, rows, tokenizer)
                    result = summarize(session, aligned, nominal)
                    write_joined(directory, "joined.jsonl", aligned)
                    write(directory / "summary.json", result)
                    print(policy, nominal, "verified", flush=True)
                    break
                except Exception as exc:
                    write(directory / "failure.json", dict(error=repr(exc), traceback=traceback.format_exc()))
                    print(policy, nominal, directory.name, "failed", repr(exc), flush=True)
                finally:
                    session.close()
            comparison(out)
    cells = passed_cells(out)
    write(out / "status.json", dict(stage="weka_verified" if len(cells) == 12 else "weka_incomplete",
        passed_cells=len(cells), total_cells=12))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("index", "gate", "matrix", "report"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--policy", choices=POLICIES)
    cli.add_argument("--rate", choices=RATES, type=int)
    args = cli.parse_args()
    out = args.out.resolve()
    if args.action == "report":
        comparison(out)
        return
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    path = out / "fixture_index.json"
    if args.action == "index":
        require(not path.exists(), "fixture index already exists")
        write(path, fixture_index(FIXTURE, tokenizer))
        return
    fixture = json.loads(path.read_text())
    require(fixture["sha256"] == sha(FIXTURE), "fixture data changed")
    if args.action == "gate":
        physical, state = idle_devices()
        (out / "npu_gate_start.txt").write_text(state)
        run_gate(out, fixture["rows"], tokenizer, physical, False)
    else:
        run_matrix(out, fixture, tokenizer, args.policy, args.rate)


if __name__ == "__main__":
    main()
