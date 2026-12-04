"""Exercise all frozen routers with four loopback CPU simulators per policy."""
import argparse
import asyncio
from collections import Counter, defaultdict
import json
from pathlib import Path
import socket
import subprocess
import sys

import aiohttp

from run_14b import CONFIGS, MODEL, POLICIES, ROOT, environment, get_text, hotspot, require, router_events, sha, write

sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/swebench_cpu")]
from cpu_backend import CpuEngine
from replay_traces import Call, load, replay

CPU_MODEL = "cpu-mock"
REPLICAS = 4


def fixture_call(index, fixture, parents=()):
    return Call(index, parents, 0, [{"role": "user", "content": get_text(fixture)}],
                fixture["input_length"], fixture["output_length"], {})


def workloads(root, mock_paths):
    fixture_index = json.loads((root / "fixture_index.json").read_text())
    rows = {row["source_index"]: row for row in fixture_index["rows"]}
    chains = []
    for base in range(0, 119 * REPLICAS, 119):
        calls = []
        for offset in range(3):
            fixture = rows[base+offset]
            require(fixture["parents"] == ([base+offset-1] if offset else []), "Weka dependency probe changed")
            calls.append(fixture_call(offset, fixture, (offset-1,) if offset else ()))
        chains.append(calls)
    longest = max(rows.values(), key=lambda row: row["input_length"]+row["output_length"])
    controls = [[fixture_call(0, longest)]]
    prefix = " Calibration fixture 7." * 600
    from tokenizers import Tokenizer
    count = len(Tokenizer.from_file(str(MODEL / "tokenizer.json")).encode(prefix, add_special_tokens=False).ids)
    require(count >= 2048, "hotspot fixture too short")
    repeated = [Call(i, (i-1,) if i else (), .005, [{"role": "user", "content": prefix}], count, 2, {}) for i in range(12)]
    agents = [load(path, allow_mock=True) for path in mock_paths]
    return {"weka_dag_probe": (chains, 4, [0, .01, .02, .03]), "weka_longest_budget_probe": (controls, 1, [0]),
            "agent_mock_replay": (agents, 2, [i*.01 for i in range(len(agents))]),
            "repeated_prefix_probe": ([repeated], 1, [0])}


def verify(directory, policy, receipts, actual, parameters):
    expected = {row["request_id"]: row for row in receipts}
    require(len(receipts) == len(expected) == len(actual), "lost or duplicate request")
    evidence = defaultdict(lambda: defaultdict(list))
    path = directory / "router.log"
    for row in router_events(path):
        message = row.get("message", "")
        if "request_id" in row:
            evidence[row["request_id"]][message].append(row)
        elif message.startswith("DYNAMO_STATE "):
            value = json.loads(message.partition(" ")[2])
            if value["kind"] == "score":
                evidence[value["request_id"]]["DYNAMO_SCORE"].append(value)
    ties = 0
    for rid, client in expected.items():
        backend = actual[rid]
        require(all(client[k] == backend[k] for k in ("input_tokens", "output_tokens")), ("budget mismatch", rid))
        chosen = backend["engine"]
        events = evidence[rid]
        decision, = events["DECISION"]
        admit, = events["REQUEST_ADMIT"]
        enqueue, = events["ROUTER_ENQUEUE"]
        dispatch, = events["ROUTER_DISPATCH"]
        require(chosen == decision["engine"] == admit["engine"], ("decision mismatch", rid))
        require(client["sent_ns"] <= enqueue["t_ns"] <= dispatch["t_ns"] <= client["first_ns"] <= client["last_ns"] <= client["end_ns"],
                ("clock order", rid))
        require(client["input_tokens"] == admit["input_length"] and client["output_tokens"] == admit["max_new_tokens"], ("router budgets", rid))
        candidates = events["CANDIDATE"][-REPLICAS:]
        by_engine = {c["engine"]: c for c in candidates if c["routing_enabled"]}
        require(set(by_engine) == set(range(REPLICAS)), ("missing candidates", rid))
        if policy == "most-hit-q":
            best = max(c["hit_tokens"] for c in by_engine.values())
            tied = [i for i, c in by_engine.items() if c["hit_tokens"] == best]
            require(chosen == max(tied), ("last replica tie-break", rid))
            ties += len(tied) > 1
        elif policy in ("join-shortest-weight-q", "lmetric-q"):
            key = "shortest_weight_score" if policy == "join-shortest-weight-q" else "lmetric_score"
            for candidate in by_engine.values():
                scores = {"shortest_weight_score": 3*candidate["waiting"]+candidate["bs"],
                          "lmetric_score": (max(0, candidate["prefill"]) + max(0, client["input_tokens"]-candidate["hit_tokens"]))*(candidate["bs"]+1)}
                require(candidate[key] == scores[key], ("candidate score", rid))
            require(by_engine[chosen][key] == min(c[key] for c in by_engine.values()), ("chosen score", rid))
        elif policy == "preble-q":
            costs = {c["engine"]: c for c in events["PREBLE_CANDIDATE"][-REPLICAS:]}
            require(set(costs) == set(by_engine), ("Preble evidence", rid))
            high = max(c["hit_tokens"] for c in by_engine.values())/client["input_tokens"] > parameters["match_ratio_threshold"]
            key = (lambda i: (-by_engine[i]["hit_tokens"], costs[i]["preble_load"])) if high else (lambda i: costs[i]["preble_cost_scaled"])
            require(key(chosen) == min(map(key, by_engine)), ("Preble score", rid))
        elif policy == "dynamo-q":
            score, = events["DYNAMO_SCORE"]
            costs = {c["engine"]: (score["weight"]*c["potential_prefill_tokens"]/score["block_size"]+c["potential_decode_blocks"], c["tree_size"])
                     for c in score["candidates"] if c["routing_enabled"]}
            require(chosen == score["chosen"] and costs[chosen] == min(costs.values()), ("Dynamo score", rid))
        client.update(engine=chosen, route_wait_ns=dispatch["t_ns"]-enqueue["t_ns"], cached_tokens=backend["cached_tokens"])
    report = dict(passed=True, requests=len(expected), requests_per_replica=dict(sorted(Counter(r["engine"] for r in receipts).items())))
    if policy == "most-hit-q":
        require(ties > 0, "no affinity tie observed")
        report["most_hit_ties_verified"] = ties
    if policy == "lmetric-hotspot-q":
        with path.open() as stream:
            events = list(hotspot.records(stream))
        report["hotspot_audit"] = hotspot.audit(events)
        decisions = {row["request_id"]: row for tag, row in events if tag == "LMETRIC_HOTSPOT"}
        require(set(decisions) == set(expected) and all(row["chosen"] == actual[rid]["engine"] for rid, row in decisions.items()),
                "hotspot decisions do not match dispatches")
        require(report["hotspot_audit"]["diversions"] > 0, "no diversion observed in repeated-prefix probe")
    return report


async def check(root, out, policy, suites):
    directory = out / policy
    directory.mkdir()
    config = json.loads((ROOT / "configs/cpu_benchmark.json").read_text())["backend"]
    config.update(block_size=128, cache_blocks=1055, max_running=1, prefill_budget=2048,
                  base_step_ms=.25, prefill_tokens_per_second=2_000_000)
    engines = [CpuEngine(i, config) for i in range(REPLICAS)]
    child = None
    try:
        urls = [await e.start() for e in engines]
        write(directory / "clients.json", urls)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        binary = root / "bins" / policy
        cli = [str(binary), "--client-config", str(directory / "clients.json"), "--hostname", "127.0.0.1",
               "--port", str(port), "--model-name", CPU_MODEL, "--tokenizer-name", str(MODEL), "--use-tokenizer",
               "--chat-template-mode", "none", "--json-output", "--kvcache-block-size", "128",
               "--max-input-length", "131071", "--max-total-tokens", "131072"]
        env = environment() | {"LMETRIC_REQUIRE_KV_JOURNAL": "0", "ASCEND_RT_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}
        parameters = {}
        if policy in CONFIGS:
            flag, cfg = CONFIGS[policy]
            cli += [flag, str(root / cfg.name)]
            result = subprocess.run(cli + ["--check-policy-config"], env=env, capture_output=True, text=True, check=True)
            parameters = json.loads(result.stdout)
        write(directory / "config.json", dict(cpu_backend=config, router_command=cli, policy_parameters=parameters,
              binary_sha256=sha(binary), provenance="legacy_native_cpu_synthetic_backend"))
        with (directory / "router.log").open("x") as log:
            child = subprocess.Popen(cli, env=env, stdout=log, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{port}"
        receipts = []
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=75)) as client:
            for _ in range(160):
                require(child.poll() is None, ("router exited", policy, child.returncode))
                try:
                    async with client.get(base + "/health") as response:
                        if response.status == 200 and all(e.subscribers for e in engines):
                            break
                except aiohttp.ClientConnectionError:
                    pass
                await asyncio.sleep(.05)
            else:
                raise TimeoutError(f"Router not ready for {policy}")
            for name, (traces, concurrency, arrivals) in suites.items():
                rows = await replay(client, base + "/v1/chat/completions", CPU_MODEL, traces, concurrency, arrivals)
                receipts.extend(dict(suite=name, **row) for row in rows)
        actual = {}
        for engine in engines:
            engine.assert_drained()
            require(engine.failure is None, ("backend failure", engine.failure))
            for row in engine.records:
                require(row["rid"] not in actual, "duplicate backend admission")
                actual[row["rid"]] = row
        write(directory / "backend.json", list(actual.values()))
        write(directory / "requests.json", receipts)
        report = verify(directory, policy, receipts, actual, parameters)
        write(directory / "requests.json", receipts)
        write(directory / "summary.json", report)
        return report
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for engine in engines:
            if engine.task is not None:
                await engine.close()


async def main(args):
    args.out.mkdir(exist_ok=False)
    suites = workloads(args.run, args.mock_trace)
    write(args.out / "plan.json", dict(provenance="CPU simulation and mock Agent traces", mock_trace_sha256={str(p): sha(p) for p in args.mock_trace},
          suites={name: dict(task_concurrency=concurrency, arrivals=arrivals,
              budgets=[[(row.input_tokens, row.output_tokens) for row in calls] for calls in traces])
              for name, (traces, concurrency, arrivals) in suites.items()}))
    results, failures = {}, {}
    for policy in POLICIES:
        try:
            results[policy] = await check(args.run, args.out, policy, suites)
            print(policy, results[policy], flush=True)
        except Exception as exc:
            import traceback
            failures[policy] = traceback.format_exc()
            print(policy, repr(exc), flush=True)
    write(args.out / "summary.json", dict(passed=not failures, provenance="CPU simulation; no generated model solution",
          verified_policies=results, failures=failures, replicas=REPLICAS))
    require(not failures, "one or more CPU policy checks failed")


if __name__ == "__main__":
    opt = argparse.ArgumentParser(description=__doc__)
    opt.add_argument("--run", type=Path, required=True)
    opt.add_argument("--out", type=Path, required=True)
    opt.add_argument("--mock-trace", type=Path, action="append", required=True)
    asyncio.run(main(opt.parse_args()))
