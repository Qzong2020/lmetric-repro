"""Audit scheduler-visible regularity from the local workload archives."""

import argparse
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import hashlib
from itertools import combinations, groupby
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = Path("results")
FULL = RESULTS / "full_performance_20261028T140241Z"
DAG = RESULTS / "multi_agent_queue_20261029T092040Z"
WEKA_RAW = Path("data/weka/traces.jsonl")
WEKA_7B = RESULTS / "weka_sampled_20261109"
WEKA_14B = RESULTS / "qwen25_14b_weka_swe_20261123"
BRIEF = RESULTS / "research_brief_20261125"
CPU = RESULTS / "cpu/full/traces"
M0 = Path("go/slo-aware-agent-serving/results")
DUAL = RESULTS / "dual_npu_20261025_hyjc_9nd"
QWEN = {
    "Qwen A（交互）": Path("data/paper_cpu/qwen_traceA_blksz_16.jsonl"),
    "Qwen B（API）": Path("data/paper_cpu/qwen_traceB_blksz_16.jsonl"),
    "Qwen Coder": FULL / "data/qwen_coder_blksz_16.jsonl",
    "Qwen Thinking": FULL / "data/qwen_thinking_blksz_16.jsonl",
}
TOOL = FULL / "data/toolagent_trace.jsonl"
TTL = 10
LONG_PREFIX = 1024
FIT_FRACTION = 0.7
OUTPUT_BINS = (0, 16, 64, 256, 1024)


def jsonl(path):
    with (ROOT / path).open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def read(path):
    return json.loads((ROOT / path).read_bytes())


def csv_rows(path):
    with (ROOT / path).open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def source(path):
    return f"[{path}]({path})"


def group_train(key):
    number = int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "big")
    return number < FIT_FRACTION * 2**64


def lcp(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def overlap(left, right, block, left_len, right_len):
    return min(lcp(left, right), left_len // block, right_len // block) * block


@dataclass(slots=True)
class Example:
    output: int
    features: dict
    train: bool


@dataclass
class Trace:
    name: str
    path: Path
    examples: list[Example] = field(default_factory=list)
    prefixes: list = field(default_factory=list)
    arrivals: list = field(default_factory=list)
    details: Counter = field(default_factory=Counter)


def qvalues(values, percentiles=(10, 50, 90, 99)):
    return list(np.percentile(values, percentiles)) if len(values) else []


def number(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def quantiles(values, percentiles=(10, 50, 90, 99), digits=0):
    return "/".join(number(value, digits) for value in qvalues(values, percentiles)) or "—"


def percentage(fraction):
    return "—" if fraction is None else f"{fraction:.1%}"


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def cv(values):
    return fraction(float(np.std(values)), float(np.mean(values))) if len(values) else None


def spearman(x, y):
    def ranks(a):
        _, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inverse]

    if len(x) < 2 or min(x) == max(x) or min(y) == max(y):
        return None
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def prefix_row(previous_len, length, shared, serving_block):
    # Leave one prompt token for the first output, and count only full cache blocks.
    potential = max(0, min(shared, length - 1) // serving_block * serving_block)
    return shared, previous_len, length, potential


def arrival_stats(stamps):
    gaps = np.diff(sorted(stamps))
    if len(gaps) == 0:
        return gaps, []
    return gaps, [gaps / np.mean(gaps)] if np.mean(gaps) > 0 else []


def peak_width(stamps, window):
    times = sorted(stamps)
    stop = 0
    best = 0
    for index, stamp in enumerate(times):
        while stop < len(times) and times[stop] - stamp < window:
            stop += 1
        best = max(best, stop - index)
    return best


def read_qwen(name, path):
    trace = Trace(name, path)
    known = {}
    stamps = []
    for row in jsonl(path):
        rid, stamp = row["chat_id"], row["timestamp"]
        length, output = row["input_length"], row["output_length"]
        if (stamps and stamp < stamps[-1]) or rid in known or length <= 0 or output < 0:
            raise ValueError(f"{path}: non-monotonic time, duplicate chat_id or invalid length")
        hashes = array("q", row["hash_ids"])
        features = {"输入长度": length, "轮次": row["turn"]}
        for category in ("text", "image", "search", "file", "api"):
            features[f"请求类型={category}"] = int(row["type"] == category)
        parent = known.get(row["parent_chat_id"])
        # Session identity is used only for splitting. A same-timestamp parent
        # can determine the split but cannot supply online prefix features.
        root = parent[0] if parent else rid
        if row["parent_chat_id"] != -1 and parent is None:
            trace.details["missing_parent"] += 1
        if parent and parent[1] < stamp:
            _, _, prev_len, prev_hashes = parent
            shared = overlap(prev_hashes, hashes, 16, prev_len, length)
            trace.prefixes.append(prefix_row(prev_len, length, shared, 16))
            features.update({"前缀未覆盖": length - shared, "净输入增量": length - prev_len})
        elif parent:
            trace.details["tied_parent"] += 1
        known[rid] = root, stamp, length, hashes
        stamps.append(stamp)
        trace.examples.append(Example(output, features, group_train(root)))
    trace.arrivals.append(stamps)
    trace.details["groups"] = len({data[0] for data in known.values()})
    return trace


def read_tool():
    trace = Trace("Mooncake ToolAgent", TOOL)
    raws = list(jsonl(TOOL))
    stamps = [row["timestamp"] / 1000 for row in raws]
    cutoff = sorted(stamps)[int(FIT_FRACTION * len(stamps))]
    for row, stamp in zip(raws, stamps, strict=True):
        trace.examples.append(Example(row["output_length"], {"输入长度": row["input_length"]}, stamp < cutoff))
    trace.arrivals.append(stamps)
    return trace


def graph_summary(parents):
    children = defaultdict(list)
    remaining = {key: len(ps) for key, ps in parents.items()}
    depth = dict.fromkeys(parents, 1)
    for child, ps in parents.items():
        for parent in ps:
            children[parent].append(child)
    pending = [key for key, size in remaining.items() if size == 0]
    order = []
    for parent in pending:
        order.append(parent)
        for child in children[parent]:
            depth[child] = max(depth[child], depth[parent] + 1)
            remaining[child] -= 1
            if remaining[child] == 0:
                pending.append(child)
    if len(order) != len(parents):
        raise ValueError("Cyclic workload graph")
    return children, depth


def api_end(row):
    duration = row.get("api_time")
    return row["t"] + duration if duration is not None and math.isfinite(duration) and duration > 0 else None


def flatten_scopes(requests, scope=()):
    for index, row in enumerate(requests):
        if row["type"] == "subagent":
            yield from flatten_scopes(row["requests"], (*scope, index))
        else:
            yield scope, row


def weka_scope_features(rows, block):
    """Use the explicit scope and only arrivals/completions visible before each request."""
    rows.sort(key=lambda row: row["t"])
    completed = sorted(
        ((api_end(row), index, row) for index, row in enumerate(rows) if api_end(row) is not None),
        key=lambda item: item[:2],
    )
    features, prefixes = {}, []
    previous = latest_finished = None
    seen = finished = 0
    for stamp, cohort in groupby(rows, key=lambda row: row["t"]):
        cohort = list(cohort)
        while finished < len(completed) and completed[finished][0] < stamp:
            latest_finished = completed[finished][2]
            finished += 1
        for row in cohort:
            current = {"输入长度": row["in"], "轮次": seen + 1,
                       "流式": int(row["type"] == "s")}
            if previous is not None:
                shared = overlap(previous["hash_ids"], row["hash_ids"], block, previous["in"], row["in"])
                current.update({"前缀未覆盖": row["in"] - shared, "净输入增量": row["in"] - previous["in"]})
                if previous["model"] == row["model"]:
                    prefixes.append(prefix_row(previous["in"], row["in"], shared, 128))
            if latest_finished is not None:
                current["上一已完成输出"] = latest_finished["out"]
            features[id(row)] = current
        previous = cohort[-1]
        seen += len(cohort)
    return features, prefixes


@dataclass
class Weka:
    trace: Trace
    ttl: list[Example] = field(default_factory=list)
    chain_prefixes: list = field(default_factory=list)
    sibling_prefixes: list = field(default_factory=list)
    graph_sessions: list = field(default_factory=list)
    forks: list = field(default_factory=list)
    joins: list = field(default_factory=list)
    inferred_forks: list = field(default_factory=list)
    inferred_joins: list = field(default_factory=list)
    chain_wait: list = field(default_factory=list)
    join_wait: list = field(default_factory=list)
    after_join: list = field(default_factory=list)
    selected_outputs: list = field(default_factory=list)


def measure_raw_markers(raw, audit, block):
    groups = defaultdict(list)
    preceding = None
    for index, row in enumerate(raw):
        if row["type"] != "subagent":
            preceding = index
            continue
        if preceding is not None:
            groups[preceding].append((index, row))
    for position, markers in groups.items():
        if len(markers) > 1:
            audit.forks.append(len(markers))
            starts = [marker["t"] for _, marker in markers]
            audit.trace.details["fork_within_100ms"] += max(starts) - min(starts) <= 0.1
            seeds = [min((row for _, row in flatten_scopes(marker["requests"])),
                         key=lambda row: row["t"], default=None) for _, marker in markers]
            for left, right in combinations((row for row in seeds if row is not None), 2):
                audit.trace.details["all_sibling_pairs"] += 1
                if left["model"] == right["model"]:
                    audit.sibling_prefixes.append(
                        overlap(left["hash_ids"], right["hash_ids"], block, left["in"], right["in"])
                    )
        ends = []
        for _, marker in markers:
            # The marker carries the recorded interval when present.
            duration = marker.get("duration_ms")
            if duration is None or not math.isfinite(duration) or duration <= 0:
                break
            ends.append(marker["t"] + duration / 1000)
        if len(ends) != len(markers):
            audit.trace.details["missing_marker_duration_group"] += 1
            continue
        latest_child = max(ends)
        following = next((row for row in raw[markers[-1][0] + 1:]
                          if row["type"] != "subagent" and row["t"] + 1e-6 >= latest_child), None)
        if following is None:
            audit.trace.details["marker_group_without_resume"] += 1
            continue
        audit.joins.append(len(markers))
        parent_end = api_end(raw[position])
        if parent_end is None or parent_end > following["t"] + 1e-6:
            audit.trace.details["marker_group_without_valid_parent_end"] += 1
            continue
        audit.join_wait.append(max(0, latest_child - parent_end))
        audit.after_join.append(max(0, following["t"] - max(latest_child, parent_end)))


def read_weka(selected):
    sys.path.insert(0, str(ROOT / "scripts/real_agent_compare"))
    from prepare_weka import chain_detector, topology

    detect = chain_detector()
    audit = Weka(Trace("Weka 原始", WEKA_RAW))
    for index, session in enumerate(jsonl(WEKA_RAW)):
        raw, block = session["requests"], session["block_size"]
        if block != 64 or session["hash_id_scope"] != "local":
            raise ValueError("Unexpected Weka hash scope or block size")
        scopes = defaultdict(list)
        for scope, row in flatten_scopes(raw):
            if row["in"] != len(row["hash_ids"]) * block or row["out"] < 0 or row["t"] < 0:
                raise ValueError("Invalid local Weka request")
            scopes[scope].append(row)
        all_rows = [row for rows in scopes.values() for row in rows]
        stamps = [row["t"] for row in all_rows]
        horizon = max(stamps)
        train = index != selected and group_train(session["id"])
        audit.trace.details["train_sessions" if train else "test_sessions"] += 1
        audit.trace.details["sessions_with_marker"] += len(scopes) > 1
        audit.trace.details["explicit_markers"] += sum(row["type"] == "subagent" for row in raw)
        audit.trace.arrivals.append(stamps)
        for scope, rows in scopes.items():
            features, prefixes = weka_scope_features(rows, block)
            audit.trace.prefixes.extend(prefixes)
            arrivals = [row["t"] for row in rows]
            for row in rows:
                inputs = features[id(row)]
                inputs["显式子 Agent"] = int(bool(scope))
                audit.trace.examples.append(Example(row["out"], inputs, train))
                if index == selected:
                    audit.selected_outputs.append(row["out"])
                end = api_end(row)
                if end is None or end + TTL > horizon:
                    audit.trace.details["ttl_missing_end" if end is None else "ttl_censored"] += 1
                    continue
                start = bisect_left(arrivals, end)
                stop = bisect_right(arrivals, end + TTL)
                revisit = any(
                    row["model"] == child["model"] and lcp(row["hash_ids"], child["hash_ids"]) * block >= LONG_PREFIX
                    for child in rows[start:stop]
                )
                audit.ttl.append(Example(int(revisit), inputs, train))
        measure_raw_markers(raw, audit, block)
        # This pinned detector can read future output and timestamps. Its graph
        # stays outside the feature builder and is used only for descriptive checks.
        nodes, parents, agents, _ = topology(session, detect)
        if len(nodes) != len(all_rows):
            raise ValueError("Source and reconstructed Weka graph counts differ")
        children, depth = graph_summary(parents)
        audit.graph_sessions.append((max(depth.values()), len(nodes)))
        audit.inferred_forks.extend(len(cs) for cs in children.values() if len(cs) > 1)
        audit.inferred_joins.extend(len(ps) for ps in parents.values() if len(ps) > 1)
        for key, ps in parents.items():
            child = nodes[key]
            for parent_key in ps:
                if agents[key] != agents[parent_key]:
                    continue
                parent = nodes[parent_key]
                if parent["t"] >= child["t"]:
                    audit.trace.details["chain_time_order"] += 1
                    continue
                if child["model"] == parent["model"]:
                    shared = overlap(parent["hash_ids"], child["hash_ids"], block, parent["in"], child["in"])
                    audit.chain_prefixes.append(prefix_row(parent["in"], child["in"], shared, 128))
                end = api_end(parent)
                if end is None or end > child["t"]:
                    audit.trace.details["chain_missing_or_overlap"] += 1
                else:
                    audit.chain_wait.append(child["t"] - end)
        if (index + 1) % 100 == 0:
            print(f"  Weka 原始会话已读取 {index + 1}", flush=True)
    return audit


def seconds(ns):
    return ns / 1e9


@dataclass
class Replay:
    name: str
    path: Path
    arrivals: list
    outputs: list
    sends_after_ready: list = field(default_factory=list)
    chain_wait: list = field(default_factory=list)
    join_wait: list = field(default_factory=list)
    join_residual: list = field(default_factory=list)
    backend_wait: list = field(default_factory=list)
    route_wait: list = field(default_factory=list)
    before_first_work: list = field(default_factory=list)
    forks: list = field(default_factory=list)
    joins: list = field(default_factory=list)
    graph_nodes: list = field(default_factory=list)
    latest_parent_chain: int = 0
    sibling: list = field(default_factory=list)
    fork_release_spans: list = field(default_factory=list)


def arrivals_from(rows):
    start = min(row["sent_ns"] for row in rows)
    return [seconds(row["sent_ns"] - start) for row in rows]


def completion_path(nodes, parents):
    """Follow observed last-finishing prerequisites back from the final completion."""
    def end(key):
        return nodes[key]["end_ns"]

    current = max(nodes, key=end)
    count = 1
    while parents[current]:
        current = max(parents[current], key=end)
        count += 1
    return count


def read_dag():
    representative = DAG / "policy_0_join-shortest-weight-q/load_80_reconciled.jsonl"
    trace = Trace("六节点 DAG（固定预算）", representative)
    runs = []
    roles = read(DAG / "method.json")["outputs"]
    for path in sorted((ROOT / DAG).glob("policy_*/load_*_reconciled.jsonl")):
        path = path.relative_to(ROOT)
        is_reference = path == representative
        rows = list(jsonl(path))
        by_workflow = defaultdict(dict)
        for row in rows:
            by_workflow[row["workflow_id"]][row["node"]] = row
        assert all(len(workflow) == len(roles) for workflow in by_workflow.values())
        assert len(rows) == 6 * len(by_workflow) == 384
        name = path.parent.name.split("_", 2)[2] + " " + path.name.split("_")[1] + "%"
        replay = Replay(name, path, arrivals_from(rows), [len(row["generated_ids"]) for row in rows])
        for wid, nodes in by_workflow.items():
            assert set(nodes) == set(roles)
            parents = {node: row["parents"] for node, row in nodes.items()}
            children, depth = graph_summary(parents)
            replay.graph_nodes.append((max(depth.values()), len(nodes)))
            replay.latest_parent_chain += completion_path(nodes, parents)
            for child_names in children.values():
                if len(child_names) < 2:
                    continue
                replay.forks.append(len(child_names))
                first = [nodes[child]["ready_ns"] for child in child_names]
                replay.fork_release_spans.append(seconds(max(first) - min(first)))
                for left, right in combinations(child_names, 2):
                    replay.sibling.append(lcp(nodes[left]["input_tokens"], nodes[right]["input_tokens"]))
            for role, row in nodes.items():
                lag = seconds(row["sent_ns"] - row["ready_ns"])
                assert row["status"] == 200 and min(lag, row["end_ns"] - row["sent_ns"]) >= 0
                assert len(row["generated_ids"]) == roles[role]
                replay.sends_after_ready.append(lag)
                features = {"输入长度": len(row["input_tokens"]), "DAG 深度": depth[role],
                            "汇合节点": int(len(parents[role]) > 1)}
                for node in roles:
                    features[f"DAG 角色={node}"] = int(node == role)
                if parents[role]:
                    ds = [nodes[parent] for parent in parents[role]]
                    assert max(parent["end_ns"] for parent in ds) <= row["ready_ns"]
                    donor = nodes["planner"] if len(ds) > 1 else ds[0]
                    current, previous = row["input_tokens"], donor["input_tokens"]
                    shared = lcp(previous, current)
                    features.update({"上一已完成输出": len(donor["generated_ids"]),
                                     "净输入增量": len(current) - len(previous),
                                     "前缀未覆盖": len(current) - shared})
                    if is_reference:
                        trace.prefixes.append(prefix_row(len(previous), len(current), shared, 128))
                    if len(ds) > 1:
                        replay.joins.append(len(ds))
                        latest = max(parent["end_ns"] for parent in ds)
                        replay.join_wait.append(seconds(latest - donor["end_ns"]))
                        replay.join_residual.append(seconds(row["sent_ns"] - latest))
                    else:
                        replay.chain_wait.append(seconds(row["sent_ns"] - donor["end_ns"]))
                if is_reference:
                    trace.examples.append(Example(len(row["generated_ids"]), features, wid < 45))
        if is_reference:
            trace.arrivals.append(replay.arrivals)
        runs.append(replay)
    return trace, runs


def read_cpu():
    traces = {}
    for path in sorted((ROOT / CPU).glob("*.json")):
        scenario, _, seed, _ = path.stem.split("-")
        trace = traces.setdefault(scenario, Trace(f"CPU {scenario}", CPU))
        rows = read(path.relative_to(ROOT))
        trace.arrivals.append([row["at"] for row in rows])
        trace.details["groups"] += 1
        previous = None
        for row in rows:
            trace.examples.append(Example(row["output_length"], {"输入长度": row["input_length"]}, seed != "43"))
            prompt = row["prompt"].split()
            if previous is not None:
                shared = lcp(previous, prompt) // 16 * 16
                trace.prefixes.append(prefix_row(len(previous), len(prompt), shared, 16))
            previous = prompt
    return traces


def read_m0():
    traces = {}
    hashes = set()
    pauses, resume_burst = [], []
    for path in sorted((ROOT / M0).glob("*/traces/m0--*.jsonl")):
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest in hashes:
            continue
        hashes.add(digest)
        _, mix, _, _ = path.stem.split("--")
        trace = traces.setdefault(mix, Trace(f"M0 {mix}", M0))
        trace.details["groups"] += 1
        events = [json.loads(line) for line in content.splitlines()]
        assert digest == read(path.relative_to(ROOT).with_suffix(".manifest.json"))["trace_sha256"]
        by_event = {row["event_id"]: row for row in events}
        arrival, runs = [], Counter()
        for row in events:
            kind = row["event_type"]
            if kind == "request":
                arrival.append(row["arrival_ms"] / 1000)
                trace.examples.append(Example(row["output_tokens"], {"输入长度": row["prompt_tokens"]}, True))
            elif kind == "resume":
                parent = by_event[row["resume_of"]]
                delta = row["arrival_ms"] - parent["arrival_ms"]
                assert parent["event_type"] == "pause" and delta >= 0
                pauses.append(delta / 1000)
                runs[row["arrival_ms"]] += 1
        trace.arrivals.append(arrival)
        resume_burst.extend(runs.values())
    return traces, pauses, resume_burst


def make_weka_replay(label, path, rows, same_agent):
    """Dependency readiness is on the client/scheduler clock, separate from backend wait."""
    by_index = {row["index"]: row for row in rows}
    assert len(rows) == len(by_index) == 952
    replay = Replay(label, path, arrivals_from(rows), [row["out"] for row in rows])
    parents = {row["index"]: row["parents"] for row in rows}
    children, depth = graph_summary(parents)
    per_instance = defaultdict(list)
    for row in rows:
        key = row["index"]
        per_instance[row["instance"]].append(key)
        assert row["sent_ns"] >= row["ready_ns"]
        replay.sends_after_ready.append(seconds(row["sent_ns"] - row["ready_ns"]))
        if row.get("first_work_ns") is not None:
            waiting = row["first_work_ns"] - row["sent_ns"]
            assert waiting >= 0
            replay.before_first_work.append(seconds(waiting))
        if row.get("backend_wait_ns") is not None:
            assert min(row["backend_wait_ns"], row["route_wait_ns"]) >= 0
            replay.backend_wait.append(seconds(row["backend_wait_ns"]))
            replay.route_wait.append(seconds(row["route_wait_ns"]))
        if len(children[key]) > 1:
            replay.forks.append(len(children[key]))
            releases = [by_index[child]["ready_ns"] for child in children[key]]
            replay.fork_release_spans.append(seconds(max(releases) - min(releases)))
        ps = [by_index[parent] for parent in parents[key]]
        if ps:
            assert max(parent["end_ns"] for parent in ps) <= row["ready_ns"]
        if len(ps) > 1:
            replay.joins.append(len(ps))
            # Keep only joins with a syntax-defined same-agent predecessor for a main-flow pause.
            same = [p for p in ps if same_agent[p["index"]] == same_agent[key]]
            if len(same) == 1:
                latest = max(p["end_ns"] for p in ps)
                replay.join_wait.append(seconds(latest - same[0]["end_ns"]))
                replay.join_residual.append(seconds(row["sent_ns"] - latest))
        elif ps and same_agent[ps[0]["index"]] == same_agent[key]:
            replay.chain_wait.append(seconds(row["sent_ns"] - ps[0]["end_ns"]))
    for keys in per_instance.values():
        replay.graph_nodes.append((max(depth[key] for key in keys), len(keys)))
        replay.latest_parent_chain += completion_path({key: by_index[key] for key in keys}, parents)
    assert len(per_instance) == 8 and all(len(keys) == 119 for keys in per_instance.values())
    return replay


def read_replays():
    metadata = {row["source_index"]: row for row in read(WEKA_7B / "fixture_metadata.json")}
    grouped = defaultdict(list)
    for row in csv_rows(BRIEF / "03_replay_requests.csv"):
        grouped[row["group"]].append(row)
    replays = []
    same_agent = {}
    for group, records in sorted(grouped.items()):
        if not group.startswith("weka_policy_"):
            continue
        paths = {row["source_dependency"] for row in records}
        assert len(paths) == 1
        path = Path(paths.pop())
        dep = {row["source_index"]: row for row in jsonl(path)}
        current_agents = {i: row["agent_id"] for i, row in dep.items()}
        assert not same_agent or same_agent == current_agents
        same_agent = current_agents
        rows = []
        for record in records:
            i = int(record["source_index"])
            base = dep[i]
            for key in ("sent_ns", "ready_ns", "end_ns", "request_id"):
                assert int(record[key]) == int(base[key])
            assert base["parents"] == metadata[i]["parents"]
            row = {**base, "index": i, "instance": int(record["instance"]),
                   "out": int(record["output_tokens"]), "first_work_ns": int(record["first_work_ns"])}
            assert row["out"] == metadata[i]["output_length"]
            rows.append(row)
        replays.append(make_weka_replay(f"7B {records[0]['policy']} {float(records[0]['nominal_rps']):g} RPS",
                                        path, rows, same_agent))
    assert len(replays) == 8
    for path in sorted((ROOT / WEKA_14B).glob("*/joined.jsonl")):
        path = path.relative_to(ROOT)
        rows = []
        for capture in jsonl(path):
            fixture = capture["fixture"]
            i = fixture["source_index"]
            assert fixture["parents"] == metadata[i]["parents"] and capture["status"] == 200
            assert capture["output_tokens"] == fixture["output_length"] == metadata[i]["output_length"]
            assert capture["backend_wait_ns"] == capture["first_prefill_scheduled_ns"] - capture["backend_admitted_ns"]
            assert capture["route_wait_ns"] == capture["router_dispatched_ns"] - capture["router_enqueued_ns"]
            rows.append({**capture, "index": i, "instance": fixture["workflow_index"],
                         "parents": fixture["parents"], "out": capture["output_tokens"]})
        name = path.parent.name.split("_", 2)[2].rsplit("_attempt_", 1)[0]
        replays.append(make_weka_replay(f"14B {name} 4 RPS", path, rows, same_agent))
    return replays


def read_retention():
    """Read independently extracted physical residency from the existing join audit."""
    groups = defaultdict(list)
    for row in csv_rows(BRIEF / "01_join_events.csv"):
        if not row["original_card_contiguous_after"] or not row["shared_full_input_blocks"]:
            continue
        if row["dataset"] == "weka_7b" and row["endpoint_state_stable_in_covering_step"] != "True":
            continue
        if not all((ROOT / row[field]).is_file() for field in ("source_original_card", "source_join_card", "source_requests")):
            raise ValueError("Join audit source is absent")
        shared = int(row["shared_full_input_blocks"]) * 128
        old = int(row["original_card_contiguous_after"]) * 128
        hit = int(row["join_hit_tokens"])
        assert 0 <= old <= shared
        groups[row["dataset"], row["same_card"] == "True"].append(
            (shared, old, hit, max(0, old - hit), int(row["original_card_contiguous_before"]) * 128)
        )
    return groups


def dual_inventory():
    trace = DUAL / "benchmark_baseline_attempt1/trace_definition.json"
    repeats_file = DUAL / "benchmark_request_audit.json"
    records = read(trace)
    audit = read(repeats_file)
    unique = sum(map(len, records.values()))
    output_budgets = {
        int(key.rsplit("_", 1)[-1])
        for trial in audit["sessions"].values()
        for key, count in trial.items()
        if key.startswith("generated_len_") and count == trial["requests"]
    }
    return len(records), unique, audit["total_requests"], sorted(output_budgets), trace, repeats_file


@dataclass
class Fit:
    rule: str
    train_n: int
    test_n: int
    train_rate: float | None
    test_rate: float | None
    precision: float | None
    recall: float | None
    predicted: int
    true_positive: int
    status: str


def fit_stump(examples, positive, selected_features=None):
    """Select one threshold, direction and missing branch using training F1 only."""
    names = sorted(set().union(*(row.features for row in examples)))
    if selected_features is not None:
        names = [name for name in names if name in selected_features]
    train = np.array([row.train for row in examples])
    y = np.array([positive(row.output) for row in examples])
    yt, ye = y[train], y[~train]
    positives = int(yt.sum())
    if not len(yt) or not len(ye) or positives in (0, len(yt)):
        status = "训练标签单一" if len(yt) and len(ye) else "缺少测试或训练组"
        return Fit("—", len(yt), len(ye), fraction(positives, len(yt)), fraction(int(ye.sum()), len(ye)),
                   None, None, 0, 0, status)

    best_score = -1
    best_rule = None
    best_predictions = None
    for name in names:
        x = np.array([row.features.get(name, math.nan) for row in examples], dtype=float)
        xt, xe = x[train], x[~train]
        valid = xt[~np.isnan(xt)]
        if len(valid) < 2:
            continue
        thresholds = np.unique(np.percentile(valid, [0, 1, 2, 5, *range(10, 100, 5), 98, 99, 100]))
        for threshold in thresholds:
            for symbol, comparison in (("≤", np.less_equal), (">", np.greater)):
                for missing_positive in (False, True):
                    pred = np.where(np.isnan(xt), missing_positive, comparison(xt, threshold))
                    tp = int(np.count_nonzero(pred & yt))
                    score = 2 * tp / (positives + int(pred.sum()))
                    if score > best_score:
                        best_score = score
                        cut = f"{threshold:,.2f}".rstrip("0").rstrip(".")
                        best_rule = f"{name}{symbol}{cut}" + ("（缺失判正）" if missing_positive else "")
                        best_predictions = np.where(np.isnan(xe), missing_positive, comparison(xe, threshold))
    if best_predictions is None:
        raise ValueError("No usable arrival-time model feature")
    tp = int(np.count_nonzero(best_predictions & ye))
    pred = int(best_predictions.sum())
    return Fit(best_rule, len(yt), len(ye), float(np.mean(yt)), float(np.mean(ye)),
               fraction(tp, pred), fraction(tp, int(ye.sum())), pred, tp, "OK")


def table(header, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |"

    return "\n".join((line(header), line(["---"] * len(header)), *(line(row) for row in rows)))


def outputs(trace):
    return [row.output for row in trace.examples]


def output_row(name, lengths, path):
    n = len(lengths)
    peaks = "、".join(f"{length} ({percentage(count/n)})"
                    for length, count in Counter(lengths).most_common(3))
    arr = np.array(lengths)
    cumulative = [0, *(int(np.count_nonzero(arr <= cut)) for cut in OUTPUT_BINS), n]
    histogram = "/".join(f"{(b-a)/n:.1%}" for a, b in zip(cumulative, cumulative[1:]))
    return name, f"{n:,}", quantiles(lengths), percentage(cumulative[2]/n), percentage(cumulative[3]/n), histogram, peaks, source(path)


def prediction_row(name, threshold, fit, input_fit):
    tested = f"{fit.train_n:,}/{fit.test_n:,}"
    if fit.status != "OK":
        return name, threshold, tested, percentage(fit.test_rate), fit.status, "—", "—", "—"
    return (name, threshold, tested, percentage(fit.test_rate), fit.rule,
            f"{percentage(fit.precision)} / {percentage(fit.recall)}",
            f"{fit.true_positive:,}/{fit.predicted:,}",
            f"{percentage(input_fit.precision)} / {percentage(input_fit.recall)}")


def correlations(trace):
    rows = []
    for key in ("输入长度", "轮次", "DAG 深度", "汇合节点", "前缀未覆盖",
                "净输入增量", "上一已完成输出", "显式子 Agent"):
        eligible = [(row.features[key], row.output) for row in trace.examples if key in row.features]
        if eligible:
            value = spearman(*zip(*eligible))
            rows.append(f"{key} {number(value)} ({len(eligible):,})")
    return trace.name, "、".join(rows), source(trace.path)


def prefix_stats(rows):
    if not rows:
        return ["—"] * 8
    shared, previous, current, potential = map(np.array, zip(*rows))
    new = current - shared
    net = current - previous
    return (f"{len(rows):,}", quantiles(100 * shared / current, (10, 50, 90), 1),
            quantiles(new, (50, 90)), number(cv(new)),
            quantiles(net, (50, 90)), percentage(float(np.mean(net < 0))),
            percentage(float(np.mean(net >= LONG_PREFIX))), quantiles(potential))


def prefix_rows(weka, qwen, dag):
    yield "Weka 同显式作用域相邻到达（同模型）", *prefix_stats(weka.trace.prefixes), source(WEKA_RAW)
    yield "Weka 推断同链邻边（同模型）", *prefix_stats(weka.chain_prefixes), source(WEKA_RAW)
    for trace in (*qwen, dag):
        yield trace.name, *prefix_stats(trace.prefixes), source(trace.path)


def retention_summary(groups):
    rows = []
    for key, values in sorted(groups.items()):
        dataset, same = key
        shared, old, hit, penalty, before = map(np.array, zip(*values))
        rows.append((
            {"synthetic": "六节点 DAG", "weka_7b": "Weka 7B"}.get(dataset, dataset),
            "同卡" if same else "切卡", len(values),
            quantiles(old, (10, 50, 90)), quantiles(hit, (10, 50, 90)),
            quantiles(penalty, (10, 50, 90)) if not same else "—",
            percentage(float(np.mean(old < before))), percentage(float(np.median(old / shared))),
        ))
    return rows


def arrival_row(name, buckets, path):
    gaps, normalized, peaks = [], [], []
    for stamps in buckets:
        absolute, scaled = arrival_stats(stamps)
        gaps.extend(absolute)
        normalized.extend(scaled)
        peaks.append(peak_width(stamps, 0.1))
    measure = cv(np.concatenate(normalized)) if normalized else None
    return (name, len(buckets), f"{len(gaps):,}", quantiles(gaps, digits=3), number(measure),
            percentage(fraction(sum(g <= 0.1 for g in gaps), len(gaps))),
            f"{number(np.median(peaks), 0)} / {max(peaks)}", source(path))


def wait_row(name, waits, path):
    return (name, f"{len(waits):,}", quantiles(waits, (50, 90, 99), 3),
            percentage(fraction(sum(wait <= TTL for wait in waits), len(waits))),
            percentage(fraction(sum(wait >= 60 for wait in waits), len(waits))), source(path))


def replay_row(replay):
    stages = (replay.chain_wait, replay.join_wait, replay.join_residual,
              replay.sends_after_ready, replay.before_first_work, replay.route_wait, replay.backend_wait)
    return replay.name, *(quantiles(stage, (50, 90), 3) for stage in stages), source(replay.path)


def graph_row(name, shapes, forks, joins, synchronized, path, realized=None):
    n = sum(size for _, size in shapes)
    return (name, f"{len(shapes):,}/{n:,}", f"{len(forks):,}", f"{len(joins):,}",
            quantiles(forks, (50, 90, 100)), quantiles(joins, (50, 90, 100)),
            f"{synchronized:,}/{len(forks):,}" if synchronized is not None else "—",
            percentage(fraction(sum(size for size, _ in shapes), n)),
            percentage(fraction(realized, n)) if realized is not None else "—", source(path))


def report_inventory(weka, qwen, tool, dag_runs, replays, cpu, m0, selected):
    counts = weka.trace.details
    mix_count, unique, audited, budgets, dual_plan, dual_audit = dual_inventory()
    go_summary = M0 / "m0-concurrent-serving-20260817/summary.json"
    go_served = read(go_summary)["request_count"]
    return "\n".join((
        "## 数据盘点",
        "",
        table(("本地数据", "覆盖与用途", "出处"), (
            ("Weka 原始 Agent", f"{len(weka.graph_sessions)} 个会话，{len(weka.trace.examples):,} 个模型调用，"
             f"{counts['sessions_with_marker']} 个会话有显式子 Agent，{counts['explicit_markers']:,} 个顶层子 Agent 标记。"
             "有模型、时间、长度、匿名块哈希和部分分支标记。", source(WEKA_RAW)),
            ("Weka 7B 和 14B DAG 回放",
             f"冻结源会话索引 {selected}（从 0 起），{len(weka.selected_outputs)} 个不同请求位置 × 8 实例。"
             f"纳入 {sum(r.name.startswith('7B ') for r in replays)} 组 7B 和 "
             f"{sum(r.name.startswith('14B ') for r in replays)} 组完成的 14B。"
             "早期 Weka/Trace B 目录、抽样复查和时间序列均为同源，另有中断采集。",
             " · ".join(map(source, (WEKA_7B / "weka_validation.json", WEKA_14B / "comparison_4rps.md",
                                     RESULTS / "weka_trace_b_compare_20261030T170218Z/weka_validation.json",
                                     RESULTS / "qwen25_14b_cpu_20261123/interrupted_capture/summary.json")))),
            ("六节点合成 DAG",
             f"{len(dag_runs)} 组、{sum(len(r.outputs) for r in dag_runs):,} 实测请求。每组复用 64 个根任务。"
             "扩展的 80%/110% 方案只冻结了输入。",
             " · ".join(map(source, (DAG / "groups.csv", DAG / "root_tasks.json",
                                     RESULTS / "multi_agent_80_110_plan_20261030T164728Z/plan_zh.md")))),
            ("Qwen 生产匿名轨迹",
             "、".join(f"{t.name} {len(t.examples):,}" for t in qwen)
             + "。A 是普通交互的近似对照，B 提供无记录父边的 API 到达对照。Coder、Thinking 是额外的应用类型切面，Agent 身份及多父 DAG 缺失。",
             " · ".join(source(t.path) for t in qwen)),
            ("Mooncake ToolAgent",
             f"{len(tool.examples):,} 条工具型工作负载入口记录，有时间、输入/输出长度和 512-token 块哈希。"
             "会话、父边、工具事件、完成时钟和语义文本缺失。",
             " · ".join(map(source, (TOOL, FULL / "kimi_inventory.json")))),
            ("CPU 普通、共享和热点对照",
             f"{sum(t.details['groups'] for t in cpu.values())} 份冻结输入，"
             f"{sum(len(t.examples) for t in cpu.values()):,} 条。"
             "no_share、shared、mixed 用独立指数间隔，hotspot_burst 分段调速。",
             " · ".join(map(source, (CPU, Path("scripts/cpu_benchmark.py"))))),
            ("Go M0 合成工作负载",
             f"按内容去重 {sum(t.details['groups'] for t in m0.values())} 份。"
             f"包括短长混合、缓存命中/未命中、工具暂停后集中恢复。另有 {go_served} 条确定性负载的硬件观测及压力扫参。",
             " · ".join(map(source, (M0, go_summary, Path("go/slo-aware-agent-serving/docs/M0_TRACE_GENERATOR.md"))))),
            ("双卡普通诊断流",
             f"{mix_count} 种前缀配方，共 {unique} 个输入位置。7B 审计 {audited} 条（含预热），"
             f"固定输出 {', '.join(map(str, budgets))} token。相同到达计划也用于 0.6B 核验。",
             " · ".join(map(source, (dual_plan, dual_audit, Path("docs/dual_npu_preliminary_benchmark.md"))))),
            ("SWE-bench Verified", "任务 Parquet、本地 mock 轨迹和验证准备可用。记录显示完成真实评测 0 项。",
             " · ".join(map(source, (Path("data/swebench_cpu/verified-test.parquet"),
                                     RESULTS / "swebench_cpu_20261122/completion.json",
                                     RESULTS / "qwen25_14b_cpu_20261123/evaluation/summary.json")))),
        )),
        "",
        "Trace A/B 的 CPU、四卡和截断回放沿用原始语料。"
        "另有固定长上下文、单请求缓存、路由器热点等诊断，不计入独立 Agent 轨迹。"
        + " · ".join(map(source, (FULL / "intended_config.json", RESULTS / "ptoken_audit_20261027/REPORT.md",
                                  RESULTS / "lmetric_hotspot_20261121/changing_workload_audit.json"))) +
        " 本地资料列出了 MAESTRO、MAServeBench 等候选，本次只发现其说明。"
        + source(Path("docs/public_agent_workload_options_20261031.md")),
    ))


def report_output(weka, observed, planned, predictions):
    return "\n".join((
        "## 1. 输出长度与在线预测", "",
        "区间占比依次为 0、1–16、17–64、65–256、257–1,024、>1,024 token。"
        " 六节点、M0 短长混合和 CPU mixed 的离散峰由负载配方产生。"
        " 生产轨迹同时列出区间和精确长度尖峰，峰数未经显著性检验。", "",
        table(("语料", "N", "P10/50/90/99", "≤16", "≤64", "区间占比", "前三精确长度及占比", "出处"), (
            *(output_row(t.name, outputs(t), t.path) for t in observed),
            output_row("Weka 回放单源去重", weka.selected_outputs, WEKA_7B / "weka_validation.json"),
            *(output_row(t.name, outputs(t), t.path) for t in planned),
        )), "",
        "关联表给 Spearman ρ（可用对数）。输出、当前请求耗时、实际引擎命中和事后拓扑均排除在模型输入之外。"
        " Qwen 完成时钟缺失，历史输出从特征中剔除。Weka 的历史输出严格先于当前到达完成。"
        " Weka、Qwen 和 ToolAgent 的模板原文缺失。"
        " 六节点显式角色在请求模板/编排元数据中已知，Weka 的显式作用域需由编排侧透传给路由器。", "",
        table(("语料", "ρ（N）", "出处"), map(correlations, observed)), "",
        "单层阈值规则在训练集最大化 F1，缺失值单独分支。"
        f" Weka 按源会话分组（{weka.trace.details['train_sessions']}/{weka.trace.details['test_sessions']} 个训练/测试会话），"
        "冻结的回放源会话始终留出。Qwen 按会话根分组，B 每行独立。ToolAgent 按时间切分，时间戳相同的记录在同侧。"
        " 六节点按 Workflow 启动顺序留出末 19 个。CPU mixed 留出种子 43。"
        " 全判短基线的精确率等于测试正例比例，召回率在有正例时为 100%。"
        " 单一训练标签、零分母和缺失字段以 — 表示。", "",
        table(("语料", "短阈值", "训练/测试请求", "测试正例", "所选规则", "精确率/召回率", "真阳/判阳",
               "仅输入长度 P/R"),
              (prediction_row(name, limit, *pair) for (name, limit), pair in predictions.items())),
    ))


def report_prefix(weka, qwen, dag, baseline_dag, retention, no_share):
    wparts, dparts = weka.sibling_prefixes, baseline_dag.sibling
    weka_stats = prefix_stats(weka.chain_prefixes)
    qwen_stats = prefix_stats(qwen[0].prefixes)
    additional = BRIEF / "01_weka_14b_additional_joins.csv"
    observed_hits = defaultdict(list)
    for row in csv_rows(additional):
        assert row["original_card_residency_available"] == "False"
        assert row["join_http_status"] == "200" and (ROOT / row["source"]).is_file()
        observed_hits[row["main_engine"] == row["join_engine"]].append(int(row["join_hit_tokens"]))
    actual = ", ".join(f"{'同卡' if same else '切卡'} {len(hits)} 个，实际命中 P50/P90 {quantiles(hits, (50, 90))}"
                       for same, hits in sorted(observed_hits.items()))
    return "\n".join((
        "## 2. 前缀复用与增量", "",
        "覆盖率为相同前导完整块 token / 当前输入。未覆盖量为当前输入减完整块前缀，净增量为当前输入减上一输入。"
        " Weka 两种口径分别使用同一显式作用域内严格早于当前的前次到达，以及事后推断的同链邻边。"
        " Weka 与合成 DAG 的可保留量按 128-token 后端块下取整，Qwen 用 16-token 源块。"
        " 潜在损失是假设旧卡全保留且新卡无对应前缀时的损失，逐请求保留至少一 token 首次计算。"
        " 六节点对子使用直接父节点，汇合使用休眠主流的 planner。ToolAgent 和 Qwen B 缺少可用轮次父边。", "",
        table(("相邻口径", "N", "覆盖 % P10/50/90", "未覆盖 P50/90", "未覆盖 CV", "净增 P50/90",
               "缩短", "净增≥1,024", "潜在损失 P10/50/90/99", "出处"),
              (*prefix_rows(weka, qwen, dag),
               ("CPU no_share 相邻独立请求", *prefix_stats(no_share.prefixes), source(no_share.path)))), "",
        f"- **上下文增长。** Weka 推断同链的净增 P50/P90 为 {weka_stats[4]} token，收缩占 {weka_stats[5]}，"
        f"净增 ≥1,024 占 {weka_stats[6]}。Qwen A 分别为 {qwen_stats[4]} token、{qwen_stats[5]} 和 {qwen_stats[6]}。"
        f"在这些采样中，用固定的每轮增量会漏掉较大跳变。 {source(WEKA_RAW)} · {source(qwen[0].path)}",
        f"- **跨分支。** Weka 显式扇出首调用的 {len(wparts):,}/"
        f"{weka.trace.details['all_sibling_pairs']:,} 个同模型兄弟对中，"
        f"共享 ≥1,024 token 占 {percentage(fraction(sum(v >= LONG_PREFIX for v in wparts), len(wparts)))}，"
        f"共享长度 P50/P90 为 {quantiles(wparts, (50, 90))}。"
        f" 六节点 80% 最短队列的 {len(dparts):,} 个 worker 对共享长度 P50/P90 为 "
        f"{quantiles(dparts, (50, 90))}，≥1,024 占 {percentage(fraction(sum(v >= LONG_PREFIX for v in dparts), len(dparts)))}。"
        f" {source(WEKA_RAW)} · {source(dag.path)}",
        "- **物理驻留。** 原卡连续块按发送时点，实际命中来自执行卡。"
        "差额为 max(原卡连续 token − 执行卡实际命中, 0)。Weka 7B 为锚定主流的 64 个汇合，"
        "发送端点所在引擎步内的状态稳定。",
        "实际路由两组有选择偏差。净收益需考虑目标卡驻留和排队。"
        f" {source(BRIEF / '01_join_events.csv')} · {source(BRIEF / 'analyze.py')}", "",
        table(("汇合样本", "实际路由", "N", "发送时原卡连续 P10/50/90", "实际命中 P10/50/90",
               "切卡差额 P10/50/90", "原卡连续较休眠前缩短", "原卡连续/逻辑共享 P50"),
              retention_summary(retention)),
        "",
        f"Weka 14B 的锚定主流汇合另有{actual} token。原卡同时驻留字段缺失，"
        f"因此这里仅提供执行卡实测命中。 {source(additional)}",
    ))


def report_wait(weka, dag_runs, baseline_dag, replays, pauses, ttl):
    details = weka.trace.details
    return "\n".join((
        "## 3. 轮间休眠、工具与排队", "",
        f"原始 Weka 同链残余为下一次到达减前次 API 完成。剔除时序反转或同刻 {details['chain_time_order']:,} 条，"
        f"API 完成缺失或重叠 {details['chain_missing_or_overlap']:,} 条。原始外部工具的开始/结束事件缺失，"
        "残余包含工具、编排等可能来源。显式汇合按前置外层调用、最后一个子 Agent 标记结束、其后开始的第一个外层调用配对。"
        f"剔除标记时长缺失 {details['missing_marker_duration_group']:,} 组，"
        f"缺少后续外层调用 {details['marker_group_without_resume']:,} 组。"
        f"能配对后续外层调用但前置完成无法对齐 {details['marker_group_without_valid_parent_end']:,} 组只计拓扑候选。"
        " Weka 回放关闭原始工具等待。M0 pause/resume 为预设工具等待。", "",
        table(("等待定义", "N", "P50/90/99 (s)", "≤10 s", "≥60 s", "出处"), (
            wait_row("Weka 原始同链前次完成→下一次到达", weka.chain_wait, WEKA_RAW),
            wait_row("Weka 原始主流完成→最后子 Agent 结束", weka.join_wait, WEKA_RAW),
            wait_row("Weka 原始所有锚点结束→外层恢复", weka.after_join, WEKA_RAW),
            wait_row("六节点全部实测组 planner→最后 worker 完成", [v for run in dag_runs for v in run.join_wait], DAG),
            wait_row("M0 计划工具 pause→resume", pauses, M0),
        )), "",
        "回放表用 P50/P90 秒。局部汇合等待从同链前驱完成计至所有父依赖完成。"
        " 7B 的发送→首次工作含接入等额外耗时，纯路由和纯后端排队字段缺失。"
        " 14B 路由等待为网关入队→派发，后端等待为后端接纳→首次 Prefill 调度。"
        f" 7B 首次工作来自 {source(BRIEF / '03_replay_requests.csv')}，出入时间与依赖结果逐条核验。", "",
        table(("回放组", "同链残余", "汇合依赖", "末依赖→发送", "就绪→发送", "发送→首次工作",
               "路由等待", "纯后端等待", "出处"),
              (replay_row(replay) for replay in (baseline_dag, *replays))), "",
        f"**TTL 留出验证。** 标签是完成后 10 s 内同一显式作用域、同模型、"
        f"共享至少 {LONG_PREFIX:,} token 前缀的调用再次到达。只在会话最后一次到达覆盖完整观察窗时打标签。"
        f"完成时间缺失 {details['ttl_missing_end']:,} 次，会话尾部右删失 {details['ttl_censored']:,} 次。"
        " 模型在当前调用到达时取特征，释放时可沿用该规则。前缀重访是逻辑需求，物理驻留另见 §2。", "",
        table(("训练/测试", "测试快重访率 / 全判快 P", "规则", "精确率", "召回率", "真阳/判阳", "出处"), (
            (f"{ttl.train_n:,}/{ttl.test_n:,}", percentage(ttl.test_rate), ttl.rule, percentage(ttl.precision),
             percentage(ttl.recall), f"{ttl.true_positive:,}/{ttl.predicted:,}", source(WEKA_RAW)),
        )),
    ))


def report_topology(weka, qwen, tool, dag_runs, baseline_dag, replays, baseline_weka, cpu, m0, pauses, burst):
    return "\n".join((
        "## 4. 拓扑与突发到达", "",
        "原始 Weka 时间为会话内时钟，其他生产轨迹为文件内时钟。"
        "间隔保留零值，分位数按秒计。CV 按各段均值归一化后汇总，避免混合不同负载档或相对时钟。"
        "100 ms 峰值为单段滑窗最大到达数。理想齐次泊松的间隔 CV 为 1，独立性和因果需另看依赖图。", "",
        table(("数据", "段数", "间隔数", "P10/50/90/99 (s)", "CV", "≤100 ms",
               "100 ms 峰值 P50/最大", "出处"), (
            *(arrival_row(t.name, t.arrivals, t.path) for t in (weka.trace, *qwen, tool, *cpu.values())),
            arrival_row("六节点实际发送", [r.arrivals for r in dag_runs], DAG),
            arrival_row("Weka 7B 实际发送", [r.arrivals for r in replays if r.name.startswith("7B ")], WEKA_7B),
            arrival_row("Weka 14B 实际发送", [r.arrivals for r in replays if r.name.startswith("14B ")], WEKA_14B),
            *(arrival_row(t.name, t.arrivals, t.path) for t in m0.values()),
        )), "",
        "结构关键路径取每图最长依赖链的节点数。回放另从最后完成节点沿每层最后完成的父依赖回溯，"
        "得到实测瓶颈链。这两种节点数分别求和后除以总节点数。"
        " Weka 推断图只用于描述。回放近同时释放按同一父节点全部直接子节点的 ready_ns 跨度 ≤100 ms，"
        "需等待其他父节点的子任务也纳入。", "",
        table(("拓扑", "图/节点", "扇出节点", "扇入节点", "扇出宽度 P50/90/最大", "扇入宽度 P50/90/最大",
               "100 ms 近同时释放", "结构关键路径占比", "实测瓶颈链占比", "出处"), (
            graph_row("Weka 原始推断 DAG", weka.graph_sessions, weka.inferred_forks, weka.inferred_joins, None, WEKA_RAW),
            graph_row("六节点 80% 最短队列", baseline_dag.graph_nodes, baseline_dag.forks, baseline_dag.joins,
                      sum(x <= 0.1 for x in baseline_dag.fork_release_spans), baseline_dag.path,
                      baseline_dag.latest_parent_chain),
            graph_row("Weka 7B LMetric 4 RPS", baseline_weka.graph_nodes, baseline_weka.forks, baseline_weka.joins,
                      sum(x <= 0.1 for x in baseline_weka.fork_release_spans), baseline_weka.path,
                      baseline_weka.latest_parent_chain),
        )), "",
        f"显式标记核对发现 {len(weka.forks):,} 个扇出组，其中 {weka.trace.details['fork_within_100ms']:,} 组在 100 ms 内启动。"
        f"宽度 P50/P90/最大为 {quantiles(weka.forks, (50, 90, 100))}。"
        f"共有 {len(weka.joins):,} 个具备后续外层调用的显式汇合候选，"
        f"其中 {sum(width > 1 for width in weka.joins):,} 个涉及多个子 Agent 标记。"
        f" M0 的 {len(pauses):,} 次恢复由计划驱动，同时间戳恢复批大小 P50/最大为 {quantiles(burst, (50, 100))}。"
        f" {source(WEKA_RAW)} · {source(M0)}",
    ))


def compose(weka, qwen, tool, dag, dag_runs, replays, cpu, m0, pauses, burst, retention, selected):
    observed = [weka.trace, *qwen, tool, dag]
    planned = [*cpu.values(), *m0.values()]
    predictions = {}
    for trace in (*observed, cpu["mixed"]):
        for threshold in (16, 64):
            condition = lambda value, threshold=threshold: value <= threshold
            predictions[trace.name, threshold] = (
                fit_stump(trace.examples, condition),
                fit_stump(trace.examples, condition, {"输入长度"}),
            )
    ttl = fit_stump(weka.ttl, bool)
    weka_pred = predictions[weka.trace.name, 64][0]
    qwen_a = qwen[0]
    baseline_dag = next(run for run in dag_runs if run.path == dag.path)
    baseline_weka = next(run for run in replays if run.name == "7B lmetric-q 4 RPS")
    off_card = retention.get(("weka_7b", False), [])
    loss = quantiles([row[3] for row in off_card], (50,))
    evicted = sum(row[1] == 0 and row[4] > 0 for row in off_card)
    weka_prefix = prefix_stats(weka.chain_prefixes)[1].split("/")[1]
    qwen_prefix = prefix_stats(qwen_a.prefixes)[1].split("/")[1]
    chain_p50 = quantiles(weka.chain_wait, (50,), 2)
    join_p50 = quantiles(weka.join_wait, (50,), 2)
    weka_cv = arrival_row(weka.trace.name, weka.trace.arrivals, WEKA_RAW)[4]
    qwen_cv = arrival_row(qwen_a.name, qwen_a.arrivals, qwen_a.path)[4]
    poisson_cv = arrival_row(cpu["no_share"].name, cpu["no_share"].arrivals, CPU)[4]
    short_pr = f"{percentage(weka_pred.precision)}/{percentage(weka_pred.recall)}"
    ttl_pr = f"{percentage(ttl.precision)}/{percentage(ttl.recall)}"
    conclusion = [
        f"**最直接的在线信号是当前前缀和逐卡驻留。** Weka 同模型推断同链的当前输入覆盖中位 {weka_prefix}%，"
        f"Qwen A 的实测父子对为 {qwen_prefix}%。Weka 7B 切卡汇合中 {evicted}/{len(off_card)} 个"
        f"原卡连续前缀在发送前已降至零，切卡差额中位为 {loss} token。长逻辑前缀需要驻留证据。"
        f" {source(WEKA_RAW)} · {source(qwen_a.path)} · {source(BRIEF / '01_join_events.csv')}",
        f"**短输出规则适合做高精确率的软信号，覆盖有限。** Weka 留出会话上，≤64 token 的"
        f"精确率/召回率为 {short_pr}，全判短的精确率为 {percentage(weka_pred.test_rate)}。"
        f"六节点角色长度由预算固定。 {source(WEKA_RAW)} · {source(DAG / 'method.json')}",
        f"**等待明显分层，TTL 预测增益较小。** Weka 原始同链残余和显式分支汇合等待的中位数分别为 "
        f"{chain_p50} s 和 {join_p50} s。10 s 内长前缀重访的留出精确率/召回率为 {ttl_pr}，"
        f"全判快的精确率为 {percentage(ttl.test_rate)}。 {source(WEKA_RAW)}",
        f"**按工作流看突发。** Weka 原始会话内归一化到达间隔 CV 为 {weka_cv}，"
        f"Qwen A 为 {qwen_cv}，CPU no_share 指数到达对照为 {poisson_cv}。"
        f" Weka 显式扇出中 {weka.trace.details['fork_within_100ms']}/{len(weka.forks)} 组在 100 ms 内启动。"
        f" {source(WEKA_RAW)} · {source(qwen_a.path)} · {source(CPU)}",
    ]
    actions = table(("证据", "上线可用信号和动作", "依据与所缺验证"), (
        ("强 · 前缀亲和",
         "对到达 prompt 查询各卡的连续驻留，结合预期排队，决定是否保持原卡。父子关系用于缩小候选卡范围。",
         f"Weka 7B 切卡样本中 {evicted}/{len(off_card)} 个原卡连续前缀已降至零。"
         f"需要多源实验中同步逐卡快照、"
         f"队列和同负载干预验证净收益。 {source(BRIEF / '01_join_events.csv')}"),
        ("有条件 · 短流保护和微等待",
         "将长度预测用于软优先级。仅在活跃 Decode 的实时进度和剩余上限可知时，验证延迟大 Prefill 的微等待。",
         f"Weka ≤64 的 P/R 为 {short_pr}。固定回放强化角色信号。需允许自然停止的多源在线 A/B，"
         f"以及长度边际和负载匹配的无依赖对照。 {source(WEKA_RAW)} · {source(DAG / 'method.json')}"),
        ("有条件 · TTL 分级",
         "使用编排器当前发出的工具等待、分支启动、汇合就绪事件，验证分层保留。",
         f"同链和汇合的原始等待中位 {chain_p50}/{join_p50} s，10 s 重访 P/R 为 {ttl_pr}。"
         f"需真实工具跨度、取消和逐卡驱逐/返访数据。 {source(WEKA_RAW)}"),
        ("强 · 已知扇出",
         "看到真实的 fork 释放时再预留服务余量，兄弟请求共享前缀时复用已存在的卡上状态。",
         f"六节点每图扇出 3，Weka 原始 {len(weka.forks):,} 个显式组有时序证据。"
         f"需跨 Agent 框架同配方回放以量化预留容量的收益。 {source(dag.path)} · {source(WEKA_RAW)}"),
        ("泛化风险 · 固定模板与模拟",
         "Weka 八个命名空间隔离缓存，源会话与节点位置相同。六节点和 M0 的固定参数适合机制回归。",
         f"需要其他实际执行的 Agent DAG、明确标记为非 Agent 的生产请求，以及按模型、载荷和长度匹配的对照。"
         f" 现有 Qwen A/B/Coder/Thinking 与 ToolAgent 提供不同入口分布。"
         f" {source(WEKA_7B / 'weka_validation.json')} · {source(DAG / 'method.json')} · {source(TOOL)}"),
    ))
    sections = [
        "\n".join(("# Agent 请求的在线可调度规律审计", "", *(f"- {item}" for item in conclusion))),
        report_inventory(weka, qwen, tool, dag_runs, replays, cpu, m0, selected),
        report_output(weka, observed, planned, predictions),
        report_prefix(weka, qwen, dag, baseline_dag, retention, cpu["no_share"]),
        report_wait(weka, dag_runs, baseline_dag, replays, pauses, ttl),
        report_topology(weka, qwen, tool, dag_runs, baseline_dag, replays, baseline_weka, cpu, m0, pauses, burst),
        "\n".join(("## 5. 调度落地与泛化", "", actions, "",
                   "复算命令为 python audit_agent_regularity.py。依赖 NumPy 和 Weka 解析器所用的 tokenizers。")),
    ]
    return "\n\n".join(sections) + "\n", conclusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("agent_regularity_audit.md"))
    args = parser.parse_args()
    print("盘点本地来源并核对回放时钟", flush=True)
    weka_config = read(WEKA_7B / "weka_validation.json")
    selected, = weka_config["selected_source_indices"]
    dag, dag_runs = read_dag()
    replays = read_replays()
    print(f"  合成 DAG {len(dag_runs)} 组，Weka {len(replays)} 组完整回放", flush=True)
    qwen = [read_qwen(name, path) for name, path in QWEN.items()]
    tool = read_tool()
    cpu = read_cpu()
    m0, pauses, burst = read_m0()
    retention = read_retention()
    print("  " + " · ".join(f"{t.name} {len(t.examples):,}" for t in (*qwen, tool)), flush=True)
    print("扫描 Weka 原始会话并按源会话划分训练和测试", flush=True)
    weka = read_weka(selected)
    assert len(weka.graph_sessions) == weka_config["source_sessions_total"]
    assert len(weka.selected_outputs) == weka_config["requests_per_workflow"]
    expected = Counter(weka.selected_outputs * weka_config["instances"])
    assert all(Counter(replay.outputs) == expected for replay in replays)
    contents, conclusion = compose(weka, qwen, tool, dag, dag_runs, replays, cpu, m0, pauses, burst, retention, selected)
    args.output.write_text(contents, encoding="utf-8")
    print(f"已输出 {args.output.resolve()}")
    for item in conclusion:
        print("- " + item.split(" [", 1)[0].replace("**", ""))


if __name__ == "__main__":
    main()
