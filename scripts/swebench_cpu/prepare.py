"""Freeze pilot tasks and audit Weka context and dependency timing on CPU."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
from statistics import mean

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/swebench_cpu"
WEKA = ROOT / "results/weka_sampled_20261109"
MODEL = Path("/models/Qwen2.5-14B-Instruct")
REPOS = ("astropy/astropy", "matplotlib/matplotlib", "scikit-learn/scikit-learn", "sympy/sympy")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def prepare_tasks(out, tokenizer):
    import pyarrow.parquet as pq

    sources = json.loads((DATA / "sources.json").read_text())
    parquet = DATA / "verified-test.parquet"
    assert sha(parquet) == sources["dataset"]["sha256"]
    assert sha(DATA / "mini-swe-agent-v2.4.6.tar.gz") == sources["agent"]["sha256"]
    fields = ["instance_id", "repo", "base_commit", "problem_statement", "difficulty", "image"]
    rows = pq.read_table(parquet, columns=fields).to_pylist()
    assert len(rows) == len({row["instance_id"] for row in rows}) == 500
    tasks = []
    for repo in REPOS:
        same_repo = [r for r in rows if r["repo"] == repo]
        # Stable rank across machines, independent of model results or routing.
        same_repo.sort(key=lambda r: hashlib.sha256(
            ("lmetric-pilot-20261122/" + r["instance_id"]).encode()).hexdigest())
        tasks.extend(same_repo[:5])
    assert len(tasks) == 20
    for row in tasks:
        row["problem_statement_tokens"] = len(tokenizer.encode(row["problem_statement"], add_special_tokens=False).ids)
    save(out / "pilot_tasks.json", {
        "sources": sources, "dataset_rows": len(rows), "split": "test",
        "selection": "five SHA256-ranked tasks from each of four preselected repositories",
        "tasks": tasks,
    })


def profile_weka(out, tokenizer):
    tokenizer_path = MODEL / "tokenizer.json"
    prior = json.loads((WEKA / "weka_validation.json").read_text())
    identity = sha(tokenizer_path)
    assert identity == prior["tokenizer_sha256"], "Do not reuse IDs when tokenizers differ"
    totals, contexts, pairs = [], [], []
    prefix_counts, seen = defaultdict(int), set()
    with (WEKA / "weka.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            tokens = row["input_tokens"]
            assert len(tokens) == row["input_length"]
            totals.append(len(tokens))
            contexts.append(len(tokens) + row["output_length"])
            # Sample actual text, not just IDs, from all eight namespaces.
            if row["source_index"] % 53 == 0:
                assert tokenizer.encode(row["text"], add_special_tokens=False).ids == tokens
                pairs.append(row["source_index"])
            if len(tokens) >= 1024:
                prefix = (row["namespace"], tuple(tokens[:1024]))
                prefix_counts[prefix] += 1
                seen.add(prefix)
    assert len(totals) == prior["requests"]
    cfg = json.loads((MODEL / "config.json").read_text())
    kv_bytes = 2 * 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * (
        cfg["hidden_size"] // cfg["num_attention_heads"])
    weight_bytes = json.loads((MODEL / "model.safetensors.index.json").read_text())["metadata"]["total_size"]
    gib = 1024 ** 3
    save(out / "weka_14b_context.json", {
        "requests": len(totals), "tokenizer_sha256": identity, "same_tokenizer_as_fixture": True,
        "reencoded_source_indices": pairs, "max_input_tokens": max(totals), "max_input_plus_output": max(contexts),
        "above_native_context": sum(x > cfg["max_position_embeddings"] for x in contexts),
        "above_128k": sum(x > 131072 for x in contexts),
        "prefix1024": {"distinct_namespaced_classes": len(seen),
                       "requests_in_repeated_classes": sum(n for n in prefix_counts.values() if n > 1),
                       "largest_class": max(prefix_counts.values())},
        "prefix_scope": "Exact 1024-token structural reuse, no runtime cache ownership or hit-rate inference",
        "bf16_kv_bytes_per_token_tp1": kv_bytes,
        "max_request_kv_gib": ((max(contexts) + 127) // 128 * 128) * kv_bytes / gib,
        "kv_gib_131072_tokens": 131072 * kv_bytes / gib,
        "kv_gib_4096_blocks_of_128": 4096 * 128 * kv_bytes / gib,
        "weight_gib": weight_bytes / gib,
        "scope": "Analytical BF16 KV size before allocator, runtime, and activation overhead",
    })


def audit_timing(out):
    requests = defaultdict(dict)
    with (WEKA / "figures/per_request.csv").open() as stream:
        for item in csv.DictReader(stream):
            requests[(item["policy"], float(item["nominal_rps"]))][int(item["source_index"])] = item
    groups = []
    for directory in sorted(WEKA.glob("weka_policy_*")):
        _, _, _, policy, _, load = directory.name.split("_")
        rate = {"100": 4.0, "150": 6.0}[load]
        reqs = requests[(policy, rate)]
        nodes = {}
        for line in (directory / f"load_{load}_dependency_outcomes.jsonl").open():
            node = json.loads(line)
            idx = node["source_index"]
            req = reqs[idx]
            assert all(node[key] == int(req[key]) for key in ("request_id", "sent_ns", "end_ns"))
            assert idx not in nodes
            nodes[idx] = node
        assert len(nodes) == len(reqs) == 952
        workflows = defaultdict(list)
        for idx, node in nodes.items():
            workflows[reqs[idx]["namespace"]].append(idx)
            assert node["planned_ns"] <= node["ready_ns"] <= node["sent_ns"] <= node["end_ns"]
            assert all(nodes[p]["end_ns"] <= node["ready_ns"] and
                       reqs[p]["namespace"] == reqs[idx]["namespace"] for p in node["parents"])
        paths = []
        for namespace, ids in sorted(workflows.items()):
            leaf = max(ids, key=lambda i: nodes[i]["end_ns"])
            path = [leaf]
            while parents := nodes[path[-1]]["parents"]:
                parent = max(parents, key=lambda i: nodes[i]["end_ns"])
                assert parent not in path
                path.append(parent)
            path.reverse()
            start = min(nodes[i]["sent_ns"] for i in ids)
            elapsed = (nodes[leaf]["end_ns"] - start) / 1e9
            request_wall = sum(nodes[i]["end_ns"] - nodes[i]["sent_ns"] for i in path) / 1e9
            gaps = elapsed - request_wall
            ttft = sum(float(reqs[i]["ttft_ms"]) for i in path) / 1000
            decode = sum(float(reqs[i]["tpot_ms"] or 0) * (int(reqs[i]["output_tokens"]) - 1)
                         for i in path) / 1000
            assert gaps >= -1e-8 and ttft + decode <= request_wall + 1e-8
            paths.append(dict(namespace=namespace, path=path, workflow_seconds=elapsed,
                              non_request_gap_seconds=gaps, ttft_seconds=ttft, decode_seconds=decode,
                              finalization_seconds=request_wall - ttft - decode))
        assert len(paths) == 8
        stats = {k: mean(p[k] for p in paths) for k in paths[0] if k.endswith("_seconds")}
        groups.append(dict(policy=policy, nominal_rps=rate, requests=len(reqs), means=stats, workflows=paths))
    assert len(groups) == 8
    save(out / "weka_timing_audit.json", {
        "scope": "Client-clock terminal causal chain per workflow; latest-finishing parent at each join",
        "limitations": "TTFT includes routing, backend queue, prefill and transport; native queue time not isolated",
        "groups": groups,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tools = {tool: shutil.which(tool) for tool in ("docker", "podman", "apptainer", "singularity", "nerdctl")}
    sockets = [str(p) for p in map(Path, ("/run/docker.sock", "/run/podman/podman.sock",
                                          "/run/containerd/containerd.sock")) if p.is_socket()]
    save(args.out / "environment.json", {
        "machine": platform.machine(), "python": platform.python_version(), "container_tools": tools,
        "container_sockets": sockets, "workspace_free_bytes": shutil.disk_usage(ROOT).free,
        "task_container_run_verified": False,
    })
    prepare_tasks(args.out, tokenizer)
    audit_timing(args.out)
    profile_weka(args.out, tokenizer)


if __name__ == "__main__":
    main()
