"""Recheck an interrupted Weka capture against its raw SSE and frozen DAG."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from run_14b import MODEL, NS, PHASES, Session, Tokenizer, audit_requests, quantiles, require, write, write_joined


def read(path):
    return json.loads(path.read_text())


def audit_sse(path, row):
    previous = row["sent_ns"]
    role, finish, done = 0, [], 0
    pieces, times = [], []
    with gzip.open(path, "rb") as stream:
        for line in stream:
            stamp, _, data = line.partition(b" ")
            now = int(stamp)
            require(previous <= now <= row["end_ns"], ("raw stream time", path))
            previous = now
            if not data.startswith(b"data:"):
                continue
            require(not done, ("event after DONE", path))
            payload = data[5:].strip()
            if payload == b"[DONE]":
                done += 1
                continue
            chunk = json.loads(payload)
            require(chunk["id"] == f"chatcmpl-{row['request_id']}", ("raw ID", path))
            choice, = chunk["choices"]
            delta = choice["delta"]
            if choice["finish_reason"] is not None:
                finish.append(choice["finish_reason"])
            elif delta.get("role") == "assistant":
                role += 1
            elif delta.get("content") is not None:
                require(role == 1 and not finish, ("content phase order", path))
                pieces.append(delta["content"])
                times.append(now)
    require(role == done == 1 and finish == ["length"], ("raw stream closure", path))
    require(len(times) == row["output_tokens"] and times[0] == row["first_ns"] and times[-1] == row["last_ns"],
            ("raw token counts or clocks", path))
    require(hashlib.sha256("".join(pieces).encode()).hexdigest() == row["output_sha256"], ("raw output hash", path))


def main(root, out):
    interruption = read(root / "interruption_audit_20261123.json")
    directory = root / interruption["attempt"]
    plan = read(directory / "arrival_plan.json")["planned_ns"]
    fixtures = {row["source_index"]: row for row in read(root / "fixture_index.json")["rows"]}
    rows = sorted((read(path) for path in directory.glob("request_*.json") if int(path.stem.split("_")[-1]) >= 0),
                  key=lambda row: row["fixture"]["source_index"])
    physical = read(root / "frozen_profile.json")["physical_devices"]
    session = Session(root, directory, interruption["policy"], list(range(len(physical))), physical)
    aligned = audit_requests(session, rows, Tokenizer.from_file(str(MODEL / "tokenizer.json")))
    by_index = {row["fixture"]["source_index"]: row for row in aligned}
    archive_indices = {int(path.name.removeprefix("request_").removesuffix(".sse.gz"))
                       for path in directory.glob("request_*.sse.gz")}
    archive_indices = {index for index in archive_indices if index >= 0}
    counts = Counter()
    budgets = Counter()
    for index, row in by_index.items():
        fixture = fixtures[index]
        require(row["fixture"] == fixture, ("frozen fixture drift", index))
        require(int(plan[str(index)]) == row["planned_ns"] <= row["ready_ns"] <= row["sent_ns"], ("arrival plan", index))
        require(all(by_index[parent]["end_ns"] <= row["ready_ns"] for parent in fixture["parents"]), ("dependency", index))
        require(sum(row[phase] for phase in PHASES) == row["end_ns"]-row["sent_ns"], ("phase coverage", index))
        audit_sse(directory / f"request_{index}.sse.gz", row)
        counts[fixture["workflow_index"]] += 1
        budgets.update(input=fixture["input_length"], output=fixture["output_length"])
    require(set(fixtures) == {int(index) for index in plan} and set(by_index) <= archive_indices <= set(fixtures),
            "archived/expected requests")
    out.mkdir(exist_ok=False)
    write_joined(out, "aligned_requests.jsonl", aligned)
    expected = Counter(fixture["workflow_index"] for fixture in fixtures.values())
    sent = [row["sent_ns"] for row in aligned]
    write(out / "summary.json", dict(provenance="physical_14B_interrupted_capture_audited_on_cpu",
        source=str(directory), policy=interruption["policy"], nominal_rps=interruption["nominal_rps"],
        requests_checked=len(aligned), expected_requests=len(fixtures),
        archived_without_completed_row=sorted(archive_indices - by_index.keys()),
        no_client_stream=sorted(fixtures.keys() - archive_indices), raw_sse_verified=True,
        complete_group=len(aligned) == len(fixtures), complete_workflows=sum(counts[i] == expected[i] for i in expected),
        workflow_coverage={i: dict(completed=counts[i], expected=expected[i]) for i in expected},
        audited_token_budgets=dict(budgets),
        audited_subset_send_rps=(len(sent)-1)*NS/(max(sent)-min(sent)),
        request_phase_seconds={k.removesuffix("_ns"): quantiles([row[k]/NS for row in aligned]) for k in PHASES},
        unseparated="NPU prefill execution time within other TTFT",
        scope="request-level subset only; no workflow critical path or cross-policy estimate"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    main(args.run.resolve(), args.out.resolve())
