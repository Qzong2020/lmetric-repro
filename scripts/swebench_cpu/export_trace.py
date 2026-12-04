"""Export frozen requests, dependency edges, timing, and recorded output lengths."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def read_capture(source, provenance):
    calls = defaultdict(dict)
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            group = calls[event["call"]]
            name = event["event"]
            if name in ("attempt", "tool"):
                group.setdefault(name, []).append(event)
            else:
                if name in group:
                    raise ValueError(f"Duplicate {name} event for call {event['call']}")
                group[name] = event
    if not calls or sorted(calls) != list(range(1, len(calls) + 1)):
        raise ValueError("Missing trace calls")
    rows = []
    origin = calls[1]["attempt"][0]["sent_ns"]
    previous_end = origin
    for call, group in sorted(calls.items()):
        request = group["request"]
        attempts = group["attempt"]
        parents = [] if call == 1 else [call - 1]
        if request["parents"] != parents or attempts[0]["sent_ns"] < previous_end:
            raise ValueError(f"Invalid dependency or clock for call {call}")
        for idx, attempt in enumerate(attempts):
            if attempt["attempt"] != idx + 1 or attempt["end_ns"] < attempt["sent_ns"]:
                raise ValueError(f"Invalid attempt for call {call}")
            if idx and (not attempts[idx - 1]["retry"] or attempt["sent_ns"] < attempts[idx - 1]["end_ns"]):
                raise ValueError(f"Invalid retry sequence for call {call}")
        final = attempts[-1]
        response = group.get("response", {}).get("response")
        if final["retry"] or (response is not None) != (200 <= final.get("status", 0) < 300):
            raise ValueError(f"Incomplete final attempt for call {call}")
        previous_end = max([final["end_ns"], *(t["end_ns"] for t in group.get("tool", []))])
        rows.append({
            "source_index": call - 1, "parents": [i - 1 for i in parents],
            "timestamp_seconds": (attempts[0]["sent_ns"] - origin) / 1e9,
            "after_parent_seconds": (attempts[0]["sent_ns"] - calls[call-1]["attempt"][-1]["end_ns"]) / 1e9
                                    if parents else 0.0,
            "payload": request["payload"], "input_tokens": request.get("input_tokens"),
            "observed_usage": response.get("usage") if response else None,
            "finish_reason": response["choices"][0].get("finish_reason") if response else None,
            "attempts": attempts, "tools": group.get("tool", []),
            "format_error": "format_error" in group,
        })
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"schema_version": 1, "provenance": provenance, "capture_sha256": digest,
            "complete_response_calls": sum("response" in g for g in calls.values()), "requests": rows}


def export(source, destination, provenance):
    data = read_capture(source, provenance)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--provenance", choices=("mock", "real"), required=True)
    args = parser.parse_args()
    export(args.source, args.destination, args.provenance)
