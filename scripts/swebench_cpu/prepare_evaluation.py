"""Freeze a local Verified evaluation dataset and validate harness input on CPU."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile

import pyarrow.parquet as pq
from swebench.harness.utils import get_predictions_from_file, load_swebench_dataset


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(pilot, parquet, out):
    manifest = read(pilot)
    if sha(parquet) != manifest["sources"]["dataset"]["sha256"]:
        raise ValueError("Frozen dataset digest mismatch")
    all_rows = {item["instance_id"]: item for item in pq.read_table(parquet).to_pylist()}
    tasks = manifest["tasks"]
    selected = [all_rows[t["instance_id"]] for t in tasks]
    for task, row in zip(tasks, selected, strict=True):
        if any(row[field] != task[field] for field in ("repo", "base_commit", "image", "problem_statement")):
            raise ValueError(f"Dataset row differs from frozen task {task['instance_id']}")
    out.mkdir(exist_ok=False)
    dataset = out / "verified_selected_instances.json"
    write(dataset, selected)
    ids = [row["instance_id"] for row in selected]
    loaded = load_swebench_dataset(str(dataset), "test", ids)
    if [row["instance_id"] for row in loaded] != ids:
        raise RuntimeError("Official loader did not return the frozen task list")

    # Check the official parser with fixture predictions. The temporary file
    # never enters the result directory or an official evaluation run.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "fixture_predictions.jsonl"
        predictions = [dict(instance_id=key, model_name_or_path="cpu-format-fixture", model_patch="") for key in ids[:3]]
        path.write_text("".join(json.dumps(row) + "\n" for row in predictions))
        if get_predictions_from_file(str(path), str(dataset), "test") != predictions:
            raise RuntimeError("Official loader did not round-trip prediction records")

    write(out / "summary.json", dict(passed=True, provenance="CPU data and prediction schema check",
        dataset_sha256=sha(dataset), source_parquet_sha256=sha(parquet), selected_instances=ids,
        evaluator_package_version=importlib.metadata.version("swebench"), prediction_format_checked=len(predictions),
        real_predictions=0, actual_evaluations=0, docker_use=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.pilot, args.parquet, args.out)
