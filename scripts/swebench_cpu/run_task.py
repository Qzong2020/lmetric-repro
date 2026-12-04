"""Run a single frozen pilot task with the pinned upstream Agent and Router adapter."""
import argparse
import json
from pathlib import Path
import platform
import shutil

import yaml
from minisweagent import package_dir
from minisweagent.agents.default import DefaultAgent

from export_trace import export
from router_model import RecordedEnvironment, RouterModel


def save_result(out, task, model_name, provenance, result):
    patch = result.get("submission", "")
    if not isinstance(patch, str):
        raise ValueError("Agent submission must be text")
    record = dict(instance_id=task["instance_id"], model_name=model_name, provenance=provenance,
                  exit_status=result.get("exit_status"), submission_bytes=len(patch.encode()))
    with (out / "agent_result.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with (out / "submission.patch").open("x", encoding="utf-8") as stream:
        stream.write(patch)
    if provenance == "real":
        prediction = dict(instance_id=task["instance_id"], model_name_or_path=model_name, model_patch=patch)
        with (out / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")


def resolve_image(task, inventory_path, machine):
    if inventory_path is None:
        return task["image"]
    by_id = {row["instance"]: row for row in json.loads(inventory_path.read_text())["tasks"]}
    row = by_id[task["instance_id"]]
    if row["base_commit"] != task["base_commit"] or row["x86_reference"] != task["image"]:
        raise ValueError("Image inventory does not match the frozen task")
    if machine in ("x86_64", "amd64"):
        repository = row["x86_reference"].rsplit(":", 1)[0]
        digests = row.get("amd64_manifests", [])
    elif machine in ("aarch64", "arm64"):
        arm = row["arm_probe"]
        repository = arm["repository"]
        digests = ([arm["manifest_digest"]] if any(p.get("architecture") == "arm64" and p.get("os") == "linux"
                                               for p in arm.get("platforms", [])) else [])
    else:
        digests = []
    if len(digests) != 1:
        raise ValueError(f"No unique verified image digest for {task['instance_id']} on {machine}")
    return f"{repository}@{digests[0]}"


def run(task, environment, out, *, endpoint, model_name, tokenizer_dir, provenance,
        step_limit=40, timeout=180, wall_time_limit_seconds=3600):
    cfg = yaml.safe_load((package_dir / "config/benchmarks/swebench_backticks.yaml").read_text())
    model_options = {key: cfg["model"][key] for key in ("observation_template", "format_error_template")}
    trace = out / "calls.jsonl"
    with RouterModel(model_name=model_name, endpoint=endpoint, trace_path=trace,
                     tokenizer_dir=tokenizer_dir, timeout=timeout, **model_options) as model:
        agent = DefaultAgent(
            model, RecordedEnvironment(environment, model), **(cfg["agent"] | {
                "step_limit": step_limit, "wall_time_limit_seconds": wall_time_limit_seconds,
                "cost_limit": 0, "output_path": out / "agent.trajectory.json",
            }),
        )
        try:
            result = agent.run(task["problem_statement"])
        finally:
            # Preserve the original error if the trace has no complete events yet.
            if trace.stat().st_size:
                try:
                    export(trace, out / "replay.json", provenance)
                except (ValueError, KeyError, IndexError) as exc:
                    (out / "export_error.txt").write_text(str(exc) + "\n")
    save_result(out, task, model_name, provenance, result)
    return result


def main():
    from minisweagent.environments.docker import DockerEnvironment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-name", default="Qwen2.5-14B-Instruct")
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--image-inventory", type=Path, help="Select the verified image digest for this host and task")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    tasks = {row["instance_id"]: row for row in json.loads(args.pilot.read_text())["tasks"]}
    if args.instance not in tasks:
        parser.error("Instance is not in the frozen pilot")
    task = tasks[args.instance]
    try:
        image = resolve_image(task, args.image_inventory, platform.machine())
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    docker = shutil.which("docker")
    if not docker:
        parser.error("The pilot task runner needs Docker and a reachable Router")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "task.json").write_text(json.dumps(task | {"runtime_image": image}, ensure_ascii=False, indent=2) + "\n")
    environment = DockerEnvironment(
        executable=docker, image=image, cwd="/testbed", timeout=60,
        run_args=["--rm", "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"],
    )
    try:
        result = run(task, environment, args.out, endpoint=args.endpoint, model_name=args.model_name,
                     tokenizer_dir=args.tokenizer_dir, provenance="real")
    finally:
        environment.cleanup()
        environment.container_id = None
    print(json.dumps({"instance": args.instance, "exit_status": result.get("exit_status")}))


if __name__ == "__main__":
    main()
