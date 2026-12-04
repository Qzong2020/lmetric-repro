"""Change the planned Weka cells at a group boundary without changing the frozen runner."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time
import traceback

import run_14b as weka
from watch_14b import identity


def read(path):
    return json.loads(path.read_text())


def alive(pid, fingerprint):
    current = identity(pid)
    return current is not None and current[0] != "Z" and current[1] == fingerprint


def report(out, cells):
    passed = weka.passed_cells(out)
    lines = ["# Qwen2.5-14B-Instruct Weka", "",
             "关键路径各阶段为八个工作流的平均秒数。", "",
             "| 策略 | 名义 RPS | 实际发送 RPS | 工作流时长 | 路由等待 | 后端等待 | 首 token 前其余耗时 | 解码 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    phases = ("workflow_seconds", "route_wait_seconds", "backend_wait_seconds", "other_ttft_seconds", "decode_seconds")
    for policy, rate in cells:
        if (policy, rate) not in passed:
            lines.append(f"| {policy} | {rate} | 待核验 |  |  |  |  |  |")
            continue
        directory, result = passed[policy, rate]
        values = " | ".join(f"{result['workflow_means'][phase]:.1f}" for phase in phases)
        lines.append(f"| [{policy}]({directory.name}/summary.json) | {rate} | {result['send_rps']:.3f} | {values} |")
    completed = sum(cell in passed for cell in cells)
    (out / "comparison_4rps.md").write_text("\n".join(lines) + f"\n\n已核验 {completed}/{len(cells)} 组。\n")
    return completed


def update(out, cells, stage, **fields):
    complete = report(out, cells)
    weka.write(out / "scope_status.json", dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(),
        controller_pid=os.getpid(), passed_cells=complete, total_cells=len(cells), **fields))
    return complete


def handoff(out, cells, previous_pid, fingerprint):
    if not alive(previous_pid, fingerprint):
        return
    target = None
    last_update = 0
    while alive(previous_pid, fingerprint):
        state = read(out / "status.json")
        cell = state.get("policy"), state.get("nominal_rps")
        # Keep any approved in-flight capture until its own audit marker is on disk.
        if cell in cells and state.get("stage") in ("weka_startup", "weka_replay"):
            if target is None:
                target = cell
            passed = weka.passed_cells(out)
            if cell == target and (cell not in passed or not (passed[cell][0] / "npu_after.txt").is_file()):
                if time.monotonic() - last_update > 20:
                    update(out, cells, "waiting_for_current_group", previous_pid=previous_pid, current_group=state)
                    last_update = time.monotonic()
                time.sleep(.5)
                continue
            if cell != target and state["stage"] == "weka_replay" and cell not in passed:
                target = cell
                continue
        update(out, cells, "handoff", previous_pid=previous_pid, previous_status=state)
        if alive(previous_pid, fingerprint):
            try:
                os.kill(previous_pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        break
    deadline = time.monotonic() + 120
    while alive(previous_pid, fingerprint) and time.monotonic() < deadline:
        time.sleep(.5)
    weka.require(not alive(previous_pid, fingerprint), "Previous driver did not stop after the verified capture")


def ready_devices(out):
    expected = read(out / "frozen_profile.json")["physical_devices"]
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        physical, state = weka.idle_devices()
        weka.require(physical == expected, ("frozen physical device mapping changed", physical, expected))
        if all(f"No running processes found in NPU {card}" in state for card in physical):
            return
        time.sleep(2)
    raise RuntimeError("Expected Ascend devices remained occupied after handoff")


def main(args):
    out = args.out.resolve()
    cells = [(policy, args.rate) for policy in args.policy]
    weka.require(len(cells) == len(set(cells)), "duplicate approved group")
    previous = identity(args.previous_pid)
    weka.require(previous is not None and previous[0] != "Z", "previous matrix driver is not running")
    cmd = Path(f"/proc/{args.previous_pid}/cmdline").read_bytes().split(b"\0")
    weka.require(any(x.endswith(b"/run_14b.py") for x in cmd) and str(out).encode() in cmd,
                 "PID does not identify the intended matrix driver")
    with (out / "scope_4rps.json").open("x") as stream:
        json.dump(dict(cells=[dict(policy=p, nominal_rps=v) for p, v in cells], requests_per_cell=952,
                       existing_verified_cells_reused=True, previous_driver_pid=args.previous_pid,
                       previous_driver_start_ticks=previous[1], controller_pid=os.getpid()), stream, indent=2)
        stream.write("\n")
    try:
        handoff(out, cells, args.previous_pid, previous[1])
        fixture = read(out / "fixture_index.json")
        tokenizer = weka.Tokenizer.from_file(str(weka.MODEL / "tokenizer.json"))
        for policy, rate in cells:
            if (policy, rate) in weka.passed_cells(out):
                continue
            ready_devices(out)
            update(out, cells, "running_scoped_matrix", current_policy=policy, nominal_rps=rate)
            # Existing per-cell entry point handles retries and acceptance.
            weka.run_matrix(out, fixture, tokenizer, only_policy=policy, only_rate=rate)
            report(out, cells)
        complete = sum(cell in weka.passed_cells(out) for cell in cells)
        update(out, cells, "scoped_matrix_verified" if complete == len(cells) else "scoped_matrix_incomplete")
    except Exception as exc:
        update(out, cells, "scoped_matrix_blocked", error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous-pid", type=int, required=True)
    parser.add_argument("--rate", type=int, choices=weka.RATES, required=True)
    parser.add_argument("--policy", action="append", choices=weka.POLICIES, required=True)
    main(parser.parse_args())
