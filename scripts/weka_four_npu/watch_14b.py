"""Observe the Weka matrix without restarting inference or changing captures."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from run_14b import NS, passed_cells, write


def identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (stat[0], stat[19])
    except FileNotFoundError:
        return None


def monitor(out):
    pid = int((out / "matrix_driver.pid").read_text())
    started = identity(pid)
    if started is None or started[0] == "Z":
        raise RuntimeError(f"Matrix driver {pid} exited before monitor startup")
    previous = None
    while True:
        status = json.loads((out / "status.json").read_text())
        live = identity(pid)
        alive = live is not None and live[0] != "Z" and live[1] == started[1]
        stage = status["stage"]
        cells = passed_cells(out)
        heartbeat = (time.monotonic_ns() - status["heartbeat_ns"])/NS if stage == "weka_replay" else None
        record = dict(observed_utc=datetime.now(timezone.utc).isoformat(), driver_pid=pid, driver_alive=alive,
                      elapsed_since_driver_heartbeat_s=heartbeat, stage=stage, current_group=status,
                      verified_cells=len(cells), required_cells=12)
        if stage == "weka_verified" and (out / "swebench_status.json").exists():
            record["swebench"] = json.loads((out / "swebench_status.json").read_text())["stage"]
        write(out / "monitor_status.json", record)
        changed = (stage, status.get("attempt"), len(cells), alive)
        if changed != previous:
            with (out / "monitor_events.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            previous = changed
        if not alive or stage in ("weka_verified", "weka_incomplete"):
            return
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    monitor(parser.parse_args().out.resolve())
