"""Read-only driver health and host resource observer; never changes run state."""
import argparse
import datetime
import json
from pathlib import Path
import time


def fingerprint(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[21]
    except FileNotFoundError:
        return None


def main(out):
    job = json.loads((out/'job.json').read_text())
    with (out/'host_samples.jsonl').open('x') as stream:
        while True:
            value = dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                driver_alive=fingerprint(job['pid']) == job['process_start_ticks'])
            for name in ['cpu.stat', 'memory.current', 'memory.events', 'pids.current']:
                try:
                    value[name] = Path('/sys/fs/cgroup', name).read_text().strip()
                except OSError as exc:
                    value[name] = repr(exc)
            try:
                status = json.loads((out/'status.json').read_text())
                value['driver_state'] = status['state']
                value['driver_stage'] = status['stage']
                value['heartbeat_utc'] = status['heartbeat_utc']
            except (OSError, ValueError, KeyError) as exc:
                value['status_read_error'] = repr(exc)
            stream.write(json.dumps(value)+'\n')
            stream.flush()
            temp = out/'monitor_status.json.tmp'
            temp.write_text(json.dumps(value, indent=2)+'\n')
            temp.replace(out/'monitor_status.json')
            if not value['driver_alive']:
                break
            time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out.resolve())
