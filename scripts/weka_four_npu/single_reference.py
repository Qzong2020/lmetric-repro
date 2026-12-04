"""Reuse one closed load-only baseline, then compare all policies at 4 and 6 rps."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('single_reference_weka_runner', Path(__file__).with_name('run.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
h = m.h
REFERENCE_RPS = 4.0


def fingerprint(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[21]
    except FileNotFoundError:
        return None


def baseline_ready(source):
    directory = source/'weka_calibration_0'
    complete = directory/'complete.json'
    if not complete.exists():
        return False
    assert m.read(complete)['passed']
    run = m.read(directory/'run.json')
    assert run['passed'] and run['finished'] and run['full_independent_audit_passed']
    capture = m.read(directory/'replay_capture.json')
    assert capture['nominal_rps'] == REFERENCE_RPS and capture['requests'] == 952
    summary = m.read(directory/'cal_0_summary.json')
    assert summary['policy'] == 'join-shortest-weight-q' and summary['nominal_rps'] == REFERENCE_RPS
    assert summary['requests'] == 952 and summary['failures'] == 0
    assert summary['ledger_verified'] and summary['dependencies_verified']
    assert (directory/'live_log_archives.json').exists() and (directory/'archive_manifest.json').exists()
    return True


def single_reference(out, fixtures, progress):
    directory = out/'weka_calibration_0'
    assert baseline_ready(out)
    summary = m.read(directory/'cal_0_summary.json')
    value = dict(dataset='weka', baseline_policy='join-shortest-weight-q',
        rate_kind='single_load_only_reference_not_queue_onset', reference_rps=REFERENCE_RPS,
        # Compatibility key consumed by the existing fixed comparison loop.
        onset_rps=REFERENCE_RPS, comparison_rps=[REFERENCE_RPS, 1.5*REFERENCE_RPS],
        highest_tested_no_queue_rps=None, lowest_tested_positive_queue_rps=None,
        interpretation='one full audited load-only baseline at4rps; no threshold or capacity claim',
        calibration_rounds=1, further_rate_search=False,
        observed_queue=summary['queues'],
        evidence=[dict(label='cal_0', rps=REFERENCE_RPS, requests=952,
                       source= m.read(out/'inherited_baseline.json')['source_directory'],
                       summary_sha256=h.sha(directory/'cal_0_summary.json'))])
    h.write(out/'weka_onset.json', value)
    progress.update('single_reference_fixed', **value)
    return value


def stop_source(source, job):
    if fingerprint(job['pid']) == job['process_start_ticks']:
        os.kill(job['pid'], signal.SIGTERM)
    deadline = time.monotonic()+240
    while fingerprint(job['pid']) == job['process_start_ticks']:
        if time.monotonic() > deadline:
            raise TimeoutError('previous driver did not finish owned-process cleanup')
        time.sleep(.1)
    # The old driver may have entered the next empty cold startup during the
    # checkpoint race. Its SIGTERM handler must clean up every owned child.
    state = m.read(source/'status.json')
    for child in state.get('child_pids', []):
        assert not Path('/proc', str(child['pid'])).exists(), ('previous child still present', child)
    smi = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, check=True).stdout
    assert smi.count('No running processes found') == 4, 'four-card allocation is not idle after handoff'
    return smi


def prepare_continuation(source, out):
    for name in ['baseline_source_sha256.json', 'baseline_release_manifest.json']:
        shutil.copy2(source/name, out/name)
    (out/'bins').mkdir()
    for policy in ['join-shortest-weight-q', 'lmetric-q', 'preble-q']:
        shutil.copy2(source/'bins'/policy, out/'bins'/policy)
    m.prepare(out)
    old = source/'weka_calibration_0'
    new = out/'weka_calibration_0'
    new.mkdir()
    for path in old.iterdir():
        assert path.is_file(), path
        if path.name.endswith(('.zst', '.zst.idx', '.gz')):
            os.link(path, new/path.name)
        else:
            shutil.copy2(path, new/path.name)
    inheritance = dict(source_directory=str(old), complete_session=True, requests=960,
        measurement_requests=952, same_allocation=True, rate=REFERENCE_RPS,
        source_run_sha256=h.sha(old/'run.json'),
        summary_sha256=h.sha(old/'cal_0_summary.json'),
        capture_manifest_sha256=h.sha(old/'live_log_archives.json'),
        remaining_archive_manifest_sha256=h.sha(old/'archive_manifest.json'),
        complete_marker_sha256=h.sha(old/'complete.json'))
    h.write(out/'inherited_baseline.json', inheritance)
    protocol = m.read(out/'protocol.json')
    protocol.update(calibration='reuse one whole closed/audited load-only run at4rps; no doubling, halving or bisection',
        reference_rps=REFERENCE_RPS, comparison_rps=[REFERENCE_RPS, 1.5*REFERENCE_RPS],
        rate_kind='single_load_only_reference_not_queue_onset',
        user_change='stop multi-round rate search; use current load-only test as common reference',
        baseline_inheritance=inheritance,
        history='new scheduling protocol; all prior captures retained; no partial-session reuse or relabeling as formal')
    protocol['artifact_sha256']['inherited_baseline.json'] = h.sha(out/'inherited_baseline.json')
    h.write(out/'protocol.json', protocol)
    h.write(out/'prepared.json', dict(passed=True, time_utc=h.now(), protocol_sha256=h.sha(out/'protocol.json')))
    assert baseline_ready(out)
    m.check_common(out)


def handoff(source, out, release):
    job = m.read(source/'job.json')
    last_status = 0
    try:
        while not baseline_ready(source):
            alive = fingerprint(job['pid']) == job['process_start_ticks']
            if not alive:
                raise RuntimeError('source driver stopped before baseline closed acceptance')
            if time.monotonic()-last_status >= 15:
                h.write(out/'status.json', dict(state='WAITING_BASELINE_COMPLETE', time_utc=h.now(),
                    source_directory=str(source), source_driver_alive=True,
                    reference_rps=REFERENCE_RPS, comparison_rps=[REFERENCE_RPS, 1.5*REFERENCE_RPS],
                    further_rate_search=False))
                last_status = time.monotonic()
            time.sleep(.1)
        evidence = dict(time_utc=h.now(), intentional_handoff=True,
            reason='user requested a single load-only reference, removing further rate search',
            preserved_session='weka_calibration_0', next_directory=str(out),
            source_driver=dict(pid=job['pid'], process_start_ticks=job['process_start_ticks']))
        h.write(source/'intentional_single_reference_handoff.json', evidence)
        h.write(out/'handoff_status.json', dict(state='STOPPING_PREVIOUS_DRIVER', **evidence))
        smi = stop_source(source, job)
        (out/'handoff_npu_idle.txt').write_text(smi)
        prepare_continuation(source, out)
        command = [sys.executable, '-u', str(Path(__file__).resolve()), 'run', '--out', str(out),
                   '--dynamo-release', str(release)]
        with (out/'driver.log').open('xb') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        h.write(out/'job.json', dict(pid=child.pid, process_start_ticks=fingerprint(child.pid),
            command=command, launched_utc=h.now(), independent_process_session=True))
        m.report(out)
        observer_script = ROOT/'scripts/weka_four_npu/monitor.py'
        with (out/'monitor.log').open('xb') as log:
            observer = subprocess.Popen([sys.executable, '-u', str(observer_script), '--out', str(out)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        h.write(out/'monitor_job.json', dict(pid=observer.pid, process_start_ticks=fingerprint(observer.pid),
            script=str(observer_script), script_sha256=h.sha(observer_script), scope='read-only host/driver observer'))
        h.write(out/'handoff_status.json', dict(state='HANDED_OFF', driver_pid=child.pid, **evidence))
        print(json.dumps(m.read(out/'job.json')), flush=True)
    except BaseException as exc:
        h.write(out/'handoff_failure.json', dict(time_utc=h.now(), error=repr(exc), traceback=traceback.format_exc()))
        h.write(out/'status.json', dict(state='HANDOFF_FAILED', time_utc=h.now(), error=repr(exc)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['handoff', 'run', 'launch-handoff'])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dynamo-release', type=Path, required=True)
    args = parser.parse_args()
    out, release = args.out.resolve(), args.dynamo_release.resolve()
    if args.action == 'run':
        m.calibrate = single_reference
        m.run(out, release)
    elif args.action == 'handoff':
        assert args.source
        handoff(args.source.resolve(), out, release)
    else:
        assert args.source
        out.mkdir(exist_ok=False)
        command = [sys.executable, '-u', str(Path(__file__).resolve()), 'handoff',
            '--source', str(args.source.resolve()), '--out', str(out), '--dynamo-release', str(release)]
        with (out/'handoff.log').open('xb') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        h.write(out/'handoff_job.json', dict(pid=child.pid, process_start_ticks=fingerprint(child.pid),
            command=command, launched_utc=h.now(), script_sha256=h.sha(Path(__file__))))
        print(json.dumps(m.read(out/'handoff_job.json')))
