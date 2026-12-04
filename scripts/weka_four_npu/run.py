"""New four-card Weka calibration and eight-cell comparison, with sealed captures."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import types

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('weka_four_card_harness', ROOT/'scripts/policy_four_npu/run.py')
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
r, base = h.r, h.base
DEVICES = [3, 4, 5, 6]
POLICIES = ['join-shortest-weight-q', 'lmetric-q', 'preble-q', 'dynamo-q']
FIXTURES = ROOT/'results/weka_trace_b_compare_20261030T170218Z'
ORIGINAL_CONFIGURE = h.configure
ORIGINAL_AUDIT = r.audit_replay


def read(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def configure():
    cfg = ORIGINAL_CONFIGURE()
    cfg.update(physical_devices=DEVICES, logical_devices=list(range(4)),
               engine_base_port=19181, router_port=19190,
               policies=POLICIES, repeats=1, measured_requests=952, warmup_requests=8,
               loads={'observed_onset': 1.0, 'one_point_five_onset': 1.5},
               scope='new Weka four-policy comparison; full observation; acceptance requires closed audits')
    base.CONFIG.update(cfg)
    base._dual.PHYS_DEVICES = list(DEVICES)
    os.environ['LMETRIC_PHYSICAL_DEVICES'] = ','.join(map(str, DEVICES))
    os.environ['LMETRIC_MODEL'] = cfg['model']
    return cfg


h.configure = configure


def terminal_consistent(events, states, indices):
    for idx in indices:
        event, state = events.get(idx), states.get(idx)
        if event is None or state is None:
            return False
        assert 'error' not in event and state['valid'], ('invalid terminal state', idx)
        if event['step_id'] != state['step_id'] or event['engine_epoch'] != state['engine_epoch']:
            return False
        if state['requests'] or any(state[k] for k in
                ['bs', 'waiting', 'prefill', 'all_tokens', 'active_entries', 'exception_entries']):
            return False
    return True


class Session(r.Session):
    def __init__(self, out, policy, progress):
        super().__init__(out, policy)
        self.progress = progress
        self.env['PYTHONPATH'] = str(ROOT/'scripts/policy_single_npu')+':'+self.env['PYTHONPATH']
        self.status.update(scope=base.CONFIG['scope'], validation_only=False,
            binary_sha256=h.sha(out.parent/'bins'/policy),
            timing_scope='host_schedule_execute_update_before_event_serialization',
            passed=False, audit_state='PENDING')
        if policy in ['preble-q', 'dynamo-q']:
            self.config_path = out.parent/('preble_legacy.json' if policy == 'preble-q' else 'dynamo_v1_1_0.json')
            self.status['policy_config_sha256'] = h.sha(self.config_path)
            checked = subprocess.run(self.router_cmd()+['--check-policy-config'], env=self.env,
                                     capture_output=True, text=True, check=True)
            self.status['policy_parameters'] = json.loads(checked.stdout)
        self.save()

    def router_cmd(self):
        command = super().router_cmd()
        if self.policy == 'preble-q':
            command += ['--preble-cost-config', str(self.out.parent/'preble_legacy.json')]
        elif self.policy == 'dynamo-q':
            command += ['--dynamo-cost-config', str(self.out.parent/'dynamo_v1_1_0.json')]
        return command

    def engine_cmd(self, idx):
        command = super().engine_cmd(idx)
        command[2] = str(ROOT/'scripts/policy_single_npu/launch.py')
        return command

    def wait_for(self, check, timeout=120, label='state'):
        def healthy_check():
            self.progress.check()
            for child in self.processes:
                if child.poll() is not None:
                    raise RuntimeError(('owned child exited', child.pid, label, child.returncode))
            return check()
        return super().wait_for(healthy_check, timeout, label)

    def drain(self, idxs=None):
        indices = self.idxs if idxs is None else idxs
        # The initial explicit reset creates the first SSE events and states.
        if not self.responses and not self.states() and not any(
                r.stream_audit.index(self.out/f'engine_{i}.log').offsets['VALIDATION_GATEWAY_SSE']
                for i in indices):
            return
        evidence = {}
        def check():
            states = {state['engine']: state for state in self.states()}
            events = {}
            for idx in indices:
                indexed = r.stream_audit.index(self.out/f'engine_{idx}.log')
                offsets = indexed.offsets['VALIDATION_GATEWAY_SSE']
                if offsets:
                    events[idx] = next(indexed.records(offsets[-1:], base.strip_ansi))['event']
            if terminal_consistent(events, states, indices):
                evidence.update(events=events, states=states)
                return True
            return False
        self.wait_for(check, 180, 'latest SSE applied and all Router ledgers empty')
        h.write(self.out/'online_terminal_state.json', dict(passed=True, time_utc=h.now(),
            scope='terminal-only check; full historical audit pending', **evidence))


class OfflineSession(Session):
    def drain(self, idxs=None):
        assert read(self.out/'online_terminal_state.json')['passed']

    def events(self, idx):
        return list(r.stream_audit.completion_events(
            (row['event'] for row in base.tagged(self.out/f'engine_{idx}.log', 'VALIDATION_GATEWAY_SSE')), True))

    def verify(self, idxs=None, filename='verified_state.json', allow_terminal_error=()):
        return r.stream_audit.verify(self, base, idxs, filename, allow_terminal_error=(0, 1, 2, 3))


def capture(s, out, dataset, fixtures, rate, label, formal, records, start):
    expected = {f['source_index']: f for f in fixtures}
    rows = {row['source_index']: row for row in records}
    assert len(rows) == len(records) == len(expected) == 952 and set(rows) == set(expected)
    failures = [row for row in records if 'error' in row]
    h.write(s.out/(label+'_outcome.json'), dict(requests=len(records), failures=len(failures),
        errors=[dict(source_index=row['source_index'], error=row['error']) for row in failures]))
    metadata = [{k: v for k, v in row.items() if k in
        ['source_index', 'agent_id', 'parents', 'ready_ns', 'planned_ns', 'sent_ns', 'end_ns', 'error', 'request_id']}
        for row in records]
    with (s.out/(label+'_dependency_outcomes.jsonl')).open('x') as f:
        for row in metadata:
            f.write(json.dumps(row)+'\n')
    assert not failures, ('request failures', failures)
    assert len({row['request_id'] for row in records}) == 952
    for index, row in rows.items():
        fixture = expected[index]
        assert row['status'] == 200 and row['request']['max_tokens'] == fixture['output_length']
        chunks = [c for c in row['chunks'] if c['chunk']['choices'][0]['delta'].get('role') is None
                  and c['chunk']['choices'][0]['delta'].get('content') is not None
                  and c['chunk']['choices'][0].get('finish_reason') is None]
        assert len(chunks) == fixture['output_length'], ('client output length', index)
        assert row['parents'] == fixture.get('parents', [])
        assert all(rows[parent]['end_ns'] <= row['ready_ns'] for parent in row['parents'])
    result = dict(state='CAPTURED_PENDING_AUDIT', requests=952, failures=0,
        client_output_lengths_verified=True, client_dependencies_verified=True,
        dataset=dataset, nominal_rps=rate, label=label, formal=formal, origin_ns=start,
        full_independent_audit_passed=False)
    h.write(s.out/'replay_capture.json', result)
    s.progress.update('capture_complete_pending_audit', session=s.out.name, captured_requests=952,
                      formal=formal, nominal_rps=rate)
    return result


def check_common(out):
    assert read(out/'prepared.json')['protocol_sha256'] == h.sha(out/'protocol.json')
    for name, digest in read(out/'protocol.json')['artifact_sha256'].items():
        assert h.sha(out/name) == digest, ('frozen artifact changed', name)
    for name, digest in read(out/'baseline_source_sha256.json').items():
        assert h.sha(ROOT/name) == digest, ('frozen common Rust source changed', name)
    for name, digest in read(out/'runtime_source_sha256.json').items():
        assert h.sha(ROOT/name) == digest, ('frozen common runtime changed', name)
    release = read(out/'baseline_release_manifest.json')
    assert release['passed']
    for item in release['builds']:
        assert h.sha(out/'bins'/item['policy']) == item['sha256']
    if (out/'formal_freeze.json').exists():
        freeze = read(out/'formal_freeze.json')
        for policy, digest in freeze['binary_sha256'].items():
            assert h.sha(out/'bins'/policy) == digest, ('formal binary changed', policy)
        for name, digest in read(out/'dynamo_source_sha256.json').items():
            assert h.sha(ROOT/name) == digest, ('formal Dynamo source changed', name)
        assert h.sha(ROOT/'scripts/policy_cpu/dynamo_v1_1_audit.py') == freeze['dynamo_auditor_sha256']


def prepare(out):
    assert read(out/'baseline_release_manifest.json')['passed']
    cfg = configure()
    exposed = sorted(int(p.name.removeprefix('davinci')) for p in Path('/dev').glob('davinci[0-9]*'))
    assert exposed == DEVICES, exposed
    smi = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, check=True).stdout
    assert smi.count('No running processes found') == 4
    (out/'npu_allocation_before.txt').write_text(smi)
    for policy, name in [('preble', 'preble_legacy_a800.json'), ('dynamo', 'dynamo_v1_1_0.json')]:
        shutil.copy2(ROOT/'configs/policy_ports'/name, out/('preble_legacy.json' if policy == 'preble' else name))
    for name in ['weka.jsonl', 'weka_validation.json', 'weka_inventory.json', 'weka_dependencies.json']:
        shutil.copy2(FIXTURES/name, out/name)
    validation = read(out/'weka_validation.json')
    assert validation['passed'] and validation['requests'] == 952
    assert h.sha(out/'weka.jsonl') == validation['fixture_sha256']
    identity = read(ROOT/'results/policy_single_npu_20261103T064740Z/model_identity.json')
    for item in identity['files']:
        path = Path(identity['model'])/item['file']
        assert path.stat().st_size == item['bytes'] and h.sha(path) == item['sha256'], path
    h.write(out/'model_identity_verified.json', dict(passed=True, time_utc=h.now(), **identity))
    paths = []
    for folder in ['policy_four_npu', 'policy_single_npu', 'real_agent_compare', 'multi_agent_queue',
                   'four_npu', 'full_performance', 'dual_npu', 'kv_journal', 'trace_a_compare', 'weka_four_npu']:
        paths.extend((ROOT/'scripts'/folder).glob('*.py'))
    paths += [ROOT/'scripts/policy_cpu'/name for name in ['policy_port_audit.py', 'replay_audit.py']]
    paths += list((ROOT/'engines/vllm/vllm/v1/engine').glob('*lmetric*'))
    paths += [ROOT/'engines/vllm/vllm/v1/engine/core.py']
    snapshot = out/'runtime_source'
    snapshot.mkdir()
    manifest = {str(p.relative_to(ROOT)): h.sha(p) for p in paths if p.is_file()}
    for name in manifest:
        shutil.copy2(ROOT/name, snapshot/name.replace('/', '__'))
    h.write(out/'runtime_source_sha256.json', manifest)
    h.write(out/'intended_config.json', cfg)
    protocol = dict(frozen_utc=h.now(), devices=DEVICES, config=cfg,
        fixture_sha256=validation['fixture_sha256'], requests=952, workflow_instances=8,
        policies=POLICIES, repeats=1, formal_cells=8,
        calibration='load-only: start4; halve/double to bracket native waiting; two bisections; audited closed full952 trials only',
        preble='legacy-a800 frozen before observation; candidate excluded from selection',
        dynamo='official-v1.1.0 weight1 and original300s expiry; lifecycle/audit repair frozen before first formal cell',
        observation='same full journal-v2, pool, native queue, policy timing, candidates and KV_STATE for all policies',
        shared_feedback='unchanged measured instrumentation; actual SSE feedback delay reported across complete Weka, including outliers',
        scheduling='capture then close every session; calibration audits before selecting R; formal captures contiguous then full offline audits',
        acceptance='capture is never passed; final8/8 requires original full independent replay and archive hashes',
        runtime_source_sha256=h.sha(out/'runtime_source_sha256.json'),
        baseline_release_manifest_sha256=h.sha(out/'baseline_release_manifest.json'),
        artifact_sha256={name: h.sha(out/name) for name in ['intended_config.json', 'preble_legacy.json',
            'dynamo_v1_1_0.json', 'model_identity_verified.json', 'baseline_release_manifest.json']},
        cpu_coexistence='Dynamo development/build may overlap calibration at user request; host and NPU samples retained; no build during formal cells',
        stop_conditions=dict(free_disk_gib=12, any_request_failure=True, unexpected_child_exit=True),
        history='new independent run; old0/8 and other historical artifacts remain unchanged')
    h.write(out/'protocol.json', protocol)
    h.write(out/'prepared.json', dict(passed=True, time_utc=h.now(), protocol_sha256=h.sha(out/'protocol.json')))


def report(out):
    recorded = read_jsonl(out/'groups.jsonl') if (out/'groups.jsonl').exists() else []
    groups = [group for group in recorded if (Path(group['artifact_directory'])/'complete.json').exists()]
    captured = list(out.glob('weka_policy_*/replay_capture.json'))
    h.write(out/'progress_summary.json', dict(weka_completed=len(groups), weka_captured=len(captured),
        required_weka_groups=8, complete=(out/'completion.json').exists()))
    lines = ['# Weka 新版四卡比较', '', f'审计完成 {len(groups)}/8 组，采集完成 {len(captured)}/8 组。', '',
             'Preble 固定 legacy-a800；Dynamo 为 v1.1.0 选择器与序列跟踪的本地适配，保留官方300秒过期。',
             '结果包含完整观测和当前共享反馈链路开销；单次重复，952条请求、8个工作流。', '',
             '| 策略 | 名义请求/秒 | TTFT P95(ms) | 输出token/s | 实际命中率 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for group in groups:
        lines.append(f'| {group["policy"]} | {group["nominal_rps"]:g} | {group["metrics"]["ttft_ms"]["p95"]:.2f} | {group["output_tps"]:.2f} | {group["hit_rate"]:.2%} |')
    (out/'report_zh.md').write_text('\n'.join(lines)+'\n')


def audit_capture(out, directory, fixtures, progress):
    directory = r.seekable_logs.LogPath(directory)
    capture_info = read(directory/'replay_capture.json')
    label = capture_info['label']
    if (directory/(label+'_summary.json')).exists():
        return read(directory/(label+'_summary.json'))
    metadata = {row['source_index']: row for row in read_jsonl(directory/(label+'_dependency_outcomes.jsonl'))}
    responses = []
    records = {}
    for row in read_jsonl(directory/'requests.jsonl'):
        if row['label'].startswith(label+'_'):
            row.update(metadata[row['source_index']])
            records[row['source_index']] = row
        responses.append(row)
    assert len(records) == len(metadata) == 952 and len(responses) == 960
    session = object.__new__(OfflineSession)
    session.out, session.policy, session.status = directory, read(directory/'run.json')['policy'], read(directory/'run.json')
    session.responses, session.processes, session.idxs, session.count = responses, [], list(range(4)), 4
    session.lock, session.progress = threading.Lock(), progress
    progress.update('offline_full_audit', session=directory.name, phase='audit', current_formal=capture_info['formal'])
    result = ORIGINAL_AUDIT(session, out, 'weka', fixtures, capture_info['nominal_rps'], label,
                            capture_info['formal'], [records[row['source_index']] for row in fixtures], capture_info['origin_ns'])
    session.status.update(passed=True, audit_state='PASSED', full_independent_audit_passed=True)
    session.save()
    h.closed_audit(out, [directory.name])
    r.archive_session(directory)
    h.write(directory/'complete.json', dict(passed=True, formal=capture_info['formal'], time_utc=h.now()))
    report(out)
    return result


def run_capture(out, name, policy, rate, label, formal, fixtures, progress):
    check_common(out)
    progress.update('engine_start', state='RUNNING', phase='inference', session=name,
                    current_formal=formal, nominal_rps=rate, complete=0, pending=952)
    s = Session(out/name, policy, progress)
    progress.session = s
    try:
        s.start()
        progress.update('four_engines_ready', session=name)
        h.group(s, [h.fixture(313, 1700000+i, 8) for i in range(8)], 'warmup')
        r.audit_replay = capture
        try:
            r.replay(s, out, 'weka', fixtures, rate, label, formal)
        finally:
            r.audit_replay = ORIGINAL_AUDIT
        s.drain()
        s.status.update(capture_complete=True, audit_state='PENDING', passed=False, requests=len(s.responses))
        s.save()
    except BaseException as exc:
        h.write(s.out/'failure.json', dict(time_utc=h.now(), error=repr(exc), traceback=traceback.format_exc()))
        s.status.update(passed=False, failure=repr(exc))
        s.save()
        raise
    finally:
        s.close()
        progress.session = None
    report(out)
    progress.update('capture_sealed', session=name, phase='between_sessions')
    return out/name


def calibrate(out, fixtures, progress):
    tested = []
    def trial(rate):
        name = 'weka_calibration_'+str(len(tested))
        directory = run_capture(out, name, POLICIES[0], rate, 'cal_'+str(len(tested)), False, fixtures, progress)
        group = audit_capture(out, directory, fixtures, progress)
        tested.append(group)
        return group['queues']['first_queue']
    rate = 4.0
    if trial(rate):
        high = rate
        while rate >= .03125:
            rate /= 2
            if not trial(rate):
                low = rate
                break
            high = rate
        else:
            raise RuntimeError('native waiting still present at0.015625; inspect intrinsic DAG before selecting R')
    else:
        low = rate
        while rate < 128:
            rate *= 2
            if trial(rate):
                high = rate
                break
            low = rate
        else:
            raise RuntimeError('no native waiting through128 requests/s')
    for _ in range(2):
        mid = (low+high)/2
        if trial(mid):
            high = mid
        else:
            low = mid
    onset = dict(dataset='weka', baseline_policy=POLICIES[0], onset_rps=high,
        comparison_rps=[high, 1.5*high], highest_tested_no_queue_rps=low,
        lowest_tested_positive_queue_rps=high,
        interpretation='finite-trace observed queue onset, not maximum stable throughput',
        evidence=[dict(rps=g['nominal_rps'], first_queue=g['queues']['first_queue'],
            peak_waiting=g['queues']['peak_aggregate_waiting'], label=g['label']) for g in tested])
    h.write(out/'weka_onset.json', onset)
    progress.update('onset_detected', **onset)
    return onset


def freeze_dynamo(out, release):
    manifest = read(release/'release_manifest.json')
    assert manifest['passed'] and manifest['profile'] == 'release'
    binary = release/'bins/dynamo-q'
    entry = next(row for row in manifest['builds'] if row['policy'] == 'dynamo-q')
    assert h.sha(binary) == entry['sha256']
    sources = read(release/'source_sha256.json')
    for name, digest in sources.items():
        assert h.sha(ROOT/name) == digest, ('Dynamo release source changed', name)
    check_common(out)
    shutil.copy2(binary, out/'bins/dynamo-q')
    snapshot = out/'dynamo_source'
    snapshot.mkdir()
    for name in sources:
        shutil.copy2(ROOT/name, snapshot/name.replace('/', '__'))
    h.write(out/'dynamo_source_sha256.json', sources)
    h.write(out/'dynamo_release_manifest.json', manifest)
    h.write(out/'formal_freeze.json', dict(time_utc=h.now(), passed=True,
        protocol_sha256=h.sha(out/'protocol.json'),
        binary_sha256={policy: h.sha(out/'bins'/policy) for policy in POLICIES},
        source_sha256=h.sha(out/'dynamo_source_sha256.json'),
        dynamo_auditor_sha256=h.sha(ROOT/'scripts/policy_cpu/dynamo_v1_1_audit.py')))


def run(out, release):
    configure()
    assert read(out/'prepared.json')['protocol_sha256'] == h.sha(out/'protocol.json')
    assert not (out/'job_started.json').exists(), 'new run directory required after interruption'
    h.write(out/'job_started.json', dict(pid=os.getpid(), process_start_ticks=Path('/proc/self/stat').read_text().split()[21], time_utc=h.now()))
    progress = h.Progress(out)
    thread = threading.Thread(target=progress.heartbeat, daemon=True)
    thread.start()
    r.progress = lambda _out, stage, **kw: progress.update(stage, **kw)
    sys.modules['report'] = types.SimpleNamespace(main=report)
    sys.modules['export_progress'] = types.SimpleNamespace(main=report)
    def interrupted(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if progress.session:
            for child in reversed(progress.session.processes):
                base.stop_owned(child)
        raise InterruptedError(f'received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        fixtures = read_jsonl(out/'weka.jsonl')
        onset = calibrate(out, fixtures, progress)
        if not (release/'release_manifest.json').exists():
            progress.update('waiting_for_dynamo_cpu_release', state='WAITING_RELEASE', phase='no_npu_services')
        while not (release/'release_manifest.json').exists():
            progress.check()
            time.sleep(15)
        freeze_dynamo(out, release)
        directories = []
        for i, policy in enumerate(POLICIES):
            for multiplier in [1.0, 1.5]:
                label = 'load_'+str(round(multiplier*100))
                name = f'weka_policy_{i}_{policy}_{label}'
                directories.append(run_capture(out, name, policy, onset['onset_rps']*multiplier,
                                               label, True, fixtures, progress))
        h.write(out/'hardware_tasks_complete.json', dict(time_utc=h.now(), hardware_tasks_complete=True,
            captured_formal_cells=8, full_audit_pending=True))
        for directory in directories:
            audit_capture(out, directory, fixtures, progress)
        groups = read_jsonl(out/'groups.jsonl')
        assert len(groups) == 8 and len({(g['policy'], g['nominal_rps']) for g in groups}) == 8
        h.write(out/'completion.json', dict(passed=True, time_utc=h.now(), weka_formal_groups=8,
            formal_requests=8*952, protocol_sha256=h.sha(out/'protocol.json')))
        report(out)
        progress.update('complete', state='COMPLETE', phase='complete', formal_groups=8)
    except BaseException as exc:
        h.write(out/'failure.json', dict(time_utc=h.now(), error=repr(exc), traceback=traceback.format_exc()))
        progress.update('failed', state='INTERRUPTED' if isinstance(exc, InterruptedError) else 'FAILED', error=repr(exc))
        raise
    finally:
        progress.stop.set()
        thread.join(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'launch'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dynamo-release', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == 'prepare':
        prepare(out)
    elif args.action == 'run':
        assert args.dynamo_release
        run(out, args.dynamo_release.resolve())
    else:
        assert args.dynamo_release and not (out/'job.json').exists()
        command = [sys.executable, '-u', str(Path(__file__).resolve()), 'run', '--out', str(out),
                   '--dynamo-release', str(args.dynamo_release.resolve())]
        with (out/'driver.log').open('xb') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        h.write(out/'job.json', dict(pid=child.pid, process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().split()[21],
            command=command, launched_utc=h.now(), independent_process_session=True))
        print(json.dumps(read(out/'job.json')))
