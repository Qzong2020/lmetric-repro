"""Single-reference Weka comparison with explicitly sampled, time-bounded audits."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('sampled_weka_existing', Path(__file__).with_name('run.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
h, r, base = m.h, m.r, m.base
TOTAL_BUDGET = 600.0
BASELINE_BUDGET = 60.0
RATE = 4.0
SEED = 20261109


def tail_bytes(path, frames=2):
    """Read bounded committed zstd frames; never index the raw log contents."""
    try:
        with r.seekable_logs.Reader(path) as stream:
            if not stream.entries:
                return b''
            start = stream.entries[max(0, len(stream.entries)-frames)][0]
            stream.seek(start)
            raw = stream.read()
        if start:
            newline = raw.find(b'\n')
            raw = raw[newline+1:] if newline >= 0 else b''
        return raw
    except FileNotFoundError:
        return b''


def latest_tag(path, tag):
    raw = tail_bytes(path)
    marker = tag.encode()+b' '
    offset = raw.rfind(marker)
    if offset < 0:
        return None
    text = base.strip_ansi(raw[offset+len(marker):].split(b'\n', 1)[0].decode())
    return json.JSONDecoder().raw_decode(text)[0]


def tail_states(path):
    raw = tail_bytes(path)
    offsets = {}
    for match in re.finditer(rb'KV_STATE state=', raw):
        offset = match.end()
        engine = re.search(rb'"engine"\s*:\s*(\d+)', raw[offset:offset+384])
        if engine:
            offsets[int(engine[1])] = offset
    result = {}
    for engine, offset in offsets.items():
        text = base.strip_ansi(raw[offset:].split(b'\n', 1)[0].decode())
        result[engine] = json.JSONDecoder().raw_decode(text)[0]
    return result


class TailSession(m.Session):
    def states(self):
        if not hasattr(self, '_tail_state_cache'):
            self._tail_state_cache = {}
        self._tail_state_cache.update(tail_states(self.out/'gateway.log'))
        return list(self._tail_state_cache.values())

    def drain(self, idxs=None):
        indices = self.idxs if idxs is None else idxs
        deadline = time.monotonic()+30
        events, states = {}, {}
        while True:
            self.progress.check()
            for child in self.processes:
                if child.poll() is not None:
                    raise RuntimeError(('owned child exited before seal', child.pid))
            states = {state['engine']: state for state in self.states()}
            events = {}
            for idx in indices:
                row = latest_tag(self.out/f'engine_{idx}.log', 'VALIDATION_GATEWAY_SSE')
                if row:
                    events[idx] = row['event']
            if not self.responses and not states and not events:
                return  # Original virgin-start reset boundary.
            if m.terminal_consistent(events, states, indices):
                h.write(self.out/'online_terminal_state.json', dict(passed=True,
                    check_status='VERIFIED', time_utc=h.now(), scope='bounded tail snapshot only',
                    full_independent_audit_passed=False, events=events, states=states))
                return
            if time.monotonic() >= deadline:
                # Completed client replay can be sealed without a claim about
                # missing tail evidence. Warmup and explicit resets stay strict.
                if (self.out/'replay_capture.json').exists():
                    h.write(self.out/'online_terminal_state.json', dict(passed=False,
                        check_status='NOT_VERIFIED', time_utc=h.now(),
                        scope='bounded tail evidence did not establish complete terminal agreement',
                        full_independent_audit_passed=False, events=events, states=states))
                    return
                raise TimeoutError('warmup/reset terminal state was not verified')
            time.sleep(.25)


def report(out):
    audit_path = out/'sampled_audit_report.json'
    audit = m.read(audit_path) if audit_path.exists() else {}
    captured = list(out.glob('weka_policy_*/replay_capture.json'))
    summaries = []
    for path in sorted(out.glob('weka_policy_*/sampled_summary.json')):
        summary = m.read(path)
        if (path.parent/'sampled_complete.json').exists():
            summaries.append(summary)
    h.write(out/'progress_summary.json', dict(weka_captured=len(captured),
        weka_sample_checked=len(summaries), required_weka_groups=8,
        acceptance_level='sampled', full_independent_audit_passed=False,
        complete=(out/'completion.json').exists() and m.read(out/'completion.json').get('state') == 'SAMPLED_COMPLETE',
        audit_budget_seconds_total=TOTAL_BUDGET))
    lines = ['# Weka 四卡比较：抽样审计', '',
        f'采集 {len(captured)}/8 组，已出抽样结果 {len(summaries)}/8 组。', '',
        'R=4、1.5R=6名义请求/秒，固定单轮仅负载参考；不是精确排队临界点。',
        '验收级别为sampled，完整历史KV/账本重放未执行。未验证指标保留null，不以预测命中代替实际命中。',
        '基线及八组正式数据的离线检查共享600秒预算；超时与缺证据明确标为未验证。', '']
    if audit:
        lines.append('总检查状态：'+str(audit.get('status', audit.get('passed', 'unknown'))))
    for summary in summaries:
        lines.append(f'- {summary.get("policy", "unknown")}：'+json.dumps({k: summary.get(k) for k in
            ['nominal_rps', 'requests', 'passed', 'acceptance_level', 'output_tps', 'request_rps']}, ensure_ascii=False))
    (out/'report_zh.md').write_text('\n'.join(lines)+'\n')


def fixture_metadata_from_saved_plan(source):
    plan = m.read(source/'weka_calibration_0/cal_0_plan.json')
    namespaces = {}
    for workflow in m.read(source/'weka_dependencies.json'):
        for index in workflow['edges']:
            namespaces[int(index)] = workflow['namespace']
    result = []
    for row in plan['requests']:
        index = row['source_index']
        result.append(dict(source_index=index, parents=row['parents'],
            input_length=row['input_tokens'], output_length=row['output_tokens'],
            namespace=namespaces[index]))
    assert len(result) == len({row['source_index'] for row in result}) == 952
    return result


def prepare(source, out):
    directory = source/'weka_calibration_0'
    captured = m.read(directory/'replay_capture.json')
    run = m.read(directory/'run.json')
    assert captured['requests'] == 952 and captured['failures'] == 0
    assert run['capture_complete'] and run['finished']
    assert m.read(directory/'online_terminal_state.json')['passed']
    assert (directory/'live_log_archives.json').exists()
    for name in ['baseline_source_sha256.json', 'baseline_release_manifest.json']:
        shutil.copy2(source/name, out/name)
    (out/'bins').mkdir()
    for policy in m.POLICIES[:3]:
        shutil.copy2(source/'bins'/policy, out/'bins'/policy)
    m.prepare(out)
    destination = out/'weka_calibration_0'
    destination.mkdir()
    preserved = ['run.json', 'replay_capture.json', 'online_terminal_state.json',
        'live_log_archives.json', 'cal_0_plan.json', 'cal_0_dependency_outcomes.jsonl', 'cal_0_outcome.json',
        'requests.jsonl', 'verified_state.json', 'warmup_reconciled.jsonl', 'warmup_audit.json', 'warmup_summary.json']
    for path in directory.iterdir():
        if path.name in preserved or path.name.endswith(('.zst', '.zst.idx')):
            if path.name.endswith(('.zst', '.zst.idx')) or path.name == 'requests.jsonl':
                # Sealed raw client/capture files are immutable and shared safely.
                __import__('os').link(path, destination/path.name)
            else:
                shutil.copy2(path, destination/path.name)
    h.write(out/'fixture_metadata.json', fixture_metadata_from_saved_plan(source))
    inheritance = dict(source_directory=str(directory), whole_capture=True, requests=960,
        measured_requests=952, source_run_sha256=h.sha(directory/'run.json'),
        archive_manifest_sha256=h.sha(directory/'live_log_archives.json'),
        previous_full_audit_not_required=True, acceptance_level='sampled',
        full_independent_audit_passed=False)
    h.write(out/'inherited_baseline.json', inheritance)
    protocol = m.read(out/'protocol.json')
    config = m.read(out/'intended_config.json')
    config['scope'] = 'Weka four-policy comparison; full request capture; sampled audit acceptance'
    h.write(out/'intended_config.json', config)
    protocol['config'] = config
    protocol['artifact_sha256']['intended_config.json'] = h.sha(out/'intended_config.json')
    protocol.update(calibration='one existing full load-only capture at4rps; sampled acceptance; no further rate search',
        reference_rps=RATE, comparison_rps=[RATE, 1.5*RATE],
        rate_kind='single_reference_not_queue_onset', audit_mode='sampled',
        audit_budget_seconds_total=TOTAL_BUDGET, baseline_audit_budget_seconds=BASELINE_BUDGET,
        deterministic_seed=SEED,
        online_checks='client completeness and DAG checks; bounded latest SSE/Router snapshots; explicit NOT_VERIFIED for missing tail evidence',
        offline_checks='all client requests plus fixed sampled compressed-log frames; never full stream replay',
        scheduling='inherit sealed single baseline; sampled baseline checks; eight sequential formal captures; bounded sampled audits',
        shared_feedback='same feedback instrumentation in all groups; no whole-run feedback-delay claim from sampled logs',
        acceptance='sampled; missing evidence and hard timeouts never become full-audit passes',
        metrics='client latency/throughput for all requests; full cache-hit/prefill metrics null without full evidence',
        baseline_inheritance=inheritance,
        history='new user-authorized sampled protocol; previous full-audit artifacts kept; all request budgets preserved')
    for name in ['fixture_metadata.json', 'inherited_baseline.json']:
        protocol['artifact_sha256'][name] = h.sha(out/name)
    h.write(out/'protocol.json', protocol)
    h.write(out/'prepared.json', dict(passed=True, time_utc=h.now(), protocol_sha256=h.sha(out/'protocol.json')))
    m.check_common(out)


def audit_worker(out, groups, budget, name):
    groups_path = out/(name+'_groups.json')
    h.write(groups_path, groups)
    command = [sys.executable, '-u', str(ROOT/'scripts/weka_four_npu/sampled_audit.py'),
        '--groups-json', str(groups_path), '--fixtures', str(out/'fixture_metadata.json'),
        '--budget-seconds', str(max(0., budget)), '--out', str(out/(name+'_report.json'))]
    start = time.monotonic()
    with (out/(name+'.log')).open('xb') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=max(.1, budget))
        except subprocess.TimeoutExpired:
            import os
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            h.write(out/(name+'_report.json'), dict(passed=False, status='TIMED_OUT',
                acceptance_level='sampled', full_independent_audit_passed=False,
                budget_seconds=budget, scope='hard parent deadline; unfinished work NOT_VERIFIED'))
            code = 124
    elapsed = time.monotonic()-start
    result = m.read(out/(name+'_report.json')) if (out/(name+'_report.json')).exists() else dict(
        passed=False, status='FAILED', error='audit worker did not produce a report')
    if code != 0:
        result['passed'] = False
    result.update(returncode=code, elapsed_wall_seconds=elapsed, acceptance_level='sampled',
                  full_independent_audit_passed=False)
    h.write(out/(name+'_report.json'), result)
    return result, elapsed


def mark_sample_results(out):
    for directory in [out/'weka_calibration_0', *sorted(out.glob('weka_policy_*'))]:
        path = directory/'sampled_audit.json'
        if not path.exists():
            continue
        result = m.read(path)
        run_path = directory/'run.json'
        run = m.read(run_path)
        run.update(passed=False, acceptance_level='sampled',
            audit_state='SAMPLED_PASSED' if result.get('passed') else 'SAMPLED_NOT_PASSED',
            sampled_audit_passed=bool(result.get('passed')), full_independent_audit_passed=False)
        h.write(run_path, run)
        h.write(directory/'sampled_complete.json', dict(sampled_audit_passed=bool(result.get('passed')),
            acceptance_level='sampled', full_independent_audit_passed=False, time_utc=h.now()))


def run(out, release):
    m.configure()
    base.CONFIG['scope'] = 'Weka four-policy comparison; full request capture; sampled audit acceptance'
    m.check_common(out)
    assert not (out/'job_started.json').exists()
    h.write(out/'job_started.json', dict(pid=__import__('os').getpid(), time_utc=h.now()))
    progress = h.Progress(out)
    heartbeat = threading.Thread(target=progress.heartbeat, daemon=True)
    heartbeat.start()
    r.progress = lambda _out, stage, **kw: progress.update(stage, **kw)
    m.report, m.Session = report, TailSession
    def interrupted(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if progress.session:
            for child in reversed(progress.session.processes):
                base.stop_owned(child)
        raise InterruptedError(f'received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        progress.update('baseline_sample_audit', phase='audit', session='weka_calibration_0')
        baseline, spent = audit_worker(out, [dict(directory=str(out/'weka_calibration_0'),
            label='cal_0', rate=RATE, formal=False)], BASELINE_BUDGET, 'baseline_sampled_audit')
        h.write(out/'audit_budget.json', dict(total_seconds=TOTAL_BUDGET, used_seconds=spent,
            remaining_seconds=max(0., TOTAL_BUDGET-spent), baseline_report=baseline))
        mark_sample_results(out)
        if not baseline.get('passed'):
            raise RuntimeError('baseline sampled checks failed or timed out; see baseline_sampled_audit_report.json')
        h.write(out/'weka_reference.json', dict(reference_rps=RATE, comparison_rps=[RATE, 1.5*RATE],
            rate_kind='single_reference_not_queue_onset', calibration_rounds=1, further_rate_search=False))
        m.freeze_dynamo(out, release)
        fixtures = m.read_jsonl(out/'weka.jsonl')
        groups = []
        for i, policy in enumerate(m.POLICIES):
            for multiplier in [1., 1.5]:
                label = 'load_'+str(round(multiplier*100))
                name = f'weka_policy_{i}_{policy}_{label}'
                directory = m.run_capture(out, name, policy, RATE*multiplier, label, True, fixtures, progress)
                groups.append(dict(directory=str(directory), label=label, rate=RATE*multiplier, formal=True))
        h.write(out/'hardware_tasks_complete.json', dict(time_utc=h.now(), captured_formal_cells=8,
            hardware_tasks_complete=True, sampled_audit_pending=True))
        progress.update('formal_sample_audit', phase='audit', state='AUDITING', session=None)
        final, final_spent = audit_worker(out, groups, max(0., TOTAL_BUDGET-spent), 'sampled_audit')
        mark_sample_results(out)
        h.write(out/'audit_budget.json', dict(total_seconds=TOTAL_BUDGET,
            used_seconds=spent+final_spent, baseline_seconds=spent, formal_seconds=final_spent,
            deadline_reached=final.get('status') == 'TIMED_OUT'))
        h.write(out/'completion.json', dict(state='SAMPLED_COMPLETE' if final.get('passed') else 'SAMPLED_INCOMPLETE',
            passed=False, sampled_audit_passed=bool(final.get('passed')), acceptance_level='sampled',
            full_independent_audit_passed=False, captured_formal_groups=8,
            time_utc=h.now(), audit_report_sha256=h.sha(out/'sampled_audit_report.json')))
        report(out)
        progress.update('sampled_audit_finished', state='SAMPLED_COMPLETE' if final.get('passed') else 'SAMPLED_INCOMPLETE',
            phase='complete', acceptance_level='sampled', full_independent_audit_passed=False)
    except BaseException as exc:
        h.write(out/'failure.json', dict(time_utc=h.now(), error=repr(exc), traceback=traceback.format_exc()))
        progress.update('failed', state='FAILED', error=repr(exc))
        raise
    finally:
        progress.stop.set()
        heartbeat.join(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'launch'])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dynamo-release', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == 'prepare':
        assert args.source
        prepare(args.source.resolve(), out)
    elif args.action == 'run':
        assert args.dynamo_release
        run(out, args.dynamo_release.resolve())
    else:
        assert args.dynamo_release and not (out/'job.json').exists()
        with (out/'driver.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'run',
                '--out', str(out), '--dynamo-release', str(args.dynamo_release.resolve())],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        h.write(out/'job.json', dict(pid=child.pid,
            process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().split()[21],
            launched_utc=h.now(), independent_process_session=True))
        print(json.dumps(m.read(out/'job.json')))
