"""Four real Ascend replicas: bounded functional gates and complete Weka replay.

Every request uses the production Router. No performance tuning or formal
matrix completion is inferred from this validation-only protocol.
"""
import argparse
import collections
import concurrent.futures as cf
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/policy_single_npu'))
import session as single
from binding import validate as validate_binding

r, base = single.r, single.base
spec = importlib.util.spec_from_file_location('four_card_fixtures', ROOT / 'scripts/policy_single_npu/run.py')
fixtures_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures_module)
fixture = fixtures_module.fixture
SOURCE = ROOT / 'results/policy_single_npu_20261103T064740Z'
WEKA = ROOT / 'results/weka_trace_b_compare_20261030T170218Z'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def configure():
    cfg = json.loads((ROOT / 'configs/four_npu/experiment.json').read_text())
    cfg.update(physical_devices=[0, 2, 4, 6], logical_devices=[0, 1, 2, 3],
        model='/models/Qwen2.5-7B-Instruct', max_num_seqs=4,
        max_model_len=131072, max_num_batched_tokens=2048,
        gpu_memory_utilization=.7, num_gpu_blocks_override=4096, block_size=128,
        engine_base_port=19081, router_port=19090, request_timeout_seconds=1800,
        router_max_concurrent_requests=1024, datasets=['weka'],
        scope='four-replica functional validation; not formal performance or optimal-weight selection')
    base.CONFIG.update(cfg)
    base._dual.PHYS_DEVICES = cfg['physical_devices']
    os.environ['LMETRIC_PHYSICAL_DEVICES'] = ','.join(map(str, cfg['physical_devices']))
    r.stream_audit._MARKERS = __import__('re').compile(
        rb'VALIDATION_[A-Z_]+ |AGENT_QUEUE |KV_STATE state=|POLICY_TIMING |DYNAMO_STATE ')
    r.stream_audit.install(base)
    return cfg


class Progress:
    def __init__(self, out):
        self.out = out
        self.lock = threading.RLock()
        self.value = dict(state='RUNNING', stage='starting', pid=os.getpid(),
                          started_utc=now(), process_start_ticks=Path('/proc/self/stat').read_text().split()[21])
        self.session = None
        self.error = None
        self.stop = threading.Event()

    def update(self, stage, **kw):
        with self.lock:
            self.value.update(stage=stage, **kw)
            self.flush()
            with (self.out / 'progress.jsonl').open('a') as f:
                f.write(json.dumps(dict(time_utc=now(), stage=stage, **kw), ensure_ascii=False) + '\n')
            print(json.dumps(dict(time_utc=now(), stage=stage, **kw), ensure_ascii=False), flush=True)

    def flush(self):
        value = dict(self.value, heartbeat_utc=now(), free_disk_gib=shutil.disk_usage(self.out).free / 2**30)
        if self.session is not None:
            s = self.session
            value.update(session=s.out.name, requests_saved=len(s.responses),
                last_request_label=s.responses[-1]['label'] if s.responses else None,
                child_pids=[dict(pid=p.pid, returncode=p.poll()) for p in s.processes],
                log_capture_errors=[pump.error for pump in s.log_pumps if pump.error])
        write(self.out / 'status.json', value)

    def heartbeat(self):
        while not self.stop.wait(15):
            try:
                with self.lock:
                    self.flush()
                    if shutil.disk_usage(self.out).free < 12 * 2**30:
                        self.error = 'disk free below frozen 12 GiB stop threshold'
                    if self.session and any(pump.error for pump in self.session.log_pumps):
                        self.error = 'log capture failed'
            except BaseException as exc:
                self.error = repr(exc)

    def check(self):
        if self.error:
            raise RuntimeError(self.error)


class Session(r.Session):
    def __init__(self, out, policy, config_path, progress, binding_path=None):
        self.expected_stopped = set()
        super().__init__(out, policy)
        self.config_path = Path(config_path).resolve()
        self.progress = progress
        self.env['PYTHONPATH'] = str(ROOT / 'scripts/policy_single_npu') + ':' + self.env['PYTHONPATH']
        self.status.update(scope=base.CONFIG['scope'], engine_count=4,
            policy_config_sha256=sha(self.config_path), binary_sha256=sha(self.out.parent/'bins'/policy),
            validation_only=True, timing_scope='host_schedule_execute_update_before_event_serialization')
        checked = subprocess.run(self.router_cmd() + ['--check-policy-config'], env=self.env,
                                 capture_output=True, text=True, check=True)
        self.status['policy_parameters'] = json.loads(checked.stdout)
        if binding_path:
            validate_binding(binding_path, self.config_path, base.CONFIG)
            self.status.update(calibration_binding=dict(path=str(binding_path.resolve()), sha256=sha(binding_path)),
                               model_files_verified_before_start=True, candidate_validation_only=True)
        self.save()

    def wait_for(self, check, timeout=120, label='state'):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            for child in self.processes:
                code=child.poll()
                if child.pid in self.expected_stopped:
                    assert code is not None, 'expected-stopped child is still running'
                elif code is not None:
                    raise RuntimeError(f'owned process {child.pid} exited ({label})')
            if check():return
            time.sleep(.25)
        raise TimeoutError(label)

    def engine_cmd(self, idx):
        cmd = super().engine_cmd(idx)
        cmd[2] = str(ROOT / 'scripts/policy_single_npu/launch.py')
        return cmd

    def router_cmd(self):
        flag = '--preble-cost-config' if self.policy == 'preble-q' else '--dynamo-cost-config'
        return super().router_cmd() + [flag, str(self.config_path)]

    def start(self):
        super().start()
        for idx in self.idxs:
            modes = base.tagged(self.out / f'engine_{idx}.log', 'VALIDATION_LOGGING')
            assert len({m['pid'] for m in modes}) >= 2
            assert all(m['mode'] == 'process_serialized_stdio' for m in modes)


def prepare(out, binary_dir, fault_diagnostic=False):
    out.mkdir(parents=True, exist_ok=False)
    cfg = configure()
    release=json.loads((binary_dir.parent/'release_manifest.json').read_text())
    assert release['passed'] and release['profile']=='release'
    assert release['source_sha256']==sha(binary_dir.parent/'source_sha256.json')
    release_builds={entry['policy']:entry for entry in release['builds']}
    build_sources=json.loads((binary_dir.parent/'source_sha256.json').read_text())
    for path,digest in build_sources.items():
        assert sha(ROOT/path)==digest,('release/source mismatch',path)
    (out / 'bins').mkdir()
    (out / 'source').mkdir()
    for policy in ['preble-q', 'dynamo-q']:
        assert sha(binary_dir/policy)==release_builds[policy]['sha256']
        shutil.copy2(binary_dir / policy, out / 'bins' / policy)
    shutil.copy2(binary_dir.parent/'release_manifest.json',out/'release_manifest.json')
    shutil.copy2(ROOT/'configs/policy_ports/preble_legacy_a800.json', out/'preble_legacy.json')
    shutil.copy2(ROOT/'configs/policy_ports/dynamo_v1_1_0.json', out/'dynamo_v1_1_0.json')
    shutil.copy2(SOURCE/'preble_candidate_not_activated.json', out/'preble_candidate.json')
    shutil.copy2(SOURCE/'preble_candidate.binding.json', out/'preble_candidate.binding.json')
    custom = json.loads((out/'dynamo_v1_1_0.json').read_text())
    custom.update(profile_id='dynamo-v1.1.0-four-npu-weight2-plumbing-only',overlap_weight=2.)
    write(out/'dynamo_weight2.json', custom)
    validation = json.loads((WEKA/'weka_validation.json').read_text())
    assert validation['passed'] and validation['requests'] == 952
    assert sha(WEKA/'weka.jsonl') == validation['fixture_sha256']
    validate_binding(out/'preble_candidate.binding.json', out/'preble_candidate.json', cfg)
    sources = [*ROOT.glob('scripts/policy_four_npu/*.py'), *ROOT.glob('scripts/policy_single_npu/*.py'),
        *ROOT.glob('scripts/policy_cpu/*.py'), *ROOT.glob('scripts/real_agent_compare/*.py'),
        *ROOT.glob('scripts/multi_agent_queue/*.py'), ROOT/'scripts/four_npu/experiment.py',
        ROOT/'scripts/four_npu/launch.py', ROOT/'scripts/full_performance/delta_launch.py',
        ROOT/'scripts/dual_npu/experiment.py', ROOT/'scripts/kv_journal/launch_gateway.py',
        ROOT/'scripts/trace_a_compare/run.py']
    sources += list((ROOT/'blitz-router/router/src').rglob('*.rs'))
    sources += list((ROOT/'blitz-router/policy-dsl/src').rglob('*.rs'))
    sources += list((ROOT/'blitz-router/radixtree/src').rglob('*.rs'))
    sources += list((ROOT/'blitz-router/vendor/dynamo-v1.1.0').rglob('*.rs'))
    sources += list((ROOT/'blitz-router/vendor/dynamo-v1.1.0').rglob('Cargo.toml'))
    sources += [ROOT/'blitz-router/vendor/dynamo-v1.1.0/UPSTREAM.json',ROOT/'blitz-router/router/Cargo.toml']
    sources += list((ROOT/'engines/vllm/vllm/v1/engine').glob('*lmetric*'))
    sources += [ROOT/'engines/vllm/vllm/v1/engine/core.py']
    sources += [ROOT/'blitz-router/Cargo.lock', ROOT/'blitz-router/Cargo.toml']
    manifest = {}
    for path in sources:
        if not path.is_file():
            continue
        name = str(path.relative_to(ROOT)).replace('/', '__')
        shutil.copy2(path, out/'source'/name)
        manifest[str(path.relative_to(ROOT))] = sha(path)
    write(out/'source_sha256.json', manifest)
    write(out/'intended_config.json', cfg)
    write(out/'protocol.json', dict(frozen_utc=now(), validation_only=True,
        binary_build_profile='release',
        sessions=[dict(name='dynamo_v1_1_0', policy='dynamo-q', config='dynamo_v1_1_0.json', full=True, weka=False),
                  dict(name='preble_legacy', policy='preble-q', config='preble_legacy.json', full=True, weka=False),
                  dict(name='preble_candidate', policy='preble-q', config='preble_candidate.json', full=True, weka=False,
                       binding='preble_candidate.binding.json'),
                  dict(name='dynamo_weight2', policy='dynamo-q', config='dynamo_weight2.json', full=False, weka=False),
                  dict(name='weka_preble_legacy',policy='preble-q',config='preble_legacy.json',full=False,weka=True,functional=False),
                  dict(name='weka_dynamo_v1_1_0',policy='dynamo-q',config='dynamo_v1_1_0.json',full=False,weka=True,functional=False),
                  dict(name='weka_preble_candidate',policy='preble-q',config='preble_candidate.json',full=False,weka=True,functional=False,
                       binding='preble_candidate.binding.json')],
        gates=['block_boundaries', 'per_replica_warm_cache', 'cache_load_competition',
               'native_queue_under_concurrency', 'long_context_cold_warm', 'real_eviction_each_replica',
               'long_output_feedback', 'complete_weka_952', 'idle_backend_failure_isolation', 'closed_independent_audit'],
        weka=dict(path=str(WEKA/'weka.jsonl'), sha256=validation['fixture_sha256'],
                  validation=validation, nominal_rps=4., requests=952, formal=False),
        fixed_output='use complete frozen output budget; no POST retries',
        proxy='same full instrumentation as single-card calibration; no pure NPU timing claim',
        parameters='fixed before observations; candidate remains validation-only; weight2 is plumbing only',
        limits=dict(free_disk_stop_gib=12, max_synthetic_concurrency=32,
                    long_output_feedback_seconds_max=10.,long_output_probe_tokens=1024),
        lifecycle='detached process, heartbeat every 15s and terminal status; cannot survive container destruction',
        failure='stop on first unresolved gate failure, preserve all evidence and clean only owned process groups',
        historical_results='read-only; does not increment original formal matrix',
        frozen_artifact_sha256={name:sha(out/name) for name in ['preble_legacy.json','dynamo_v1_1_0.json',
            'preble_candidate.json','preble_candidate.binding.json','dynamo_weight2.json','release_manifest.json']},
        binary_sha256={p:sha(out/'bins'/p) for p in ['preble-q','dynamo-q']}))
    if fault_diagnostic:
        protocol=json.loads((out/'protocol.json').read_text())
        protocol.update(scope='bounded fault diagnostic only; excludes full validation',
            sessions=[dict(name='dynamo_fault_diagnostic',policy='dynamo-q',config='dynamo_v1_1_0.json',
                           full=False,weka=False,functional=False,fault_only=True)],
            gates=['four_replica_warmup','idle_backend_failure_isolation','closed_independent_audit'])
        write(out/'protocol.json',protocol)
    write(out/'prepared.json', dict(passed=True, time_utc=now(), protocol_sha256=sha(out/'protocol.json')))
    print(str(out), flush=True)


def assert_frozen(out):
    prepared = json.loads((out/'prepared.json').read_text())
    assert prepared['protocol_sha256'] == sha(out/'protocol.json'), 'protocol changed'
    for path, digest in json.loads((out/'source_sha256.json').read_text()).items():
        assert sha(ROOT/path) == digest, ('source changed after freeze', path)
    protocol = json.loads((out/'protocol.json').read_text())
    for name,digest in protocol.get('frozen_artifact_sha256',{}).items():
        assert sha(out/name)==digest,('frozen artifact changed',name)
    for policy, digest in protocol['binary_sha256'].items():
        assert sha(out/'bins'/policy) == digest, 'binary changed'
    return protocol


def group(s, values, label, *, reset=False):
    s.progress.check()
    if reset:
        s.reset()
    s.progress.update('gate_running', session=s.out.name, gate=label, group_requests=len(values))
    start = time.monotonic_ns()
    rows = fixtures_module.group(s, values, label)
    for row in rows:
        assert len(row['candidates']) == 4
        assert len(row['generated_ids']) == row['request']['max_tokens']
    summary = dict(label=label, requests=len(rows), failures=0,
        distribution=dict(collections.Counter(x['engine'] for x in rows)),
        actual_hit_tokens=sum(x['actual_hits'] for x in rows),
        input_tokens=sum(len(x['input_tokens']) for x in rows),
        prefill_work=sum(x['prefill_work'] for x in rows),
        queues=r.h.queue_stats(s,start,max(x['end_ns'] for x in rows)))
    assert summary['actual_hit_tokens'] + summary['prefill_work'] == summary['input_tokens']
    write(s.out/(label+'_summary.json'), summary)
    with (s.out/'validation_groups.jsonl').open('a') as f:
        f.write(json.dumps(summary)+'\n')
    s.progress.update('gate_group_passed', session=s.out.name, gate=label, requests=len(rows),
                      distribution=summary['distribution'], peak_waiting=summary['queues']['peak_aggregate_waiting'])
    return rows, summary


def functional(s, full):
    group(s, [fixture(313, 800000+i, 8) for i in range(8)], 'warmup')
    rows, _ = group(s, [fixture(n, 810000+i, (1,2,8)[i%3])
        for i,n in enumerate([127,128,129,255,256,257,1024,1025])], 'block_boundaries', reset=True)
    assert all(x['actual_hits'] == 0 for x in rows)
    for prefix in [3968,4096,6144]:
        target = fixture(8192, 815000+prefix, 16)
        prime = fixture(prefix+1, 816000+prefix, 1, prefix=target['input_tokens'][:prefix+1])
        group(s,[prime],f'partial_{prefix}_prime',reset=True)
        test,_ = group(s,[target],f'partial_{prefix}_target')
        assert max(int(c['hit_tokens']) for c in test[0]['candidates']) == prefix
        if prefix>4096:
            assert test[0]['actual_hits']==prefix
    s.reset()
    # Equal work admitted concurrently populates independent real replica caches.
    seeds = [fixture(8193, 820000+i, 32) for i in range(4)]
    rows, _ = group(s, seeds, 'cache_seed')
    assert {x['engine'] for x in rows} == {0,1,2,3}, 'cache fixtures did not cover every replica'
    for i, (value, original) in enumerate(zip(seeds, rows)):
        hot, _ = group(s, [value], f'warm_replica_{i}')
        row = hot[0]
        assert row['engine'] == original['engine'] and row['actual_hits'] == 8192
        assert sum(int(c['hit_tokens'])>0 for c in row['candidates']) == 1
    # Native waiting and actual load/cache conflict; all decisions still audited.
    hotset = [dict(seeds[0], source_index=830000+i, output_length=64) for i in range(24)]
    group(s, hotset, 'cache_load_competition')
    concurrent = [fixture([1025,8193,16385,32769][i%4],840000+i,64) for i in range(32)]
    _, summary = group(s, concurrent, 'concurrent_32', reset=True)
    assert summary['queues']['first_queue'], 'queue-pressure gate did not exercise native waiting'
    if not full:
        s.verify(filename='full_pre_failure_verified.json')
        return
    for length in [65536,130000]:
        values = [fixture(length,850000+length+i,32) for i in range(4)]
        rows, _ = group(s, values, f'long_{length}_cold', reset=True)
        assert all(x['actual_hits']==0 for x in rows)
        rows, _ = group(s, values, f'long_{length}_warm')
        assert all(x['actual_hits']==((length-1)//128)*128 for x in rows)
    s.reset()
    before = {i:sum(m['type']=='cache_remove' for e in s.events(i)
                    for m in e['kv_journal']['mutations']) for i in s.idxs}
    eviction_rows = []
    # 17 x 256 blocks per replica exceeds its 4095 usable cache blocks.
    for batch in range(17):
        values = [fixture(32768, 1100000+batch*4+i, 1) for i in range(4)]
        # Keep expensive historical parsing outside the 180-second sequence.
        # Capture remains lossless/full; every request is audited together below.
        s.progress.check()
        s.progress.update('eviction_requests',session=s.out.name,batch=batch,completed=len(eviction_rows))
        gate=threading.Barrier(4)
        def send(i):
            gate.wait()
            return s.request(values[i],f'eviction_{batch:02d}_{i}')
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            rows=list(pool.map(send,range(4)))
        assert all('error' not in x for x in rows),rows
        s.drain()
        eviction_rows.extend(rows)
    s.progress.update('eviction_full_audit',session=s.out.name,requests=len(eviction_rows))
    eviction_rows=s.reconcile(eviction_rows,'eviction_all_reconciled.jsonl')
    assert all(x['actual_hits']==0 for x in eviction_rows)
    write(s.out/'eviction_policy_audit.json',r.h.policy_audit(s,eviction_rows))
    after = {i:sum(m['type']=='cache_remove' for e in s.events(i)
                   for m in e['kv_journal']['mutations']) for i in s.idxs}
    removals = {i:after[i]-before[i] for i in s.idxs}
    assert all(v>0 for v in removals.values()), ('no actual eviction on some replica',removals)
    history = None
    if s.policy == 'preble-q':
        evidence = {}
        observed_order = []
        wanted = {x['request_id'] for x in eviction_rows}
        for line in base.log_lines(s.out/'gateway.log'):
            if ' PREBLE_CANDIDATE ' in line:
                f = base.fields(line)
                rid = int(f['request_id'])
                if rid in wanted and rid not in observed_order:
                    observed_order.append(rid)
                evidence[(rid,int(f['engine']))] = int(f['preble_load'])
        # Within the 180s window, cache removals/tree updates cannot reset history.
        span = (max(x['end_ns'] for x in eviction_rows)-min(x['sent_ns'] for x in eviction_rows))/1e9
        assert span<180, ('history assertion requires an unexpired window',span)
        previous = {i:0 for i in s.idxs}
        assert set(observed_order)==wanted
        for rid in observed_order:
            for idx in s.idxs:
                load = evidence[(rid,idx)]
                assert load>=previous[idx], ('Preble history decreased during eviction',idx)
                previous[idx]=load
        history = dict(non_decreasing_during_real_evictions=True, span_seconds=span)
    write(s.out/'eviction_verified.json',dict(passed=True,cache_removes=removals,history=history))
    # Reproduce the long-output path that exposed minutes of debug-build lag.
    rows,_=group(s,[fixture(57024,1400000+i,1024) for i in range(4)],'long_output_feedback')
    completed={int(x['external_id']):x['monotonic_ns'] for idx in s.idxs
        for x in base.tagged(s.out/f'engine_{idx}.log','VALIDATION_HTTP') if x['phase']=='completed'}
    delays=[dict(request_id=x['request_id'],engine=x['engine'],
        backend_complete_to_client_end_seconds=(x['end_ns']-completed[x['request_id']])/1e9) for x in rows]
    write(s.out/'long_output_feedback.json',dict(delays=delays,max_seconds=10.))
    assert all(x['backend_complete_to_client_end_seconds']<=10. for x in delays),('feedback backlog',delays)
    s.verify(filename='synthetic_full_verified.json')


def weka(s, protocol):
    p = Path(protocol['weka']['path'])
    assert sha(p) == protocol['weka']['sha256']
    values = [json.loads(line) for line in p.open()]
    assert len(values) == 952
    s.progress.update('weka_full_replay', session=s.out.name, requests=952, nominal_rps=4.)
    summary = r.replay(s, s.out.parent, 'weka', values, 4., 'weka_functional_952', False)
    assert summary['requests']==952 and summary['failures']==0 and summary['dependencies_verified']
    assert len(json.loads((s.out/'weka_functional_952_workflows.json').read_text()))==8
    write(s.out/'weka_complete.json',dict(passed=True,requests=952,workflows=8,formal=False))


def failure_isolation(s):
    s.drain()
    verified_path=s.out/'synthetic_full_verified.json'
    if not verified_path.exists():verified_path=s.out/'full_pre_failure_verified.json'
    verified=json.loads(verified_path.read_text())
    latest={row['engine']:row for row in s.states()}
    assert len(verified)==4
    for row in verified:
        assert row['remaining_live_requests']==0
        assert latest[row['engine']]['step_id']==row['events'], 'new step after full audit'
    # Stop only this job's idle backend; other owned replicas remain live.
    base.stop_owned(s.engines[0])
    base._dual.wait(lambda:'BACKEND_ROUTING_DISABLED engine=0' in (s.out/'gateway.log').read_text(),
                    30, 'failed backend exclusion')
    assert s.engines[0].poll() is not None
    s.expected_stopped.add(s.engines[0].pid)
    s.status['expected_stopped_processes']=[s.engines[0].pid]
    s.save()
    live = [1,2,3]
    previous = s.idxs
    s.idxs = live
    try:
        rows, _ = group(s,[fixture(1025,1300000+i,8) for i in range(6)],'failure_survivors')
        for row in rows:
            assert row['engine'] in live
            assert next(c for c in row['candidates'] if int(c['engine'])==0)['routing_enabled']=='false'
        s.verify(filename='survivors_verified.json')
    finally:
        s.idxs = previous
    write(s.out/'failure_isolation.json',dict(passed=True,terminated_owned_engine=0,survivors=live,requests=6))


def closed_audit(out, names):
    configure()
    results = []
    for name in names:
        directory = r.seekable_logs.LogPath(out/name)
        status = json.loads((directory/'run.json').read_text())
        assert status.get('passed') and status.get('finished')
        source = [json.loads(line) for line in (directory/'requests.jsonl').open()]
        rows = []
        for path in sorted(directory.glob('*_reconciled.jsonl')):
            rows.extend(json.loads(line) for line in path.open())
        wanted = {str(x['request_id']) for x in source}
        assert len(source)==len(rows)==len(wanted) and not any('error' in x for x in source)
        assert {str(x['request_id']) for x in rows}==wanted
        http = collections.defaultdict(list)
        for idx in range(4):
            for row in base.tagged(directory/f'engine_{idx}.log','VALIDATION_HTTP'):
                http[row['external_id']].append(dict(engine=idx,**row))
        assert set(http)==wanted
        by_id = {str(x['request_id']):x for x in rows}
        for rid, events in http.items():
            assert [x['phase'] for x in events]==['accepted','response','completed'],(rid,events)
            assert events[1]['status']==200 and events[1]['connection']=='close'
            assert {e['engine'] for e in events}=={by_id[rid]['engine']}
        fake = types.SimpleNamespace(out=directory,policy=status['policy'],status=status,
                                     responses=source,idxs=[0,1,2,3],count=4)
        fake.events=lambda idx: list(r.stream_audit.completion_events(
            (x['event'] for x in base.tagged(directory/f'engine_{idx}.log','VALIDATION_GATEWAY_SSE')),True))
        # Recompute actual outputs/work and candidates from closed raw captures.
        rechecked=base.FourSession.reconcile(fake,source,output_name=f'closed_request_reaudit_{time.time_ns()}.jsonl')
        for row in rechecked:
            saved=by_id[str(row['request_id'])]
            for key in ['engine','actual_hits','prefill_work','generated_ids','predicted_hits']:
                assert row[key]==saved[key],('closed request evidence mismatch',row['request_id'],key)
        parameters = r.h.policy_audit(fake, rows)
        # Replay all event streams after service shutdown, independently of live gates.
        verified = r.stream_audit.verify(fake,base,filename='closed_full_verified.json',allow_terminal_error=(0,1,2,3))
        assert len(verified)==4 and all(x['remaining_live_requests']==0 for x in verified)
        records = json.loads((directory/'live_log_archives.json').read_text())
        assert len(records)==5
        for record in records:
            archive=directory/record['archive']
            assert sha(archive)==record['archive_sha256']
            proc=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            digest=hashlib.sha256();size=0
            while chunk:=proc.stdout.read(4*1024*1024):
                digest.update(chunk);size+=len(chunk)
            stderr=proc.stderr.read()
            assert proc.wait(timeout=60)==0,stderr
            assert size==record['original_bytes'] and digest.hexdigest()==record['original_sha256']
        entry=dict(session=name,passed=True,requests=len(rows),parameters=parameters,
            all_four_replica_streams_verified=True,exactly_once_backend_admission=True,
            output_and_prefill_reconciled=True,lossless_independent_decode=True,
            native_steps=sum(x['events'] for x in verified),
            cache_removes={x['engine']:x['cache_removes'] for x in verified})
        results.append(entry)
        print(json.dumps(entry),flush=True)
        write(out/'closed_capture_audit.json',dict(passed=len(results)==len(names),sessions=results))
    return results


def run(out):
    configure()
    protocol = assert_frozen(out)
    if (out/'status.json').exists():
        raise ValueError('new run directory required; do not merge interrupted sessions')
    progress = Progress(out)
    progress.update('preflight',protocol_sha256=sha(out/'protocol.json'))
    thread=threading.Thread(target=progress.heartbeat,daemon=True)
    thread.start()
    names=[]
    def interrupted(signum, frame):
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        progress.update('cancelling',state='CANCELLING',signal=signum)
        # End owned transports before executor shutdown waits on dependent jobs.
        # stop_owned escalates a Router stuck in graceful shutdown after 15s.
        if progress.session:
            for child in reversed(progress.session.processes):
                base.stop_owned(child)
        raise InterruptedError(f'received signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    try:
        with r.h.SmiMonitor(out/'npu_samples.jsonl'):
            for plan in protocol['sessions']:
                progress.check()
                assert_frozen(out)
                progress.update('engine_start',session=plan['name'])
                s=Session(out/plan['name'],plan['policy'],out/plan['config'],progress,
                          out/plan['binding'] if plan.get('binding') else None)
                progress.session=s
                try:
                    s.start()
                    progress.update('four_engines_ready',session=plan['name'])
                    if plan.get('functional',True):
                        functional(s,plan['full'])
                    else:
                        group(s,[fixture(313,1600000+i,8) for i in range(8)],'warmup')
                    if plan.get('fault_only'):
                        s.verify(filename='full_pre_failure_verified.json')
                    if plan['weka']:
                        weka(s,protocol)
                    if plan.get('functional',True) or plan.get('fault_only'):
                        failure_isolation(s)
                    s.status.update(passed=True,requests=len(s.responses),all_gates_passed=True)
                    s.save()
                except BaseException as exc:
                    s.status.update(passed=False,failure=repr(exc))
                    s.save()
                    write(s.out/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
                    raise
                finally:
                    s.close()
                    progress.session=None
                names.append(plan['name'])
                progress.update('session_closed',session=plan['name'],successful_sessions=names)
                progress.check()
            progress.update('closed_independent_audit',successful_sessions=names)
            results=closed_audit(out,names)
        assert_frozen(out)
        completion=dict(passed=True,time_utc=now(),sessions=results,validation_only=True,
                        formal_matrix_increment=0,protocol_sha256=sha(out/'protocol.json'))
        write(out/'completion.json',completion)
        progress.update('complete',state='COMPLETE',requests=sum(x['requests'] for x in results))
    except BaseException as exc:
        write(out/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),time_utc=now()))
        progress.update('failed',state='INTERRUPTED' if isinstance(exc,InterruptedError) else 'FAILED',error=repr(exc))
        raise
    finally:
        progress.stop.set()
        thread.join(timeout=20)


def launch(out):
    assert_frozen(out)
    assert not (out/'job.json').exists()
    with (out/'driver.log').open('xb') as log:
        child=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-u',str(Path(__file__).resolve()),'run','--out',str(out)],
                               stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(out/'job.json',dict(pid=child.pid,launched_utc=now(),command=child.args,
        process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().split()[21],
        independent_process_session=True))
    print(json.dumps(dict(out=str(out),pid=child.pid)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','launch','run','audit'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bin-dir',type=Path)
    p.add_argument('--fault-diagnostic',action='store_true')
    args=p.parse_args();out=args.out.resolve()
    if args.action=='prepare':
        if args.bin_dir is None:p.error('prepare requires an audited release --bin-dir')
        prepare(out,args.bin_dir.resolve(),args.fault_diagnostic)
    elif args.action=='launch':launch(out)
    elif args.action=='run':run(out)
    else:closed_audit(out,[s['name'] for s in json.loads((out/'protocol.json').read_text())['sessions']])
