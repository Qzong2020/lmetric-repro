"""Four independent Ascend engines using the existing Session and KV verifier."""
import collections
import concurrent.futures
import importlib.util
import json
import os
import re
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / 'configs/four_npu/experiment.json').read_text())
os.environ['LMETRIC_MODEL'] = str(ROOT / CONFIG['model'])
os.environ['LMETRIC_PHYSICAL_DEVICES'] = ','.join(map(str, CONFIG['physical_devices']))
_spec = importlib.util.spec_from_file_location('existing_dual_session', ROOT / 'scripts/dual_npu/experiment.py')
_dual = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dual)
Session, fields, post = _dual.Session, _dual.fields, _dual.post
strip_ansi, tagged, stop_owned, TOKENIZER = _dual.strip_ansi, _dual.tagged, _dual.stop_owned, _dual.TOKENIZER

def log_lines(path):
    """Read structured routing records without duplicating the complete log."""
    with path.open(errors='replace') as source:
        for line in source:yield strip_ansi(line)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    p = (len(values) - 1) * q
    lo = int(p)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (p - lo)


class FourSession(Session):
    def __init__(self, out, policy='lmetric-q', count=4):
        super().__init__(out, policy, mode='sync')
        self.count = count
        self.idxs = list(range(count))
        self.port = CONFIG['router_port']
        self.base_port = CONFIG['engine_base_port']
        self.status.update(scope=CONFIG['model_identity'] + ' real anonymous Trace B', config=CONFIG,
                           engine_count=count,
                           gpu_memory_utilization=CONFIG['gpu_memory_utilization'],
                           num_gpu_blocks_override=CONFIG['num_gpu_blocks_override'],
                           max_model_len=CONFIG['max_model_len'],
                           max_num_seqs=CONFIG['max_num_seqs'],
                           max_num_batched_tokens=CONFIG['max_num_batched_tokens'])
        self.env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                        MKL_NUM_THREADS='1', RAYON_NUM_THREADS='2',
                        TOKIO_WORKER_THREADS='4')
        self.save()

    def wait_for(self, check, timeout=120, label='state'):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if check():
                return
            for p in self.processes:
                if p.poll() is not None:
                    raise RuntimeError(f'owned process {p.pid} exited ({label})')
            time.sleep(0.25)
        raise TimeoutError(label)

    def health(self, port, p):
        def check():
            if p.poll() is not None:
                raise RuntimeError(f'owned process {p.pid} exited during startup')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                    return r.status == 200
            except OSError:
                return False
        self.wait_for(check, 900, f'health:{port}')

    def engine_cmd(self, idx):
        cmd = [str(ROOT / '.venv/bin/python'), '-u', str(ROOT / 'scripts/four_npu/launch.py'),
                '--model', os.environ['LMETRIC_MODEL'], '--served-model-name', CONFIG['served_model_name'],
                '--host', '127.0.0.1', '--port', str(self.base_port + idx),
                '--tensor-parallel-size', '1', '--pipeline-parallel-size', '1',
                '--max-model-len', str(CONFIG['max_model_len']),
                '--max-num-seqs', str(CONFIG['max_num_seqs']),
                '--max-num-batched-tokens', str(CONFIG['max_num_batched_tokens']),
                '--gpu-memory-utilization', str(CONFIG['gpu_memory_utilization']),
                '--enforce-eager', '--no-async-scheduling', '--enable-prefix-caching',
                '--enable-chunked-prefill', '--block-size', str(CONFIG['block_size'])]
        if CONFIG['num_gpu_blocks_override'] is not None:
            cmd += ['--num-gpu-blocks-override', str(CONFIG['num_gpu_blocks_override'])]
        return cmd

    def router_cmd(self):
        return [str(self.out.parent / 'bins' / self.policy),
                '--client-config', str(self.out / 'clients.json'),
                '--hostname', '127.0.0.1', '--port', str(self.port),
                '--tokenizer-name', os.environ['LMETRIC_MODEL'], '--use-tokenizer',
                '--model-name', CONFIG['served_model_name'], '--kvcache-block-size', '128',
                '--max-concurrent-requests', str(CONFIG['router_max_concurrent_requests']),
                '--max-best-of', '1', '--validation-workers', '2',
                '--max-input-length', str(CONFIG['max_model_len'] - 1),
                '--max-total-tokens', str(CONFIG['max_model_len']),
                '--chat-template-mode', 'none']

    def start(self):
        before = self.smi('npu_before.txt')
        assert before.count('No running processes found') == 4, 'NPU occupied'
        for port in [self.base_port + i for i in self.idxs] + [self.port]:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(('127.0.0.1', port))
        self.engines = []
        records = []
        for idx in self.idxs:
            cmd = self.engine_cmd(idx)
            p = self.spawn(cmd, f'engine_{idx}.log', dict(self.env, ASCEND_RT_VISIBLE_DEVICES=str(idx)))
            self.engines.append(p)
            records.append(dict(physical_device=CONFIG['physical_devices'][idx],
                                runtime_device=idx, pid=p.pid, command=cmd))
            self.status['engines'] = records
            self.save()
        # Four independent startup processes fit the verified 128-GiB host
        # limit. Initialization finishes before any measured request arrives.
        for idx, p in enumerate(self.engines):
            self.health(self.base_port + idx, p)
            smi = self.smi(f'npu_loaded_{idx}.txt')
            runtime = tagged(self.out / f'engine_{idx}.log', 'VALIDATION_RUNTIME')[-1]
            assert runtime['kv_groups'] == 1
            assert runtime['scheduler_block_size'] == runtime['hash_block_size'] == 128
            assert runtime['enforce_eager'] and not runtime['async_scheduling']
            assert runtime['num_blocks'] > 8
            if CONFIG['num_gpu_blocks_override'] is not None:
                assert runtime['num_blocks'] == CONFIG['num_gpu_blocks_override']
            matches = [line.split('|') for line in smi.splitlines()
                       if re.match(r'^\|\s*\d+\s+0\s*\|', line)]
            physical = [int(c[1].split()[0]) for c in matches
                        if str(runtime['pid']) in [c[2].strip(), c[-2].strip()]]
            assert physical == [CONFIG['physical_devices'][idx]], ('device binding', idx, physical)
            profile = tagged(self.out / f'engine_{idx}.log', 'VALIDATION_PROFILE')[-1]
            for key in ['max_num_seqs', 'max_num_batched_tokens', 'max_model_len']:
                assert profile[key] == CONFIG[key], ('runtime profile', key, profile[key])
            assert profile['tensor_parallel_size'] == profile['pipeline_parallel_size'] == profile['data_parallel_size'] == 1
            assert profile['model'] == CONFIG['model']
            self.status.setdefault('actual_profile', []).append(profile)
            self.status.setdefault('actual_runtime', []).append(runtime)
            self.save()
        assert len({r['num_blocks'] for r in self.status['actual_runtime']}) == 1, 'unequal KV capacity'
        (self.out / 'clients.json').write_text(json.dumps([
            f'http://127.0.0.1:{self.base_port + i}' for i in self.idxs]))
        cmd = self.router_cmd()
        self.gateway = self.spawn(cmd, 'gateway.log', self.env)
        self.status['gateway'] = dict(pid=self.gateway.pid, command=cmd)
        self.save()
        self.health(self.port, self.gateway)
        for idx in self.idxs:
            self.wait_for(lambda idx=idx: 'GET /v1/metrics HTTP/1.1" 200'
                          in (self.out / f'engine_{idx}.log').read_text(), 30, 'SSE subscription')
        self.reset()
        self.status['subscribed_before_requests'] = True
        self.save()

    def drain(self, idxs=None):
        idxs = self.idxs if idxs is None else idxs
        def check():
            latest = {s['engine']: s for s in self.states()}
            for idx in idxs:
                es = self.events(idx)
                assert not any('error' in e for e in es), ('engine failed', idx)
                if not es:
                    continue
                s = latest.get(idx)
                if s is None or s['step_id'] != es[-1]['step_id']:
                    return False
                assert s['valid'], ('invalid ledger', idx)
                if any(s[k] for k in ['bs', 'waiting', 'prefill', 'all_tokens',
                                     'active_entries', 'exception_entries']) or s['requests']:
                    return False
            return True
        self.wait_for(check, 180, 'all request ledgers drained')

    def reset(self, idxs=None):
        idxs = self.idxs if idxs is None else idxs
        self.drain(idxs)
        for idx in idxs:
            previous = len(self.events(idx))
            assert post(f'http://127.0.0.1:{self.base_port + idx}/reset_prefix_cache')[0] == 200
            self.wait_for(lambda idx=idx: len(self.events(idx)) > previous, 30, 'reset SSE')
            step = self.events(idx)[-1]['step_id']
            self.wait_for(lambda idx=idx, step=step: any(
                s['engine'] == idx and s['step_id'] == step and not s['physical']
                for s in self.states()), 30, 'empty cache in Rust')
        self.verify(idxs)

    def verify(self, idxs=None, filename='verified_state.json', allow_terminal_error=()):
        idxs = self.idxs if idxs is None else idxs
        result = super().verify(idxs, filename, allow_terminal_error)
        epochs = [r['epoch'] for r in result if r['epoch']]
        assert len(epochs) == len(set(epochs)), 'independent engine epochs'
        return result

    def request(self, fixture, label, planned_ns=None):
        body = dict(model=CONFIG['served_model_name'], messages=[dict(role='user', content=fixture['text'])],
                    max_tokens=fixture['output_length'], stream=True, temperature=0.6)
        row = dict(label=label, source_index=fixture['source_index'], request=body,
                   input_tokens=fixture['input_tokens'], planned_ns=planned_ns,
                   sent_ns=time.monotonic_ns(), chunks=[])
        try:
            req = urllib.request.Request(f'http://127.0.0.1:{self.port}/v1/chat/completions',
                                         data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=CONFIG['request_timeout_seconds']) as r:
                row['status'] = r.status
                done = False
                for line in r:
                    if not line.startswith(b'data:'):
                        continue
                    value = line[5:].strip()
                    now = time.monotonic_ns()
                    if value == b'[DONE]':
                        done = True
                        break
                    row['chunks'].append(dict(received_ns=now, chunk=json.loads(value)))
                assert done, 'incomplete stream'
            row['request_id'] = int(row['chunks'][0]['chunk']['id'].split('-')[-1])
        except Exception as e:
            row['error'] = repr(e)
        finally:
            row['end_ns'] = time.monotonic_ns()
            with self.lock:
                self.responses.append(row)
                with (self.out / 'requests.jsonl').open('a') as f:
                    f.write(json.dumps(row) + '\n')
        return row

    def reconcile(self, rows, output_name='reconciled.jsonl'):
        observations = collections.defaultdict(lambda: collections.defaultdict(list))
        decision_order = {}
        for line in log_lines(self.out / 'gateway.log'):
            for tag in ['CANDIDATE', 'DECISION', 'REQUEST_ADMIT']:
                if f' {tag} ' in line:
                    f = fields(line)
                    observations[int(f['request_id'])][tag].append(f)
                    if tag == 'DECISION':
                        decision_order.setdefault(int(f['request_id']), len(decision_order))
        backend_outputs = collections.defaultdict(list)
        backend_work = collections.defaultdict(int)
        for idx in self.idxs:
            identity = {r['internal_id']: int(r['external_id']) for r in
                        tagged(self.out / f'engine_{idx}.log', 'VALIDATION_IDENTITY')}
            es = self.events(idx)
            works = tagged(self.out / f'engine_{idx}.log', 'VALIDATION_REQUEST_WORK')
            for e in es:
                for output in e.get('outputs', []):
                    backend_outputs[output['request_id']].append((idx, output))
            by_step = {e['step_id']: e for e in es}
            for work in works:
                per_request = work['requests']
                assert sum(x['prefill'] for x in per_request.values()) == by_step[work['step_id']]['prefill_tokens']
                for rid, value in per_request.items():
                    backend_work[identity[rid]] += value['prefill']
        result = []
        for row in rows:
            if 'error' in row:
                result.append(row)
                continue
            rid = row['request_id']
            obs = observations[rid]
            assert len(obs['DECISION']) == len(obs['REQUEST_ADMIT']) == 1
            candidates = obs['CANDIDATE'][-self.count:]
            assert len(candidates) == self.count
            chosen = int(obs['DECISION'][0]['engine'])
            assert chosen == int(obs['REQUEST_ADMIT'][0]['engine'])
            eligible = [c for c in candidates if c['routing_enabled'] == 'true']
            if self.policy in ['lmetric-q', 'join-shortest-weight-q']:
                key = 'lmetric_score' if self.policy == 'lmetric-q' else 'shortest_weight_score'
                assert next(int(c[key]) for c in eligible if int(c['engine']) == chosen) == min(int(c[key]) for c in eligible)
            elif self.policy == 'most-hit-q':
                assert next(int(c['hit_tokens']) for c in eligible if int(c['engine']) == chosen) == max(int(c['hit_tokens']) for c in eligible)
            elif self.policy == 'round-robin-q':
                assert chosen == decision_order[rid] % self.count
            for c in candidates:
                expected = (max(0, int(c['prefill'])) + max(0, len(row['input_tokens']) - int(c['hit_tokens']))) * (int(c['bs']) + 1)
                assert expected == int(c['lmetric_score'])
                assert 3 * int(c['waiting']) + int(c['bs']) == int(c['shortest_weight_score'])
            outs = backend_outputs[rid]
            assert outs and {idx for idx, _ in outs} == {chosen}
            outputs = [o for _, o in outs]
            generated = [t for o in outputs for t in o['new_token_ids']]
            assert len(generated) == row['request']['max_tokens']
            assert outputs[0]['state'] == 'PREFILL'
            assert sum(o['is_finished'] for o in outputs) == 1 and outputs[-1]['is_finished']
            hits = outputs[0]['hit_token_cnt']
            work = backend_work[rid]
            assert hits % 128 == 0 and 0 <= hits < len(row['input_tokens'])
            assert work == len(row['input_tokens']) - hits, (rid, work, hits)
            chunks = [c for c in row['chunks'] if c['chunk']['choices'][0]['delta'].get('role') is None
                      and c['chunk']['choices'][0]['delta'].get('content') is not None
                      and c['chunk']['choices'][0].get('finish_reason') is None]
            assert len(chunks) == len(generated), ('one token per gateway chunk', rid)
            text = ''.join(c['chunk']['choices'][0]['delta']['content'] for c in chunks)
            assert text == TOKENIZER.decode(generated, skip_special_tokens=False), ('output text', rid)
            times = [c['received_ns'] for c in chunks]
            row.update(engine=chosen, actual_hits=hits, predicted_hits=int(obs['DECISION'][0]['predicted_hits']) * 128,
                       prefill_work=work, generated_ids=generated, token_times_ns=times,
                       ttft_ms=(times[0] - row['sent_ns']) / 1e6,
                       tpot_ms=(times[-1] - times[0]) / 1e6 / (len(generated) - 1) if len(generated) > 1 else None,
                       latency_ms=(row['end_ns'] - row['sent_ns']) / 1e6,
                       arrival_lateness_ms=(row['sent_ns'] - row['planned_ns']) / 1e6 if row['planned_ns'] else None,
                       candidates=candidates, decision=obs['DECISION'][0])
            result.append(row)
        with (self.out / output_name).open('a') as f:
            for row in result:
                f.write(json.dumps(row) + '\n')
        return result


def replay(s, fixtures, factor, label, reset=True):
    if reset:
        s.reset()
    initial_steps = {i: s.events(i)[-1]['step_id'] for i in s.idxs}
    cpu_before = dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
    origin = fixtures[0]['timestamp_seconds']
    offsets = [(r['timestamp_seconds'] - origin) / factor for r in fixtures]
    start = time.monotonic_ns() + 300_000_000
    def send(i):
        planned = start + int(offsets[i] * 1e9)
        remaining = (planned - time.monotonic_ns()) / 1e9
        if remaining > 0:
            time.sleep(remaining)
        return s.request(fixtures[i], f'{label}_{i}', planned_ns=planned)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(fixtures)) as pool:
        rows = list(pool.map(send, range(len(fixtures))))
    failures = sum('error' in r for r in rows)
    if failures:
        (s.out / f'{label}_failed.json').write_text(json.dumps(dict(failed=failures, total=len(rows))))
        raise RuntimeError((label, failures, 'request failures; no larger load'))
    s.drain()
    cpu_after = dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
    s.verify(filename=f'{label}_verified.json')
    rows = s.reconcile(rows)
    elapsed = (max(r['end_ns'] for r in rows) - start) / 1e9
    latencies = {key: [r[key] for r in rows if r[key] is not None]
                 for key in ['ttft_ms', 'tpot_ms', 'latency_ms']}
    summary = dict(label=label, policy=s.policy, factor=factor,
                   requests=len(rows), failures=failures, failure_rate=failures / len(rows),
                   elapsed_seconds=elapsed,
                   offered_rps=(len(rows) - 1) / offsets[-1] if offsets[-1] else None,
                   request_throughput_rps=len(rows) / elapsed,
                   output_token_throughput_tps=sum(len(r['generated_ids']) for r in rows) / elapsed,
                   actual_hit_tokens=sum(r['actual_hits'] for r in rows),
                   actual_kv_hit_rate=sum(r['actual_hits'] for r in rows) / sum(len(r['input_tokens']) for r in rows),
                   prediction_hit_tokens=sum(r['predicted_hits'] for r in rows),
                   prefill_work=sum(r['prefill_work'] for r in rows),
                   max_arrival_lateness_ms=max(r['arrival_lateness_ms'] for r in rows),
                   distribution=dict(collections.Counter(r['engine'] for r in rows)),
                   cpu_stat_delta={k: int(cpu_after[k]) - int(v) for k, v in cpu_before.items()},
                   engine_queue_observations={str(i): {
                       'peak_running': max([x['running'] for x in tagged(s.out / f'engine_{i}.log', 'VALIDATION_STEP')
                                            if x['seq'] > initial_steps[i]] or [0]),
                       'peak_waiting': max([x['waiting'] for x in tagged(s.out / f'engine_{i}.log', 'VALIDATION_STEP')
                                            if x['seq'] > initial_steps[i]] or [0])}
                       for i in s.idxs},
                   planned_offsets_seconds=offsets,
                   metrics={key: dict(mean=sum(v) / len(v), p50=percentile(v, .5),
                                      p95=percentile(v, .95), p99=percentile(v, .99), n=len(v))
                            for key, v in latencies.items() if v})
    with (s.out / 'groups.jsonl').open('a') as f:
        f.write(json.dumps(summary) + '\n')
    print(json.dumps(summary), flush=True)
    return summary
