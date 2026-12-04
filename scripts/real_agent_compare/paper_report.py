"""Export audited existing cells using the paper's TTFT/TPOT comparison metrics."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import zipfile
from collections import defaultdict

POLICIES = ['join-shortest-weight-q', 'lmetric-q', 'preble-q', 'dynamo-q']
NAMES = dict(zip(POLICIES, ['Load only', 'LMetric (base)', 'Preble (local port)', 'Dynamo (local port)']))
ZH = dict(zip(POLICIES, ['仅负载／最短队列', 'LMetric', 'Preble 本地移植', 'Dynamo 本地移植']))
COLORS = dict(zip(POLICIES, ['#475569', '#087e8b', '#ed8b36', '#3caa83']))
METRICS = ['ttft_ms', 'tpot_ms', 'latency_ms']
STATS = ['mean', 'p50', 'p95', 'p99']
PAPER = 'https://arxiv.org/html/2603.15202v3'


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main(root, dataset, destination, plot_packages):
    destination.mkdir(parents=True, exist_ok=True)
    title='Weka' if dataset=='weka' else 'Trace B'
    onset = json.loads((root / f'{dataset}_onset.json').read_text())
    fixture_path = root / f'{dataset}.jsonl'
    validation = json.loads((root / f'{dataset}_validation.json').read_text())
    assert validation['passed'] and sha(fixture_path) == validation['fixture_sha256']
    fixtures = {r['source_index']: r for r in map(json.loads, fixture_path.open())}
    groups = [g for g in map(json.loads, (root / 'groups.jsonl').open()) if g['dataset'] == dataset]
    assert len(groups) == 8
    assert (root/f'{dataset}_complete.json').exists()
    rates = onset['comparison_rps']
    assert {(g['policy'], g['nominal_rps']) for g in groups} == {(p, r) for p in POLICIES for r in rates}
    by_cell = {}
    all_requests, cdf_rows, table, receipts = [], [], [], []
    for g in sorted(groups, key=lambda g: (g['nominal_rps'], POLICIES.index(g['policy']))):
        assert g['formal'] and g['failures'] == 0 and g['ledger_verified'] and g['dependencies_verified']
        assert g['policy_audit']['score_decisions_verified']
        session = Path(g['artifact_directory'])
        path = session / (g['label'] + '_reconciled.jsonl')
        if not path.exists():
            path = Path(str(path) + '.gz')
        opener = gzip.open if path.suffix == '.gz' else open
        values = {m: [] for m in METRICS}
        seen = set()
        hit_tokens = prefill = inputs = outputs = 0
        with opener(path, 'rt') as f:
            for line in f:
                r = json.loads(line)
                assert 'error' not in r and r['status'] == 200
                index = r['source_index']
                assert index not in seen
                seen.add(index)
                fixture = fixtures[index]
                assert r['input_tokens'] == fixture['input_tokens']
                count = len(r['generated_ids'])
                assert count == fixture['output_length'] == r['request']['max_tokens']
                # Recompute from the original received SSE events, excluding role and finish events.
                chunks = [c for c in r['chunks'] if c['chunk']['choices'][0]['delta'].get('role') is None
                          and c['chunk']['choices'][0]['delta'].get('content') is not None
                          and c['chunk']['choices'][0].get('finish_reason') is None]
                times = [c['received_ns'] for c in chunks]
                assert len(times) == count and all(a <= b for a, b in zip(times, times[1:]))
                assert r['sent_ns'] <= times[0] <= times[-1] <= r['end_ns']
                calculated = dict(ttft_ms=(times[0] - r['sent_ns']) / 1e6,
                                  tpot_ms=(times[-1] - times[0]) / 1e6 / (count - 1) if count > 1 else None,
                                  latency_ms=(r['end_ns'] - r['sent_ns']) / 1e6)
                for m, value in calculated.items():
                    assert value == r[m]
                    if value is not None:
                        values[m].append(value)
                all_requests.append(dict(dataset=dataset, policy=g['policy'], nominal_rps=g['nominal_rps'],
                    source_index=index, request_id=r['request_id'], engine=r['engine'],
                    input_tokens=len(r['input_tokens']), output_tokens=count,
                    actual_hit_tokens=r['actual_hits'], prefill_tokens=r['prefill_work'],
                    agent_id=r.get('agent_id'),parents=json.dumps(r.get('parents',[])),
                    dependency_ready_ns=r.get('ready_ns'),planned_ns=r.get('planned_ns'),
                    sent_ns=r['sent_ns'], first_token_ns=times[0], last_token_ns=times[-1], end_ns=r['end_ns'],
                    **calculated))
                hit_tokens += r['actual_hits']
                prefill += r['prefill_work']
                inputs += len(r['input_tokens'])
                outputs += count
        assert seen == set(fixtures) and len(seen) == g['requests']
        assert hit_tokens == g['actual_hit_tokens'] and prefill == g['prefill_work']
        assert inputs == g['input_tokens'] and outputs == g['output_tokens']
        assert hit_tokens / inputs == g['hit_rate']
        flat = dict(dataset=dataset, policy=g['policy'], nominal_rps=g['nominal_rps'],
                    relative_queue_onset=g['nominal_rps'] / onset['onset_rps'], requests=g['requests'])
        for m, vs in values.items():
            calculated = dict(mean=sum(vs) / len(vs), p50=percentile(vs, .5),
                              p95=percentile(vs, .95), p99=percentile(vs, .99))
            for stat, value in calculated.items():
                assert math.isclose(value, g['metrics'][m][stat], rel_tol=1e-12, abs_tol=1e-8)
                flat[m + '_' + stat] = value
            flat[m + '_n'] = len(vs)
            sorted_values = sorted(vs)
            cdf_rows.extend(dict(dataset=dataset, policy=g['policy'], nominal_rps=g['nominal_rps'],
                metric=m, value_ms=value, cdf=(i + 1) / len(vs), n=len(vs)) for i, value in enumerate(sorted_values))
        flat.update(actual_hit_rate=g['hit_rate'], prefill_tokens=prefill,
                    output_tokens_per_second=g['output_tps'], completed_requests_per_second=g['request_throughput_rps'],
                    native_queue_peak=g['queues']['peak_aggregate_waiting'],
                    native_queue_longest_seconds=g['queues']['longest_snapshot_held_positive_seconds'], failures=0,actual_dispatch_span_seconds=g['actual_dispatch_span_seconds'],
                    actual_send_rps=(g['requests']-1)/g['actual_dispatch_span_seconds'])
        table.append(flat)
        cell_requests = [r for r in all_requests if r['policy'] == g['policy'] and r['nominal_rps'] == g['nominal_rps']]
        origin = json.loads((session / (g['label'] + '_plan.json')).read_text())['origin_ns']
        by_cell[(g['policy'], g['nominal_rps'])] = dict(group=g, values=values, flat=flat,
            requests=cell_requests, origin=origin, end=max(r['end_ns'] for r in cell_requests))
        receipts.append(dict(path=str(path), sha256=sha(path), requests=len(seen),
                             metric_counts={m: len(vs) for m, vs in values.items()}))
    write_csv(destination / 'comparison.csv', table)
    write_csv(destination / 'per_request.csv', all_requests)
    write_csv(destination / 'cdf.csv', cdf_rows)
    differences = []
    for rate in rates:
        a = by_cell[('lmetric-q', rate)]['flat']
        for policy in POLICIES:
            if policy == 'lmetric-q':
                continue
            b = by_cell[(policy, rate)]['flat']
            for m in METRICS:
                for stat in STATS:
                    key = m + '_' + stat
                    differences.append(dict(nominal_rps=rate, comparator=policy, metric=m, statistic=stat,
                        lmetric_value_ms=a[key], comparator_value_ms=b[key],
                        lmetric_change_percent=100 * (a[key] / b[key] - 1)))
    write_csv(destination / 'lmetric_relative.csv', differences)
    (destination / 'audit.json').write_text(json.dumps(dict(passed=True, formal_groups=8,
        requests=len(all_requests), fixture_sha256=sha(fixture_path), source_files=receipts,
        independently_recomputed='TTFT/TPOT/E2E from received SSE token timestamps; all summary statistics; input/output lengths and cache totals',
        single_token_TPOT='undefined; excluded from TPOT CDF and summaries, retained in other metrics'), indent=2))
    (destination / 'metrics.json').write_text(json.dumps(table, ensure_ascii=False, indent=2))

    if plot_packages:
        sys.path.insert(0, str(plot_packages))
    os.environ.setdefault('MPLCONFIGDIR', str(destination / 'mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    def save(fig, stem):
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(destination / (stem + '.' + ext), dpi=170, bbox_inches='tight')
        plt.close(fig)

    for logarithmic in [False, True]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        for ri, rate in enumerate(rates):
            for mi, m in enumerate(['ttft_ms', 'tpot_ms']):
                ax = axes[ri, mi]
                for policy in POLICIES:
                    vs = sorted(by_cell[(policy, rate)]['values'][m])
                    scale = 1000 if m == 'ttft_ms' else 1
                    xs = [v / scale for v in vs]
                    ys = [(i + 1) / len(vs) for i in range(len(vs))]
                    ax.step([xs[0]] + xs, [0] + ys, where='post', color=COLORS[policy],
                            label=f'{NAMES[policy]} (n={len(vs)})')
                ax.set(title=f'{rate:g} requests/s | {"TTFT" if mi == 0 else "TPOT"}',
                       xlabel='TTFT (seconds)' if mi == 0 else 'TPOT (ms/token)',
                       ylabel='Empirical CDF', ylim=(0, 1.01))
                if logarithmic and mi == 0:
                    ax.set_xscale('log')
                else:
                    ax.set_xlim(left=0)
                ax.grid(alpha=.2)
                ax.legend(fontsize=8, loc='lower right')
        fig.suptitle(f'{title} | Qwen2.5-7B | 4 x Ascend 910B2\nSingle run per cell; all observations retained')
        save(fig, 'ttft_tpot_cdf_log' if logarithmic else 'ttft_tpot_cdf')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for mi, m in enumerate(['ttft_ms', 'tpot_ms']):
        for si, stat in enumerate(['mean', 'p99']):
            ax = axes[mi, si]
            scale = 1000 if m == 'ttft_ms' else 1
            for policy in POLICIES:
                ys = [by_cell[(policy, rate)]['flat'][m + '_' + stat] / scale for rate in rates]
                ax.plot(rates, ys, marker='o', color=COLORS[policy], label=NAMES[policy])
            ax.set(title=f'{"TTFT" if mi == 0 else "TPOT"} {stat.upper()}',
                   xlabel='Offered requests/s', ylabel='Seconds' if mi == 0 else 'ms/token', xticks=rates)
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'Paper-style mean / P99 comparison | {title}\nTwo measured rates only; connecting lines are visual guides')
    save(fig, 'mean_p99_by_rate')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ri, rate in enumerate(rates):
        ax = axes[ri]
        bars = ax.bar(range(4), [by_cell[(p, rate)]['flat']['actual_hit_rate'] * 100 for p in POLICIES],
                      color=[COLORS[p] for p in POLICIES])
        ax.set(xticks=range(4), xticklabels=['Load only', 'LMetric', 'Preble local', 'Dynamo local'],
               ylabel='Cached prompt tokens / all prompt tokens (%)', ylim=(0, 100), title=f'{rate:g} requests/s')
        ax.bar_label(bars, fmt='%.2f%%', padding=3)
    fig.suptitle('Actual KV prefix-cache hit ratio | token-weighted whole-run aggregation')
    save(fig, 'cache_hit_ratio')

    cache_windows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ri, rate in enumerate(rates):
        for policy in POLICIES:
            cell = by_cell[(policy, rate)]
            windows = {}
            for r in cell['requests']:
                bucket = (r['sent_ns'] - cell['origin']) // 10_000_000_000
                assert bucket >= 0
                pair = windows.setdefault(bucket, [0, 0])
                pair[0] += r['actual_hit_tokens']
                pair[1] += r['input_tokens']
            xs, ys = [], []
            for bucket, (hits, tokens) in sorted(windows.items()):
                xs.append((bucket + .5) * 10)
                ys.append(hits / tokens * 100)
                cache_windows.append(dict(policy=policy, nominal_rps=rate, window_start_seconds=bucket * 10,
                    window_end_seconds=(bucket + 1) * 10, actual_hit_tokens=hits, input_tokens=tokens, hit_rate=hits / tokens))
            axes[ri].plot(xs, ys, marker='.', label=NAMES[policy], color=COLORS[policy])
        axes[ri].set(title=f'{rate:g} requests/s', xlabel='Seconds since planned first arrival',
                     ylabel='Actual prefix-cache hit ratio (%)', ylim=(0, 100))
        axes[ri].grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('KV prefix-cache hit ratio over time | 10-second request-arrival buckets\nToken-weighted in each nonempty bucket; final bucket may be partial')
    save(fig, 'cache_hit_ratio_over_time')
    write_csv(destination / 'cache_windows_10s.csv', cache_windows)

    # Native per-step running batch size was captured during inference; no new inference or proxy timing.
    native_rows = []
    native_colors = ['#2563eb', '#ea580c', '#16a34a', '#9333ea']
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), constrained_layout=True)
    for pi, policy in enumerate(POLICIES):
        cells = [by_cell[(policy, rate)] for rate in rates]
        series = {(rate, engine): [] for rate in rates for engine in range(4)}
        for rate,cell in zip(rates,cells):
            session=Path(cell['group']['artifact_directory'])
            compact=session/(cell['group']['label']+'_native_queue.jsonl')
            def records():
                if compact.exists() or Path(str(compact)+'.gz').exists():
                    opener=open if compact.exists() else gzip.open
                    source=compact if compact.exists() else Path(str(compact)+'.gz')
                    with opener(source,'rt') as f:yield from map(json.loads,f)
                else:
                    for engine in range(4):
                        path=session/f'engine_{engine}.log'
                        if not path.exists():path=Path(str(path)+'.gz')
                        opener=gzip.open if path.suffix=='.gz' else open
                        with opener(path,'rb') as f:
                            for line in f:
                                if b'AGENT_QUEUE ' in line:
                                    row=json.JSONDecoder().raw_decode(line.split(b'AGENT_QUEUE ',1)[1].decode())[0]
                                    yield dict(engine=engine,**row)
            for record in records():
                ns=record['monotonic_ns'];engine=record['engine']
                if cell['origin']<=ns<=cell['end']:
                    elapsed=(ns-cell['origin'])/1e9
                    series[(rate,engine)].append((elapsed,record['running']))
                    native_rows.append(dict(policy=policy,nominal_rps=rate,engine=engine,monotonic_ns=ns,
                        relative_seconds=elapsed,native_step=record['seq'],running=record['running'],waiting=record['waiting']))
        for ri, rate in enumerate(rates):
            ax = axes[pi, ri]
            for engine in range(4):
                pairs = series[(rate, engine)]
                assert pairs and all(0 <= value <= (4 if dataset=='weka' else 8) for _, value in pairs)
                ax.step([x for x, _ in pairs], [y for _, y in pairs], where='post', linewidth=.8,
                        color=native_colors[engine], label=f'Engine {engine}', alpha=.8)
            ax.set(title=f'{NAMES[policy]} | {rate:g} requests/s', ylabel='Native running requests',
                   xlabel='Seconds since planned first arrival', ylim=(-.2, 4.5 if dataset=='weka' else 8.5))
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, ncol=4)
    fig.suptitle('Per-instance native running batch size | full replay including drain\nCompleted-step snapshots; lines hold the last observed value between samples')
    save(fig, 'running_batch_size')
    write_csv(destination / 'native_queue_samples.csv', native_rows)
    grouped_native = defaultdict(list)
    for r in native_rows:
        grouped_native[(r['policy'], r['nominal_rps'], r['engine'])].append(r)
    for (policy, rate, engine), rows in grouped_native.items():
        expected = by_cell[(policy, rate)]['group']['queues']['per_engine'][str(engine)]
        assert len(rows) == expected['samples']
        assert max(r['running'] for r in rows) == expected['peak_running']
        assert max(r['waiting'] for r in rows) == expected['peak_waiting']
        assert sum(r['waiting'] > 0 for r in rows) == expected['positive_samples']
        assert all(a['native_step'] < b['native_step'] for a, b in zip(rows, rows[1:]))
    assert len(grouped_native) == 32
    audit_path = destination / 'audit.json'
    audit = json.loads(audit_path.read_text())
    audit.update(native_queue_samples=len(native_rows), native_sample_counts_and_peaks_match_saved_audit=True)
    audit_path.write_text(json.dumps(audit, indent=2))

    lines = [f'# {title}：按 LMetric 论文指标整理的四策略结果', '',
        f'已完成 8/8 个 {title} 组合，合计 {len(all_requests)} 条正式请求，失败 0。每个组合仅一次，未估计重复试验置信区间。', '',
        f'论文固定为 [arXiv:2603.15202v3]({PAPER})。图 22 比较 TTFT/TPOT 的 CDF；图 23 比较不同请求速率下的性能；图 26 明确报告 TTFT/TPOT 的均值与 P99。图 24 另比较缓存命中率，图 25 比较每 10 秒的实例实际预填充时间。', '',
        '| 论文比较项 | 本报告覆盖 |', '|---|---|',
        '| 图22：TTFT、TPOT CDF | 完整逐请求经验 CDF；线性版和 TTFT 对数版均保留全部样本 |',
        '| 图23/26：不同速率下 TTFT/TPOT 均值、P99 | 两个已测速率；同时导出 P50/P95；未声称完整负载扫描 |',
        '| 图24：KV 缓存命中率 | 实际命中输入 token / 总输入 token；整轮聚合与10秒到达分桶时间序列，分桶定义在本报告单独明确 |',
        '| 图25：每10秒实例实际预填充时间 | 未采集可分离的纯预填充执行时间，不能用预填充 token 数冒充；排队峰值与预填充 token 数仅作补充 |',
        '| 图28：实例运行 batch size 随时间 | 四策略各四副本的原生 scheduler.running 逐步快照，覆盖本次完整回放；没有原论文的 PolyServe 或10分钟窗口 |',
        '| 图29：真实生产灰度对比 | 本地回放未覆盖 |', '',
        f'共同速率为 {rates[0]:g} 和 {rates[1]:g} 请求/秒，相对仅负载策略观察到的排队起点为 100% 和 150%。这不是论文默认的离线容量 50%，也不是 NPU 利用率。', '',
        '## 核心性能表', '', '下表延迟单位均为毫秒；均值和分位数先按请求计算后等权统计。TPOT 是每请求首 token 后的平均 token 间隔，再对请求取均值/P99，不是所有单 token 间隔的 P99。', '',
        '| 请求/秒 | 策略 | TTFT 均值 | TTFT P99 | TPOT 均值 | TPOT P99 | TTFT样本数 | TPOT样本数 |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in table:
        lines.append(f'| {row["nominal_rps"]:g} | {ZH[row["policy"]]} | {row["ttft_ms_mean"]:.2f} | {row["ttft_ms_p99"]:.2f} | {row["tpot_ms_mean"]:.2f} | {row["tpot_ms_p99"]:.2f} | {row["ttft_ms_n"]} | {row["tpot_ms_n"]} |')
    lines += ['', '![TTFT和TPOT的CDF](ttft_tpot_cdf.png)', '', '[CDF PDF](ttft_tpot_cdf.pdf) · [TTFT对数版](ttft_tpot_cdf_log.png)', '',
              '![不同速率下均值和P99](mean_p99_by_rate.png)', '', '![实际缓存命中率](cache_hit_ratio.png)', '',
              '![缓存命中率随时间](cache_hit_ratio_over_time.png)', '',
              '![各副本运行batch size](running_batch_size.png)', '',
              '## LMetric 相对仅负载策略', '', '变化率为 (LMetric / 仅负载 − 1) × 100%；负数表示 LMetric 延迟更低。', '',
              '| 请求/秒 | TTFT均值变化 | TTFT P99变化 | TPOT均值变化 | TPOT P99变化 |',
              '|---:|---:|---:|---:|---:|']
    for rate in rates:
        ds = {(d['metric'], d['statistic']): d['lmetric_change_percent'] for d in differences if d['nominal_rps'] == rate and d['comparator'] == POLICIES[0]}
        lines.append(f'| {rate:g} | ' + ' | '.join(f'{ds[(m,s)]:+.2f}%' for m,s in [('ttft_ms','mean'),('ttft_ms','p99'),('tpot_ms','mean'),('tpot_ms','p99')]) + ' |')
    lines += ['', '以上正负变化均保留。不同延迟指标可能互有优劣；单次实验不能据此宣称稳定排名。', '',
              '## 补充指标', '',
              '| 请求/秒 | 策略 | E2E均值/P95/P99（秒） | 命中率 | 预填充tokens | 输出token/s | 原生等待峰值 | 最长正等待（秒） |',
              '|---:|---|---|---:|---:|---:|---:|---:|']
    for row in table:
        e2e = '/'.join(f'{row["latency_ms_"+s]/1000:.3f}' for s in ['mean','p95','p99'])
        lines.append(f'| {row["nominal_rps"]:g} | {ZH[row["policy"]]} | {e2e} | {row["actual_hit_rate"]:.2%} | {row["prefill_tokens"]} | {row["output_tokens_per_second"]:.2f} | {row["native_queue_peak"]} | {row["native_queue_longest_seconds"]:.3f} |')
    lines += ['', '## 口径与适用范围', '',
        '- TTFT 从实际客户端发送到首个真实生成 token；排除角色与结束事件。TPOT=(末 token 接收时间−首 token 接收时间)/(实际输出 token 数−1)。单 token 请求的 TPOT 未定义，不填 0。E2E 从实际发送到完整流结束。',
        '- CDF 使用每请求等权经验分布；分位数在 (N−1)q 位置线性插值。图和表使用同一批请求，不合并不同负载。吞吐包括排空时间。',
        f'- 本地 Qwen2.5-7B、4张 Ascend 910B2；{title} 匿名重建回放。Weka保留一个完整119节点DAG的8个独立实例、全部输入输出和fork/join；Trace B使用开头512请求。论文使用不同模型和GPU环境，本轮仅对齐指标口径。',
        '- 本报告保持用户指定四策略。论文还比较 Bailian、llm-d、PolyServe，本轮未测，不能补造数据。Preble 使用默认 A800 代价模型，未按 NPU 校准；Dynamo 为权重1的本地分数移植，未按负载扫描调参；LMetric 未接入两阶段热点保护。',
        '- 额外核验已保存 SSE 原始时间戳、输入/输出长度、命中/预填充总量及所有汇总统计，并检查正式组评分、依赖和账本验证通过。见 audit.json。', '',
        '文件：comparison.csv（完整指标）、per_request.csv（逐请求）、cdf.csv（完整CDF）、lmetric_relative.csv（相对各基线变化）、cache_windows_10s.csv（缓存时间分桶）、native_queue_samples.csv（逐步原生运行/等待数）、metrics.json、audit.json；所有图均附 PNG/PDF/SVG。']
    if dataset=='weka':
        workflow_rows=[]
        for g in groups:
            values=json.loads((Path(g['artifact_directory'])/(g['label']+'_workflows.json')).read_text())
            assert len(values)==8 and all(w['requests']==119 and w['dependencies_verified'] for w in values)
            for w in values:
                workflow_rows.append(dict(policy=g['policy'],nominal_rps=g['nominal_rps'],**w))
        write_csv(destination/'workflows.csv',workflow_rows)
        fig,axes=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
        for ri,rate in enumerate(rates):
            for pi,policy in enumerate(POLICIES):
                ws=[w for w in workflow_rows if w['policy']==policy and w['nominal_rps']==rate]
                axes[ri].scatter([pi]*8,[w['completion_ms']/1000 for w in ws],color=COLORS[policy],alpha=.65)
            axes[ri].set(xticks=range(4),xticklabels=['Load only','LMetric','Preble local','Dynamo local'],
                ylabel='Workflow completion (seconds)',title=f'{rate:g} nominal requests/s | n=8 per policy')
        save(fig,'workflow_completion')
        lines+=['','## 多Agent工作流','',
            '每组只有8个同源工作流实例；逐实例完成时间、根迟到、发送跨度、实际发送速率与依赖延迟均保存在 workflows.csv。不得把8个实例称为8个不同源会话。',
            '名义LLM速率=计划工作流启动速率×119；实际发送速率=(请求数−1)/(末次发送−首次发送)，完成吞吐还包含排空时间。依赖完成才释放节点，因此两种速率不能混用。',
            '![工作流完成时间](workflow_completion.png)','',
            '首次失败校准未用于阈值或正式性能统计。旧压缩编码转换后保留原始日志逐字节SHA256及旧编码哈希；见 weka_calibration_0/repack_manifest.json。',
            '后端HTTP补全响应统一关闭连接且无POST自动重试；原失败发生在后端登记前，历史TCP关闭的精确触发条件未采集，不能将连接复用竞态写成已证明事实。',
            '原生排队R只是有限轨迹观察区间的正端点；持续拥塞另以正等待≥10秒报告，未测得最大稳定容量。',
            '纯预填充执行时间未能精确分离，明确缺失；保存真实预填充token数，不用其替代执行时间。']
    (destination / 'report_zh.md').write_text('\n'.join(lines) + '\n')
    (destination / 'report_generator.py').write_bytes(Path(__file__).read_bytes())
    (destination / 'provenance.json').write_text(json.dumps(dict(paper_url=PAPER,
        paper_local_sha256=sha(Path(__file__).resolve().parents[2] / 'data/paper/2603.15202v3.pdf'),
        python=sys.version, matplotlib=matplotlib.__version__, generator_sha256=sha(Path(__file__)),
        command=f'.venv/bin/python scripts/real_agent_compare/paper_report.py {root} --plot-packages {plot_packages}',
        notes='Plotting dependencies installed only into a temporary directory; inference environment unchanged'), indent=2))
    artifacts = sorted(p for p in destination.iterdir() if p.is_file() and p.suffix in ['.csv','.json','.md','.png','.pdf','.svg','.py'] and p.name != 'manifest.json')
    manifest = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in artifacts}
    manifest_path = destination / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    with zipfile.ZipFile(destination / f'{dataset}_paper_comparison.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in artifacts + [manifest_path]:
            archive.write(path, arcname=path.name)
    print(json.dumps(dict(passed=True, groups=len(groups), requests=len(all_requests), destination=str(destination),
                         core_rows=[{k:r[k] for k in ['policy','nominal_rps','ttft_ms_mean','ttft_ms_p99','tpot_ms_mean','tpot_ms_p99','tpot_ms_n']} for r in table]),ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--dataset', default='trace_b', choices=['trace_b', 'weka'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plot-packages', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    main(root, args.dataset, args.output or root / (args.dataset + '_paper_comparison'), args.plot_packages)
