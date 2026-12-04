"""Plot only completed, audited real-trace matrix groups; never fill missing runs."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, '/tmp/lmetric_plot_packages')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lmetric_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = {'round-robin-q': 'Round Robin', 'join-shortest-weight-q': 'Load only',
         'most-hit-q': 'Cache affinity', 'lmetric-q': 'LMetric (base)'}
COLORS = ['#64748b', '#e29538', '#8b5cf6', '#087e8b']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--output-dir', type=Path, help='new directory; preserves prior reports')
    args = parser.parse_args()
    out = args.out.resolve()
    destination = args.output_dir.resolve() if args.output_dir else out
    destination.mkdir(parents=True, exist_ok=True)
    gate = json.loads((out / 'matrix_gate.json').read_text())
    assert gate['passed'] and gate['repeats'] == 3
    config = json.loads((out / 'experiment_config.json').read_text())
    groups = []
    latency = {}
    for session in gate['sessions']:
        policy = session['policy']
        repeat = session['repeat']
        expected = {g['label']: g for g in session['summaries']}
        for g in session['summaries']:
            load = g['label'].split('_r')[0]
            groups.append(dict(g, load=load, repeat=repeat, session=session['session']))
        for line in (out / session['session'] / 'reconciled.jsonl').open():
            row = json.loads(line)
            for label in expected:
                if row['label'].startswith(label + '_'):
                    load = label.split('_r')[0]
                    for metric in ['ttft_ms', 'tpot_ms', 'latency_ms']:
                        if row[metric] is not None:
                            latency.setdefault((policy, load, metric), []).append(row[metric])
    assert len(groups) == 36
    assert sum(g['requests'] for g in groups) == gate['measured_requests']
    assert len({(g['policy'], g['load'], g['repeat']) for g in groups}) == 36
    columns = ['policy', 'load', 'repeat', 'requests', 'failure_rate', 'offered_rps',
               'request_throughput_rps', 'output_token_throughput_tps', 'actual_kv_hit_rate',
               'actual_hit_tokens', 'prediction_hit_tokens', 'prefill_work', 'max_arrival_lateness_ms']
    for metric in ['ttft_ms', 'tpot_ms', 'latency_ms']:
        columns += [metric + '_' + q for q in ['mean', 'p50', 'p95', 'p99', 'n']]
    with (destination / 'runs.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for group in groups:
            flat = {key: group.get(key) for key in columns}
            for metric, values in group['metrics'].items():
                for key, value in values.items():
                    flat[metric + '_' + key] = value
            writer.writerow(flat)
    aggregates = []
    def summarize(values):
        return dict(mean=statistics.mean(values), sample_std=statistics.stdev(values), values=values)
    for load in config['loads']:
        for policy in config['policies']:
            runs = [g for g in groups if g['load'] == load and g['policy'] == policy]
            assert len(runs) == 3
            record = dict(load=load, policy=policy, repeats=3, requests=sum(g['requests'] for g in runs))
            for key in ['request_throughput_rps', 'output_token_throughput_tps',
                        'actual_kv_hit_rate', 'failure_rate', 'max_arrival_lateness_ms']:
                record[key] = summarize([g[key] for g in runs])
            record['metrics'] = {m: {q: summarize([g['metrics'][m][q] for g in runs])
                                     for q in ['mean', 'p50', 'p95', 'p99']}
                                 for m in ['ttft_ms', 'tpot_ms', 'latency_ms']}
            aggregates.append(record)
    (destination / 'comparison.json').write_text(json.dumps(dict(
        model=config['model'], model_identity=config['model_identity'],
        scope='first 64 consecutive anonymous Trace B requests, 3 independent sessions per policy',
        percentile_method='linear interpolation at (N-1)*q; per-run percentiles averaged over 3 runs',
        cdf_method='request-pooled empirical CDF, 192 requests per policy/load; TPOT excludes N=1',
        aggregates=aggregates), indent=2))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), constrained_layout=True)
    metrics = [('ttft_ms', 'TTFT (ms; log scale)'), ('tpot_ms', 'TPOT (ms)'), ('latency_ms', 'End-to-end (s)')]
    for i, load in enumerate(config['loads']):
        for j, (metric, label) in enumerate(metrics):
            ax = axes[i, j]
            for policy, color in zip(config['policies'], COLORS):
                values = sorted(latency[(policy, load, metric)])
                if metric == 'latency_ms':
                    values = [value / 1000 for value in values]
                ax.step(values, [(n + 1) / len(values) for n in range(len(values))],
                        where='post', label=NAMES[policy], color=color)
            ax.set(xlabel=label, ylabel='Empirical CDF', title=load.capitalize(), ylim=(0, 1.01))
            if metric == 'ttft_ms':
                ax.set_xscale('log')
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Local Qwen2.5-7B · 4 × Ascend 910B2 · real anonymous Trace B window')
    fig.supxlabel('3 runs × 64 requests; TTFT/E2E n=192; TPOT n=180 (one-token outputs excluded)', fontsize=9)
    fig.savefig(destination / 'latency_cdf.png', dpi=180)
    fig.savefig(destination / 'latency_cdf.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for ax, key, title, multiplier in zip(axes,
            ['output_token_throughput_tps', 'actual_kv_hit_rate', 'failure_rate'],
            ['Output token/s', 'Actual cached prompt tokens (%)', 'Request failures (%)'],
            [1, 100, 100]):
        for i, (policy, color) in enumerate(zip(config['policies'], COLORS)):
            records = [next(a for a in aggregates if a['load'] == load and a['policy'] == policy)
                       for load in config['loads']]
            ax.errorbar([x + (i - 1.5) * .12 for x in range(3)],
                        [a[key]['mean'] * multiplier for a in records],
                        yerr=[a[key]['sample_std'] * multiplier for a in records],
                        marker='o', capsize=3, label=NAMES[policy], color=color)
        ax.set_xticks(range(3), [s.capitalize() for s in config['loads']])
        ax.set(ylabel=title)
        if key == 'failure_rate':
            ax.set_ylim(0, 1)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Mean ± sample standard deviation across 3 runs')
    fig.savefig(destination / 'throughput_cache_failures.png', dpi=180)
    fig.savefig(destination / 'throughput_cache_failures.pdf')
    plt.close(fig)
    lines = ['|Load|Policy|TTFT mean ms|TPOT mean ms|E2E P50/P95/P99 ms|Output token/s|Actual hit %|Failure %|',
             '|---|---|---:|---:|---|---:|---:|---:|']
    for a in aggregates:
        m = a['metrics']
        e2e = '/'.join(f'{m["latency_ms"][q]["mean"]:.1f}' for q in ['p50', 'p95', 'p99'])
        lines.append(f'|{a["load"]}|{NAMES[a["policy"]]}|{m["ttft_ms"]["mean"]["mean"]:.1f}|'
                     f'{m["tpot_ms"]["mean"]["mean"]:.1f}|{e2e}|'
                     f'{a["output_token_throughput_tps"]["mean"]:.1f}|'
                     f'{a["actual_kv_hit_rate"]["mean"]*100:.2f}|{a["failure_rate"]["mean"]*100:.2f}|')
    (destination / 'comparison_table.md').write_text('\n'.join(lines) + '\n')
    print('Audited real-trace report generated:', destination)


if __name__ == '__main__':
    main()
