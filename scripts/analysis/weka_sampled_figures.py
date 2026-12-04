"""Client-derived figures for the sealed Weka sampled-audit experiment."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

POLICIES = ['join-shortest-weight-q', 'lmetric-q', 'preble-q', 'dynamo-q']
NAMES = ['Load only', 'LMetric', 'Preble (local)', 'Dynamo (repaired local)']
COLORS = ['#475569', '#087e8b', '#ed8b36', '#3caa83']
FOOTNOTE = 'Weka: 1 source trace x 8 instances; 952 requests/cell; 1 run/cell; sampled audit'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def percentile(values, q):
    values = sorted(values)
    position = (len(values)-1)*q
    low, high = math.floor(position), math.ceil(position)
    return values[low]+(values[high]-values[low])*(position-low)


def csv_write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(root, out, packages):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    completion = json.loads((root/'completion.json').read_text())
    assert completion['sampled_audit_passed'] and completion['captured_formal_groups'] == 8
    namespaces = {r['source_index']: r['namespace'] for r in
                  json.loads((root/'fixture_metadata.json').read_text())}
    cells, all_rows, comparisons, receipts = {}, [], [], []
    for directory in sorted(root.glob('weka_policy_*')):
        summary = json.loads((directory/'sampled_summary.json').read_text())
        capture = json.loads((directory/'replay_capture.json').read_text())
        assert summary['passed'] and capture['failures'] == 0
        policy, rate, label = summary['policy'], summary['nominal_rps'], summary['label']
        rows, ids, sources = [], set(), set()
        client_path = directory/'requests.jsonl'
        digest = hashlib.sha256()
        with client_path.open('rb') as stream:
            for raw in stream:
                digest.update(raw)
                record = json.loads(raw)
                if not record['label'].startswith(label+'_'):
                    assert record['label'].startswith('warmup_')
                    continue
                assert record['status'] == 200 and not record.get('error')
                rid, source = record['request_id'], record['source_index']
                assert rid not in ids and source not in sources
                ids.add(rid)
                sources.add(source)
                times = []
                for chunk in record['chunks']:
                    choice = chunk['chunk']['choices'][0]
                    delta = choice['delta']
                    if delta.get('role') is None and delta.get('content') is not None and choice.get('finish_reason') is None:
                        times.append(chunk['received_ns'])
                assert len(times) == record['request']['max_tokens']
                sent, end = record['sent_ns'], record['end_ns']
                assert sent <= times[0] <= times[-1] <= end
                assert all(a <= b for a, b in zip(times, times[1:]))
                rows.append(dict(policy=policy, nominal_rps=rate, source_index=source,
                    request_id=rid, namespace=namespaces[source], sent_ns=sent, end_ns=end,
                    output_tokens=len(times), ttft_ms=(times[0]-sent)/1e6,
                    tpot_ms=(times[-1]-times[0])/1e6/(len(times)-1) if len(times)>1 else None,
                    latency_ms=(end-sent)/1e6))
        assert len(rows) == 952 and sources == set(namespaces)
        for metric in ['ttft_ms', 'tpot_ms', 'latency_ms']:
            values = [r[metric] for r in rows if r[metric] is not None]
            expected = summary['metrics'][metric]
            assert len(values) == expected['count']
            for key, actual in [('mean', sum(values)/len(values)), ('p99', percentile(values, .99)), ('p95', percentile(values, .95))]:
                assert math.isclose(actual, expected[key], rel_tol=1e-9, abs_tol=1e-7), (policy, rate, metric, key)
        workflows = []
        for namespace in sorted(set(namespaces.values())):
            subset = [r for r in rows if r['namespace'] == namespace]
            workflows.append((max(r['end_ns'] for r in subset)-min(r['sent_ns'] for r in subset))/1e6)
        assert len(workflows) == 8
        assert math.isclose(sum(workflows)/8, summary['metrics']['workflow_ms']['mean'], rel_tol=1e-9)
        assert sum(r['output_tokens'] for r in rows) == summary['output_tokens']
        duration = (max(r['end_ns'] for r in rows)-min(r['sent_ns'] for r in rows))/1e9
        assert math.isclose(summary['output_tps'], summary['output_tokens']/duration, rel_tol=1e-9)
        cells[policy, rate] = dict(summary=summary, rows=rows, workflows=workflows)
        all_rows.extend(rows)
        comparisons.append(dict(policy=policy, nominal_rps=rate, output_tps=summary['output_tps'],
            ttft_mean_ms=summary['metrics']['ttft_ms']['mean'], ttft_p99_ms=summary['metrics']['ttft_ms']['p99'],
            tpot_mean_ms=summary['metrics']['tpot_ms']['mean'], tpot_p99_ms=summary['metrics']['tpot_ms']['p99'],
            workflow_mean_minutes=summary['metrics']['workflow_ms']['mean']/60000))
        receipts.append(dict(directory=str(directory), requests=952, client_file_sha256=digest.hexdigest(),
            sampled_summary_sha256=sha(directory/'sampled_summary.json'), statistics_match_saved_summary=True))
        print(json.dumps(dict(stage='client_metrics_extracted', policy=policy, rate=rate,
                              elapsed_seconds=round(time.monotonic()-started, 1))), flush=True)
    rates = [4., 6.]
    assert set(cells) == {(p, r) for p in POLICIES for r in rates}
    csv_write(out/'per_request.csv', all_rows)
    csv_write(out/'comparison.csv', comparisons)
    sys.path.insert(0, str(packages))
    os.environ['MPLCONFIGDIR'] = str(out/'mplconfig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    generated = []

    def finish(fig, name, title):
        fig.suptitle(title, fontsize=14)
        fig.text(.5, .015, FOOTNOTE, ha='center', fontsize=8, color='#475569')
        fig.tight_layout(rect=(0, .055, 1, .94))
        for suffix in ['pdf', 'png', 'svg']:
            path = out/(name+'.'+suffix)
            fig.savefig(path, dpi=180, bbox_inches='tight')
            generated.append(path.name)
        plt.close(fig)

    def ecdf(ax, values, name, color):
        values = sorted(v for v in values if v is not None)
        ax.step(values, np.arange(1, len(values)+1)/len(values), where='post', label=name, color=color, linewidth=1.7)
        ax.set_ylim(0, 1.01)
        ax.grid(alpha=.2)

    for logarithmic in [False, True]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
        for i, rate in enumerate(rates):
            for j, (metric, scale, unit) in enumerate([('ttft_ms', 1000, 's'), ('tpot_ms', 1, 'ms/token')]):
                ax = axes[i, j]
                for policy, name, color in zip(POLICIES, NAMES, COLORS):
                    values = [r[metric]/scale for r in cells[policy, rate]['rows'] if r[metric] is not None]
                    ecdf(ax, values, name, color)
                if logarithmic: ax.set_xscale('log')
                else: ax.set_xlim(left=0)
                ax.set(title=f'Nominal rate {rate:g} req/s', xlabel=f'{"TTFT" if j == 0 else "TPOT"} ({unit})', ylabel='Empirical CDF')
                if i == 0 and j == 0: ax.legend(fontsize=8)
        finish(fig, 'ttft_tpot_cdf_log' if logarithmic else 'ttft_tpot_cdf',
               'Weka client latency distributions'+(' (log x-axis)' if logarithmic else ''))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for ax, (metric, stat, factor, title) in zip(axes.flat, [
        ('ttft_ms', 'mean', 1000, 'Mean TTFT (s)'), ('ttft_ms', 'p99', 1000, 'P99 TTFT (s)'),
        ('tpot_ms', 'mean', 1, 'Mean TPOT (ms/token)'), ('tpot_ms', 'p99', 1, 'P99 TPOT (ms/token)')]):
        for policy, name, color in zip(POLICIES, NAMES, COLORS):
            ax.plot(rates, [cells[policy, r]['summary']['metrics'][metric][stat]/factor for r in rates],
                    marker='o', color=color, label=name)
        ax.set(title=title, xlabel='Nominal request rate (req/s)', ylabel=title)
        ax.set_xticks(rates)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    finish(fig, 'mean_p99_by_rate', 'Weka mean and P99 client latency at two measured rates')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, field, unit, title in [(axes[0], 'output_tps', 'Output token/s', 'Output throughput (higher is better)'),
        (axes[1], 'workflow_ms', 'Minutes', 'Mean workflow latency (lower is better)')]:
        for index, (policy, name, color) in enumerate(zip(POLICIES, NAMES, COLORS)):
            values = [cells[policy, r]['summary']['output_tps'] if field == 'output_tps' else
                      cells[policy, r]['summary']['metrics']['workflow_ms']['mean']/60000 for r in rates]
            pos = np.arange(2)+(index-1.5)*.2
            ax.bar(pos, values, width=.19, color=color, label=name)
        ax.set_xticks([0, 1], ['R=4', '1.5R=6'])
        ax.set(ylabel=unit, title=title)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=8)
    finish(fig, 'throughput_workflow', 'Weka throughput and workflow completion time')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, rate in zip(axes, rates):
        for policy, name, color in zip(POLICIES, NAMES, COLORS):
            ecdf(ax, [v/60000 for v in cells[policy, rate]['workflows']], name, color)
        ax.set(title=f'Nominal rate {rate:g} req/s; 8 instances', xlabel='Workflow latency (minutes)', ylabel='Empirical CDF')
    axes[0].legend(fontsize=8)
    finish(fig, 'workflow_latency_cdf', 'Weka workflow latency distributions (one source trace replicated)')
    readme = '''# 本次 Weka 实验图表

图表对应 results/weka_sampled_20261109，四策略、名义速率4/6、每组952条测量请求。来自同一条Weka完整多agent轨迹的8个独立实例，每策略每档只运行一次。输入按匿名前缀哈希重建、固定输出长度，关闭原始工具等待；属于依赖感知轨迹回放。四策略包含本地Preble和修复后的本地Dynamo。

## 可用图

- ttft_tpot_cdf.pdf：两档负载下全部请求的TTFT与TPOT经验CDF。
- ttft_tpot_cdf_log.pdf：相同数据，对数横轴。
- mean_p99_by_rate.pdf：TTFT/TPOT的均值与P99。两点连线仅连接已测点，不代表完整速率扫描。
- throughput_workflow.pdf：输出吞吐与平均工作流耗时。
- workflow_latency_cdf.pdf：8个工作流实例的耗时CDF；实例来自同一条轨迹，不是8种任务。

每张均附PNG和SVG。per_request.csv含全部7616条测量请求，comparison.csv含汇总值。TTFT从实际发送到首个内容token；TPOT为每请求首末内容token间隔除以输出token数减一，单token请求不计TPOT。工作流从首请求实际发送到最后请求完成。吞吐包含排空。分位数采用(N-1)q线性插值。

已从封存客户端记录重新计算图中指标并逐组与抽样审计汇总核对，未重复底层日志审计。metric_extraction_checks.json记录原始客户端文件SHA256和核对结果。图中没有重复实验置信区间，不能证明稳定算法排名。

## 本次未生成的图

cache_hit_ratio.pdf、cache_hit_ratio_over_time.pdf：本次全局实际命中/预填充指标为null，没有完整独立验证的全量数据。

running_batch_size.pdf：抽样快照不能代表完整运行批量时间曲线；本次未提取验收完整的全量原生运行队列序列。

旧六张同名图位于 results/weka_trace_b_compare_20261030T170218Z/trace_b_paper_comparison，属于Trace B；不能作为此次Weka结果使用。
'''
    (out/'README_zh.md').write_text(readme)
    checks = dict(client_metric_extraction_verified=True, cells=8, measured_requests=len(all_rows),
        acceptance_level='sampled', full_independent_audit_passed=False, engine_logs_reaudited=False,
        elapsed_seconds=time.monotonic()-started, receipts=receipts, matplotlib=matplotlib.__version__,
        generator_sha256=sha(Path(__file__)), generated=generated)
    (out/'metric_extraction_checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    bundle = out/'weka_figures.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in generated+['README_zh.md', 'per_request.csv', 'comparison.csv', 'metric_extraction_checks.json']:
            archive.write(out/name, name)
    print(json.dumps(dict(stage='complete', elapsed_seconds=time.monotonic()-started, bundle=str(bundle))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plot-packages', type=Path, required=True)
    args = parser.parse_args()
    main(args.root.resolve(), args.out.resolve(), args.plot_packages.resolve())
