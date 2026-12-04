"""Publish only recorded, audited groups; retain all workflow instance values."""
import csv,json
from pathlib import Path
import sys

def write_csv(path, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    temp.replace(path)

def main(root):
    groups=[g for g in map(json.loads,(root/'groups.jsonl').open())]
    rows=[];workflows=[]
    for g in groups:
        row={k:g.get(k) for k in ['dataset','policy','label','nominal_rps','requests','failures','elapsed_seconds','actual_dispatch_span_seconds','actual_send_rps','request_throughput_rps','output_tps','hit_rate','actual_hit_tokens','prefill_work','input_tokens','output_tokens','dependencies_verified','ledger_verified']}
        if row['actual_send_rps'] is None:row['actual_send_rps']=(g['requests']-1)/g['actual_dispatch_span_seconds']
        for metric,stats in g['metrics'].items():
            if stats:
                row.update({metric+'_'+k:v for k,v in stats.items()})
        for k in ['first_queue','peak_aggregate_waiting','sustained_queue','longest_snapshot_held_positive_seconds','snapshot_held_positive_fraction']:row['queue_'+k]=g['queues'][k]
        rows.append(row)
        if g['dataset']=='weka':
            path=Path(g['artifact_directory'])/(g['label']+'_workflows.json')
            for wf in json.loads(path.read_text()):
                workflows.append(dict(policy=g['policy'],nominal_rps=g['nominal_rps'],**wf))
    write_csv(root/'comparison_progress.csv',rows)
    write_csv(root/'weka_workflows_progress.csv',workflows)
    state=dict(trace_b_completed=sum(g['dataset']=='trace_b' for g in groups),weka_completed=sum(g['dataset']=='weka' for g in groups),
               formal_total=len(groups),required_formal_total=16,complete=(root/'completion.json').exists())
    (root/'progress_summary.json').write_text(json.dumps(state,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
