"""Low overhead progress snapshot; never reads or controls foreign processes."""
import datetime
import json
from pathlib import Path
import sys
import time

def main(out):
    active=[]
    for p in out.glob('*/run.json'):
        try:r=json.loads(p.read_text())
        except json.JSONDecodeError:continue
        if not r.get('finished'):active.append((p.parent,r))
    rows=[]
    for d,run in active:
        records=[]
        if (d/'requests.jsonl').exists():
            for line in (d/'requests.jsonl').open():
                try:records.append(json.loads(line))
                except json.JSONDecodeError:pass
        phase='starting';plan=None
        for label in ['measurement','capacity_validation','offline','calibration','warmup']:
            p=d/(label+'_plan.json')
            if p.exists():plan=json.loads(p.read_text());phase=label;break
        completed=[r for r in records if r['label'].startswith(phase+'_')]
        queues={};unsupported=[]
        for i in range(4):
            p=d/f'engine_{i}.log'
            if not p.exists():continue
            with p.open('rb') as f:f.seek(max(0,p.stat().st_size-262144));tail=f.read().decode(errors='replace')
            if 'LMetric request-v1 does not support preempt/resume' in tail:unsupported.append(i)
            for l in reversed(tail.splitlines()):
                if 'VALIDATION_STEP ' not in l:continue
                try:r=json.loads(l.split('VALIDATION_STEP ',1)[1])
                except json.JSONDecodeError:continue
                queues[i]={k:r[k] for k in ['seq','running','waiting']};break
        rows.append(dict(session=d.name,phase=phase,policy=run['policy'],completed=len(completed),
            total=len(plan['requests']) if plan else None,elapsed_seconds=(time.monotonic_ns()-plan['origin_monotonic_ns'])/1e9 if plan else None,
            failures=[dict(label=r['label'],error=r['error']) for r in completed if 'error' in r],
            queues=queues,unsupported=unsupported,final_summary_written=(d/(phase+'_summary.json')).exists()))
    formal=sum(1 for _ in (out/'formal_groups.jsonl').open()) if (out/'formal_groups.jsonl').exists() else 0
    result=dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage='live_progress',formal_groups_completed=formal,active=rows)
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
