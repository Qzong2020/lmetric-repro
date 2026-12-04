"""Read-only interactive status helper for one four-card validation directory."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

_spec=importlib.util.spec_from_file_location('four_card_readonly_harness',Path(__file__).with_name('run.py'))
h=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(h)
h.configure()
out=Path(sys.argv[1]).resolve()
cursors={}


def request_counts(directory):
    path=directory/'requests.jsonl'
    cursor,counts=cursors.get(str(path),(0,dict(saved=0,errors=0,weka=0,recent=[])))
    if not path.exists():return counts
    with path.open('rb') as f:
        f.seek(cursor)
        while True:
            line=f.readline()
            if not line or not line.endswith(b'\n'):break
            row=json.loads(line);cursor=f.tell()
            counts['saved']+=1;counts['errors']+=int('error' in row)
            counts['weka']+=int(row['label'].startswith('weka_'))
            counts['recent'].append(dict(label=row['label'],input_tokens=len(row['input_tokens']),
                output_tokens=row['request']['max_tokens'],error=row.get('error'),
                elapsed_seconds=(row['end_ns']-row['sent_ns'])/1e9))
            counts['recent']=counts['recent'][-5:]
    cursors[str(path)]=(cursor,counts)
    return counts


def inspect(action):
    if action=='smi':
        p=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=15)
        return dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
    if action=='resources':
        return {key:Path('/sys/fs/cgroup',key).read_text().strip() for key in
            ['memory.current','memory.max','pids.current','pids.max','cpu.max']}
    if action=='status':
        value=json.loads((out/'status.json').read_text())
        if value.get('session'):
            value['request_evidence']=request_counts(out/value['session'])
        return value
    if action=='driver':
        with (out/'driver.log').open('rb') as f:
            f.seek(max(0,f.seek(0,2)-12000));return f.read().decode(errors='replace')
    if action=='queues':
        value=json.loads((out/'status.json').read_text())
        directory=h.r.seekable_logs.LogPath(out/value['session']);result=[]
        for idx in range(4):
            index=h.r.stream_audit.index(directory/f'engine_{idx}.log')
            record=list(index.records(index.offsets['AGENT_QUEUE'][-1:],h.base.strip_ansi))
            result.append(dict(engine=idx,latest_queue=record[-1] if record else None))
        return result
    raise ValueError('unknown read-only action')


print(json.dumps(dict(ready=True,out=str(out))),flush=True)
for line in sys.stdin:
    try:
        command=json.loads(line)
        print(json.dumps(dict(action=command['action'],result=inspect(command['action'])),ensure_ascii=False),flush=True)
    except Exception as exc:
        print(json.dumps(dict(error=repr(exc))),flush=True)
