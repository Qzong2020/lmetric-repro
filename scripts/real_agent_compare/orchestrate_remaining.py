"""Continue the authorized sequence after the already-running Trace B driver."""
import importlib.util,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def alive(pid):
    try:return 'real_agent_compare/run.py' in Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace')
    except FileNotFoundError:return False
def main(out,pid):
    while not (out/'trace_b_complete.json').exists():
        if not alive(pid):raise RuntimeError('Trace B driver exited before successful completion; no Weka inference started')
        time.sleep(10)
    while not (out/'weka_validation.json').exists():time.sleep(5)
    assert json.loads((out/'weka_validation.json').read_text())['passed']
    spec=importlib.util.spec_from_file_location('remaining_real_compare',ROOT/'scripts/real_agent_compare/run.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    for directory in sorted(out.glob('trace_b_*')):
        if directory.is_dir() and (directory/'npu_after.txt').exists():
            runner.archive_session(directory);print('archived '+directory.name,flush=True)
    with (out/'weka_driver.log').open('x') as log:
        p=subprocess.run([str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'scripts/real_agent_compare/run.py'),str(out),'weka'],
                         cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    assert p.returncode==0,('Weka driver failed; preserved logs',p.returncode)
    subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/real_agent_compare/report.py'),str(out),'--complete'],check=True)
    with (out/'npu_final.txt').open('x') as f:subprocess.run(['npu-smi','info'],stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
