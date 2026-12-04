"""Add monotonic native-queue snapshots to the existing audited engine wrapper."""
import functools,json,os,time
if os.environ.get('WEKA_LOG_LOCKFILE'):
    from serialized_stdio import install
    install()
from pathlib import Path
import vllm.v1.engine.core as core
for _name in ('step','step_with_batch_queue'):
    _original=getattr(core.EngineCore,_name)
    def observed(self,*args,_original=_original,_name=_name,**kwargs):
        result=_original(self,*args,**kwargs)
        tracker=getattr(self,'lmetric_tracker',None)
        print('AGENT_QUEUE '+json.dumps(dict(monotonic_ns=time.monotonic_ns(),pid=os.getpid(),
            seq=getattr(tracker,'seq',None),running=len(self.scheduler.running),waiting=len(self.scheduler.waiting),
            waiting_ids=[r.request_id for r in self.scheduler.waiting])),flush=True)
        return result
    setattr(core.EngineCore,_name,observed)
_wrapper=Path(__file__).resolve().parents[1]/'full_performance/delta_launch.py'
exec(compile(_wrapper.read_text(),str(_wrapper),'exec'),globals())
