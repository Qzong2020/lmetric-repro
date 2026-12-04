"""Load the fitted proxy under its binding and force native cache evictions."""
import importlib.util
import json
from pathlib import Path
import sys
import traceback

from session import Session,configure,base,r,ROOT
from binding import validate,sha
spec=importlib.util.spec_from_file_location('single_candidate_groups',Path(__file__).with_name('run.py'))
groups=importlib.util.module_from_spec(spec);spec.loader.exec_module(groups)


def main(out, session_name="preble_candidate_validation"):
    cfg=configure();binding_path=out/'preble_candidate.binding.json';config_path=out/'preble_candidate_not_activated.json'
    binding=validate(binding_path,config_path,cfg)
    smi=__import__('subprocess').run(['npu-smi','info'],capture_output=True,text=True,check=True).stdout
    if '910B2' not in smi:raise ValueError('hardware mismatch')
    s=Session(out/session_name,'preble-q',config_path)
    s.status.update(calibration_binding=dict(path=str(binding_path.resolve()),sha256=sha(binding_path)),
        model_files_verified_before_start=True,candidate_validation_only=True)
    s.save();passed=False
    try:
        print('Candidate binding and model file hashes verified',flush=True)
        s.start()
        groups.group(s,[groups.fixture(313,960000,8)],'warmup');s.reset()
        rows=[]
        for i in range(17):
            # At 4096 physical blocks, 17 independent 32K inputs exceed cache capacity.
            row=groups.group(s,[groups.fixture(32768,970000+i,1)],f'eviction_{i:02d}')[0]
            rows.append(row);print(json.dumps(dict(complete=i+1,request_id=row['request_id'],actual_hits=row['actual_hits'])),flush=True)
            assert row['actual_hits']==0
        s.verify(filename='full_verified.json')
        extras={}
        for line in base.log_lines(s.out/'gateway.log'):
            if ' PREBLE_CANDIDATE ' in line:
                fields=base.fields(line);extras[int(fields['request_id'])]=fields
        # Entire sequence fits inside the 180s window; no reset during the sequence.
        assert (max(x['end_ns'] for x in rows)-min(x['sent_ns'] for x in rows))/1e9<180
        assert [int(extras[x['request_id']]['preble_load']) for x in rows]==list(range(17))
        full=json.loads((s.out/'full_verified.json').read_text())[0]
        assert full['cache_removes']>0, 'eviction pressure did not actually evict blocks'
        result=dict(passed=True,session=session_name,candidate_only=True,requests=len(rows)+1,
            candidate_profile=s.status['policy_parameters']['parameters'],binding_verified=True,
            native_cache_removes=full['cache_removes'],history_window_survived_tree_updates=True,
            ledger_and_physical_pool_verified=True,multi_replica=False)
        (out/'candidate_validation.json').write_text(json.dumps(result,indent=2))
        s.status['passed']=True;s.save();passed=True
    except BaseException as exc:
        (out/(session_name+'_failure.json')).write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc()),indent=2));raise
    finally:s.close()
    if passed:print('Candidate validation and real eviction gate passed',flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),sys.argv[2] if len(sys.argv)>2 else 'preble_candidate_validation')
