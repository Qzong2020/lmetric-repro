"""Version-bound audit for parameterized local Preble/Dynamo runs."""
import collections
import hashlib
import json
import math
import subprocess
from pathlib import Path
from replay_audit import decision_check


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def startup_parameters(path):
    with path.open() as f:
        header=f.read(65536)
    records=[]
    for line in header.splitlines():
        if 'POLICY_PARAMETERS ' in line:
            records.append(json.loads(line.split('POLICY_PARAMETERS ',1)[1]))
    if len(records)>1:raise ValueError('ambiguous startup parameters')
    return records[0] if records else None


def audit_session(s, rows, base):
    recorded=startup_parameters(s.out/'gateway.log')
    frozen=s.status.get('policy_parameters')
    if recorded is None or frozen is None or recorded!=frozen:
        raise ValueError('missing or mismatched frozen/startup parameters')
    if recorded['policy']!=s.policy:raise ValueError('policy identity mismatch')
    flag='--preble-cost-config' if s.policy=='preble-q' else '--dynamo-cost-config'
    command=s.status['gateway']['command']
    if flag not in command:raise ValueError('profile flag missing from actual launch command')
    path=Path(command[command.index(flag)+1])
    if sha(path)!=s.status.get('policy_config_sha256'):raise ValueError('configuration file changed')
    if sha(command[0])!=s.status.get('binary_sha256'):raise ValueError('binary identity changed')
    # Re-use the exact frozen binary's parser. Python and serde_json can differ
    # by one ULP when reading the same decimal; never replace hash checks with
    # a broad numeric tolerance or assume Python's parse is the serving value.
    checked=subprocess.run(command+['--check-policy-config'],capture_output=True,text=True,check=True)
    if json.loads(checked.stdout)!=recorded:raise ValueError('effective loader parameters differ from startup')
    binding=s.status.get('calibration_binding')
    if binding:
        binding_path=Path(binding['path'])
        if sha(binding_path)!=binding['sha256']:raise ValueError('profile binding changed')
        bound=json.loads(binding_path.read_text())
        if bound['config_sha256']!=s.status['policy_config_sha256']:raise ValueError('binding/config mismatch')
        if sha(bound['model_identity_file'])!=bound['model_identity_sha256']:raise ValueError('bound model manifest changed')
        if not s.status.get('model_files_verified_before_start'):raise ValueError('bound model files not verified')
    cfg=s.status['config'];block_size=int(cfg['block_size'])
    if int(command[command.index('--kvcache-block-size')+1])!=block_size:raise ValueError('block size mismatch')
    p=recorded['parameters']
    if p['schema_version'] not in [1,2]:raise ValueError('unsupported parameters schema')
    weight=p.get('overlap_weight',1.)
    threshold=recorded.get('match_ratio_threshold',.5)
    if not math.isfinite(weight) or weight<0 or (p['schema_version']==1 and weight==0) or not math.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('invalid frozen scoring parameters')
    if s.policy=='dynamo-q' and p['schema_version']==2:
        from dynamo_v1_1_audit import audit
        return dict(audit(s,rows,base,p),requests=len(rows),parameters_verified=True,profile_id=p['profile_id'],
            config_sha256=s.status['policy_config_sha256'],binary_sha256=s.status['binary_sha256'],block_size=block_size,overlap_weight=weight)
    extras=collections.defaultdict(dict)
    if s.policy=='preble-q':
        for line in base.log_lines(s.out/'gateway.log'):
            if ' PREBLE_CANDIDATE ' not in line:continue
            value=base.fields(line);rid=int(value['request_id']);engine=int(value['engine'])
            if engine in extras[rid]:raise ValueError('duplicate Preble observation')
            extras[rid][engine]=value
    for row in rows:
        if not decision_check(row,s.policy,block_size,extras.get(row['request_id']),weight,threshold):
            raise ValueError(('score/decision mismatch',row['request_id']))
    return dict(requests=len(rows),score_decisions_verified=True,parameters_verified=True,
                profile_id=p['profile_id'],config_sha256=s.status['policy_config_sha256'],
                binary_sha256=s.status['binary_sha256'],block_size=block_size,overlap_weight=weight,
                match_ratio_threshold=threshold)
