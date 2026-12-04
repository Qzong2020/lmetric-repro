"""Fail-closed experiment-runner binding for a measured proxy candidate."""
import hashlib
import json
from pathlib import Path

BACKEND_FIELDS=['model','max_model_len','max_num_seqs','max_num_batched_tokens',
                'num_gpu_blocks_override','block_size','tensor_parallel_size','execution_mode']


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def validate(binding_path, config_path, backend, *, verify_model_files=True):
    binding_path=Path(binding_path);config_path=Path(config_path)
    value=json.loads(binding_path.read_text())
    if value['config_sha256']!=sha(config_path):raise ValueError('candidate configuration hash mismatch')
    for key in BACKEND_FIELDS:
        if backend[key]!=value['backend'][key]:raise ValueError(('profile/backend mismatch',key))
    model_path=Path(value['model_identity_file'])
    if sha(model_path)!=value['model_identity_sha256']:raise ValueError('model manifest changed')
    model=json.loads(model_path.read_text())
    if model['model']!=backend['model']:raise ValueError('model path mismatch')
    if verify_model_files:
        for record in model['files']:
            path=Path(model['model'])/record['file']
            if path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']:
                raise ValueError(('model file mismatch',record['file']))
    if value.get('hardware_name')!='910B2':raise ValueError('unsupported hardware binding')
    return value
