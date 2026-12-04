"""One real Ascend replica, using the existing full journal/pool verifier."""
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/real_agent_compare'))
spec = importlib.util.spec_from_file_location('single_card_existing_runner', ROOT/'scripts/real_agent_compare/run.py')
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
base = r.base


def configure():
    cfg = json.loads((ROOT/'configs/four_npu/experiment.json').read_text())
    cfg.update(model='/models/Qwen2.5-7B-Instruct', physical_devices=[1], logical_devices=[0],
        max_num_seqs=4, max_model_len=131072, max_num_batched_tokens=2048,
        gpu_memory_utilization=.7, num_gpu_blocks_override=4096, block_size=128,
        engine_base_port=18981, router_port=18990, request_timeout_seconds=1800,
        router_max_concurrent_requests=32, datasets=['weka'],
        scope='single-card parameter plumbing and host service-proxy calibration; no multi-replica performance claim')
    base.CONFIG.update(cfg); base._dual.PHYS_DEVICES=[1]
    r.stream_audit._MARKERS=re.compile(rb'VALIDATION_[A-Z_]+ |AGENT_QUEUE |KV_STATE state=|POLICY_TIMING ')
    r.stream_audit.install(base)
    return cfg


class Session(r.Session):
    def __init__(self, out, policy, config_path):
        super().__init__(out, policy)
        self.count=1; self.idxs=[0]
        self.config_path=Path(config_path).resolve()
        self.env['PYTHONPATH']=str(ROOT/'scripts/policy_single_npu')+':'+self.env['PYTHONPATH']
        self.status.update(engine_count=1, devices=[1], physical_devices=[1],
                           scope=base.CONFIG['scope'], timing_scope='host_schedule_execute_update_before_event_serialization')
        self.status['policy_config_sha256']=r.sha(self.config_path)
        self.status['binary_sha256']=r.sha(self.out.parent/'bins'/policy)
        record=subprocess.run(self.router_cmd()+['--check-policy-config'],env=self.env,
                              capture_output=True,text=True,check=True)
        self.status['policy_parameters']=json.loads(record.stdout)
        self.save()

    def engine_cmd(self, idx):
        cmd=super().engine_cmd(idx);cmd[2]=str(ROOT/'scripts/policy_single_npu/launch.py')
        return cmd

    def router_cmd(self):
        cmd=super().router_cmd()
        flag='--preble-cost-config' if self.policy=='preble-q' else '--dynamo-cost-config'
        return cmd+[flag,str(self.config_path)]

    def start(self):
        before=self.smi('npu_before.txt')
        assert before.count('No running processes found')==1, 'Device already occupied'
        for port in [self.base_port,self.port]:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);sock.bind(('127.0.0.1',port))
        cmd=self.engine_cmd(0)
        p=self.spawn(cmd,'engine_0.log',dict(self.env,ASCEND_RT_VISIBLE_DEVICES='0'))
        self.engines=[p];self.status['engines']=[dict(physical_device=1,runtime_device=0,pid=p.pid,command=cmd)];self.save()
        self.health(self.base_port,p)
        smi=self.smi('npu_loaded.txt')
        runtime=base.tagged(self.out/'engine_0.log','VALIDATION_RUNTIME')[-1]
        profile=base.tagged(self.out/'engine_0.log','VALIDATION_PROFILE')[-1]
        assert runtime['kv_groups']==1 and runtime['scheduler_block_size']==runtime['hash_block_size']==128
        assert runtime['num_blocks']==4096 and runtime['enforce_eager'] and not runtime['async_scheduling']
        for key in ['max_num_seqs','max_num_batched_tokens','max_model_len']:
            assert profile[key]==base.CONFIG[key],(key,profile)
        assert profile['model']==base.CONFIG['model'] and profile['tensor_parallel_size']==profile['pipeline_parallel_size']==1
        assert str(runtime['pid']) in smi,('worker physical device identity missing',runtime['pid'])
        self.status['actual_runtime']=[runtime];self.status['actual_profile']=[profile];self.save()
        (self.out/'clients.json').write_text(json.dumps([f'http://127.0.0.1:{self.base_port}']))
        cmd=self.router_cmd();self.gateway=self.spawn(cmd,'gateway.log',self.env)
        self.status['gateway']=dict(pid=self.gateway.pid,command=cmd);self.save();self.health(self.port,self.gateway)
        self.wait_for(lambda:'GET /v1/metrics HTTP/1.1" 200' in (self.out/'engine_0.log').read_text(),30,'SSE subscription')
        modes=base.tagged(self.out/'engine_0.log','VALIDATION_LOGGING')
        assert len({m['pid'] for m in modes})>=2 and all(m['mode']=='process_serialized_stdio' for m in modes)
        self.reset();self.status['subscribed_before_requests']=True;self.save()
