"""Prepare a sparse Ascend measurement plan and empty CSV; runs no model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(hardware='Ascend 910B2', model='local Qwen2.5-7B-Instruct',
                    max_model_len=131072, rope_scaling='YaRN x4', max_num_seqs=4,
                    max_num_batched_tokens=2048, num_gpu_blocks=4096, block_size=128,
                    execution='sync eager', tensor_parallel_size=1)
    cases = []
    for context in [1024, 8192, 16384, 32768, 65536, 98304, 130000]:
        split = 'holdout' if context in [16384, 98304] else 'development'
        for concurrent, hit_ratio in [(1, 0), (1, .5), (1, .9), (2, .5), (4, 0), (4, .9)]:
            for output in [64, 256]:
                hit_tokens = int(context * hit_ratio) // 128 * 128
                for repeat in range(3):
                    cases.append(dict(sample_id=f'sample_{len(cases):04d}', split=split,
                        context_tokens=context, planned_hit_tokens=hit_tokens,
                        concurrent_sequences=concurrent, output_budget_tokens=output,
                        repeat=repeat, status='not_run'))
    payload = dict(schema_version=1, status='plan_only_no_measurements', identity=identity,
        cases=cases, notes=[
            'All lengths must be verified against the actual tokenizer and actual KV hits.',
            'Warm kernels, then reset or construct the specified cache state for every trial.',
            'Do not label TTFT as pure prefill time; record timing_scope and per-phase instrument provenance.',
            'Under mixed batching, define service-time attribution before fitting per-request costs.',
            'Holdout context groups must not be used to select scale, decode time or Dynamo weight.',
            'Single-card trials are followed by multi-card validation; no result is Ascend calibrated yet.'])
    (out/'measurement_plan.json').write_text(json.dumps(payload, indent=2))
    headers = list(cases[0])+['actual_hit_tokens', 'actual_output_tokens', 'prefill_seconds',
        'decode_seconds', 'decode_steps', 'ttft_seconds', 'timing_scope', 'instrumentation_id',
        'raw_log_sha256', 'model_identity_sha256', 'reset_id', 'device', 'error']
    with (out/'measurements_pending.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers);writer.writeheader();writer.writerows(cases)
    digest = hashlib.sha256((out/'measurement_plan.json').read_bytes()).hexdigest()
    (out/'plan_sha256.txt').write_text(digest+'\n')
    print(json.dumps(dict(cases=len(cases), independent_conditions=len(cases)//3, npu_runs=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out.resolve())
