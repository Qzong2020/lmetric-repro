"""Real long-context gate; diagnostic prompts never count as measured traces."""
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/four_npu'))
import experiment as base


def main():
    out = Path(sys.argv[1]).resolve()
    cfg = json.loads((out/'intended_config.json').read_text())
    base.CONFIG.update(cfg)
    # Worst-case KV reservation of three 128K requests fits 4096 blocks.
    base.CONFIG['max_num_seqs'] = 3
    s = base.FourSession(out/('long_context_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())), 'lmetric-q', 1)
    s.env['VLLM_LMETRIC_CONTEXT_LIMIT'] = str(cfg['max_model_len'])
    original = s.engine_cmd
    s.engine_cmd = lambda idx: original(idx) + ['--hf-overrides', json.dumps({'rope_scaling':cfg['rope_scaling']})]
    s.status.update(stage='long_context_validation', measured=False, rope_scaling=cfg['rope_scaling'])
    s.save()
    try:
        s.start()
        results = []
        tokenizer = base.TOKENIZER
        unit = tokenizer.encode(' test', add_special_tokens=False).ids
        assert len(unit)==1
        for length, output in [(313, 8), (9000, 8), (33000, 8), (126195, 332)]:
            ids = unit * length
            text = tokenizer.decode(ids, skip_special_tokens=False)
            assert tokenizer.encode(text, add_special_tokens=False).ids == ids
            fixture = dict(text=text,input_tokens=ids,input_length=length,output_length=output,source_index=-1)
            s.reset()
            row = s.request(fixture, f'diagnostic_length_{length}')
            assert 'error' not in row, row.get('error')
            s.drain()
            s.verify(filename=f'length_{length}_verified.json')
            row = s.reconcile([row])[0]
            assert row['actual_hits']==0 and row['prefill_work']==length
            result = {k:row[k] for k in ['label','ttft_ms','tpot_ms','latency_ms','actual_hits','prefill_work']}
            results.append(result)
            print(json.dumps(result), flush=True)
        s.status.update(passed=True)
        gate = dict(passed=True, session=str(s.out), max_model_len=cfg['max_model_len'],
                    rope_scaling=cfg['rope_scaling'],max_num_seqs=3,results=results,measured=False)
        with (out/'long_context_gate.json').open('x') as stream:
            json.dump(gate, stream, indent=2)
    except BaseException as error:
        s.status.update(passed=False,failure=repr(error))
        raise
    finally:
        s.save()
        s.close()


if __name__ == '__main__':
    main()
