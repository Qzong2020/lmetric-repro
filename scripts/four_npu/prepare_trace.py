"""Validate existing author-inflated Trace B tokens against raw data and tokenizer."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = Path(sys.argv[1])
    raw_path = ROOT / 'data/paper_cpu/qwen_traceB_blksz_16.jsonl'
    tokens_path = ROOT / 'results/paper_cpu/replay-B/tokenized.jsonl'
    origin_tok_path = ROOT / 'models/paper-qwen2-7b-tokenizer/tokenizer.json'
    experiment = json.loads((ROOT / 'configs/four_npu/experiment.json').read_text())
    tok_path = ROOT / experiment['model'] / 'tokenizer.json'
    config = json.loads((ROOT / 'configs/paper_cpu/inputs.json').read_text())
    for p in (raw_path, origin_tok_path):
        expected = next(f for f in config['files'] if f['path'] == str(p.relative_to(ROOT)))
        assert sha(p) == expected['sha256']
    tokenizer = Tokenizer.from_file(str(tok_path))
    rows = [json.loads(s) for s in tokens_path.open()]
    raw = [json.loads(s) for s in itertools.islice(raw_path.open(), len(rows))]
    forward = {16: {}, 128: {}}
    reverse = {16: {}, 128: {}}
    repeats = {16: 0, 128: 0}
    for i, (r, original) in enumerate(zip(rows, raw)):
        ids = r['input_tokens']
        assert r['index'] == i
        assert r['input_length'] == original['input_length'] == len(ids)
        assert r['output_length'] == original['output_length'] > 0
        assert r['hash_ids'] == original['hash_ids']
        text = tokenizer.decode(ids, skip_special_tokens=False)
        assert tokenizer.encode(text, add_special_tokens=False).ids == ids, ('tokenizer roundtrip', i)
        r.update(text=text, timestamp_seconds=original['timestamp'],
                 source_index=i, chat_id=original.get('chat_id'),
                 parent_chat_id=original.get('parent_chat_id'))
        for size in (16, 128):
            for j in range(len(ids) // size):
                # Cache identity includes every preceding block, as in a prefix tree.
                anonymous = tuple(r['hash_ids'][:(j + 1) * (size // 16)])
                tokens = tuple(ids[:(j + 1) * size])
                if anonymous in forward[size]:
                    repeats[size] += 1
                    assert forward[size][anonymous] == tokens, (i, size, 'prefix changed')
                if tokens in reverse[size]:
                    assert reverse[size][tokens] == anonymous, (i, size, 'prefix alias')
                forward[size][anonymous] = tokens
                reverse[size][tokens] = anonymous
    selected = rows[:64]
    assert max(r['input_length'] + r['output_length'] for r in selected) <= 8192
    target = out / 'trace_b_64.jsonl'
    with target.open('x') as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    result = dict(passed=True, source=str(raw_path), source_sha256=sha(raw_path),
                  inflated_tokens=str(tokens_path), inflated_sha256=sha(tokens_path),
                  tokenizer_sha256=sha(tok_path), checked_requests=len(rows),
                  actual_model=experiment['model'], tokenizer_path=str(tok_path),
                  origin_tokenizer_sha256=sha(origin_tok_path),
                  measured_source_indices=[0, 63], measured_requests=64,
                  full_prefix_checks=repeats, block_sizes=[16, 128],
                  trace_sha256=sha(target),
                  max_context=max(r['input_length'] + r['output_length'] for r in selected),
                  raw_span_seconds=selected[-1]['timestamp_seconds'] - selected[0]['timestamp_seconds'],
                  scope='anonymous real Trace B lengths/timestamps/prefixes; no original semantic content; no inference')
    (out / 'trace_validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
