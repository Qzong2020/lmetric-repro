"""Fetch pinned public traces, check integrity, and inventory every request."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
QWEN = '5f7439c51ec248a0c585f7d90a41a6f57773b912'
MOONCAKE = '811c97f0f8fd3687e199e7c3589a92a68fa9a6a1'


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def download(url, path, expected_sha=None, expected_size=None):
    if not path.exists():
        partial = path.with_suffix(path.suffix + '.part')
        with urllib.request.urlopen(url, timeout=60) as source, partial.open('wb') as target:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                target.write(block)
        assert expected_size is None or partial.stat().st_size == expected_size
        assert expected_sha is None or sha(partial) == expected_sha
        partial.rename(path)
    assert expected_size is None or path.stat().st_size == expected_size
    assert expected_sha is None or sha(path) == expected_sha
    return path


def inventory(path, name, block_size, time_divisor):
    count = inputs = outputs = 0
    maxima = dict(input_length=0, output_length=0, total_length=0)
    longest = None
    first = previous = None
    beyond = {8192: 0, 32768: 0, 131072: 0}
    for line in path.open():
        row = json.loads(line)
        length, output = row['input_length'], row['output_length']
        timestamp = row['timestamp'] / time_divisor
        assert length > 0 and output > 0
        assert len(row['hash_ids']) == (length + block_size - 1) // block_size, (name, count)
        assert previous is None or timestamp >= previous, (name, count, 'timestamp reversal')
        assert all(isinstance(h, int) and h >= 0 for h in row['hash_ids'])
        if first is None:
            first = timestamp
        previous = timestamp
        total = length + output
        if total > maxima['total_length']:
            longest = dict(index=count, **row)
        maxima['input_length'] = max(maxima['input_length'], length)
        maxima['output_length'] = max(maxima['output_length'], output)
        maxima['total_length'] = max(maxima['total_length'], total)
        for limit in beyond:
            beyond[limit] += total > limit
        count += 1
        inputs += length
        outputs += output
    assert count > 0 and previous > first
    return dict(name=name, path=str(path.resolve()), sha256=sha(path), bytes=path.stat().st_size,
                requests=count, input_tokens=inputs, output_tokens=outputs,
                duration_seconds=previous-first, timestamp_divisor=time_divisor,
                source_block_size=block_size, maxima=maxima, requests_beyond_context=beyond,
                longest_request=longest, schema_passed=True)


def prepare(out, name):
    names = dict(trace_a='qwen_traceA_blksz_16.jsonl', trace_b='qwen_traceB_blksz_16.jsonl',
                 coder='qwen_coder_blksz_16.jsonl', thinking='qwen_thinking_blksz_16.jsonl')
    if name in ('trace_a', 'trace_b'):
        path = ROOT / 'data/paper_cpu' / names[name]
        items = json.loads((ROOT/'configs/paper_cpu/inputs.json').read_text())['files']
        pin = next(x for x in items if x['path'] == str(path.relative_to(ROOT)))
        assert sha(path) == pin['sha256'] and path.stat().st_size == pin['bytes']
        result = inventory(path, name, 16, 1)
        result.update(repository_revision=QWEN, url=pin['url'])
    elif name in names:
        relative = f'alibaba-edu/qwen-bailian-usagetraces-anon/{QWEN}/{names[name]}'
        with urllib.request.urlopen('https://raw.githubusercontent.com/'+relative, timeout=60) as r:
            pointer = r.read().decode()
        (out/'data'/(names[name]+'.lfs-pointer')).write_text(pointer)
        expected_sha = next(x.split(':', 1)[1] for x in pointer.splitlines() if x.startswith('oid sha256:'))
        expected_size = int(next(x.split()[1] for x in pointer.splitlines() if x.startswith('size ')))
        url = 'https://media.githubusercontent.com/media/'+relative
        path = download(url, out/'data'/names[name], expected_sha, expected_size)
        result = inventory(path, name, 16, 1)
        result.update(repository_revision=QWEN, url=url)
    else:
        relative = f'kvcache-ai/Mooncake/{MOONCAKE}/FAST25-release/traces/toolagent_trace.jsonl'
        url = 'https://raw.githubusercontent.com/'+relative
        path = download(url, out/'data'/'toolagent_trace.jsonl')
        # Mooncake's documented timestamps are milliseconds, blocks are 512 tokens.
        result = inventory(path, name, 512, 1000)
        result.update(repository_revision=MOONCAKE, url=url)
    with (out/(name+'_inventory.json')).open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != 'longest_request'}), flush=True)
    return result


def main():
    out = Path(sys.argv[1]).resolve()
    names = ['trace_b', 'trace_a', 'coder', 'kimi', 'thinking']
    results = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(prepare, out, name):name for name in names}
        for future in concurrent.futures.as_completed(pending):
            try:
                results.append(future.result())
            except Exception as e:
                errors.append(dict(dataset=pending[future], error=repr(e)))
    result = dict(passed=not errors and len(results)==5, datasets=results, errors=errors)
    with (out/'data_gate.json').open('x') as f:
        json.dump(result, f, indent=2)
    if errors:
        raise RuntimeError(errors)


if __name__ == '__main__':
    main()
